use std::collections::{HashMap, HashSet};

use crate::deser::{BuiltinId, OuterEntryRole};
use crate::ir::{ConstVal, IrBinOp, IrUnOp};
use crate::luau::ast::*;

use super::dispatch::{extract_dispatchers, HandlerAst};
use super::roles::{analyze_vm_roles, VmFactoryRoles, VmRole};

#[derive(Debug, Clone, PartialEq)]
pub enum TmplVal {
    IntCol(u8, i32),
    ConstCol(u8, i32),
    Reg(Box<TmplVal>),
    Add(Box<TmplVal>, Box<TmplVal>),
    Sub(Box<TmplVal>, Box<TmplVal>),
    Lit(ConstVal),
    UpvalCell(Box<TmplVal>),
    UpvalRaw(Box<TmplVal>),
    Env,
    Chunk,
    VmInternal(String),
    RuntimeTable,
    RuntimeIndex(Box<TmplVal>),
    KeyReg(u8),
    Vararg,
    /// `tbl[key]` expression (used for nested table reads like `Env[k1][k2]` or `Upval[k]`)
    Index(Box<TmplVal>, Box<TmplVal>),
    BinOp(IrBinOp, Box<TmplVal>, Box<TmplVal>),
    UnOp(IrUnOp, Box<TmplVal>),
    BuiltinCall(BuiltinId, Vec<TmplVal>),
    NewTable,
    /// Value returned by an inline call expression (temporarily held in a local)
    CallResult {
        func: Box<TmplVal>,
        args: TmplCallArgs,
        packed: bool,
    },
    /// Local temporary `unpack(pack_reg, 1, pack_reg.n)`
    UnpackPack(Box<TmplVal>),
    /// Local temporary `unpack(pack_reg, start, pack_reg.n)`
    UnpackPackFrom(Box<TmplVal>, Box<TmplVal>),
    /// Local temporary `unpack(R, a, b)`
    UnpackRegRange(Box<TmplVal>, Box<TmplVal>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum TmplCallArgs {
    Fixed(Vec<TmplVal>),
    Range {
        base: Box<TmplVal>,
        count: Box<TmplVal>,
    },
    RangeWithPack {
        fixed: Vec<TmplVal>,
        pack_reg: Box<TmplVal>,
    },
    RangeOpen {
        base: Box<TmplVal>,
        fixed_count: Box<TmplVal>,
        pack_reg: Box<TmplVal>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum TmplCallRets {
    None,
    Single(TmplVal),
    Multi(Vec<TmplVal>),
    Range { base: TmplVal, count: TmplVal },
    Pack(TmplVal),
}

#[derive(Debug, Clone, PartialEq)]
pub enum TmplReturnVals {
    Empty,
    Fixed(Vec<TmplVal>),
    Range { base: TmplVal, end: TmplVal },
    Pack(TmplVal),
    FixedPlusPack { fixed: Vec<TmplVal>, pack_reg: TmplVal },
    RangePlusPack { base: TmplVal, fixed_count: TmplVal, pack_reg: TmplVal },
}

#[derive(Debug, Clone, PartialEq)]
pub enum TmplCond {
    Truthy(TmplVal),
    Falsy(TmplVal),
    Cmp {
        op: IrBinOp,
        lhs: TmplVal,
        rhs: TmplVal,
    },
}

impl TmplCond {
    pub fn invert(&self) -> Self {
        match self {
            TmplCond::Truthy(v) => TmplCond::Falsy(v.clone()),
            TmplCond::Falsy(v) => TmplCond::Truthy(v.clone()),
            TmplCond::Cmp { op, lhs, rhs } => {
                if let Some(inv) = op.invert_cmp() {
                    TmplCond::Cmp {
                        op: inv,
                        lhs: lhs.clone(),
                        rhs: rhs.clone(),
                    }
                } else {
                    TmplCond::Falsy(lhs.clone())
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpvalKindMap {
    pub kind_open: i64,
    pub kind_copy: i64,
    pub kind_parent: i64,
    pub kind_vararg: i64,
    /// Offsets `+1`, `+2`, `+3` inside each 3-element tuple `(slot, kind, vararg_len)`
    pub slot_off: usize,
    pub kind_off: usize,
    pub len_off: usize,
}

impl Default for UpvalKindMap {
    fn default() -> Self {
        Self {
            kind_open: 1,
            kind_copy: 2,
            kind_parent: 3,
            kind_vararg: 0,
            slot_off: 2,
            kind_off: 3,
            len_off: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TmplOp {
    Move {
        dst: TmplVal,
        src: TmplVal,
    },
    MoveDyn {
        dst_base: TmplVal,
        dst_off: TmplVal,
        src: TmplVal,
    },
    LoadGlobal {
        dst: TmplVal,
        key: TmplVal,
    },
    SetGlobal {
        key: TmplVal,
        val: TmplVal,
    },
    GetTable {
        dst: TmplVal,
        tbl: TmplVal,
        key: TmplVal,
    },
    SetTable {
        tbl: TmplVal,
        key: TmplVal,
        val: TmplVal,
    },
    NewTable {
        dst: TmplVal,
    },
    SetList {
        tbl_reg: TmplVal,
        start_reg: TmplVal,
        count: TmplVal,
        offset: TmplVal,
        vararg_reg: Option<TmplVal>,
    },
    BinOp {
        dst: TmplVal,
        op: IrBinOp,
        lhs: TmplVal,
        rhs: TmplVal,
    },
    UnOp {
        dst: TmplVal,
        op: IrUnOp,
        val: TmplVal,
    },
    BuiltinCall {
        dst: Option<TmplVal>,
        builtin: BuiltinId,
        args: Vec<TmplVal>,
    },
    MethodPrep {
        dst_base: TmplVal,
        obj: TmplVal,
        method: TmplVal,
    },
    Call {
        func: TmplVal,
        args: TmplCallArgs,
        rets: TmplCallRets,
    },
    PackRange {
        dst: TmplVal,
        start_reg: TmplVal,
        end_reg: TmplVal,
    },
    PackSlice {
        dst: TmplVal,
        src_pack_reg: TmplVal,
        start_idx: TmplVal,
    },
    VarargLoad {
        base_reg: TmplVal,
        count: TmplVal,
        pack_rest: bool,
    },
    GetUpval {
        dst: TmplVal,
        idx: TmplVal,
        is_cell: bool,
    },
    SetUpval {
        idx: TmplVal,
        is_cell: bool,
        val: TmplVal,
    },
    GetUpvalTable {
        dst: TmplVal,
        idx: TmplVal,
        is_cell: bool,
        key: TmplVal,
    },
    SetUpvalTable {
        idx: TmplVal,
        is_cell: bool,
        key: TmplVal,
        val: TmplVal,
    },
    NewClosure {
        dst_col: u8,
        proto_col: u8,
        proto_in_reg: bool,
        desc_col: u8,
        is_args_table: bool,
        kinds: UpvalKindMap,
        pc_off: i32,
    },
    CloseUpvals {
        regs: Vec<TmplVal>,
    },
    SetKey {
        key_idx: u8,
        val: TmplVal,
    },
    GetKey {
        dst: TmplVal,
        key_idx: u8,
    },
    ForNumPrep {
        base_reg: TmplVal,
    },
    ForGenPrep {
        base_reg: TmplVal,
        var_count: TmplVal,
    },
    ForPop,
    ClearRegs {
        start: TmplVal,
        end: TmplVal,
    },
    UnpackToRegs {
        src_reg: TmplVal,
        start_idx: TmplVal,
        end_idx: TmplVal,
        dst_base: TmplVal,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum TmplTerm {
    Fallthrough,
    Jump(TmplVal),
    JumpReg(TmplVal),
    CondJump {
        cond: TmplCond,
        /// Target if `cond` is true (`None` = fallthrough!)
        then_target: Option<TmplVal>,
        /// Target if `cond` is false (`None` = fallthrough!)
        else_target: Option<TmplVal>,
    },
    ForNumStep {
        var_reg: TmplVal,
        body_target: TmplVal,
        exit_target: TmplVal,
    },
    ForGenStep {
        base_reg: TmplVal,
        num_vars: usize,
        body_target: TmplVal,
        exit_target: TmplVal,
    },
    Return(TmplReturnVals),
    TailCall {
        func: TmplVal,
        args: TmplCallArgs,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeedSource {
    Col(u8),
    ColXorKey { col: u8, key_idx: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynSplitMode {
    /// `val < 16384 and 7 or (val < 2097152 and 14 or 21)`
    ThreeWay16K2M,
    /// `val < 2097152 and 7 or 14`
    TwoWay2M,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynValSrc {
    OrigCol(u8),
    SplitLo,
    SplitHi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynColPatch {
    pub target_col: u8,
    pub src: DynValSrc,
    pub const_xor: u32,
    pub shift: u32,
    /// When a hoisted external constant table (e.g. `consts[188]`) held the 7-bit XOR salt,
    /// records the constant index so Stage-2.5/Stage-4 can detect and solve it.
    pub salt_const_id: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VarintScheme {
    /// Multipliers for `(b0-128, b1)` in 2-byte varint
    pub w2: [u64; 2],
    /// Multipliers for `(b0-128, b1-128, b2)` in 3-byte varint
    pub w3: [u64; 3],
    /// Multipliers for `(b0-128, b1-128, b2-128, b3%128)` in 4-byte varint (high bit `(b3 - b3%128)*2097152` always added)
    pub w4: [u64; 4],
}

impl VarintScheme {
    pub fn decode(&self, buf: &[u8], pos: usize) -> Option<(usize, usize)> {
        let b0 = *buf.get(pos)? as u64;
        if b0 < 128 {
            return Some((b0 as usize, pos + 1));
        }
        let b1 = *buf.get(pos + 1)? as u64;
        if b1 < 128 {
            let v = (b0 - 128) * self.w2[0] + b1 * self.w2[1];
            return Some((v as usize, pos + 2));
        }
        let b2 = *buf.get(pos + 2)? as u64;
        if b2 < 128 {
            let v = (b0 - 128) * self.w3[0] + (b1 - 128) * self.w3[1] + b2 * self.w3[2];
            return Some((v as usize, pos + 3));
        }
        let b3 = *buf.get(pos + 3)? as u64;
        let lo = b3 % 128;
        let hi = b3 - lo;
        let v = (b0 - 128) * self.w4[0]
            + (b1 - 128) * self.w4[1]
            + (b2 - 128) * self.w4[2]
            + lo * self.w4[3]
            + hi * 2097152;
        Some((v as usize, pos + 4))
    }
}

#[derive(Debug, Clone)]
pub enum VmHandlerSemantics {
    Nop,
    DispatchSwitch {
        disp_col: u8,
        pc_col: u8,
        pc_add: i64,
    },
    XorshiftBlockDecrypt {
        start_col: u8,
        start_add: i64,
        len_col: u8,
        /// PC offset (relative to current pc) holding the block length operand.
        len_off: i32,
        /// PC offset (relative to current pc) holding the seed operand.
        seed_off: i32,
        seed_source: SeedSource,
        col_shifts: Vec<(u8, u32)>,
        nop_col: u8,
        nop_val: i64,
        /// Extra PC advance beyond the dispatcher's implicit +1 (e.g. stack VM `pc += 2`).
        pc_extra_advance: i32,
    },
    DynamicOpUnpack {
        key_idx: u8,
        /// Key derived directly from the InitDisp factory param (`keyfold(f)`), used by stack-VM variants.
        key_init_disp: bool,
        packed_col: u8,
        split_mode: DynSplitMode,
        patches: Vec<DynColPatch>,
    },
    LazyBufferXor {
        const_id_col: u8,
        key_source: SeedSource,
        /// Stack-VM packed operand layout: `(const_id << 8) | xor_key_byte`.
        packed_shift8: bool,
        off_slot: i64,
        buf_slot: i64,
        magic_xor: u32,
        varint: VarintScheme,
        patches: Vec<(u8, i64)>,
    },
    Generic {
        ops: Vec<TmplOp>,
        term: TmplTerm,
        /// Additional `pc` advance beyond the dispatcher's implicit `+1` (for fused superinstructions `pc += k`)
        pc_extra_advance: i32,
    },
    Unlifted(String),
}

#[derive(Debug, Clone)]
pub struct LiftedDispatcher {
    pub disp_id: u32,
    pub op_col: u8,
    pub handlers: HashMap<u32, VmHandlerSemantics>,
    pub default_handler: Option<VmHandlerSemantics>,
    pub nop_opcodes: HashSet<u32>,
    /// Dense O(1) lookup table for opcodes `0..fast_handlers.len()` (up to 2048).
    /// Populated by `rebuild_fast_handlers()` to avoid per-step SipHash lookups.
    pub fast_handlers: Vec<Option<VmHandlerSemantics>>,
    /// Raw stack-VM handler ASTs (populated for `roles.is_stack_vm` factories).
    pub stack_handlers: HashMap<u32, HandlerAst>,
    pub stack_default_handler: Option<HandlerAst>,
}

impl LiftedDispatcher {
    pub fn rebuild_fast_handlers(&mut self) {
        let mut max_op: usize = 0;
        let mut any_dense = false;
        for &op in self.handlers.keys().chain(self.nop_opcodes.iter()) {
            let u = op as usize;
            if u < 2048 {
                any_dense = true;
                if u > max_op {
                    max_op = u;
                }
            }
        }
        if !any_dense {
            self.fast_handlers.clear();
            return;
        }
        let mut table: Vec<Option<VmHandlerSemantics>> = vec![None; max_op + 1];
        for &op in &self.nop_opcodes {
            let u = op as usize;
            if u < table.len() {
                table[u] = Some(VmHandlerSemantics::Nop);
            }
        }
        for (&op, h) in &self.handlers {
            let u = op as usize;
            if u < table.len() {
                table[u] = Some(h.clone());
            }
        }
        self.fast_handlers = table;
    }

    #[inline]
    pub fn get_handler(&self, opcode: u32) -> Option<&VmHandlerSemantics> {
        let u = opcode as usize;
        if u < self.fast_handlers.len() {
            return self.fast_handlers[u].as_ref().or(self.default_handler.as_ref());
        }
        if let Some(h) = self.handlers.get(&opcode) {
            Some(h)
        } else if self.nop_opcodes.contains(&opcode) {
            Some(&VmHandlerSemantics::Nop)
        } else {
            self.default_handler.as_ref()
        }
    }
}

#[derive(Debug, Clone)]
pub struct LiftedVmFactory {
    pub factory_key: String,
    pub roles: VmFactoryRoles,
    pub dispatchers: HashMap<u32, LiftedDispatcher>,
    pub total_handlers: usize,
    pub lifted_handlers: usize,
    pub unlifted_samples: Vec<(u32, u32, String)>,
}

pub fn lift_vm_factory(
    factory_key: &str,
    fb: &FuncBody,
    outer_roles: &HashMap<String, OuterEntryRole>,
) -> Option<LiftedVmFactory> {
    if std::env::var("LURAPH_DBG_F116").is_ok() && factory_key == "116" {
        if let Some(uw) = crate::vm::roles::unwrap_vm_factory(fb) {
            eprintln!("[DBG F116] L1 body n={} L2 body n={} L3 body n={} pcall={}", uw.level1.body.len(), uw.level2.body.len(), uw.level3.body.len(), uw.is_pcall_wrapped);
            for (li, body) in [("L1", &uw.level1.body), ("L2", &uw.level2.body), ("L3", &uw.level3.body)] {
                for (i, st) in body.iter().enumerate() {
                    if li == "L3" && i == 4 { continue; }
                    eprintln!("[DBG F116 {}:{}] {:#?}", li, i, st);
                }
            }
        }
    }
    let roles = analyze_vm_roles(factory_key, fb, outer_roles)?;
    let raw_disps = extract_dispatchers(fb, &roles);
    let mut dispatchers = HashMap::new();
    let mut total_handlers = 0usize;
    let mut lifted_handlers = 0usize;
    let mut unlifted_samples = Vec::new();

    let is_stack_vm = roles.is_stack_vm;
    for (disp_id, dinfo) in raw_disps {
        let local_roles_owned: Option<VmFactoryRoles> = roles
            .disp_shadow_keys
            .iter()
            .find(|sh| sh.disp_id == disp_id)
            .or_else(|| {
                roles
                    .stack_shadow_key
                    .as_ref()
                    .filter(|sh| sh.disp_id == disp_id)
            })
            .map(|sh| {
                let mut r = roles.clone();
                r.var_roles.insert(sh.shadow_name.clone(), VmRole::KeyReg(0));
                if !sh.alias_name.is_empty() {
                    r.var_roles.insert(sh.alias_name.clone(), VmRole::KeyReg(1));
                }
                if !sh.extra_name.is_empty() {
                    r.var_roles.insert(sh.extra_name.clone(), VmRole::KeyReg(2));
                }
                r
            });
        let handler_roles: &VmFactoryRoles = local_roles_owned.as_ref().unwrap_or(&roles);
        let mut lifted_map = HashMap::new();
        let mut stack_map = HashMap::new();
        let mut nop_opcodes = HashSet::new();
        let stack_default = if is_stack_vm {
            dinfo.default_handler.clone()
        } else {
            None
        };
        for (op, h) in dinfo.handlers {
            if std::env::var("LURAPH_DBG_D151AST").is_ok() && disp_id == 151 && matches!(op, 9 | 21 | 45 | 1 | 47 | 22) {
                eprintln!("[DBG D151AST] op={} stmts={:#?}", op, h.stmts);
            }
            total_handlers += 1;
            if is_stack_vm {
                // Stack-VM handlers are interpreted/translated at CFG decode time from the raw AST.
                // Meta handlers (xorshift / dynamic unpack / lazy buffer XOR) are still lifted here
                // into structured semantics shared with the stack CFG builder.
                let sem = lift_handler(&h, handler_roles);
                if matches!(
                    sem,
                    VmHandlerSemantics::XorshiftBlockDecrypt { .. }
                        | VmHandlerSemantics::DynamicOpUnpack { .. }
                        | VmHandlerSemantics::LazyBufferXor { .. }
                ) {
                    lifted_map.insert(op, sem);
                } else {
                    stack_map.insert(op, h);
                }
                lifted_handlers += 1;
                continue;
            }
            let sem = lift_handler(&h, handler_roles);
            if let VmHandlerSemantics::XorshiftBlockDecrypt {
                nop_col, nop_val, ..
            } = &sem
            {
                if *nop_col == dinfo.op_col && *nop_val >= 0 {
                    nop_opcodes.insert(*nop_val as u32);
                }
            }
            if let VmHandlerSemantics::Unlifted(ref note) = sem {
                if std::env::var("LURAPH_DBG_UNLIFTED_DUMP").is_ok() {
                    eprintln!("[UL_DUMP] fk={} disp={} op={} note={} roles={:?}\n  stmts={:?}", factory_key, disp_id, op, note, handler_roles.var_roles, h.stmts);
                }
                if unlifted_samples.len() < 16 {
                    unlifted_samples.push((disp_id, op, note.clone()));
                }
            } else {
                lifted_handlers += 1;
            }
            lifted_map.insert(op, sem);
        }
        let default_handler = if is_stack_vm {
            if stack_default.is_some() {
                total_handlers += 1;
                lifted_handlers += 1;
            }
            None
        } else if let Some(h) = dinfo.default_handler {
            total_handlers += 1;
            let sem = lift_handler(&h, handler_roles);
            if let VmHandlerSemantics::Unlifted(ref note) = sem {
                if unlifted_samples.len() < 16 {
                    unlifted_samples.push((disp_id, 0, note.clone()));
                }
            } else {
                lifted_handlers += 1;
            }
            Some(sem)
        } else {
            // Switch-style dispatcher with no explicit catch-all branch: in the original
            // Lua dispatch loop any opcode that matches no `if` arm falls through to the
            // trailing `pc += 1`, i.e. it is an implicit NOP (this is how absent keys
            // such as 68 and out-of-range decoy values in the op column behave).
            Some(VmHandlerSemantics::Nop)
        };
        let mut lifted_disp = LiftedDispatcher {
            disp_id,
            op_col: dinfo.op_col,
            handlers: lifted_map,
            default_handler,
            nop_opcodes,
            fast_handlers: Vec::new(),
            stack_handlers: stack_map,
            stack_default_handler: stack_default,
        };
        lifted_disp.rebuild_fast_handlers();
        dispatchers.insert(disp_id, lifted_disp);
    }

    Some(LiftedVmFactory {
        factory_key: factory_key.to_string(),
        roles,
        dispatchers,
        total_handlers,
        lifted_handlers,
        unlifted_samples,
    })
}


fn lift_handler(h: &HandlerAst, roles: &VmFactoryRoles) -> VmHandlerSemantics {
    if h.stmts.is_empty() {
        return VmHandlerSemantics::Nop;
    }

    // 1. Check the 4 SMC / dispatch meta-handlers first by exact structural signature
    if let Some(ds) = try_lift_dispatch_switch(&h.stmts, roles) {
        return ds;
    }
    if let Some(xs) = try_lift_xorshift_decrypt(&h.stmts, roles) {
        return xs;
    }
    if let Some(du) = try_lift_dynamic_unpack(&h.stmts, roles) {
        return du;
    }
    if let Some(lb) = try_lift_lazy_buf_xor(&h.stmts, roles) {
        return lb;
    }

    // 2. General symbolic handler lifter (supports single-op & fused multi-op superinstructions!)
    let mut lifter = SymLifter::new(roles);
    match lifter.lift_stmts(&h.stmts) {
        Ok(()) => VmHandlerSemantics::Generic {
            ops: lifter.ops,
            term: lifter.term,
            pc_extra_advance: lifter.pc_extra_advance,
        },
        Err(msg) => VmHandlerSemantics::Unlifted(msg),
    }
}

// ============================================================================
// Meta-handler classifiers
// ============================================================================

fn extract_int_col_at_pc(expr: &Expr, roles: &VmFactoryRoles) -> Option<(u8, i32)> {
    let Expr::Index { base, key } = expr.strip_parens() else {
        return None;
    };
    let col = match roles.var_roles.get(base.as_ident()?) {
        Some(VmRole::IntCol(c)) => *c,
        _ => return None,
    };
    let off = extract_pc_offset(key, roles)?;
    Some((col, off))
}

fn extract_const_col_at_pc(expr: &Expr, roles: &VmFactoryRoles) -> Option<(u8, i32)> {
    let Expr::Index { base, key } = expr.strip_parens() else {
        return None;
    };
    let col = match roles.var_roles.get(base.as_ident()?) {
        Some(VmRole::ConstCol(c)) => *c,
        _ => return None,
    };
    let off = extract_pc_offset(key, roles)?;
    Some((col, off))
}

fn extract_pc_offset(expr: &Expr, roles: &VmFactoryRoles) -> Option<i32> {
    match expr.strip_parens() {
        Expr::Ident(id) if roles.var_roles.get(id) == Some(&VmRole::Pc) => Some(0),
        Expr::BinOp {
            op: BinOp::Add,
            left,
            right,
        } => {
            if left.as_ident().and_then(|s| roles.var_roles.get(s)) == Some(&VmRole::Pc) {
                return right.as_i64().map(|n| n as i32);
            }
            if right.as_ident().and_then(|s| roles.var_roles.get(s)) == Some(&VmRole::Pc) {
                return left.as_i64().map(|n| n as i32);
            }
            None
        }
        Expr::BinOp {
            op: BinOp::Sub,
            left,
            right,
        } => {
            if left.as_ident().and_then(|s| roles.var_roles.get(s)) == Some(&VmRole::Pc) {
                return right.as_i64().map(|n| -(n as i32));
            }
            None
        }
        _ => None,
    }
}

fn try_lift_dispatch_switch(stmts: &[Stmt], roles: &VmFactoryRoles) -> Option<VmHandlerSemantics> {
    if !matches!(stmts.last(), Some(Stmt::Break)) {
        return None;
    }
    let mut disp_col = None;
    let mut pc_col = None;
    let mut pc_add = 0i64;
    for s in &stmts[..stmts.len() - 1] {
        if let Stmt::Assign { targets, values } = s {
            for (t, v) in targets.iter().zip(values.iter()) {
                let Some(tname) = t.as_ident() else { continue };
                match roles.var_roles.get(tname) {
                    Some(VmRole::DispId) => {
                        if let Some((c, 0)) = extract_int_col_at_pc(v, roles) {
                            disp_col = Some(c);
                        }
                    }
                    Some(VmRole::Pc) => {
                        if let Some((c, 0)) = extract_int_col_at_pc(v, roles) {
                            pc_col = Some(c);
                            pc_add = 0;
                        } else if let Expr::BinOp {
                            op: BinOp::Add,
                            left,
                            right,
                        } = v.strip_parens()
                        {
                            if let (Some((c, 0)), Some(k)) =
                                (extract_int_col_at_pc(left, roles), right.as_i64())
                            {
                                pc_col = Some(c);
                                pc_add = k;
                            } else if let (Some(k), Some((c, 0))) =
                                (left.as_i64(), extract_int_col_at_pc(right, roles))
                            {
                                pc_col = Some(c);
                                pc_add = k;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Some(VmHandlerSemantics::DispatchSwitch {
        disp_col: disp_col?,
        pc_col: pc_col?,
        pc_add,
    })
}

fn match_repeat_tou32<'a>(body: &'a [Stmt], cond: &Expr) -> Option<(&'a str, &'a Expr)> {
    if !matches!(cond.strip_parens(), Expr::Bool(true)) || body.len() != 3 {
        return None;
    }
    let (tmp, val0) = match &body[0] {
        Stmt::Local { names, values } if names.len() == 1 && values.len() == 1 => {
            (names[0].as_str(), &values[0])
        }
        Stmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
            (targets[0].as_ident()?, &values[0])
        }
        _ => return None,
    };
    let Expr::BinOp {
        op: BinOp::Mod,
        left: src,
        right: modulus,
    } = val0.strip_parens()
    else {
        return None;
    };
    if modulus.as_i64() != Some(4294967296) {
        return None;
    }
    let Stmt::If {
        cond: if_cond,
        then_body,
        elseifs,
        else_body,
    } = &body[1]
    else {
        return None;
    };
    if !elseifs.is_empty() || else_body.is_some() || then_body.len() != 2 {
        return None;
    }
    let Expr::BinOp {
        op: BinOp::Ne,
        left: l1,
        right: r1,
    } = if_cond.strip_parens()
    else {
        return None;
    };
    if l1.as_ident() != Some(tmp) || r1.as_ident() != Some(tmp) {
        return None;
    }
    let Stmt::Assign {
        targets: t1,
        values: v1,
    } = &then_body[0]
    else {
        return None;
    };
    if !matches!(then_body[1], Stmt::Break) || t1.len() != 1 || v1.len() != 1 {
        return None;
    }
    let dst = t1[0].as_ident()?;
    if v1[0].as_i64() != Some(0) {
        return None;
    }
    let Stmt::Assign {
        targets: t2,
        values: v2,
    } = &body[2]
    else {
        return None;
    };
    if t2.len() != 1 || v2.len() != 1 || t2[0].as_ident() != Some(dst) {
        return None;
    }
    let Expr::BinOp {
        op: BinOp::Sub,
        left: sub_l,
        right: sub_r,
    } = v2[0].strip_parens()
    else {
        return None;
    };
    if sub_l.as_ident() != Some(tmp) {
        return None;
    }
    let Expr::BinOp {
        op: BinOp::Mod,
        left: mod_l,
        right: mod_r,
    } = sub_r.strip_parens()
    else {
        return None;
    };
    if mod_l.as_ident() != Some(tmp) || mod_r.as_i64() != Some(1) {
        return None;
    }
    Some((dst, src))
}

fn contains_num_const(stmts: &[Stmt], target: f64) -> bool {
    for s in stmts {
        match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                if values.iter().any(|e| expr_contains_num(e, target)) {
                    return true;
                }
            }
            Stmt::CompoundAssign { value, .. } => {
                if expr_contains_num(value, target) {
                    return true;
                }
            }
            Stmt::Call(e) => {
                if expr_contains_num(e, target) {
                    return true;
                }
            }
            Stmt::ForNum {
                start,
                end,
                step,
                body,
                ..
            } => {
                if expr_contains_num(start, target)
                    || expr_contains_num(end, target)
                    || step.as_ref().map_or(false, |e| expr_contains_num(e, target))
                    || contains_num_const(body, target)
                {
                    return true;
                }
            }
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                if expr_contains_num(cond, target)
                    || contains_num_const(then_body, target)
                    || elseifs
                        .iter()
                        .any(|(c, b)| expr_contains_num(c, target) || contains_num_const(b, target))
                    || else_body
                        .as_ref()
                        .map_or(false, |b| contains_num_const(b, target))
                {
                    return true;
                }
            }
            Stmt::While { cond, body } | Stmt::Repeat { body, cond } => {
                if expr_contains_num(cond, target) || contains_num_const(body, target) {
                    return true;
                }
            }
            Stmt::Do(b) => {
                if contains_num_const(b, target) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn expr_contains_num(e: &Expr, target: f64) -> bool {
    match e {
        Expr::Num(n) => (*n - target).abs() == 0.0,
        Expr::BinOp { left, right, .. } => {
            expr_contains_num(left, target) || expr_contains_num(right, target)
        }
        Expr::UnOp { expr, .. } | Expr::Paren(expr) | Expr::Field { base: expr, .. } => {
            expr_contains_num(expr, target)
        }
        Expr::Index { base, key } => {
            expr_contains_num(base, target) || expr_contains_num(key, target)
        }
        Expr::Call { func, args } => {
            expr_contains_num(func, target) || args.iter().any(|a| expr_contains_num(a, target))
        }
        Expr::MethodCall { base, args, .. } => {
            expr_contains_num(base, target) || args.iter().any(|a| expr_contains_num(a, target))
        }
        Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        } => {
            expr_contains_num(cond, target)
                || expr_contains_num(then_expr, target)
                || elseifs
                    .iter()
                    .any(|(c, t)| expr_contains_num(c, target) || expr_contains_num(t, target))
                || expr_contains_num(else_expr, target)
        }
        Expr::Table(fields) => fields.iter().any(|f| match f {
            TableField::KeyVal(k, v) => {
                expr_contains_num(k, target) || expr_contains_num(v, target)
            }
            TableField::NameVal(_, v) | TableField::ArrayVal(v) => expr_contains_num(v, target),
        }),
        _ => false,
    }
}

fn extract_seed_source_with_off(expr: &Expr, roles: &VmFactoryRoles) -> Option<(SeedSource, i32)> {
    if let Some((c, off)) = extract_int_col_at_pc(expr, roles) {
        return Some((SeedSource::Col(c), off));
    }
    // `bxor(col[pc + k], band(bxor(key, band(rshift(key, 29), 7)), 536870911))`
    if let Expr::Call { args, .. } = expr.strip_parens() {
        let mut col = None;
        let mut key_idx = None;
        for a in args {
            if let Some((c, off)) = extract_int_col_at_pc(a, roles) {
                col = Some((c, off));
            } else if let Some(k) = find_key_reg_in_expr(a, roles) {
                key_idx = Some(k);
            }
        }
        if let (Some((c, off)), Some(k)) = (col, key_idx) {
            return Some((SeedSource::ColXorKey { col: c, key_idx: k }, off));
        }
    }
    None
}

fn extract_seed_source(expr: &Expr, roles: &VmFactoryRoles) -> Option<SeedSource> {
    let (s, off) = extract_seed_source_with_off(expr, roles)?;
    if off == 0 {
        Some(s)
    } else {
        None
    }
}

fn find_key_reg_in_expr(e: &Expr, roles: &VmFactoryRoles) -> Option<u8> {
    match e {
        Expr::Ident(id) => match roles.var_roles.get(id) {
            Some(VmRole::KeyReg(k)) => Some(*k),
            _ => None,
        },
        Expr::Call { args, .. } => args.iter().find_map(|a| find_key_reg_in_expr(a, roles)),
        Expr::BinOp { left, right, .. } => {
            find_key_reg_in_expr(left, roles).or_else(|| find_key_reg_in_expr(right, roles))
        }
        Expr::Paren(inner) | Expr::UnOp { expr: inner, .. } => find_key_reg_in_expr(inner, roles),
        _ => None,
    }
}

fn try_lift_xorshift_decrypt(stmts: &[Stmt], roles: &VmFactoryRoles) -> Option<VmHandlerSemantics> {
    if !contains_num_const(stmts, 536870911.0) {
        return None;
    }
    // Build a small map of locals bound directly to int-column cells in header assignments
    // (stack-VM handlers store `len = col[pc + 2]` then iterate `for ... = 1, len`).
    let mut local_col: HashMap<String, (u8, i32)> = HashMap::new();
    for s in stmts {
        match s {
            Stmt::Assign { targets, values } => {
                for (t, v) in targets.iter().zip(values.iter()) {
                    if let (Some(tn), Some((c, off))) = (t.as_ident(), extract_int_col_at_pc(v, roles)) {
                        local_col.insert(tn.to_string(), (c, off));
                    }
                }
            }
            Stmt::Local { names, values } => {
                for (i, n) in names.iter().enumerate() {
                    if let Some(v) = values.get(i) {
                        if let Some((c, off)) = extract_int_col_at_pc(v, roles) {
                            local_col.insert(n.clone(), (c, off));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // Must contain at least one `ForNum` loop that updates int columns.
    let for_body = stmts.iter().find_map(|s| match s {
        Stmt::ForNum { end, body, .. } => {
            // len_col from `end` (`col[pc]` / `col[pc + k]`) or a local bound to one.
            if let Some((lc, loff)) = extract_int_col_at_pc(end, roles) {
                Some((lc, loff, body))
            } else if let Some(en) = end.as_ident() {
                local_col.get(en).copied().map(|(lc, loff)| (lc, loff, body))
            } else if let Expr::Index { base, .. } = end.strip_parens() {
                // Register-VM handlers index the length column with the loop/counter variable
                // rather than the current PC; the column base is still the int column.
                match base.as_ident().and_then(|n| roles.var_roles.get(n)) {
                    Some(VmRole::IntCol(c)) => Some((*c, 0, body)),
                    _ => None,
                }
            } else {
                None
            }
        }
        _ => None,
    })?;
    let (len_col, len_off, loop_body) = for_body;

    // Column shifts from loop body: `col[Y] = bxor(col[Y], band(rshift(x, SHIFT), 127))`
    let mut col_shifts = Vec::new();
    for s in loop_body {
        if let Stmt::Assign { targets, values } = s {
            if targets.len() == 1 && values.len() == 1 {
                if let Expr::Index { base, .. } = targets[0].strip_parens() {
                    if let Some(VmRole::IntCol(c)) = base.as_ident().and_then(|n| roles.var_roles.get(n)) {
                        let shift = extract_rshift_amount(&values[0], roles).unwrap_or(0);
                        col_shifts.push((*c, shift));
                    }
                }
            }
        }
    }
    if col_shifts.len() != 4 && col_shifts.len() != 2 {
        return None;
    }

    // Extract start_col & start_add (`col[pc] + k`) and seed_source + seed_off across header values.
    let mut start: Option<(u8, i64)> = None;
    let mut seed: Option<(SeedSource, i32)> = None;
    let mut nop_patch: Option<(u8, i64)> = None;
    let mut pc_extra = 0i32;
    for s in stmts {
        match s {
            Stmt::Assign { targets, values } => {
                for (_t, v) in targets.iter().zip(values.iter()) {
                    if let Some((c, off)) = extract_int_col_at_pc(v, roles) {
                        if start.is_none() && off == 0 {
                            // Plain column operand (not the `+ const` start); ignored for start.
                            let _ = c;
                        }
                    }
                    if start.is_none() {
                        if let Expr::BinOp { op: BinOp::Add, left, right } = v.strip_parens() {
                            if let Some((c, off)) = extract_int_col_at_pc(left, roles) {
                                if off == 0 {
                                    if let Some(k) = right.as_i64() { start = Some((c, k)); }
                                }
                            } else if let Some((c, off)) = extract_int_col_at_pc(right, roles) {
                                if off == 0 {
                                    if let Some(k) = left.as_i64() { start = Some((c, k)); }
                                }
                            }
                        }
                    }
                    if seed.is_none() {
                        if let Some((ss, off)) = extract_seed_source_with_off(v, roles) {
                            seed = Some((ss, off));
                        }
                    }
                }
                // Self-patch: `intcol[pc] = nop_val`
                for (i, t) in targets.iter().enumerate() {
                    if let Expr::Index { base, key } = t.strip_parens() {
                        if let Some(VmRole::IntCol(c)) = base.as_ident().and_then(|n| roles.var_roles.get(n)) {
                            if extract_pc_offset(key, roles) == Some(0) {
                                if let Some(val) = values.get(i).and_then(|v| v.as_i64()) {
                                    // Prefer the last self-patch (patches appear after loop/header)
                                    nop_patch = Some((*c, val));
                                }
                            }
                        }
                    }
                    // Trailing PC advance: `pc = pc + k`
                    if let Some(tn) = t.as_ident() {
                        if roles.var_roles.get(tn) == Some(&VmRole::Pc) {
                            if let Some(v) = values.get(i) {
                                if let Expr::BinOp { op: BinOp::Add, left, right } = v.strip_parens() {
                                    if left.as_ident() == Some(tn) {
                                        if let Some(k) = right.as_i64() { pc_extra = k as i32; }
                                    } else if right.as_ident() == Some(tn) {
                                        if let Some(k) = left.as_i64() { pc_extra = k as i32; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Stmt::CompoundAssign {
                target,
                op: CompoundOp::Add,
                value,
            } => {
                if let Some(tn) = target.as_ident() {
                    if roles.var_roles.get(tn) == Some(&VmRole::Pc) {
                        if let Some(k) = value.as_i64() {
                            pc_extra += k as i32;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let (start_col, start_add) = start?;
    let (seed_source, seed_off) = seed?;
    let (nop_col, nop_val) = nop_patch?;
    // Guard against lazy-buffer XOR handlers which also contain 536870911 in keyfold but have no
    // column update loop (col_shifts is empty / len extraction fails).
    if col_shifts.len() == 2 && len_off == 0 && seed_off == 0 {
        return None;
    }
    if std::env::var("LURAPH_DBG_XSAST").is_ok() && len_col == 1 && start_col == 2 && nop_col == 3 && nop_val == 68 {
        eprintln!("[DBG XSAST] start=({},{}) len=({},{}) seed=({:?},{}) nop=({},{}) shifts={:?} extra={} stmts={:#?}", start_col, start_add, len_col, len_off, seed_source, seed_off, nop_col, nop_val, col_shifts, pc_extra, stmts);
    }
    Some(VmHandlerSemantics::XorshiftBlockDecrypt {
        start_col,
        start_add,
        len_col,
        len_off,
        seed_off,
        seed_source,
        col_shifts,
        nop_col,
        nop_val,
        pc_extra_advance: pc_extra,
    })
}

fn extract_rshift_amount(e: &Expr, roles: &VmFactoryRoles) -> Option<u32> {
    match e.strip_parens() {
        Expr::Call { func, args } => {
            if let Some(fname) = func.as_ident() {
                if roles.var_roles.get(fname) == Some(&VmRole::Builtin(BuiltinId::Bit32Rshift))
                    && args.len() == 2
                {
                    if let Some(sh) = args[1].as_i64() {
                        return Some(sh as u32);
                    }
                }
            }
            args.iter().find_map(|a| extract_rshift_amount(a, roles))
        }
        Expr::BinOp { left, right, .. } => {
            extract_rshift_amount(left, roles).or_else(|| extract_rshift_amount(right, roles))
        }
        Expr::Paren(inner) => extract_rshift_amount(inner, roles),
        _ => None,
    }
}

fn expr_has_role_ident(e: &Expr, roles: &VmFactoryRoles, want: VmRole) -> bool {
    match e {
        Expr::Ident(id) => roles.var_roles.get(id).copied() == Some(want),
        Expr::Call { func, args } => {
            expr_has_role_ident(func, roles, want)
                || args.iter().any(|a| expr_has_role_ident(a, roles, want))
        }
        Expr::BinOp { left, right, .. } => {
            expr_has_role_ident(left, roles, want) || expr_has_role_ident(right, roles, want)
        }
        Expr::Paren(inner) | Expr::UnOp { expr: inner, .. } => {
            expr_has_role_ident(inner, roles, want)
        }
        Expr::Index { base, key } => {
            expr_has_role_ident(base, roles, want) || expr_has_role_ident(key, roles, want)
        }
        _ => false,
    }
}

fn try_lift_dynamic_unpack(stmts: &[Stmt], roles: &VmFactoryRoles) -> Option<VmHandlerSemantics> {
    if !contains_num_const(stmts, 262143.0) {
        return None;
    }
    // Check last statement is `pc -= 1` or `pc = pc - 1`
    let is_pc_dec = match stmts.last()? {
        Stmt::CompoundAssign {
            target,
            op: CompoundOp::Sub,
            value,
        } => {
            target.as_ident().and_then(|s| roles.var_roles.get(s)) == Some(&VmRole::Pc)
                && value.as_i64() == Some(1)
        }
        Stmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
            if targets[0].as_ident().and_then(|s| roles.var_roles.get(s)) != Some(&VmRole::Pc) {
                return None;
            }
            matches!(
                values[0].strip_parens(),
                Expr::BinOp { op: BinOp::Sub, left, right }
                if left.as_ident() == targets[0].as_ident() && right.as_i64() == Some(1)
            )
        }
        _ => false,
    };
    if !is_pc_dec {
        return None;
    }

    // Track local temp -> DynValSrc / KeyIdx / PackedCol
    let mut var_to_col: HashMap<String, u8> = HashMap::new();
    let mut var_to_src: HashMap<String, DynValSrc> = HashMap::new();
    let mut key_idx: Option<u8> = None;
    let mut key_init_disp = false;
    let mut packed_col: Option<u8> = None;
    let mut split_mode = if contains_num_const(stmts, 16384.0) {
        DynSplitMode::ThreeWay16K2M
    } else {
        DynSplitMode::TwoWay2M
    };
    let mut patches = Vec::new();

    for s in &stmts[..stmts.len() - 1] {
        match s {
            Stmt::Assign { targets, values } => {
                // Multi-assign like `Y, t, OP, A = T[V], p[V], b[V], r(X, ...)`
                for (t, v) in targets.iter().zip(values.iter()) {
                    if let Some(tname) = t.as_ident() {
                        if let Some((c, 0)) = extract_int_col_at_pc(v, roles) {
                            var_to_col.insert(tname.to_string(), c);
                            var_to_src.insert(tname.to_string(), DynValSrc::OrigCol(c));
                        } else if expr_contains_num(v, 262143.0) {
                            key_idx = find_key_reg_in_expr(v, roles);
                            if key_idx.is_none()
                                && expr_has_role_ident(v, roles, VmRole::InitDisp)
                            {
                                key_init_disp = true;
                            }
                        } else if expr_contains_num(v, 2097152.0) {
                            // `j = packed < 16384 and 7 or (packed < 2097152 and 14 or 21)`
                            if expr_contains_num(v, 16384.0) {
                                split_mode = DynSplitMode::ThreeWay16K2M;
                            } else {
                                split_mode = DynSplitMode::TwoWay2M;
                            }
                            if let Some(pvar) = find_ident_in_map(v, &var_to_col) {
                                packed_col = var_to_col.get(&pvar).copied();
                            }
                        } else if let Expr::Call { func, .. } = v.strip_parens() {
                            if let Some(fname) = func.as_ident() {
                                match roles.var_roles.get(fname) {
                                    Some(VmRole::Builtin(BuiltinId::Bit32Band)) => {
                                        var_to_src.insert(tname.to_string(), DynValSrc::SplitLo);
                                    }
                                    Some(VmRole::Builtin(BuiltinId::Bit32Rshift)) => {
                                        var_to_src.insert(tname.to_string(), DynValSrc::SplitHi);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    } else if let Expr::Index { base, .. } = t.strip_parens() {
                        // Patch write: `col[pc_alias] = bxor(src_var, CONST_XOR, band(rshift(A, SHIFT), 127))`
                        if let Some(VmRole::IntCol(target_col)) =
                            base.as_ident().and_then(|n| roles.var_roles.get(n))
                        {
                            if let Expr::Call { args, .. } = v.strip_parens() {
                                let mut src = None;
                                let mut const_xor = None;
                                let mut salt_const_id = None;
                                let mut shift = 0u32;
                                for a in args {
                                    if let Some(id) = a.as_ident() {
                                        if let Some(ds) = var_to_src.get(id) {
                                            src = Some(*ds);
                                        }
                                    } else if let Some(k) = a.as_i64() {
                                        const_xor = Some(k as u32);
                                    } else if expr_contains_num(a, 127.0) {
                                        shift = extract_rshift_amount(a, roles).unwrap_or(0);
                                    } else if let Expr::Call { func: af, .. } = a.strip_parens() {
                                        if let Some(afn) = af.as_ident() {
                                            match roles.var_roles.get(afn) {
                                                Some(VmRole::Builtin(BuiltinId::Bit32Band)) => {
                                                    src = Some(DynValSrc::SplitLo);
                                                }
                                                Some(VmRole::Builtin(BuiltinId::Bit32Rshift)) => {
                                                    src = Some(DynValSrc::SplitHi);
                                                }
                                                _ => {}
                                            }
                                        }
                                    } else if let Expr::Index { base: cb, key: ck } = a.strip_parens() {
                                        if cb.as_ident().is_some() {
                                            if let Some(cid) = ck.as_i64() {
                                                const_xor = Some(0);
                                                salt_const_id = Some(cid);
                                            }
                                        }
                                    }
                                }
                                if let (Some(src), Some(const_xor)) = (src, const_xor) {
                                    patches.push(DynColPatch {
                                        target_col: *target_col,
                                        src,
                                        const_xor,
                                        shift,
                                        salt_const_id,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if patches.len() != 4 && patches.len() != 2 {
        return None;
    }
    if key_idx.is_none() && !key_init_disp {
        return None;
    }
    Some(VmHandlerSemantics::DynamicOpUnpack {
        key_idx: key_idx.unwrap_or(0),
        key_init_disp,
        packed_col: packed_col?,
        split_mode,
        patches,
    })
}

fn find_ident_in_map(e: &Expr, map: &HashMap<String, u8>) -> Option<String> {
    match e {
        Expr::Ident(id) if map.contains_key(id) => Some(id.clone()),
        Expr::BinOp { left, right, .. } => {
            find_ident_in_map(left, map).or_else(|| find_ident_in_map(right, map))
        }
        Expr::Paren(inner) | Expr::UnOp { expr: inner, .. } => find_ident_in_map(inner, map),
        _ => None,
    }
}

fn try_lift_lazy_buf_xor(stmts: &[Stmt], roles: &VmFactoryRoles) -> Option<VmHandlerSemantics> {
    if !contains_num_const(stmts, 16843009.0) {
        return None;
    }
    // 1. First local: `local cid, key, off_tbl = colA[pc], key_expr, chunk[OFF_SLOT]`
    let mut const_id_col = None;
    let mut key_source = None;
    let mut off_slot = None;
    let mut buf_slot = None;
    let mut magic_xor = None;
    let mut varint = VarintScheme {
        w2: [128, 1],
        w3: [128, 1, 16384],
        w4: [1, 16384, 128, 2097152],
    };
    let mut patches = Vec::new();
    let mut byte_vars: Vec<String> = Vec::new();

    for s in stmts {
        match s {
            Stmt::Local { names, values } => {
                for (i, v) in values.iter().enumerate() {
                    if const_id_col.is_none() {
                        if let Some((c, 0)) = extract_int_col_at_pc(v, roles) {
                            const_id_col = Some(c);
                            continue;
                        }
                    }
                    if key_source.is_none() {
                        if let Some(ks) = extract_seed_source(v, roles) {
                            key_source = Some(ks);
                            continue;
                        }
                    }
                    if let Expr::Index { base, key } = v.strip_parens() {
                        if base.as_ident().and_then(|n| roles.var_roles.get(n))
                            == Some(&VmRole::Chunk)
                        {
                            if let Some(k) = key.as_i64() {
                                if off_slot.is_none() {
                                    off_slot = Some(k);
                                }
                            }
                        }
                    }
                    if magic_xor.is_none() {
                        if let Expr::Call { func, args } = v.strip_parens() {
                            if func.as_ident().and_then(|n| roles.var_roles.get(n))
                                == Some(&VmRole::Builtin(BuiltinId::Bit32Bxor))
                            {
                                for a in args {
                                    if let Some(m) = a.as_i64() {
                                        if m > 65535 {
                                            magic_xor = Some(m as u32);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(n) = names.get(i) {
                        if is_buf_readu8_call(v, roles) {
                            byte_vars.push(n.clone());
                        }
                    }
                }
            }
            Stmt::Assign { targets, values } => {
                // `E = bxor(y[t], MAGIC)` OR `buf_var, pos_var = chunk[BUF_SLOT], off + 1`
                for (t, v) in targets.iter().zip(values.iter()) {
                    if const_id_col.is_none() {
                        if let Some((c, 0)) = extract_int_col_at_pc(v, roles) {
                            const_id_col = Some(c);
                        }
                    }
                    if key_source.is_none() {
                        if let Some(ks) = extract_seed_source(v, roles) {
                            key_source = Some(ks);
                        }
                    }
                    if magic_xor.is_none() {
                        if let Expr::Call { func, args } = v.strip_parens() {
                            if func.as_ident().and_then(|n| roles.var_roles.get(n))
                                == Some(&VmRole::Builtin(BuiltinId::Bit32Bxor))
                            {
                                for a in args {
                                    if let Some(m) = a.as_i64() {
                                        if m > 65535 {
                                            magic_xor = Some(m as u32);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Expr::Index { base, key } = v.strip_parens() {
                        if base.as_ident().and_then(|n| roles.var_roles.get(n))
                            == Some(&VmRole::Chunk)
                        {
                            if let Some(k) = key.as_i64() {
                                if off_slot.is_none() {
                                    off_slot = Some(k);
                                } else {
                                    buf_slot = Some(k);
                                }
                            }
                        }
                    }
                    if let Some(tn) = t.as_ident() {
                        if is_buf_readu8_call(v, roles) {
                            byte_vars.push(tn.to_string());
                        }
                    }
                    // Self-patch writes: `col[pc] = val`
                    if let Expr::Index { base, .. } = t.strip_parens() {
                        if let Some(VmRole::IntCol(c)) =
                            base.as_ident().and_then(|n| roles.var_roles.get(n))
                        {
                            if let Some(val) = v.as_i64() {
                                patches.push((*c, val));
                            }
                        }
                    }
                }
            }
            Stmt::If { .. } => {
                // Extract exact 2/3/4-byte varint multipliers from nested `if < 128` AST!
                if let Some(b0) = byte_vars.last() {
                    extract_varint_scheme(s, b0, roles, &mut varint);
                }
            }
            _ => {}
        }
    }

    if patches.is_empty() {
        return None;
    }
    // Stack-VM packed layout: `seed = base ^ keyfold(key)`, `shift = seed >> 8`, `xor_byte = seed & 255`.
    // The matcher above captures `key_source` from the seed expression and (for direct-index
    // handlers) also sets `const_id_col` from the same column.
    let packed_shift8 = contains_seed_shift8_mask255(stmts, roles);
    if packed_shift8 && const_id_col.is_none() {
        if let Some(SeedSource::Col(c)) = key_source {
            const_id_col = Some(c);
        } else if let Some(SeedSource::ColXorKey { col: c, .. }) = key_source {
            const_id_col = Some(c);
        }
    }
    Some(VmHandlerSemantics::LazyBufferXor {
        const_id_col: const_id_col?,
        key_source: key_source?,
        packed_shift8,
        off_slot: off_slot?,
        buf_slot: buf_slot?,
        magic_xor: magic_xor?,
        varint,
        patches,
    })
}

fn contains_seed_shift8_mask255(stmts: &[Stmt], roles: &VmFactoryRoles) -> bool {
    fn scan_expr(e: &Expr, roles: &VmFactoryRoles, saw_rshift8: &mut bool, saw_band255: &mut bool) {
        match e {
            Expr::Call { func, args } => {
                if let Some(fname) = func.as_ident() {
                    match roles.var_roles.get(fname) {
                        Some(VmRole::Builtin(BuiltinId::Bit32Rshift))
                            if args.len() == 2 && args[1].as_i64() == Some(8) =>
                        {
                            *saw_rshift8 = true;
                        }
                        Some(VmRole::Builtin(BuiltinId::Bit32Band))
                            if args.len() == 2 && args[1].as_i64() == Some(255) =>
                        {
                            *saw_band255 = true;
                        }
                        _ => {}
                    }
                }
                for a in args {
                    scan_expr(a, roles, saw_rshift8, saw_band255);
                }
            }
            Expr::BinOp { left, right, .. } => {
                scan_expr(left, roles, saw_rshift8, saw_band255);
                scan_expr(right, roles, saw_rshift8, saw_band255);
            }
            Expr::UnOp { expr, .. } | Expr::Paren(expr) | Expr::Field { base: expr, .. } => {
                scan_expr(expr, roles, saw_rshift8, saw_band255);
            }
            Expr::Index { base, key } => {
                scan_expr(base, roles, saw_rshift8, saw_band255);
                scan_expr(key, roles, saw_rshift8, saw_band255);
            }
            Expr::IfExpr { cond, then_expr, elseifs, else_expr } => {
                scan_expr(cond, roles, saw_rshift8, saw_band255);
                scan_expr(then_expr, roles, saw_rshift8, saw_band255);
                for (c, t) in elseifs {
                    scan_expr(c, roles, saw_rshift8, saw_band255);
                    scan_expr(t, roles, saw_rshift8, saw_band255);
                }
                scan_expr(else_expr, roles, saw_rshift8, saw_band255);
            }
            Expr::Table(fs) => {
                for f in fs {
                    match f {
                        TableField::ArrayVal(v) | TableField::NameVal(_, v) => {
                            scan_expr(v, roles, saw_rshift8, saw_band255);
                        }
                        TableField::KeyVal(k, v) => {
                            scan_expr(k, roles, saw_rshift8, saw_band255);
                            scan_expr(v, roles, saw_rshift8, saw_band255);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    fn scan_stmt(s: &Stmt, roles: &VmFactoryRoles, saw8: &mut bool, saw255: &mut bool) {
        match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                for v in values { scan_expr(v, roles, saw8, saw255); }
            }
            Stmt::CompoundAssign { value, .. } => scan_expr(value, roles, saw8, saw255),
            Stmt::Call(e) => scan_expr(e, roles, saw8, saw255),
            Stmt::If { cond, then_body, elseifs, else_body } => {
                scan_expr(cond, roles, saw8, saw255);
                for st in then_body { scan_stmt(st, roles, saw8, saw255); }
                for (c, body) in elseifs {
                    scan_expr(c, roles, saw8, saw255);
                    for st in body { scan_stmt(st, roles, saw8, saw255); }
                }
                if let Some(eb) = else_body { for st in eb { scan_stmt(st, roles, saw8, saw255); } }
            }
            Stmt::ForNum { start, end, step, body, .. } => {
                scan_expr(start, roles, saw8, saw255);
                scan_expr(end, roles, saw8, saw255);
                if let Some(st) = step { scan_expr(st, roles, saw8, saw255); }
                for st in body { scan_stmt(st, roles, saw8, saw255); }
            }
            Stmt::While { cond, body } | Stmt::Repeat { body, cond } => {
                scan_expr(cond, roles, saw8, saw255);
                for st in body { scan_stmt(st, roles, saw8, saw255); }
            }
            Stmt::Do(b) => for st in b { scan_stmt(st, roles, saw8, saw255); },
            Stmt::Return(vs) => for v in vs { scan_expr(v, roles, saw8, saw255); },
            _ => {}
        }
    }
    let mut saw_rshift8 = false;
    let mut saw_band255 = false;
    for st in stmts {
        scan_stmt(st, roles, &mut saw_rshift8, &mut saw_band255);
    }
    saw_rshift8 && saw_band255
}

fn is_buf_readu8_call(e: &Expr, roles: &VmFactoryRoles) -> bool {
    if let Expr::Call { func, args } = e.strip_parens() {
        if args.len() == 2 {
            if let Some(fname) = func.as_ident() {
                return roles.var_roles.get(fname) == Some(&VmRole::Builtin(BuiltinId::BufferReadu8));
            }
        }
    }
    false
}

/// Parse the nested 1/2/3/4-byte varint `if b0 < 128 ... else local b1 = readu8(...); if b1 < 128 ...`
/// directly from the AST to obtain exact per-build byte weights!
fn extract_varint_scheme(
    if_stmt: &Stmt,
    b0_var: &str,
    roles: &VmFactoryRoles,
    scheme: &mut VarintScheme,
) {
    let Stmt::If { else_body: Some(eb1), .. } = if_stmt else { return };
    // Inside eb1: `local b1 = readu8(...); if b1 < 128 then len, pos = EXPR2, ... else ... end`
    let mut b1_var = None;
    let mut if2 = None;
    for s in eb1 {
        match s {
            Stmt::Local { names, values } => {
                if values.first().map_or(false, |v| is_buf_readu8_call(v, roles)) {
                    b1_var = names.first().cloned();
                }
            }
            Stmt::If { .. } => if2 = Some(s),
            _ => {}
        }
    }
    let (Some(b1), Some(Stmt::If { then_body: tb2, else_body: Some(eb2), .. })) = (b1_var, if2)
    else {
        return;
    };
    if let Some(expr2) = first_assign_rhs0(tb2) {
        let m0 = find_var_multiplier(expr2, b0_var).unwrap_or(128);
        let m1 = find_var_multiplier(expr2, &b1).unwrap_or(1);
        scheme.w2 = [m0, m1];
    }

    // Inside eb2: `local b2 = readu8(...); if b2 < 128 then len, pos = EXPR3, ... else local b3 = readu8(...); len, pos = EXPR4, ... end`
    let mut b2_var = None;
    let mut if3 = None;
    for s in eb2 {
        match s {
            Stmt::Local { names, values } => {
                if values.first().map_or(false, |v| is_buf_readu8_call(v, roles)) {
                    b2_var = names.first().cloned();
                }
            }
            Stmt::If { .. } => if3 = Some(s),
            _ => {}
        }
    }
    let (Some(b2), Some(Stmt::If { then_body: tb3, else_body: Some(eb3), .. })) = (b2_var, if3)
    else {
        return;
    };
    if let Some(expr3) = first_assign_rhs0(tb3) {
        let m0 = find_var_multiplier(expr3, b0_var).unwrap_or(128);
        let m1 = find_var_multiplier(expr3, &b1).unwrap_or(1);
        let m2 = find_var_multiplier(expr3, &b2).unwrap_or(16384);
        scheme.w3 = [m0, m1, m2];
    }

    let mut b3_var = None;
    let mut expr4 = None;
    for s in eb3 {
        match s {
            Stmt::Local { names, values } => {
                if values.first().map_or(false, |v| is_buf_readu8_call(v, roles)) {
                    b3_var = names.first().cloned();
                }
            }
            Stmt::Assign { values, .. } => {
                expr4 = values.first();
            }
            _ => {}
        }
    }
    if let (Some(b3), Some(e4)) = (b3_var, expr4) {
        let m0 = find_var_multiplier(e4, b0_var).unwrap_or(1);
        let m1 = find_var_multiplier(e4, &b1).unwrap_or(16384);
        let m2 = find_var_multiplier(e4, &b2).unwrap_or(128);
        let m3 = find_mod128_multiplier(e4, &b3).unwrap_or(1);
        scheme.w4 = [m0, m1, m2, m3];
    }
}

fn first_assign_rhs0(stmts: &[Stmt]) -> Option<&Expr> {
    stmts.iter().find_map(|s| match s {
        Stmt::Assign { values, .. } => values.first(),
        _ => None,
    })
}

/// Finds the multiplicative weight of `var` (or `(var - 128)`) inside a sum expression.
fn find_var_multiplier(expr: &Expr, var: &str) -> Option<u64> {
    match expr.strip_parens() {
        Expr::Ident(id) if id == var => Some(1),
        Expr::BinOp {
            op: BinOp::Sub,
            left,
            right,
        } if left.as_ident() == Some(var) && right.as_i64() == Some(128) => Some(1),
        Expr::BinOp {
            op: BinOp::Mul,
            left,
            right,
        } => {
            if let Some(k) = left.as_i64() {
                if is_var_or_sub128(right, var) {
                    return Some(k as u64);
                }
            }
            if let Some(k) = right.as_i64() {
                if is_var_or_sub128(left, var) {
                    return Some(k as u64);
                }
            }
            None
        }
        Expr::BinOp {
            op: BinOp::Add,
            left,
            right,
        } => find_var_multiplier(left, var).or_else(|| find_var_multiplier(right, var)),
        _ => None,
    }
}

fn is_var_or_sub128(expr: &Expr, var: &str) -> bool {
    match expr.strip_parens() {
        Expr::Ident(id) => id == var,
        Expr::BinOp {
            op: BinOp::Sub,
            left,
            right,
        } => left.as_ident() == Some(var) && right.as_i64() == Some(128),
        _ => false,
    }
}

/// Finds multiplier of `b3 % 128` inside 4-byte varint sum (`1` vs `2097152`).
fn find_mod128_multiplier(expr: &Expr, var: &str) -> Option<u64> {
    match expr.strip_parens() {
        Expr::BinOp {
            op: BinOp::Mod,
            left,
            right,
        } if left.as_ident() == Some(var) && right.as_i64() == Some(128) => Some(1),
        Expr::BinOp {
            op: BinOp::Mul,
            left,
            right,
        } => {
            if let Some(k) = left.as_i64() {
                if matches!(right.strip_parens(), Expr::BinOp { op: BinOp::Mod, left: l, right: r } if l.as_ident() == Some(var) && r.as_i64() == Some(128))
                {
                    return Some(k as u64);
                }
            }
            if let Some(k) = right.as_i64() {
                if matches!(left.strip_parens(), Expr::BinOp { op: BinOp::Mod, left: l, right: r } if l.as_ident() == Some(var) && r.as_i64() == Some(128))
                {
                    return Some(k as u64);
                }
            }
            None
        }
        Expr::BinOp {
            op: BinOp::Add,
            left,
            right,
        } => find_mod128_multiplier(left, var).or_else(|| find_mod128_multiplier(right, var)),
        _ => None,
    }
}

// ============================================================================
// General Symbolic Handler Lifter (Single + Multi-Statement Superinstructions)
// ============================================================================

#[derive(Debug, Clone)]
enum SymSlot {
    Val(TmplVal),
    /// Open-arg staging buffer `N = R[Y + t]` whose elements were shifted right by `t-1` and filled from `R[Y+1 .. Y+t-1]`!
    StagedOpenArgs {
        base_reg: TmplVal,
        fixed_count: TmplVal,
        pack_reg: TmplVal,
    },
    /// Packed call result `W = table.pack(func(args))` awaiting `table.move(W, 1, OP, Y, R)`
    PendingCallPack {
        func: TmplVal,
        args: TmplCallArgs,
    },
    /// Temporary `{n = s - t + 1}` being populated by `table.move(R, t, s, 1, h)` before `R[Z] = h`
    PendingPackRange {
        start: TmplVal,
        end: TmplVal,
    },
    /// Temporary `{...}` vararg table
    VarargTable,
    /// Temporary `coroutine.wrap(qT)`
    ForCoroWrap,
    /// Ignored/dead scaffolding (e.g. `A = Y + OP - 1`)
    Dead,
}

struct SymLifter<'a> {
    roles: &'a VmFactoryRoles,
    locals: HashMap<String, SymSlot>,
    ops: Vec<TmplOp>,
    term: TmplTerm,
    pc_extra_advance: i32,
}

impl<'a> SymLifter<'a> {
    fn new(roles: &'a VmFactoryRoles) -> Self {
        Self {
            roles,
            locals: HashMap::new(),
            ops: Vec::new(),
            term: TmplTerm::Fallthrough,
            pc_extra_advance: 0,
        }
    }

    fn role_of(&self, name: &str) -> Option<&VmRole> {
        if self.locals.contains_key(name) {
            return None;
        }
        self.roles.var_roles.get(name)
    }

    fn is_reg_file(&self, name: &str) -> bool {
        self.role_of(name) == Some(&VmRole::RegFile)
    }

    fn is_builtin(&self, name: &str, bid: BuiltinId) -> bool {
        self.role_of(name) == Some(&VmRole::Builtin(bid))
    }

    fn lift_stmts(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        // Check whole-block special idioms first:
        // 1) Inline 32-bit Imul32 (`65535` + `4294967295` + `repeat %4294967296 until true`)
        if let Some(op) = self.try_lift_imul32(stmts) {
            self.ops.push(op);
            return Ok(());
        }
        // 2) Inline ToU32 (`repeat x%4294967296 ... until true`)
        if let Some(op) = self.try_lift_tou32(stmts) {
            self.ops.push(op);
            return Ok(());
        }
        // 3) ForNumPrep / ForGenPrep / ForGenStep / ForPop
        if self.try_lift_for_idiom(stmts)? {
            return Ok(());
        }
        // 4) Standalone CloseUpvals (`if open_uv then ... end`)
        if self.try_lift_close_upvals_block(stmts) {
            return Ok(());
        }

        // General statement-by-statement symbolic lifting (handles fused superinstructions!)
        let mut idx = 0;
        while idx < stmts.len() {
            // NewClosure (Shape A & Shape B — including fused superinstructions with leading and/or trailing ops + `pc += k`)
            if let Some((op, tail_start, dst_binding)) = self.try_lift_new_closure(&stmts[idx..]) {
                self.ops.push(op);
                if let Some((ident, col, pc_off)) = dst_binding {
                    self.locals
                        .insert(ident, SymSlot::Val(TmplVal::IntCol(col, pc_off)));
                }
                idx += tail_start;
                continue;
            }
            // Fused ForNumStep tail inside superinstructions:
            // `ForIter += ForStep; [l = if ...]; if l then R[vr] = ForIter; pc = body else pc = exit end; [pc += k]`
            if let Some(consumed) = self.try_lift_for_num_step_at(&stmts[idx..])? {
                idx += consumed;
                continue;
            }
            // Fused ForGenPrep / ForGenStep tail inside superinstructions
            if self.try_lift_fused_for_tail(&stmts[idx..])? {
                break;
            }
            // Look ahead for `MethodPrep` pair: `R[Y+1] = t; R[Y] = t[key]`
            if idx + 1 < stmts.len() {
                if let Some(mp) = self.try_lift_method_prep(&stmts[idx], &stmts[idx + 1]) {
                    self.ops.push(mp);
                    idx += 2;
                    continue;
                }
            }
            // Skip upvalue-closing prefix right before `return`!
            if self.is_upval_close_prefix(&stmts[idx..]) {
                idx += 1;
                continue;
            }
            self.lift_stmt(&stmts[idx])?;
            idx += 1;
        }
        Ok(())
    }

    fn lift_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Local { names, values } => {
                // Evaluate RHS first using current locals
                let mut rhs_slots = Vec::with_capacity(names.len());
                for (i, _) in names.iter().enumerate() {
                    if let Some(v) = values.get(i) {
                        rhs_slots.push(self.eval_sym(v)?);
                    } else {
                        rhs_slots.push(SymSlot::Dead);
                    }
                }
                for (n, slot) in names.iter().zip(rhs_slots) {
                    self.locals.insert(n.clone(), slot);
                }
                Ok(())
            }
            Stmt::CompoundAssign {
                target,
                op: CompoundOp::Add,
                value,
            } => {
                if let Some(tn) = target.as_ident() {
                    if self.role_of(tn) == Some(&VmRole::Pc) {
                        if let Some(k) = value.as_i64() {
                            self.pc_extra_advance += k as i32;
                            return Ok(());
                        }
                    }
                }
                Err(format!("unsupported compound assign: {:?}", stmt))
            }
            Stmt::Assign { targets, values } => self.lift_assign(targets, values),
            Stmt::Call(expr) => self.lift_call_stmt(expr),
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => self.lift_if_stmt(cond, then_body, elseifs, else_body.as_deref()),
            Stmt::Return(vals) => self.lift_return(vals),
            Stmt::Do(b) => self.lift_stmts(b),
            Stmt::ForNum {
                var,
                start,
                end,
                body,
                ..
            } => {
                // `for I = colA[pc], colB[pc], 1 do R[I] = nil end` -> ClearRegs!
                if body.len() == 1 {
                    if let Stmt::Assign { targets, values } = &body[0] {
                        if targets.len() == 1
                            && values.len() == 1
                            && matches!(values[0].strip_parens(), Expr::Nil)
                        {
                            if let Expr::Index { base, key } = targets[0].strip_parens() {
                                if base.as_ident().map_or(false, |b| self.is_reg_file(b))
                                    && key.as_ident() == Some(var.as_str())
                                {
                                    let s = self.eval_val(start)?;
                                    let e = self.eval_val(end)?;
                                    self.ops.push(TmplOp::ClearRegs { start: s, end: e });
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
                Err(format!("unsupported ForNum in handler: {:?}", stmt))
            }
            Stmt::Repeat { body, cond } => {
                if let Some((dst_ident, src_expr)) = match_repeat_tou32(body, cond) {
                    let src_val = self.eval_val(src_expr)?;
                    self.locals.insert(
                        dst_ident.to_string(),
                        SymSlot::Val(TmplVal::UnOp(IrUnOp::ToU32, Box::new(src_val))),
                    );
                    return Ok(());
                }
                Err(format!("unsupported stmt in handler: {:?}", stmt))
            }
            _ => Err(format!("unsupported stmt in handler: {:?}", stmt)),
        }
    }

    fn lift_assign(&mut self, targets: &[Expr], values: &[Expr]) -> Result<(), String> {
        // Multi-return call assignment: `R[Z], R[z] = R[T]()`
        if targets.len() >= 2 && values.len() == 1 {
            if let Expr::Call { func, args } = values[0].strip_parens() {
                let mut dst_regs = Vec::new();
                let mut all_regs = true;
                for t in targets {
                    if let Some(r) = self.extract_reg_target(t)? {
                        dst_regs.push(r);
                    } else {
                        all_regs = false;
                        break;
                    }
                }
                if all_regs {
                    let fval = self.eval_val(func)?;
                    let cargs = self.eval_call_args(args)?;
                    self.ops.push(TmplOp::Call {
                        func: fval,
                        args: cargs,
                        rets: TmplCallRets::Multi(dst_regs),
                    });
                    return Ok(());
                }
            }
        }

        // Snapshot all RHS evaluations BEFORE mutating locals (handles swaps & `Y, t = ...` accurately!)
        let mut rhs_evals: Vec<Result<SymSlot, String>> = Vec::with_capacity(values.len());
        for v in values {
            rhs_evals.push(self.eval_sym(v));
        }

        // Handle each `(target, value)` pair
        for (i, target) in targets.iter().enumerate() {
            // Special check: `pc = pc + k` (superinstruction PC advance)
            if let Some(tn) = target.as_ident() {
                if self.role_of(tn) == Some(&VmRole::Pc) {
                    if let Some(vexpr) = values.get(i) {
                        if let Some(k) = self.extract_pc_advance_expr(vexpr) {
                            self.pc_extra_advance += k;
                            continue;
                        }
                        // Conditional PC expression: `pc = if cond then A else B`
                        // or shifted `(if cond then A else B) +/- k` (fused superinstruction tail).
                        let if_pc_parts = match vexpr.strip_parens() {
                            Expr::IfExpr {
                                cond,
                                then_expr,
                                elseifs,
                                else_expr,
                            } if elseifs.is_empty() => Some((cond, then_expr, else_expr, 0i64)),
                            Expr::BinOp {
                                op: op @ (BinOp::Add | BinOp::Sub),
                                left,
                                right,
                            } => match (left.strip_parens(), right.strip_parens()) {
                                (
                                    Expr::IfExpr {
                                        cond,
                                        then_expr,
                                        elseifs,
                                        else_expr,
                                    },
                                    rhs_e,
                                ) if elseifs.is_empty() => rhs_e.as_i64().map(|k| {
                                    let delta = if *op == BinOp::Add { k } else { -k };
                                    (cond, then_expr, else_expr, delta)
                                }),
                                (
                                    lhs_e,
                                    Expr::IfExpr {
                                        cond,
                                        then_expr,
                                        elseifs,
                                        else_expr,
                                    },
                                ) if elseifs.is_empty() && *op == BinOp::Add => {
                                    lhs_e.as_i64().map(|k| (cond, then_expr, else_expr, k))
                                }
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some((cond, then_expr, else_expr, delta)) = if_pc_parts {
                            let tcond = self.eval_cond(cond)?;
                            let apply_delta = |v: TmplVal, d: i64| -> TmplVal {
                                if d == 0 {
                                    v
                                } else if d > 0 {
                                    simplify_add_sub(TmplVal::Add(
                                        Box::new(v),
                                        Box::new(TmplVal::Lit(ConstVal::Num(d as f64))),
                                    ))
                                } else {
                                    simplify_add_sub(TmplVal::Sub(
                                        Box::new(v),
                                        Box::new(TmplVal::Lit(ConstVal::Num((-d) as f64))),
                                    ))
                                }
                            };
                            let then_is_pc = then_expr.strip_parens().as_ident() == Some(tn);
                            let else_is_pc = else_expr.strip_parens().as_ident() == Some(tn);
                            if (then_is_pc || else_is_pc) && delta != 0 {
                                self.pc_extra_advance += delta as i32;
                            }
                            let t_tgt = if then_is_pc {
                                None
                            } else {
                                Some(apply_delta(self.eval_val(then_expr)?, delta))
                            };
                            let e_tgt = if else_is_pc {
                                None
                            } else {
                                Some(apply_delta(self.eval_val(else_expr)?, delta))
                            };
                            self.term = TmplTerm::CondJump {
                                cond: tcond,
                                then_target: t_tgt,
                                else_target: e_tgt,
                            };
                            continue;
                        }
                        // Direct jump `pc = col[pc]`, indirect jump `pc = R[col[pc]]`, or no-op `pc = pc`!
                        if vexpr.as_ident() == Some(tn) {
                            continue;
                        }
                        let val = self.eval_val(vexpr)?;
                        match val {
                            TmplVal::VmInternal(ref s) if s == "PC" => {}
                            TmplVal::Reg(r) => self.term = TmplTerm::JumpReg(*r),
                            other => self.term = TmplTerm::Jump(other),
                        }
                        continue;
                    }
                }
                // Key register store: `KeyH = R[x]` / `KeyL = R[x]`
                if let Some(VmRole::KeyReg(kidx)) = self.role_of(tn).copied() {
                    let val = match rhs_evals.get(i) {
                        Some(Ok(SymSlot::Val(v))) => v.clone(),
                        _ => self.eval_val(values.get(i).unwrap_or(&Expr::Nil))?,
                    };
                    self.ops.push(TmplOp::SetKey {
                        key_idx: kidx,
                        val,
                    });
                    continue;
                }
                // OpenUpvals/VarargUpvals/ForStack assignment: only ignore true internal table/nil
                // management (`s = {}`, `s = nil`); if a handler reuses an outer local name as a
                // scratch value (e.g. `O = true; return true, false, O, m`), track it in `self.locals`!
                if !self.locals.contains_key(tn)
                    && matches!(
                        self.role_of(tn),
                        Some(VmRole::OpenUpvals | VmRole::VarargUpvals | VmRole::ForStack)
                    )
                {
                    let is_internal_mgmt = match values.get(i).map(|e| e.strip_parens()) {
                        None | Some(Expr::Nil) => true,
                        Some(Expr::Table(_)) => true,
                        Some(Expr::Ident(vn)) => matches!(
                            self.role_of(vn),
                            Some(VmRole::OpenUpvals | VmRole::VarargUpvals | VmRole::ForStack)
                        ),
                        _ => false,
                    };
                    if is_internal_mgmt {
                        continue;
                    }
                }
                // Local temporary assignment (`Y = ...`, `t = ...`, `N = ...`)
                let slot = match rhs_evals.get(i) {
                    Some(Ok(s)) => s.clone(),
                    Some(Err(_)) => SymSlot::Dead,
                    None => SymSlot::Dead,
                };
                self.locals.insert(tn.to_string(), slot);
                continue;
            }

            // Field assign: `N.n = i` (part of Open-Arg staging, handled via `StagedOpenArgs` — ignore safely!)
            if let Expr::Field { field, .. } = target.strip_parens() {
                if field == "n" {
                    continue;
                }
            }

            // Indexed assignment!
            if let Expr::Index { base, key } = target.strip_parens() {
                // Case A: Register write `R[dst] = rhs`
                if let Some(bname) = base.as_ident() {
                    if self.is_reg_file(bname) {
                        // Check dynamic register index `R[colA + R[colB]] = rhs`
                        if let Expr::BinOp {
                            op: BinOp::Add,
                            left,
                            right,
                        } = key.strip_parens()
                        {
                            let lv = self.eval_val(left)?;
                            let rv = self.eval_val(right)?;
                            if matches!(lv, TmplVal::Reg(_)) || matches!(rv, TmplVal::Reg(_)) {
                                let rhs_v = self.eval_val(values.get(i).unwrap_or(&Expr::Nil))?;
                                self.ops.push(TmplOp::MoveDyn {
                                    dst_base: lv,
                                    dst_off: rv,
                                    src: rhs_v,
                                });
                                continue;
                            }
                        }
                        let dst = self.eval_val(key)?;
                        let vexpr = values.get(i).unwrap_or(&Expr::Nil);
                        // Check PendingPackRange (`J[Z] = h`)
                        if let Some(vn) = vexpr.as_ident() {
                            if let Some(SymSlot::PendingPackRange { start, end }) =
                                self.locals.get(vn).cloned()
                            {
                                self.ops.push(TmplOp::PackRange {
                                    dst,
                                    start_reg: start,
                                    end_reg: end,
                                });
                                continue;
                            }
                        }
                        let rhs_slot = match rhs_evals.get(i) {
                            Some(Ok(s)) => s.clone(),
                            _ => self.eval_sym(vexpr)?,
                        };
                        self.emit_reg_store(dst, rhs_slot)?;
                        continue;
                    }
                    // Case B: Global write `Env[key] = val`
                    if self.role_of(bname) == Some(&VmRole::Env) {
                        let k = self.eval_val(key)?;
                        let v = self.eval_val(values.get(i).unwrap_or(&Expr::Nil))?;
                        self.ops.push(TmplOp::SetGlobal { key: k, val: v });
                        continue;
                    }
                }

                // Case C: Upvalue cell write `Y[storage][Y[index]] = val` MUST be checked BEFORE `eval_val(base)`
                // because `eval_val(Y[storage])` produces `TmplVal::Index(UpvalRaw(idx), Lit(storage))`!
                if let Some(uv_idx) = self.match_upval_cell_write(base, key) {
                    let val_v = self.eval_val(values.get(i).unwrap_or(&Expr::Nil))?;
                    self.ops.push(TmplOp::SetUpval {
                        idx: uv_idx,
                        is_cell: true,
                        val: val_v,
                    });
                    continue;
                }

                let base_v = self.eval_val(base)?;
                let key_v = self.eval_val(key)?;
                let val_v = self.eval_val(values.get(i).unwrap_or(&Expr::Nil))?;
                match base_v {
                    TmplVal::UpvalCell(uv_idx) => {
                        self.ops.push(TmplOp::SetUpvalTable {
                            idx: *uv_idx,
                            is_cell: true,
                            key: key_v,
                            val: val_v,
                        });
                    }
                    TmplVal::UpvalRaw(uv_idx) => {
                        self.ops.push(TmplOp::SetUpvalTable {
                            idx: *uv_idx,
                            is_cell: false,
                            key: key_v,
                            val: val_v,
                        });
                    }
                    other => {
                        self.ops.push(TmplOp::SetTable {
                            tbl: other,
                            key: key_v,
                            val: val_v,
                        });
                    }
                }
                continue;
            }

            return Err(format!("unsupported assign target: {:?}", target));
        }
        Ok(())
    }

    fn match_upval_cell_write(&self, base: &Expr, key: &Expr) -> Option<TmplVal> {
        let slots = self.roles.upval_cell_slots;
        let Expr::Index {
            base: b1,
            key: k1,
        } = base.strip_parens()
        else {
            return None;
        };
        let Expr::Index {
            base: b2,
            key: k2,
        } = key.strip_parens()
        else {
            return None;
        };
        let n1 = b1.as_ident()?;
        let n2 = b2.as_ident()?;
        if n1 != n2 {
            return None;
        }
        if k1.as_i64() == Some(slots.storage_field) && k2.as_i64() == Some(slots.index_field) {
            if let Some(SymSlot::Val(TmplVal::UpvalRaw(uv_idx))) = self.locals.get(n1) {
                return Some((**uv_idx).clone());
            }
        }
        None
    }

    fn emit_reg_store(&mut self, dst: TmplVal, slot: SymSlot) -> Result<(), String> {
        match slot {
            SymSlot::Val(val) => match val {
                TmplVal::NewTable => self.ops.push(TmplOp::NewTable { dst }),
                TmplVal::Index(b, k) => match *b {
                    TmplVal::Env => self.ops.push(TmplOp::LoadGlobal { dst, key: *k }),
                    TmplVal::UpvalCell(u) => self.ops.push(TmplOp::GetUpvalTable {
                        dst,
                        idx: *u,
                        is_cell: true,
                        key: *k,
                    }),
                    TmplVal::UpvalRaw(u) => self.ops.push(TmplOp::GetUpvalTable {
                        dst,
                        idx: *u,
                        is_cell: false,
                        key: *k,
                    }),
                    other => self.ops.push(TmplOp::GetTable {
                        dst,
                        tbl: other,
                        key: *k,
                    }),
                },
                TmplVal::UpvalCell(u) => self.ops.push(TmplOp::GetUpval {
                    dst,
                    idx: *u,
                    is_cell: true,
                }),
                TmplVal::UpvalRaw(u) => self.ops.push(TmplOp::GetUpval {
                    dst,
                    idx: *u,
                    is_cell: false,
                }),
                TmplVal::KeyReg(kidx) => self.ops.push(TmplOp::GetKey { dst, key_idx: kidx }),
                TmplVal::BinOp(op, l, r) => self.ops.push(TmplOp::BinOp {
                    dst,
                    op,
                    lhs: *l,
                    rhs: *r,
                }),
                TmplVal::UnOp(op, v) => self.ops.push(TmplOp::UnOp { dst, op, val: *v }),
                TmplVal::BuiltinCall(BuiltinId::TablePack, mut args) => {
                    if args.len() == 1 {
                        match args.remove(0) {
                            TmplVal::CallResult { func, args, .. } => {
                                self.ops.push(TmplOp::Call {
                                    func: *func,
                                    args,
                                    rets: TmplCallRets::Pack(dst),
                                });
                            }
                            TmplVal::UnpackPackFrom(pack_reg, start_idx) => {
                                self.ops.push(TmplOp::PackSlice {
                                    dst,
                                    src_pack_reg: *pack_reg,
                                    start_idx: *start_idx,
                                });
                            }
                            TmplVal::BuiltinCall(BuiltinId::Select, sargs) if sargs.len() == 2 => {
                                // `J[h+t-1] = P(select(t, ...))` — handled by VarargLoad!
                                if let Some(TmplOp::VarargLoad { pack_rest, .. }) =
                                    self.ops.last_mut()
                                {
                                    *pack_rest = true;
                                } else {
                                    self.ops.push(TmplOp::BuiltinCall {
                                        dst: Some(dst),
                                        builtin: BuiltinId::Select,
                                        args: sargs,
                                    });
                                }
                            }
                            other => {
                                self.ops.push(TmplOp::BuiltinCall {
                                    dst: Some(dst),
                                    builtin: BuiltinId::TablePack,
                                    args: vec![other],
                                });
                            }
                        }
                    } else {
                        self.ops.push(TmplOp::BuiltinCall {
                            dst: Some(dst),
                            builtin: BuiltinId::TablePack,
                            args,
                        });
                    }
                }
                TmplVal::BuiltinCall(bid, args) => {
                    self.ops.push(TmplOp::BuiltinCall {
                        dst: Some(dst),
                        builtin: bid,
                        args,
                    });
                }
                TmplVal::CallResult { func, args, packed } => {
                    self.ops.push(TmplOp::Call {
                        func: *func,
                        args,
                        rets: if packed {
                            TmplCallRets::Pack(dst)
                        } else {
                            TmplCallRets::Single(dst)
                        },
                    });
                }
                other => self.ops.push(TmplOp::Move { dst, src: other }),
            },
            SymSlot::PendingCallPack { func, args } => {
                self.ops.push(TmplOp::Call {
                    func,
                    args,
                    rets: TmplCallRets::Pack(dst),
                });
            }
            other => return Err(format!("unexpected SymSlot in reg store: {:?}", other)),
        }
        Ok(())
    }

    fn lift_call_stmt(&mut self, expr: &Expr) -> Result<(), String> {
        // Handle Luraph vararg helper method call: `R:<method>(tbl_var, 0, ...)` -> marks `tbl_var` as VarargTable.
        if let Expr::MethodCall { base, args, .. } = expr.strip_parens() {
            if base.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::RuntimeTable)
                && args.len() >= 2
                && matches!(args.last().map(|e| e.strip_parens()), Some(Expr::Vararg))
            {
                if let Some(tbl_name) = args[0].as_ident() {
                    self.locals.insert(tbl_name.to_string(), SymSlot::VarargTable);
                    return Ok(());
                }
            }
        }
        let Expr::Call { func, args } = expr.strip_parens() else {
            return Err(format!("non-call in Stmt::Call: {:?}", expr));
        };

        // Check `table.move(...)` idioms!
        if let Some(fname) = func.as_ident() {
            if self.is_builtin(fname, BuiltinId::TableMove) && args.len() == 5 {
                return self.lift_table_move(args);
            }
            if let Some(VmRole::Builtin(bid)) = self.role_of(fname).copied() {
                let mut eargs = Vec::new();
                for a in args {
                    eargs.push(self.eval_val(a)?);
                }
                self.ops.push(TmplOp::BuiltinCall {
                    dst: None,
                    builtin: bid,
                    args: eargs,
                });
                return Ok(());
            }
        }

        // General call statement with 0 returns: `R[p](...)`
        let fval = self.eval_val(func)?;
        let cargs = self.eval_call_args(args)?;
        self.ops.push(TmplOp::Call {
            func: fval,
            args: cargs,
            rets: TmplCallRets::None,
        });
        Ok(())
    }

    fn lift_table_move(&mut self, args: &[Expr]) -> Result<(), String> {
        // `table.move(src, a, b, t, dst)`
        // Direct `{...}` vararg table literal passed to `table.move({...}, 1, count, base, R)`!
        if matches!(
            args[0].strip_parens(),
            Expr::Table(f) if matches!(f.as_slice(), [TableField::ArrayVal(Expr::Vararg)])
        ) {
            let count = self.eval_val(&args[2])?;
            let dst_base = self.eval_val(&args[3])?;
            self.ops.push(TmplOp::VarargLoad {
                base_reg: dst_base,
                count,
                pack_rest: false,
            });
            return Ok(());
        }
        // Direct inline `table.move(table.pack(func(args)), 1, count, base, R)`!
        if let Ok(SymSlot::PendingCallPack { func, args: cargs }) = self.eval_sym(&args[0]) {
            let count = self.eval_val(&args[2])?;
            let dst_base = self.eval_val(&args[3])?;
            self.ops.push(TmplOp::Call {
                func,
                args: cargs,
                rets: TmplCallRets::Range {
                    base: dst_base,
                    count,
                },
            });
            return Ok(());
        }

        let src_ident = args[0].as_ident();
        let dst_ident = args[4].as_ident();

        // Idiom 1: `table.move(PendingCallPack, 1, count, dst_base, R)` -> Call with Range returns!
        if let Some(sn) = src_ident {
            if let Some(SymSlot::PendingCallPack { func, args: cargs }) =
                self.locals.get(sn).cloned()
            {
                let count = self.eval_val(&args[2])?;
                let dst_base = self.eval_val(&args[3])?;
                self.ops.push(TmplOp::Call {
                    func,
                    args: cargs,
                    rets: TmplCallRets::Range {
                        base: dst_base,
                        count,
                    },
                });
                return Ok(());
            }

            // Idiom 2: `table.move(VarargTable | table.pack(...), 1, count, dst_base, R)` -> VarargLoad!
            if matches!(
                self.locals.get(sn),
                Some(SymSlot::VarargTable)
                    | Some(SymSlot::Val(TmplVal::Vararg))
            ) || matches!(
                self.locals.get(sn),
                Some(SymSlot::Val(TmplVal::BuiltinCall(BuiltinId::TablePack, a)))
                if a.len() == 1 && matches!(a[0], TmplVal::Vararg)
            ) {
                let count = self.eval_val(&args[2])?;
                let dst_base = self.eval_val(&args[3])?;
                self.ops.push(TmplOp::VarargLoad {
                    base_reg: dst_base,
                    count,
                    pack_rest: false,
                });
                return Ok(());
            }

            // Idiom 2b: `table.move(R[pack], start_idx, end_idx, dst_base, R)` -> UnpackToRegs!
            if dst_ident.map_or(false, |d| self.is_reg_file(d)) {
                if let Some(SymSlot::Val(TmplVal::Reg(pack_reg))) = self.locals.get(sn).cloned() {
                    let start_idx = self.eval_val(&args[1])?;
                    let end_idx = self.eval_val(&args[2])?;
                    let dst_base = self.eval_val(&args[3])?;
                    self.ops.push(TmplOp::UnpackToRegs {
                        src_reg: *pack_reg,
                        start_idx,
                        end_idx,
                        dst_base,
                    });
                    return Ok(());
                }
            }

            // Idiom 3: Open-arg staging step 1: `table.move(N, 1, N_len, t, N)` (shift pack right in place!)
            if dst_ident == Some(sn) {
                if let Some(SymSlot::Val(TmplVal::Reg(pack_reg))) = self.locals.get(sn).cloned() {
                    let t_val = self.eval_val(&args[3])?;
                    self.locals.insert(
                        sn.to_string(),
                        SymSlot::StagedOpenArgs {
                            base_reg: TmplVal::Lit(ConstVal::Num(0.0)), // filled in step 2
                            fixed_count: TmplVal::Sub(
                                Box::new(t_val),
                                Box::new(TmplVal::Lit(ConstVal::Num(1.0))),
                            ),
                            pack_reg: *pack_reg,
                        },
                    );
                    return Ok(());
                }
            }

            // Idiom 4: `table.move(R, ...)`
            if self.is_reg_file(sn) {
                // 4a: Open-arg staging step 2: `table.move(R, Y+1, j-1, 1, N)`
                if let Some(dn) = dst_ident {
                    if let Some(SymSlot::StagedOpenArgs {
                        fixed_count,
                        pack_reg,
                        ..
                    }) = self.locals.get(dn).cloned()
                    {
                        let base_reg = self.eval_val(&args[1])?;
                        self.locals.insert(
                            dn.to_string(),
                            SymSlot::StagedOpenArgs {
                                base_reg,
                                fixed_count,
                                pack_reg,
                            },
                        );
                        return Ok(());
                    }
                    // 4b: PackRange: `table.move(R, t, s, 1, h)` where `h = {n = s - t + 1}`
                    if matches!(self.locals.get(dn), Some(SymSlot::PendingPackRange { .. })) {
                        let start = self.eval_val(&args[1])?;
                        let end = self.eval_val(&args[2])?;
                        self.locals
                            .insert(dn.to_string(), SymSlot::PendingPackRange { start, end });
                        return Ok(());
                    }
                    // 4c: SetList: `table.move(R, Y+1, Y+t, OP+1, A)` where `A = R[Y]`
                    if let Some(SymSlot::Val(TmplVal::Reg(tbl_reg))) = self.locals.get(dn).cloned()
                    {
                        let start_reg = self.eval_val(&args[1])?;
                        let end_reg = self.eval_val(&args[2])?;
                        let dst_start = self.eval_val(&args[3])?;
                        let count = simplify_add_sub(TmplVal::Add(
                            Box::new(TmplVal::Sub(Box::new(end_reg), Box::new(start_reg.clone()))),
                            Box::new(TmplVal::Lit(ConstVal::Num(1.0))),
                        ));
                        let offset = simplify_add_sub(TmplVal::Sub(
                            Box::new(dst_start),
                            Box::new(TmplVal::Lit(ConstVal::Num(1.0))),
                        ));
                        self.ops.push(TmplOp::SetList {
                            tbl_reg: *tbl_reg,
                            start_reg,
                            count,
                            offset,
                            vararg_reg: None,
                        });
                        return Ok(());
                    }
                }
                // 4d: Direct SetList with indexed table register: `table.move(R, 24, 26, 1, R[23])`
                if let Expr::Index { base, key } = args[4].strip_parens() {
                    if base.as_ident().map_or(false, |b| self.is_reg_file(b)) {
                        let tbl_reg = self.eval_val(key)?;
                        let start_reg = self.eval_val(&args[1])?;
                        let end_reg = self.eval_val(&args[2])?;
                        let dst_start = self.eval_val(&args[3])?;
                        let count = simplify_add_sub(TmplVal::Add(
                            Box::new(TmplVal::Sub(Box::new(end_reg), Box::new(start_reg.clone()))),
                            Box::new(TmplVal::Lit(ConstVal::Num(1.0))),
                        ));
                        let offset = simplify_add_sub(TmplVal::Sub(
                            Box::new(dst_start),
                            Box::new(TmplVal::Lit(ConstVal::Num(1.0))),
                        ));
                        self.ops.push(TmplOp::SetList {
                            tbl_reg,
                            start_reg,
                            count,
                            offset,
                            vararg_reg: None,
                        });
                        return Ok(());
                    }
                }
            }

            // Idiom 5: SetList vararg tail: `table.move(N, 1, N.n, OP+t, A)` where `N = R[j]` and previous op is SetList!
            if let Some(SymSlot::Val(TmplVal::Reg(pack_reg))) = self.locals.get(sn).cloned() {
                if let Some(TmplOp::SetList { vararg_reg, .. }) = self.ops.last_mut() {
                    *vararg_reg = Some(*pack_reg);
                    return Ok(());
                }
            }
        }

        Err(format!("unrecognized table.move pattern: {:?}", args))
    }

    fn lift_if_stmt(
        &mut self,
        cond: &Expr,
        then_body: &[Stmt],
        elseifs: &[(Expr, Vec<Stmt>)],
        else_body: Option<&[Stmt]>,
    ) -> Result<(), String> {
        if !elseifs.is_empty() {
            return Err("unexpected elseif inside leaf handler".into());
        }
        // Conditional jump: `if COND then pc = TARGET [else pc = TARGET2] end`
        let tcond = self.eval_cond(cond)?;
        let then_pc = extract_single_pc_target(then_body, self)?;
        let else_pc = if let Some(eb) = else_body {
            if eb.is_empty() {
                None
            } else {
                extract_single_pc_target(eb, self)?
            }
        } else {
            None
        };
        if then_pc.is_some() || else_pc.is_some() {
            self.term = TmplTerm::CondJump {
                cond: tcond,
                then_target: then_pc,
                else_target: else_pc,
            };
            return Ok(());
        }
        // CloseUpvals guarded block: `if open_uv then ... tbl[k] = nil ... end`
        if else_body.is_none() && contains_nil_table_clear(then_body) {
            self.ops.push(TmplOp::CloseUpvals { regs: Vec::new() });
            return Ok(());
        }
        if std::env::var("LURAPH_DBG_UNLIFTED").is_ok() {
            eprintln!("[DBG UNLIFTED IF] cond={:?} role={:?} local={:?} then={:?} elseifs={} else={:?}",
                cond,
                cond.as_ident().and_then(|n| self.role_of(n)),
                cond.as_ident().and_then(|n| self.locals.get(n)),
                then_body,
                elseifs.len(),
                else_body,
            );
        }
        Err(format!("unsupported if inside handler: {:?}", cond))
    }

    fn lift_return(&mut self, vals: &[Expr]) -> Result<(), String> {
        if self.roles.is_pcall_wrapped {
            // `pcall`-wrapped VM return protocol:
            //   `return false, false` -> empty return
            //   `return false, true, a[K]` -> single return
            //   `return false, true, P(v1, v2)` -> fixed/pack return
            //   `return false, true, Y, OP` -> range return `R[Y..OP]`
            //   `return true, false, Y, OP` -> tailcall `R[Y](R[Y+1..OP])`
            //   `return true, true, K, P(a1, a2, ...)` -> tailcall `R[K](...)`
            if vals.len() >= 2 {
                let is_tail = matches!(vals[0].strip_parens(), Expr::Bool(true));
                let is_pack = matches!(vals[1].strip_parens(), Expr::Bool(true));
                if !is_tail {
                    if !is_pack {
                        if vals.len() == 2 {
                            self.term = TmplTerm::Return(TmplReturnVals::Empty);
                            return Ok(());
                        } else if vals.len() >= 4 {
                            let base = self.eval_val(&vals[2])?;
                            let end = self.eval_val(&vals[3])?;
                            self.term = TmplTerm::Return(TmplReturnVals::Range { base, end });
                            return Ok(());
                        }
                    } else if vals.len() >= 3 {
                        // `return false, true, P(...)` or `return false, true, a[k]`
                        if let Some(rv) = self.eval_packed_return(&vals[2])? {
                            self.term = TmplTerm::Return(rv);
                            return Ok(());
                        }
                        let v = self.eval_val(&vals[2])?;
                        self.term = TmplTerm::Return(TmplReturnVals::Fixed(vec![v]));
                        return Ok(());
                    }
                } else {
                    // Tailcall!
                    if !is_pack && vals.len() >= 4 {
                        let base = self.eval_val(&vals[2])?;
                        let end = self.eval_val(&vals[3])?;
                        let count = simplify_add_sub(TmplVal::Sub(
                            Box::new(end),
                            Box::new(base.clone()),
                        ));
                        self.term = TmplTerm::TailCall {
                            func: TmplVal::Reg(Box::new(base.clone())),
                            args: TmplCallArgs::Range {
                                base: Box::new(simplify_add_sub(TmplVal::Add(
                                    Box::new(base),
                                    Box::new(TmplVal::Lit(ConstVal::Num(1.0))),
                                ))),
                                count: Box::new(count),
                            },
                        };
                        return Ok(());
                    } else if is_pack && vals.len() >= 4 {
                        let f_reg = self.eval_val(&vals[2])?;
                        let cargs = self.eval_packed_tailcall_args(&vals[3])?;
                        self.term = TmplTerm::TailCall {
                            func: TmplVal::Reg(Box::new(f_reg)),
                            args: cargs,
                        };
                        return Ok(());
                    }
                }
            }
        }

        // Direct VM return protocol:
        if vals.is_empty() {
            self.term = TmplTerm::Return(TmplReturnVals::Empty);
            return Ok(());
        }
        // Single tailcall: `return R[f](...)`
        if vals.len() == 1 {
            if let Expr::Call { func, args } = vals[0].strip_parens() {
                // Check if `func` is `unpack` -> `return unpack(R, a, b)` or `return unpack(R[p], 1, R[p].n)`
                if let Some(fname) = func.as_ident() {
                    if self.is_builtin(fname, BuiltinId::Unpack)
                        || self.is_builtin(fname, BuiltinId::TableUnpack)
                    {
                        if let Some(rv) = self.eval_unpack_return(args)? {
                            self.term = TmplTerm::Return(rv);
                            return Ok(());
                        }
                    }
                }
                let fval = self.eval_val(func)?;
                let cargs = self.eval_call_args(args)?;
                self.term = TmplTerm::TailCall {
                    func: fval,
                    args: cargs,
                };
                return Ok(());
            }
        }
        // Check last item is `unpack(R[p], 1, R[p].n)` -> FixedPlusPack!
        if let Some(Expr::Call { func, args }) = vals.last().map(|e| e.strip_parens()) {
            if let Some(fname) = func.as_ident() {
                if (self.is_builtin(fname, BuiltinId::Unpack)
                    || self.is_builtin(fname, BuiltinId::TableUnpack))
                    && args.len() == 3
                {
                    if let Ok(TmplVal::Reg(pack_reg)) = self.eval_val(&args[0]) {
                        let mut fixed = Vec::new();
                        for v in &vals[..vals.len() - 1] {
                            fixed.push(self.eval_val(v)?);
                        }
                        self.term = TmplTerm::Return(TmplReturnVals::FixedPlusPack {
                            fixed,
                            pack_reg: *pack_reg,
                        });
                        return Ok(());
                    }
                }
            }
        }

        let mut rvals = Vec::with_capacity(vals.len());
        for v in vals {
            rvals.push(self.eval_val(v)?);
        }
        self.term = TmplTerm::Return(TmplReturnVals::Fixed(rvals));
        Ok(())
    }

    fn eval_packed_return(&self, expr: &Expr) -> Result<Option<TmplReturnVals>, String> {
        let Expr::Call { func, args } = expr.strip_parens() else {
            return Ok(None);
        };
        let Some(fname) = func.as_ident() else {
            return Ok(None);
        };
        if !self.is_builtin(fname, BuiltinId::TablePack) {
            return Ok(None);
        }
        if args.is_empty() {
            return Ok(Some(TmplReturnVals::Empty));
        }
        // Check if last arg is `unpack(pack_reg, 1, pack_reg.n)`
        if let Some(Expr::Call { func: uf, args: ua }) = args.last().map(|e| e.strip_parens()) {
            if let Some(un) = uf.as_ident() {
                if (self.is_builtin(un, BuiltinId::Unpack)
                    || self.is_builtin(un, BuiltinId::TableUnpack))
                    && ua.len() == 3
                {
                    if let Ok(TmplVal::Reg(pack_reg)) = self.eval_val(&ua[0]) {
                        let mut fixed = Vec::new();
                        for a in &args[..args.len() - 1] {
                            fixed.push(self.eval_val(a)?);
                        }
                        if fixed.is_empty() {
                            return Ok(Some(TmplReturnVals::Pack(*pack_reg)));
                        }
                        return Ok(Some(TmplReturnVals::FixedPlusPack {
                            fixed,
                            pack_reg: *pack_reg,
                        }));
                    }
                }
            }
        }
        let mut fixed = Vec::new();
        for a in args {
            fixed.push(self.eval_val(a)?);
        }
        Ok(Some(TmplReturnVals::Fixed(fixed)))
    }

    fn eval_packed_tailcall_args(&self, expr: &Expr) -> Result<TmplCallArgs, String> {
        if let Expr::Call { func, args } = expr.strip_parens() {
            if let Some(fname) = func.as_ident() {
                if self.is_builtin(fname, BuiltinId::TablePack) {
                    return self.eval_call_args(args);
                }
            }
        }
        if let Some(id) = expr.strip_parens().as_ident() {
            if let Some(SymSlot::StagedOpenArgs {
                base_reg,
                fixed_count,
                pack_reg,
            }) = self.locals.get(id)
            {
                return Ok(TmplCallArgs::RangeOpen {
                    base: Box::new(base_reg.clone()),
                    fixed_count: Box::new(fixed_count.clone()),
                    pack_reg: Box::new(pack_reg.clone()),
                });
            }
            if let Some(SymSlot::Val(TmplVal::Reg(pack_reg))) = self.locals.get(id) {
                return Ok(TmplCallArgs::RangeWithPack {
                    fixed: Vec::new(),
                    pack_reg: pack_reg.clone(),
                });
            }
        }
        let v = self.eval_val(expr)?;
        Ok(TmplCallArgs::Fixed(vec![v]))
    }

    fn eval_unpack_return(&self, args: &[Expr]) -> Result<Option<TmplReturnVals>, String> {
        if args.len() == 3 {
            if let Some(an) = args[0].as_ident() {
                if self.is_reg_file(an) {
                    let base = self.eval_val(&args[1])?;
                    let end = self.eval_val(&args[2])?;
                    return Ok(Some(TmplReturnVals::Range { base, end }));
                }
                if let Some(SymSlot::StagedOpenArgs {
                    base_reg,
                    fixed_count,
                    pack_reg,
                }) = self.locals.get(an)
                {
                    return Ok(Some(TmplReturnVals::RangePlusPack {
                        base: base_reg.clone(),
                        fixed_count: fixed_count.clone(),
                        pack_reg: pack_reg.clone(),
                    }));
                }
            }
            if let Ok(TmplVal::Reg(pack_reg)) = self.eval_val(&args[0]) {
                return Ok(Some(TmplReturnVals::Pack(*pack_reg)));
            }
        }
        Ok(None)
    }

    fn eval_call_args(&self, args: &[Expr]) -> Result<TmplCallArgs, String> {
        if args.len() == 1 {
            if let Expr::Call { func, args: uargs } = args[0].strip_parens() {
                if let Some(fname) = func.as_ident() {
                    if self.is_builtin(fname, BuiltinId::Unpack)
                        || self.is_builtin(fname, BuiltinId::TableUnpack)
                    {
                        if uargs.len() == 3 {
                            if let Some(un) = uargs[0].as_ident() {
                                // `unpack(R, Y+1, Y+t)`
                                if self.is_reg_file(un) {
                                    let base = self.eval_val(&uargs[1])?;
                                    let end = self.eval_val(&uargs[2])?;
                                    let count = simplify_add_sub(TmplVal::Add(
                                        Box::new(TmplVal::Sub(
                                            Box::new(end),
                                            Box::new(base.clone()),
                                        )),
                                        Box::new(TmplVal::Lit(ConstVal::Num(1.0))),
                                    ));
                                    return Ok(TmplCallArgs::Range {
                                        base: Box::new(base),
                                        count: Box::new(count),
                                    });
                                }
                                // `unpack(StagedOpenArgs, 1, N.n)`
                                if let Some(SymSlot::StagedOpenArgs {
                                    base_reg,
                                    fixed_count,
                                    pack_reg,
                                }) = self.locals.get(un)
                                {
                                    return Ok(TmplCallArgs::RangeOpen {
                                        base: Box::new(base_reg.clone()),
                                        fixed_count: Box::new(fixed_count.clone()),
                                        pack_reg: Box::new(pack_reg.clone()),
                                    });
                                }
                            }
                            // `unpack(R[b], 1, R[b].n)`
                            if let Ok(TmplVal::Reg(pack_reg)) = self.eval_val(&uargs[0]) {
                                return Ok(TmplCallArgs::RangeWithPack {
                                    fixed: Vec::new(),
                                    pack_reg,
                                });
                            }
                        }
                    }
                }
            }
        }

        // Check if last arg is `unpack(R[b], 1, R[b].n)` with preceding fixed args
        if let Some(Expr::Call { func, args: uargs }) = args.last().map(|e| e.strip_parens()) {
            if let Some(fname) = func.as_ident() {
                if (self.is_builtin(fname, BuiltinId::Unpack)
                    || self.is_builtin(fname, BuiltinId::TableUnpack))
                    && uargs.len() == 3
                {
                    if let Ok(TmplVal::Reg(pack_reg)) = self.eval_val(&uargs[0]) {
                        let mut fixed = Vec::new();
                        for a in &args[..args.len() - 1] {
                            fixed.push(self.eval_val(a)?);
                        }
                        return Ok(TmplCallArgs::RangeWithPack { fixed, pack_reg });
                    }
                }
            }
        }

        let mut fixed = Vec::with_capacity(args.len());
        for a in args {
            fixed.push(self.eval_val(a)?);
        }
        Ok(TmplCallArgs::Fixed(fixed))
    }

    fn eval_sym(&self, expr: &Expr) -> Result<SymSlot, String> {
        match expr.strip_parens() {
            Expr::Table(fields) => {
                if fields.len() == 1 {
                    if let TableField::ArrayVal(Expr::Vararg) = &fields[0] {
                        return Ok(SymSlot::VarargTable);
                    }
                    if let TableField::NameVal(n, _) = &fields[0] {
                        if n == "n" {
                            return Ok(SymSlot::PendingPackRange {
                                start: TmplVal::Lit(ConstVal::Num(0.0)),
                                end: TmplVal::Lit(ConstVal::Num(0.0)),
                            });
                        }
                    }
                }
                if fields.is_empty() {
                    return Ok(SymSlot::Val(TmplVal::NewTable));
                }
                Ok(SymSlot::Dead)
            }
            Expr::Call { func, args } => {
                if let Some(fname) = func.as_ident() {
                    if self.is_builtin(fname, BuiltinId::TablePack) && args.len() == 1 {
                        if let Expr::Call {
                            func: cf,
                            args: ca,
                        } = args[0].strip_parens()
                        {
                            // Check not `unpack(...)` or `select(...)`
                            let is_special = cf.as_ident().map_or(false, |n| {
                                self.is_builtin(n, BuiltinId::Unpack)
                                    || self.is_builtin(n, BuiltinId::TableUnpack)
                                    || self.is_builtin(n, BuiltinId::Select)
                            });
                            if !is_special {
                                let fval = self.eval_val(cf)?;
                                let cargs = self.eval_call_args(ca)?;
                                return Ok(SymSlot::PendingCallPack {
                                    func: fval,
                                    args: cargs,
                                });
                            }
                        }
                    }
                    if self.is_builtin(fname, BuiltinId::CoroutineWrap) {
                        return Ok(SymSlot::ForCoroWrap);
                    }
                }
                Ok(SymSlot::Val(self.eval_val(expr)?))
            }
            _ => Ok(SymSlot::Val(self.eval_val(expr)?)),
        }
    }

    fn eval_val(&self, expr: &Expr) -> Result<TmplVal, String> {
        match expr.strip_parens() {
            Expr::Nil => Ok(TmplVal::Lit(ConstVal::Nil)),
            Expr::Bool(b) => Ok(TmplVal::Lit(ConstVal::Bool(*b))),
            Expr::Num(n) => Ok(TmplVal::Lit(ConstVal::Num(*n))),
            Expr::Str(s) => Ok(TmplVal::Lit(ConstVal::Str(s.clone()))),
            Expr::Vararg => Ok(TmplVal::Vararg),
            Expr::Table(f) if f.is_empty() => Ok(TmplVal::NewTable),
            Expr::Table(f) if matches!(f.as_slice(), [TableField::ArrayVal(Expr::Vararg)]) => {
                Ok(TmplVal::Vararg)
            }
            Expr::Ident(id) => {
                if let Some(slot) = self.locals.get(id) {
                    return match slot {
                        SymSlot::Val(v) => Ok(v.clone()),
                        SymSlot::PendingCallPack { func, args } => Ok(TmplVal::CallResult {
                            func: Box::new(func.clone()),
                            args: args.clone(),
                            packed: true,
                        }),
                        SymSlot::VarargTable => Ok(TmplVal::Vararg),
                        _ => Err(format!("non-value local '{}' used as expr", id)),
                    };
                }
                match self.roles.var_roles.get(id) {
                    Some(VmRole::Env) => Ok(TmplVal::Env),
                    Some(VmRole::Chunk) => Ok(TmplVal::Chunk),
                    Some(VmRole::RuntimeTable) => Ok(TmplVal::RuntimeTable),
                    Some(VmRole::KeyReg(k)) => Ok(TmplVal::KeyReg(*k)),
                    Some(VmRole::RegFile) => Ok(TmplVal::VmInternal("REGFILE".into())),
                    Some(VmRole::IntCol(c)) => Ok(TmplVal::VmInternal(format!("INTCOL{}", c))),
                    Some(VmRole::ConstCol(c)) => Ok(TmplVal::VmInternal(format!("CONSTCOL{}", c))),
                    Some(VmRole::Upvals) => Ok(TmplVal::VmInternal("UPVALS".into())),
                    Some(VmRole::OpenUpvals) => Ok(TmplVal::VmInternal("OPEN_UV".into())),
                    Some(VmRole::VarargUpvals) => Ok(TmplVal::VmInternal("VARARG_UV".into())),
                    Some(VmRole::Pc) => Ok(TmplVal::VmInternal("PC".into())),
                    Some(VmRole::DispId) => Ok(TmplVal::VmInternal("DISP".into())),
                    Some(VmRole::Builtin(bid)) => {
                        Ok(TmplVal::VmInternal(format!("BUILTIN_{:?}", bid)))
                    }
                    _ => {
                        if is_standard_luau_global(id)
                            || (id.len() >= 3 && !self.roles.param_indices.contains_key(id))
                        {
                            Ok(TmplVal::Index(
                                Box::new(TmplVal::Env),
                                Box::new(TmplVal::Lit(ConstVal::Str(id.as_bytes().to_vec()))),
                            ))
                        } else {
                            Err(format!("unresolved ident '{}'", id))
                        }
                    }
                }
            }
            Expr::Index { base, key } => {
                // 1) IntCol[pc + off] or ConstCol[pc + off]
                if let Some((c, off)) = extract_int_col_at_pc(expr, self.roles) {
                    return Ok(TmplVal::IntCol(c, off));
                }
                if let Some((c, off)) = extract_const_col_at_pc(expr, self.roles) {
                    return Ok(TmplVal::ConstCol(c, off));
                }
                // 2) Upval cell read `Y[storage][Y[index]]`
                if let Some(uv_idx) = self.match_upval_cell_write(base, key) {
                    return Ok(TmplVal::UpvalCell(Box::new(uv_idx)));
                }
                if let Some(bname) = base.as_ident() {
                    // 3) RegFile[idx]
                    if self.is_reg_file(bname) {
                        let idx = self.eval_val(key)?;
                        return Ok(TmplVal::Reg(Box::new(idx)));
                    }
                    // 4) Upvals[idx]
                    if self.role_of(bname) == Some(&VmRole::Upvals) {
                        let idx = self.eval_val(key)?;
                        return Ok(TmplVal::UpvalRaw(Box::new(idx)));
                    }
                    // 5) RuntimeTable[idx]
                    if self.role_of(bname) == Some(&VmRole::RuntimeTable) {
                        let idx = self.eval_val(key)?;
                        return Ok(TmplVal::RuntimeIndex(Box::new(idx)));
                    }
                }
                let bv = self.eval_val(base)?;
                let kv = self.eval_val(key)?;
                Ok(TmplVal::Index(Box::new(bv), Box::new(kv)))
            }
            Expr::Field { base, field } => {
                let bv = self.eval_val(base)?;
                Ok(TmplVal::Index(
                    Box::new(bv),
                    Box::new(TmplVal::Lit(ConstVal::Str(field.as_bytes().to_vec()))),
                ))
            }
            Expr::UnOp { op, expr: inner } => {
                // Only invert `not (a == b)` <-> `a ~= b` (NaN-sound); relational `<, <=, >, >=`
                // cannot be inverted when NaN or metamethods may be present.
                if *op == UnOp::Not {
                    if let Expr::BinOp {
                        op: bop,
                        left,
                        right,
                    } = inner.strip_parens()
                    {
                        if let Some(ir_bop) = match IrBinOp::from_ast(*bop) {
                            Some(IrBinOp::Eq) => Some(IrBinOp::Ne),
                            Some(IrBinOp::Ne) => Some(IrBinOp::Eq),
                            _ => None,
                        } {
                            let l = self.eval_val(left)?;
                            let r = self.eval_val(right)?;
                            return Ok(TmplVal::BinOp(ir_bop, Box::new(l), Box::new(r)));
                        }
                    }
                }
                let v = self.eval_val(inner)?;
                Ok(TmplVal::UnOp(IrUnOp::from_ast(*op), Box::new(v)))
            }
            Expr::BinOp { op, left, right } => {
                let l = self.eval_val(left)?;
                let r = self.eval_val(right)?;
                match op {
                    BinOp::Add => Ok(simplify_add_sub(TmplVal::BinOp(
                        IrBinOp::Add,
                        Box::new(l),
                        Box::new(r),
                    ))),
                    BinOp::Sub => Ok(simplify_add_sub(TmplVal::BinOp(
                        IrBinOp::Sub,
                        Box::new(l),
                        Box::new(r),
                    ))),
                    _ => {
                        let ir_op = IrBinOp::from_ast(*op)
                            .ok_or_else(|| format!("unsupported binop {:?}", op))?;
                        Ok(TmplVal::BinOp(ir_op, Box::new(l), Box::new(r)))
                    }
                }
            }
            Expr::Call { func, args } => {
                if let Some(fname) = func.as_ident() {
                    if let Some(VmRole::Builtin(bid)) = self.role_of(fname).copied() {
                        // Binary bit32 ops -> IrBinOp!
                        if let Some(bop) = IrBinOp::from_bit32(bid) {
                            if args.len() == 2 {
                                let l = self.eval_val(&args[0])?;
                                let r = self.eval_val(&args[1])?;
                                return Ok(TmplVal::BinOp(bop, Box::new(l), Box::new(r)));
                            }
                        }
                        if bid == BuiltinId::Bit32Bnot && args.len() == 1 {
                            let v = self.eval_val(&args[0])?;
                            return Ok(TmplVal::UnOp(IrUnOp::BitNot, Box::new(v)));
                        }
                        if (bid == BuiltinId::Unpack || bid == BuiltinId::TableUnpack)
                            && args.len() == 3
                        {
                            if let Ok(TmplVal::Reg(pack_reg)) = self.eval_val(&args[0]) {
                                let start = self.eval_val(&args[1])?;
                                return Ok(TmplVal::UnpackPackFrom(pack_reg, Box::new(start)));
                            }
                        }
                        let mut eargs = Vec::with_capacity(args.len());
                        for a in args {
                            eargs.push(self.eval_val(a)?);
                        }
                        return Ok(TmplVal::BuiltinCall(bid, eargs));
                    }
                }
                let fval = self.eval_val(func)?;
                let cargs = self.eval_call_args(args)?;
                Ok(TmplVal::CallResult {
                    func: Box::new(fval),
                    args: cargs,
                    packed: false,
                })
            }
            other => Err(format!("unsupported expr in handler: {:?}", other)),
        }
    }

    fn eval_cond(&self, expr: &Expr) -> Result<TmplCond, String> {
        match expr.strip_parens() {
            Expr::UnOp {
                op: UnOp::Not,
                expr: inner,
            } => Ok(self.eval_cond(inner)?.invert()),
            Expr::BinOp { op, left, right } => {
                if let Some(ir_op) = IrBinOp::from_ast(*op) {
                    if ir_op.is_cmp() {
                        let l = self.eval_val(left)?;
                        let r = self.eval_val(right)?;
                        return Ok(TmplCond::Cmp {
                            op: ir_op,
                            lhs: l,
                            rhs: r,
                        });
                    }
                }
                let v = self.eval_val(expr)?;
                Ok(TmplCond::Truthy(v))
            }
            _ => {
                let v = self.eval_val(expr)?;
                Ok(TmplCond::Truthy(v))
            }
        }
    }

    fn extract_reg_target(&self, expr: &Expr) -> Result<Option<TmplVal>, String> {
        if let Expr::Index { base, key } = expr.strip_parens() {
            if let Some(bname) = base.as_ident() {
                if self.is_reg_file(bname) {
                    return Ok(Some(self.eval_val(key)?));
                }
            }
        }
        Ok(None)
    }

    fn extract_pc_advance_expr(&self, expr: &Expr) -> Option<i32> {
        if let Expr::BinOp {
            op: BinOp::Add,
            left,
            right,
        } = expr.strip_parens()
        {
            if left.as_ident().and_then(|s| self.role_of(s)) == Some(&VmRole::Pc) {
                return right.as_i64().map(|n| n as i32);
            }
            if right.as_ident().and_then(|s| self.role_of(s)) == Some(&VmRole::Pc) {
                return left.as_i64().map(|n| n as i32);
            }
        }
        None
    }

    // ---- Specialized Idiom Lifters ----

    /// `R[Y+1] = t; R[Y] = t[key]` (where `t = R[obj]`) -> `MethodPrep`
    fn try_lift_method_prep(&self, s1: &Stmt, s2: &Stmt) -> Option<TmplOp> {
        let (Stmt::Assign { targets: t1, values: v1 }, Stmt::Assign { targets: t2, values: v2 }) =
            (s1, s2)
        else {
            return None;
        };
        if t1.len() != 1 || v1.len() != 1 || t2.len() != 1 || v2.len() != 1 {
            return None;
        }
        // Check `t2[0]` is `R[Y]` and `t1[0]` is `R[Y+1]`
        let dst2 = self.extract_reg_target(&t2[0]).ok()??;
        let dst1 = self.extract_reg_target(&t1[0]).ok()??;
        let expected_dst1 = simplify_add_sub(TmplVal::Add(
            Box::new(dst2.clone()),
            Box::new(TmplVal::Lit(ConstVal::Num(1.0))),
        ));
        if dst1 != expected_dst1 {
            return None;
        }
        // Check `v1[0]` is local `t` and `v2[0]` is `t[method_key]`
        let obj_var = v1[0].as_ident()?;
        let Expr::Index { base, key } = v2[0].strip_parens() else {
            return None;
        };
        if base.as_ident() != Some(obj_var) {
            return None;
        }
        let obj = self.eval_val(&v1[0]).ok()?;
        let method = self.eval_val(key).ok()?;
        Some(TmplOp::MethodPrep {
            dst_base: dst2,
            obj,
            method,
        })
    }

    fn try_lift_imul32(&self, stmts: &[Stmt]) -> Option<TmplOp> {
        if !contains_num_const(stmts, 65535.0) || !contains_num_const(stmts, 4294967295.0) {
            return None;
        }
        // First statement: `local dst, lhs, rhs = col0[pc], expr1, expr2`
        let Stmt::Local { values, .. } = stmts.first()? else {
            return None;
        };
        if values.len() < 3 {
            return None;
        }
        let dst = self.eval_val(&values[0]).ok()?;
        let lhs = self.eval_val(&values[1]).ok()?;
        let rhs = self.eval_val(&values[2]).ok()?;
        Some(TmplOp::BinOp {
            dst,
            op: IrBinOp::Imul32,
            lhs,
            rhs,
        })
    }

    fn try_lift_tou32(&self, stmts: &[Stmt]) -> Option<TmplOp> {
        if !contains_num_const(stmts, 4294967296.0) || contains_num_const(stmts, 65535.0) {
            return None;
        }
        let Stmt::Local { values, .. } = stmts.first()? else {
            return None;
        };
        if values.len() < 2 {
            return None;
        }
        let dst = self.eval_val(&values[0]).ok()?;
        let val = self.eval_val(&values[1]).ok()?;
        Some(TmplOp::UnOp {
            dst,
            op: IrUnOp::ToU32,
            val,
        })
    }

    fn try_lift_new_closure(
        &self,
        stmts: &[Stmt],
    ) -> Option<(TmplOp, usize, Option<(String, u8, i32)>)> {
        // Signature: contains `#var / 3` inside a nested `if` and writes `R[dst] = proto(...)`.
        // Locate the top-level `if` containing `#var / 3` first; only match when `stmts[0]` is
        // the start of this NewClosure preamble (so leading fused ops in superinstructions lift first).
        let dbg_nc = std::env::var("LURAPH_DBG_UNLIFTED").is_ok();
        let div3_idx = stmts.iter().position(|s| {
            let mut has = false;
            scan_for_div3(std::slice::from_ref(s), &mut has);
            has
        })?;
        let extract_reg_int_col_at_pc = |expr: &Expr| -> Option<(u8, i32)> {
            if let Expr::Index { base, key } = expr.strip_parens() {
                if base.as_ident().map_or(false, |b| self.is_reg_file(b)) {
                    return extract_int_col_at_pc(key, self.roles);
                }
            }
            None
        };
        let is_nc_preamble_stmt = |s: &Stmt| -> bool {
            match s {
                Stmt::Local { values, .. } => {
                    values.is_empty()
                        || values.iter().all(|v| {
                            extract_int_col_at_pc(v, self.roles).is_some()
                                || extract_const_col_at_pc(v, self.roles).is_some()
                                || extract_reg_int_col_at_pc(v).is_some()
                                || matches!(
                                    v.strip_parens(),
                                    Expr::Ident(_) | Expr::Table(_)
                                )
                                || matches!(
                                    v.strip_parens(),
                                    Expr::Index { key, .. }
                                        if matches!(key.as_i64(), Some(0) | Some(-1) | Some(-2))
                                )
                        })
                }
                Stmt::Assign { targets, values } => {
                    let targets_ok = targets.iter().all(|t| match t.strip_parens() {
                        Expr::Ident(n) => !matches!(
                            self.role_of(n),
                            Some(VmRole::Pc | VmRole::DispId | VmRole::KeyReg(_))
                        ),
                        Expr::Index { base, key } => {
                            !base.as_ident().map_or(false, |b| self.is_reg_file(b))
                                && matches!(key.as_i64(), Some(0) | Some(-1) | Some(-2))
                        }
                        _ => false,
                    });
                    if !targets_ok {
                        return false;
                    }
                    let has_nc_source = values.iter().any(|v| {
                        extract_int_col_at_pc(v, self.roles).is_some()
                            || extract_const_col_at_pc(v, self.roles).is_some()
                            || extract_reg_int_col_at_pc(v).is_some()
                            || matches!(
                                v.strip_parens(),
                                Expr::Index { key, .. }
                                    if matches!(key.as_i64(), Some(0) | Some(-1) | Some(-2))
                            )
                            || v.as_ident().and_then(|n| self.role_of(n)).map_or(false, |r| {
                                matches!(r, VmRole::OpenUpvals | VmRole::VarargUpvals)
                            })
                    });
                    let has_nc_target = targets.iter().any(|t| {
                        matches!(
                            t.strip_parens(),
                            Expr::Index { key, .. }
                                if matches!(key.as_i64(), Some(0) | Some(-1) | Some(-2))
                        )
                    });
                    let is_tbl_or_nil = !values.is_empty()
                        && values
                            .iter()
                            .all(|v| matches!(v.strip_parens(), Expr::Nil | Expr::Table(_)));
                    has_nc_source || has_nc_target || is_tbl_or_nil
                }
                _ => false,
            }
        };
        let mut head_start = div3_idx;
        while head_start > 0 && is_nc_preamble_stmt(&stmts[head_start - 1]) {
            head_start -= 1;
        }
        if head_start > 0 {
            if dbg_nc {
                eprintln!("[DBG NC] fail head_start={} div3_idx={} blocker={:?}", head_start, div3_idx, stmts[head_start - 1]);
            }
            return None;
        }

        // Partition `stmts` into the NewClosure prefix `stmts[..tail_start]` and any fused
        // trailing superinstruction statements `stmts[tail_start..]` (e.g. `n[i[B+1]] = {}; B += 1;`).
        let mut seen_reg_write = false;
        let mut tail_start = stmts.len();
        for (idx, s) in stmts.iter().enumerate().skip(div3_idx + 1) {
            if !seen_reg_write {
                if let Stmt::Assign { targets, .. } = s {
                    if targets.len() == 1 {
                        if let Expr::Index { base, .. } = targets[0].strip_parens() {
                            if base.as_ident().map_or(false, |b| self.is_reg_file(b)) {
                                seen_reg_write = true;
                            }
                        }
                    }
                }
                continue;
            }
            // After `R[dst] = closure`: allow only trailing `open_uv, vararg_uv = ...` writebacks
            // or `args_tbl[slot] = nil` cleanup; everything beyond that is a fused trailing op.
            let is_nc_cleanup = match s {
                Stmt::Assign { targets, values } => {
                    let all_uv_roles = !targets.is_empty()
                        && targets.iter().all(|t| {
                            t.as_ident()
                                .and_then(|n| self.role_of(n))
                                .map_or(false, |r| {
                                    matches!(r, VmRole::OpenUpvals | VmRole::VarargUpvals)
                                })
                        });
                    let is_args_tbl_clear = targets.len() == 1
                        && values.len() == 1
                        && matches!(values[0].strip_parens(), Expr::Nil)
                        && matches!(
                            targets[0].strip_parens(),
                            Expr::Index { base, .. }
                                if !base.as_ident().map_or(false, |b| self.is_reg_file(b))
                        );
                    all_uv_roles || is_args_tbl_clear
                }
                _ => false,
            };
            if !is_nc_cleanup {
                tail_start = idx;
                break;
            }
        }
        let nc_stmts = &stmts[..tail_start];

        // Extract `dst_col`, `proto_col`, `desc_col`, `pc_off`, `is_args_table`, and exact `UpvalKindMap`!
        let mut dst_col = None;
        let mut dst_ident: Option<String> = None;
        let mut proto_col = None;
        let mut proto_in_reg = false;
        let mut desc_col = None;
        let mut nc_pc_off: Option<i32> = None;
        let mut record_off = |off: i32| -> bool {
            match nc_pc_off {
                None => {
                    nc_pc_off = Some(off);
                    true
                }
                Some(prev) => {
                    if prev != off && dbg_nc {
                        eprintln!("[DBG NC] fail record_off prev={} off={}", prev, off);
                    }
                    prev == off
                }
            }
        };
        let mut is_args_table = false;
        let mut kinds = UpvalKindMap::default();

        // Check Shape B: `local dst, proto, desc, ... = int_col[pc+k], const_colA[pc+k], const_colB[pc+k], open_uv, vararg_uv`
        for s in nc_stmts {
            match s {
                Stmt::Local { names, values } => {
                    for (vi, v) in values.iter().enumerate() {
                        if let Some((c, off)) = extract_int_col_at_pc(v, self.roles) {
                            if dst_col.is_none() {
                                if !record_off(off) {
                                    return None;
                                }
                                dst_col = Some(c);
                                dst_ident = names.get(vi).cloned();
                            }
                        } else if let Some((c, off)) = extract_reg_int_col_at_pc(v) {
                            if !record_off(off) {
                                return None;
                            }
                            if !proto_in_reg && proto_col.is_some() && desc_col.is_none() {
                                desc_col = proto_col;
                            }
                            proto_col = Some(c);
                            proto_in_reg = true;
                        } else if let Some((c, off)) = extract_const_col_at_pc(v, self.roles) {
                            if proto_in_reg {
                                if desc_col.is_none() {
                                    if !record_off(off) {
                                        return None;
                                    }
                                    desc_col = Some(c);
                                }
                            } else if proto_col.is_none() {
                                if !record_off(off) {
                                    return None;
                                }
                                proto_col = Some(c);
                            } else if desc_col.is_none() {
                                if !record_off(off) {
                                    return None;
                                }
                                desc_col = Some(c);
                            }
                        }
                        if matches!(
                            v.strip_parens(),
                            Expr::Index { key, .. }
                                if matches!(key.as_i64(), Some(0) | Some(-1) | Some(-2))
                        ) {
                            is_args_table = true;
                        }
                    }
                }
                Stmt::Assign { targets, values } => {
                    // Also pick up `Q = const_col[pc+k]` and `Q[-1]`/`Q[-2]`/`Q[0]` when outer scratch is reused!
                    for (vi, v) in values.iter().enumerate() {
                        if let Some((c, off)) = extract_int_col_at_pc(v, self.roles) {
                            if dst_col.is_none() {
                                if !record_off(off) {
                                    return None;
                                }
                                dst_col = Some(c);
                                dst_ident = targets.get(vi).and_then(|t| t.as_ident()).map(str::to_string);
                            }
                        } else if let Some((c, off)) = extract_reg_int_col_at_pc(v) {
                            if !record_off(off) {
                                return None;
                            }
                            if !proto_in_reg && proto_col.is_some() && desc_col.is_none() {
                                desc_col = proto_col;
                            }
                            proto_col = Some(c);
                            proto_in_reg = true;
                        } else if let Some((c, off)) = extract_const_col_at_pc(v, self.roles) {
                            if proto_in_reg {
                                if desc_col.is_none() {
                                    if !record_off(off) {
                                        return None;
                                    }
                                    desc_col = Some(c);
                                }
                            } else if proto_col.is_none() {
                                if !record_off(off) {
                                    return None;
                                }
                                proto_col = Some(c);
                            } else if desc_col.is_none() {
                                if !record_off(off) {
                                    return None;
                                }
                                desc_col = Some(c);
                            }
                        }
                        if matches!(
                            v.strip_parens(),
                            Expr::Index { key, .. }
                                if matches!(key.as_i64(), Some(0) | Some(-1) | Some(-2))
                        ) {
                            is_args_table = true;
                        }
                    }
                    // Shape A final write: `J[z[i+k]] = W[i+k](oU)`
                    if targets.len() == 1 && values.len() == 1 {
                        if let Expr::Index { base, key } = targets[0].strip_parens() {
                            if base.as_ident().map_or(false, |b| self.is_reg_file(b)) {
                                if let Some((c, off)) = extract_int_col_at_pc(key, self.roles) {
                                    if !record_off(off) {
                                        return None;
                                    }
                                    dst_col = Some(c);
                                }
                                if let Expr::Call { func, .. } = values[0].strip_parens() {
                                    if let Some((pc, off)) = extract_const_col_at_pc(func, self.roles)
                                    {
                                        if !record_off(off) {
                                            return None;
                                        }
                                        // In Shape A, earlier `local ZU = b[i]` was mistakenly stored in `proto_col`!
                                        if proto_col.is_some() && desc_col.is_none() {
                                            desc_col = proto_col;
                                        }
                                        proto_col = Some(pc);
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Extract exact `UpvalKindMap` from the `for XP = 1, sP, 1 do ... end` loop!
        extract_upval_kind_map(nc_stmts, self.roles, &mut kinds);

        let dcol = match dst_col {
            Some(v) => v,
            None => {
                if dbg_nc {
                    eprintln!("[DBG NC] fail dst_col=None div3_idx={} proto={:?} desc={:?} is_args={} nc_len={} stmts[0]={:?}", div3_idx, proto_col, desc_col, is_args_table, nc_stmts.len(), stmts.first());
                }
                return None;
            }
        };
        let pc_off = nc_pc_off.unwrap_or(0);
        let dst_binding = dst_ident.map(|id| (id, dcol, pc_off));
        let pcol = match proto_col {
            Some(v) => v,
            None => {
                if dbg_nc {
                    eprintln!("[DBG NC] fail proto_col=None div3_idx={} dst={:?} desc={:?} is_args={}", div3_idx, dst_col, desc_col, is_args_table);
                }
                return None;
            }
        };
        let dscol = match desc_col {
            Some(v) => v,
            None => {
                if dbg_nc {
                    eprintln!("[DBG NC] fail desc_col=None div3_idx={} dst={:?} proto={:?} is_args={}", div3_idx, dst_col, proto_col, is_args_table);
                }
                return None;
            }
        };
        Some((
            TmplOp::NewClosure {
                dst_col: dcol,
                proto_col: pcol,
                proto_in_reg,
                desc_col: dscol,
                is_args_table,
                kinds,
                pc_off,
            },
            tail_start,
            dst_binding,
        ))
    }

    fn try_lift_for_num_step_at(&mut self, tail: &[Stmt]) -> Result<Option<usize>, String> {
        let Some(Stmt::CompoundAssign {
            target,
            op: CompoundOp::Add,
            value,
        }) = tail.first()
        else {
            return Ok(None);
        };
        if target.as_ident().and_then(|n| self.role_of(n)) != Some(&VmRole::ForIter)
            || value.as_ident().and_then(|n| self.role_of(n)) != Some(&VmRole::ForStep)
        {
            return Ok(None);
        }
        let Some(if_pos) = tail.iter().position(|s| matches!(s, Stmt::If { .. })) else {
            return Ok(None);
        };
        if if_pos > 3 {
            return Ok(None);
        }
        let Stmt::If {
            then_body,
            elseifs,
            else_body: Some(eb),
            ..
        } = &tail[if_pos]
        else {
            return Ok(None);
        };
        if !elseifs.is_empty() {
            return Ok(None);
        }
        let mut var_reg = None;
        let mut body_target = None;
        for ts in then_body {
            if let Stmt::Assign { targets, values } = ts {
                for (t, v) in targets.iter().zip(values.iter()) {
                    if let Some(r) = self.extract_reg_target(t)? {
                        var_reg = Some(r);
                    } else if t.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::Pc) {
                        body_target = Some(self.eval_val(v)?);
                    }
                }
            }
        }
        let exit_target = extract_single_pc_target(eb, self)?;
        let (Some(vr), Some(mut bt), Some(mut et)) = (var_reg, body_target, exit_target) else {
            return Ok(None);
        };
        let mut consumed = if_pos + 1;
        // Fold trailing `pc = pc + k` / `pc += k` into both targets!
        if let Some(next_st) = tail.get(consumed) {
            let extra_k = match next_st {
                Stmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
                    if targets[0].as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::Pc) {
                        self.extract_pc_advance_expr(&values[0])
                    } else {
                        None
                    }
                }
                Stmt::CompoundAssign {
                    target,
                    op: CompoundOp::Add,
                    value,
                } => {
                    if target.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::Pc) {
                        value.as_i64().map(|k| k as i32)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(k) = extra_k {
                if k > 0 {
                    let kv = TmplVal::Lit(ConstVal::Num(k as f64));
                    bt = simplify_add_sub(TmplVal::Add(Box::new(bt), Box::new(kv.clone())));
                    et = simplify_add_sub(TmplVal::Add(Box::new(et), Box::new(kv)));
                } else if k < 0 {
                    let kv = TmplVal::Lit(ConstVal::Num((-k) as f64));
                    bt = simplify_add_sub(TmplVal::Sub(Box::new(bt), Box::new(kv.clone())));
                    et = simplify_add_sub(TmplVal::Sub(Box::new(et), Box::new(kv)));
                }
                consumed += 1;
            }
        }
        self.term = TmplTerm::ForNumStep {
            var_reg: vr,
            body_target: bt,
            exit_target: et,
        };
        Ok(Some(consumed))
    }

    fn try_lift_for_idiom(&mut self, stmts: &[Stmt]) -> Result<bool, String> {
        // 1) ForPop: assigns `ForStack = ForStack[next]` (either standalone `N = N[k]` or
        //    combined multi-assign `A, q, y, d, N = N[6], N[9], N[8], N[5], N[7]`, optionally inside `if N then`).
        let is_for_pop_assign = |s: &Stmt| -> bool {
            if let Stmt::Assign { targets, values } = s {
                targets.iter().zip(values.iter()).any(|(t, v)| {
                    t.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::ForStack)
                        && matches!(
                            v.strip_parens(),
                            Expr::Index { base, .. } if base.as_ident() == t.as_ident()
                        )
                })
            } else {
                false
            }
        };
        let has_for_pop = stmts.iter().any(|s| {
            is_for_pop_assign(s)
                || matches!(s, Stmt::If { then_body, .. } if then_body.iter().any(is_for_pop_assign))
        });
        if has_for_pop {
            self.ops.push(TmplOp::ForPop);
            return Ok(true);
        }

        // 2) ForNumStep: `ForIter += ForStep; ... if Y then R[var] = ForIter; pc = body else pc = exit end`
        if let Some(Stmt::CompoundAssign {
            target,
            op: CompoundOp::Add,
            value,
        }) = stmts.first()
        {
            if target.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::ForIter)
                && value.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::ForStep)
            {
                if let Some(Stmt::If {
                    then_body,
                    else_body: Some(eb),
                    ..
                }) = stmts.iter().find(|s| matches!(s, Stmt::If { .. }))
                {
                    let mut var_reg = None;
                    let mut body_target = None;
                    for ts in then_body {
                        if let Stmt::Assign { targets, values } = ts {
                            for (t, v) in targets.iter().zip(values.iter()) {
                                if let Some(r) = self.extract_reg_target(t)? {
                                    var_reg = Some(r);
                                } else if t.as_ident().and_then(|n| self.role_of(n))
                                    == Some(&VmRole::Pc)
                                {
                                    body_target = Some(self.eval_val(v)?);
                                }
                            }
                        }
                    }
                    let exit_target = extract_single_pc_target(eb, self)?;
                    if let (Some(vr), Some(bt), Some(et)) = (var_reg, body_target, exit_target) {
                        self.term = TmplTerm::ForNumStep {
                            var_reg: vr,
                            body_target: bt,
                            exit_target: et,
                        };
                        return Ok(true);
                    }
                }
            }
        }

        // 3) ForNumPrep / ForGenPrep: assigns `ForStack = { ... }` OR pushes a 5-field table + 4-arg coro prime!
        let pushes_for_stack = stmts.iter().any(|s| {
            matches!(s, Stmt::Assign { targets, values } if targets.iter().zip(values.iter()).any(|(t, v)| {
                (t.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::ForStack)
                    && matches!(v.strip_parens(), Expr::Table(_)))
                || matches!(v.strip_parens(), Expr::Table(fs) if fs.len() == 5)
            }))
        });
        if pushes_for_stack {
            let is_gen = stmts.iter().any(|s| {
                matches!(s, Stmt::Call(Expr::Call { args, .. }) if args.len() == 4)
            });
            let mut base_reg = None;
            let mut var_count = TmplVal::Lit(ConstVal::Num(2.0));
            let mut jump_target = None;
            for s in stmts {
                if let Stmt::Assign { targets, values } = s {
                    for (t, v) in targets.iter().zip(values.iter()) {
                        if let Some(tn) = t.as_ident() {
                            match self.role_of(tn) {
                                Some(VmRole::Pc) => jump_target = Some(self.eval_val(v)?),
                                Some(VmRole::ForVar) => var_count = self.eval_val(v)?,
                                _ => {
                                    if base_reg.is_none() {
                                        if let Some((c, 0)) = extract_int_col_at_pc(v, self.roles) {
                                            base_reg = Some(TmplVal::IntCol(c, 0));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let (Some(br), Some(jt)) = (base_reg, jump_target) {
                if is_gen {
                    self.ops.push(TmplOp::ForGenPrep {
                        base_reg: br,
                        var_count,
                    });
                } else {
                    self.ops.push(TmplOp::ForNumPrep { base_reg: br });
                }
                self.term = TmplTerm::Jump(jt);
                return Ok(true);
            }
        }

        // 4) ForGenStep:
        //    `Y = col[pc]; local ok, v1 [, v2, ...] = ForIter(); if ok then R[Y]=v1; ...; pc=body else pc=exit end`
        //    OR `Y, ok, v1 [, v2, ...] = col[pc], ForIter(); if ok then R[Y]=v1; ...; pc=body else pc=exit end`
        let is_for_iter_call = |v: &Expr| -> bool {
            matches!(v.strip_parens(), Expr::Call { func, args } if args.is_empty()
                && func.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::ForIter))
        };
        let calls_for_iter = stmts.iter().any(|s| match s {
            Stmt::Local { values, .. } => values.iter().any(is_for_iter_call),
            Stmt::Assign { values, .. } => values.iter().any(is_for_iter_call),
            _ => false,
        });
        if calls_for_iter {
            let mut base_reg = None;
            let mut num_vars = 1usize;
            let mut body_target = None;
            let mut exit_target = None;
            for s in stmts {
                match s {
                    Stmt::Assign { targets, values } => {
                        if let Some(call_pos) = values.iter().position(is_for_iter_call) {
                            // `b, n, P = s[e], f()` -> targets before call_pos hold base_reg, targets from call_pos+1 hold vars!
                            if call_pos > 0 && base_reg.is_none() {
                                if let Some((c, 0)) = extract_int_col_at_pc(&values[0], self.roles) {
                                    base_reg = Some(TmplVal::IntCol(c, 0));
                                }
                            }
                            let ret_slots = targets.len().saturating_sub(call_pos);
                            num_vars = ret_slots.saturating_sub(1).max(1);
                        } else if targets.len() == 1 && values.len() == 1 && base_reg.is_none() {
                            if let Some((c, off)) = extract_int_col_at_pc(&values[0], self.roles) {
                                base_reg = Some(TmplVal::IntCol(c, off));
                            } else if let Expr::BinOp {
                                op: BinOp::Sub,
                                left,
                                right,
                            } = values[0].strip_parens()
                            {
                                if right.as_i64() == Some(1) {
                                    if let Some((c, off)) = extract_int_col_at_pc(left, self.roles) {
                                        base_reg = Some(TmplVal::IntCol(c, off));
                                    } else if let Some(n) = left.as_i64() {
                                        base_reg = Some(TmplVal::Lit(ConstVal::Num(n as f64)));
                                    }
                                }
                            } else if let Some(n) = values[0].as_i64() {
                                base_reg = Some(TmplVal::Lit(ConstVal::Num(n as f64)));
                            }
                        }
                    }
                    Stmt::Local { names, values } => {
                        if let Some(call_pos) = values.iter().position(is_for_iter_call) {
                            let ret_slots = names.len().saturating_sub(call_pos);
                            num_vars = ret_slots.saturating_sub(1).max(1);
                        }
                    }
                    Stmt::If {
                        then_body,
                        else_body: Some(eb),
                        ..
                    } => {
                        for ts in then_body {
                            if let Stmt::ForNum { end, .. } = ts {
                                if let Some(k) = end.as_i64() {
                                    num_vars = (k.max(1) as usize).min(16);
                                } else {
                                    num_vars = num_vars.max(2);
                                }
                            } else if let Stmt::Assign { targets, values } = ts {
                                for (t, v) in targets.iter().zip(values.iter()) {
                                    if t.as_ident().and_then(|n| self.role_of(n))
                                        == Some(&VmRole::Pc)
                                    {
                                        body_target = Some(self.eval_val(v)?);
                                    }
                                }
                            }
                        }
                        exit_target = extract_single_pc_target(eb, self)?;
                    }
                    _ => {}
                }
            }
            if let (Some(br), Some(bt), Some(et)) = (base_reg, body_target, exit_target) {
                self.term = TmplTerm::ForGenStep {
                    base_reg: br,
                    num_vars,
                    body_target: bt,
                    exit_target: et,
                };
                return Ok(true);
            }
        }

        Ok(false)
    }

    /// Recognizes a fused `ForGenPrep` or `ForGenStep` tail inside a superinstruction handler.
    fn try_lift_fused_for_tail(&mut self, tail: &[Stmt]) -> Result<bool, String> {
        let first = match tail.first() {
            Some(s) => s,
            None => return Ok(false),
        };

        // 1) Fused ForGenPrep tail:
        //    starts with `j, G = base, K; K, c = {...}, s(r); c(R, J[j], J[...], J[...]); H, ... = target, ...`
        //    OR `G, K, j = K, {}, base; K[9]=G; ...; c = s(r); c(R, J[j], ...); H, ... = target, ...`
        let reads_or_writes_for_stack = match first {
            Stmt::Assign { targets, values } => {
                let lhs_fs = targets
                    .iter()
                    .any(|t| t.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::ForStack));
                let rhs_fs = values
                    .iter()
                    .any(|v| v.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::ForStack));
                lhs_fs || rhs_fs
            }
            _ => false,
        };
        if reads_or_writes_for_stack {
            let has_coro_prime = tail.iter().any(|s| {
                matches!(s, Stmt::Call(Expr::Call { args, .. }) if args.len() == 4)
            });
            if has_coro_prime {
                // Capture any local integer binding (e.g. `j = 13` / `j = 17`) from the tail prefix
                // before evaluating `args[1]` (`J[j]`).
                let mut tail_ints: HashMap<String, TmplVal> = HashMap::new();
                let mut base_reg: Option<TmplVal> = None;
                let mut var_count = TmplVal::Lit(ConstVal::Num(2.0));
                let mut jump_target: Option<TmplVal> = None;
                for s in tail {
                    match s {
                        Stmt::Assign { targets, values } => {
                            for (t, v) in targets.iter().zip(values.iter()) {
                                let Some(tn) = t.as_ident() else { continue };
                                match self.role_of(tn) {
                                    Some(VmRole::Pc) => {
                                        jump_target = Some(self.eval_val(v)?);
                                    }
                                    Some(VmRole::ForVar) => {
                                        if let Ok(vc) = self.eval_val(v) {
                                            var_count = vc;
                                        }
                                    }
                                    Some(VmRole::ForStack | VmRole::ForIter) => {}
                                    _ => {
                                        if let Some((c, off)) = extract_int_col_at_pc(v, self.roles)
                                        {
                                            tail_ints.insert(tn.to_string(), TmplVal::IntCol(c, off));
                                        } else if let Some(n) = v.as_i64() {
                                            tail_ints.insert(
                                                tn.to_string(),
                                                TmplVal::Lit(ConstVal::Num(n as f64)),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        Stmt::Call(Expr::Call { args, .. }) if args.len() == 4 => {
                            if let Expr::Index { base, key } = args[1].strip_parens() {
                                if base.as_ident().map_or(false, |b| self.is_reg_file(b)) {
                                    if let Some(kid) = key.as_ident() {
                                        if let Some(tv) = tail_ints.get(kid) {
                                            base_reg = Some(tv.clone());
                                        } else if let Ok(tv) = self.eval_val(key) {
                                            base_reg = Some(tv);
                                        }
                                    } else if let Ok(tv) = self.eval_val(key) {
                                        base_reg = Some(tv);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if let (Some(br), Some(jt)) = (base_reg, jump_target) {
                    self.ops.push(TmplOp::ForGenPrep {
                        base_reg: br,
                        var_count,
                    });
                    self.term = TmplTerm::Jump(jt);
                    return Ok(true);
                }
            }
        }

        // 2) Fused ForGenStep tail:
        //    `local v, m, h = E(); if v then J[j]=m; J[18]=h; H=k[H]-1 else H=Q[H+1]-1 end; [H, ... = H+1, ...]`
        let is_for_iter_call = |v: &Expr| -> bool {
            matches!(v.strip_parens(), Expr::Call { func, args } if args.is_empty()
                && func.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::ForIter))
        };
        let call_ret_slots = match first {
            Stmt::Local { names, values } => values
                .iter()
                .position(is_for_iter_call)
                .map(|p| names.len().saturating_sub(p)),
            Stmt::Assign { targets, values } => values
                .iter()
                .position(is_for_iter_call)
                .map(|p| targets.len().saturating_sub(p)),
            _ => None,
        };
        if let Some(ret_slots) = call_ret_slots {
            if let Some(Stmt::If {
                then_body,
                else_body: Some(eb),
                ..
            }) = tail.get(1)
            {
                let mut base_reg: Option<TmplVal> = None;
                let mut num_vars = ret_slots.saturating_sub(1).max(1);
                let mut body_target: Option<TmplVal> = None;
                for ts in then_body {
                    if let Stmt::ForNum { end, .. } = ts {
                        if let Some(k) = end.as_i64() {
                            num_vars = (k.max(1) as usize).min(16);
                        } else {
                            num_vars = num_vars.max(2);
                        }
                    } else if let Stmt::Assign { targets, values } = ts {
                        for (t, v) in targets.iter().zip(values.iter()) {
                            if t.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::Pc) {
                                body_target = Some(self.eval_val(v)?);
                            } else if base_reg.is_none() {
                                if let Expr::Index { base, key } = t.strip_parens() {
                                    if base.as_ident().map_or(false, |b| self.is_reg_file(b)) {
                                        if let Ok(tv) = self.eval_val(key) {
                                            base_reg = Some(tv);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let exit_target = extract_single_pc_target(eb, self)?;
                // Fold any trailing `H, ... = H + k, ...` into both targets!
                let mut extra_k: i64 = 0;
                if let Some(Stmt::Assign { targets, values }) = tail.get(2) {
                    for (t, v) in targets.iter().zip(values.iter()) {
                        if t.as_ident().and_then(|n| self.role_of(n)) == Some(&VmRole::Pc) {
                            if let Some(k) = self.extract_pc_advance_expr(v) {
                                extra_k = k as i64;
                            }
                        }
                    }
                }
                if let (Some(br), Some(mut bt), Some(mut et)) = (base_reg, body_target, exit_target)
                {
                    if extra_k != 0 {
                        bt = simplify_add_sub(TmplVal::Add(
                            Box::new(bt),
                            Box::new(TmplVal::Lit(ConstVal::Num(extra_k as f64))),
                        ));
                        et = simplify_add_sub(TmplVal::Add(
                            Box::new(et),
                            Box::new(TmplVal::Lit(ConstVal::Num(extra_k as f64))),
                        ));
                    }
                    self.term = TmplTerm::ForGenStep {
                        base_reg: br,
                        num_vars,
                        body_target: bt,
                        exit_target: et,
                    };
                    return Ok(true);
                }
            }
        }

        Ok(false)
    }

    fn try_lift_close_upvals_block(&mut self, stmts: &[Stmt]) -> bool {
        if stmts.len() != 1 {
            return false;
        }
        let Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body: None,
        } = &stmts[0]
        else {
            return false;
        };
        if !elseifs.is_empty() {
            return false;
        }
        let is_open_uv = cond.as_ident().map_or(false, |n| {
            self.role_of(n) == Some(&VmRole::OpenUpvals)
                || matches!(
                    self.locals.get(n),
                    Some(SymSlot::Val(TmplVal::VmInternal(s))) if s == "OPEN_UV"
                )
        });
        if !is_open_uv {
            return false;
        }
        // Collect all int-col regs being closed
        let mut regs = Vec::new();
        for s in then_body {
            match s {
                Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                    for v in values {
                        if let Some((c, off)) = extract_int_col_at_pc(v, self.roles) {
                            regs.push(TmplVal::IntCol(c, off));
                        }
                    }
                }
                _ => {}
            }
        }
        self.ops.push(TmplOp::CloseUpvals { regs });
        true
    }

    fn is_upval_close_prefix(&self, remaining: &[Stmt]) -> bool {
        // Matches `local K, HP = w, m` or `if K then for ...` / `if G then for ...` / `if A then for ...`
        // when followed eventually by a `Stmt::Return`!
        let has_return_later = remaining.iter().any(|s| matches!(s, Stmt::Return(_)));
        if !has_return_later {
            return false;
        }
        match &remaining[0] {
            Stmt::Local { values, .. } => {
                !values.is_empty()
                    && values.iter().all(|v| {
                        v.as_ident().map_or(false, |n| {
                            matches!(
                                self.roles.var_roles.get(n),
                                Some(VmRole::OpenUpvals | VmRole::VarargUpvals)
                            )
                        })
                    })
            }
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body: None,
            } if elseifs.is_empty() => {
                cond.as_ident().is_some()
                    && matches!(then_body.first(), Some(Stmt::ForGen { .. }))
            }
            _ => false,
        }
    }
}

fn contains_nil_table_clear(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::Assign { targets, values } => {
                if targets.iter().any(|t| matches!(t.strip_parens(), Expr::Index { .. }))
                    && values.iter().any(|v| matches!(v.strip_parens(), Expr::Nil))
                {
                    return true;
                }
            }
            Stmt::If { then_body, .. } | Stmt::ForGen { body: then_body, .. } => {
                if contains_nil_table_clear(then_body) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn is_standard_luau_global(name: &str) -> bool {
    matches!(
        name,
        "print"
            | "warn"
            | "error"
            | "assert"
            | "pcall"
            | "xpcall"
            | "type"
            | "typeof"
            | "tostring"
            | "tonumber"
            | "select"
            | "next"
            | "pairs"
            | "ipairs"
            | "unpack"
            | "rawget"
            | "rawset"
            | "rawequal"
            | "rawlen"
            | "getmetatable"
            | "setmetatable"
            | "getfenv"
            | "setfenv"
            | "loadstring"
            | "newproxy"
            | "string"
            | "debug"
            | "math"
            | "table"
            | "bit32"
            | "buffer"
            | "coroutine"
            | "utf8"
            | "os"
            | "task"
            | "tick"
            | "time"
            | "wait"
            | "delay"
            | "spawn"
            | "game"
            | "workspace"
            | "script"
            | "Instance"
            | "Vector2"
            | "Vector3"
            | "vector"
            | "CFrame"
            | "Color3"
            | "UDim"
            | "UDim2"
            | "Rect"
            | "Enum"
            | "BrickColor"
            | "Ray"
            | "Region3"
            | "NumberRange"
            | "NumberSequence"
            | "ColorSequence"
            | "TweenInfo"
            | "shared"
            | "_G"
            | "_VERSION"
    )
}

fn extract_single_pc_target(stmts: &[Stmt], lifter: &SymLifter) -> Result<Option<TmplVal>, String> {
    if stmts.len() == 1 {
        if let Stmt::Assign { targets, values } = &stmts[0] {
            if targets.len() == 1 && values.len() == 1 {
                if targets[0].as_ident().and_then(|n| lifter.role_of(n)) == Some(&VmRole::Pc) {
                    return Ok(Some(lifter.eval_val(&values[0])?));
                }
            }
        }
    }
    Ok(None)
}

fn simplify_add_sub(v: TmplVal) -> TmplVal {
    match v {
        TmplVal::Add(a, b) | TmplVal::BinOp(IrBinOp::Add, a, b) => match (*a, *b) {
            (TmplVal::Lit(ConstVal::Num(x)), TmplVal::Lit(ConstVal::Num(y))) => {
                TmplVal::Lit(ConstVal::Num(x + y))
            }
            (TmplVal::Sub(x, y), z) if *y == z => *x,
            (TmplVal::BinOp(IrBinOp::Sub, x, y), z) if *y == z => *x,
            (x, TmplVal::Lit(ConstVal::Num(0.0))) => x,
            (TmplVal::Lit(ConstVal::Num(0.0)), y) => y,
            (x, y) => TmplVal::Add(Box::new(x), Box::new(y)),
        },
        TmplVal::Sub(a, b) | TmplVal::BinOp(IrBinOp::Sub, a, b) => match (*a, *b) {
            (TmplVal::Lit(ConstVal::Num(x)), TmplVal::Lit(ConstVal::Num(y))) => {
                TmplVal::Lit(ConstVal::Num(x - y))
            }
            (TmplVal::Add(x, y), z) if *x == z => *y,
            (TmplVal::Add(x, y), z) if *y == z => *x,
            (TmplVal::BinOp(IrBinOp::Add, x, y), z) if *x == z => *y,
            (TmplVal::BinOp(IrBinOp::Add, x, y), z) if *y == z => *x,
            (x, TmplVal::Lit(ConstVal::Num(0.0))) => x,
            (x, y) => TmplVal::Sub(Box::new(x), Box::new(y)),
        },
        other => other,
    }
}

fn scan_for_div3(stmts: &[Stmt], found: &mut bool) {
    if *found {
        return;
    }
    for s in stmts {
        match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                for v in values {
                    if let Expr::BinOp {
                        op: BinOp::Div,
                        left,
                        right,
                    } = v.strip_parens()
                    {
                        if matches!(left.strip_parens(), Expr::UnOp { op: UnOp::Len, .. })
                            && right.as_i64() == Some(3)
                        {
                            *found = true;
                            return;
                        }
                    }
                }
            }
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                scan_for_div3(then_body, found);
                for (_, b) in elseifs {
                    scan_for_div3(b, found);
                }
                if let Some(eb) = else_body {
                    scan_for_div3(eb, found);
                }
            }
            _ => {}
        }
    }
}

fn extract_upval_kind_map(stmts: &[Stmt], roles: &VmFactoryRoles, kinds: &mut UpvalKindMap) {
    for s in stmts {
        match s {
            Stmt::ForNum { body, .. } => {
                let mut kind_var: Option<String> = None;
                let mut slot_var: Option<String> = None;
                // Extract `local DP, aP = CP[sP + K_OFF], CP[sP + S_OFF]`
                for bs in body {
                    if let Stmt::Local { names, values } = bs {
                        if names.len() == 2 && values.len() == 2 {
                            // Figure out which of names[0]/names[1] is compared against 0..3 inside the `if`!
                            let off0 = extract_plus_const(&values[0]);
                            let off1 = extract_plus_const(&values[1]);
                            if let (Some(o0), Some(o1)) = (off0, off1) {
                                // Check which ident is used in `if X == NUM`
                                if let Some(Stmt::If { cond, .. }) =
                                    body.iter().find(|x| matches!(x, Stmt::If { .. }))
                                {
                                    if cond_tests_ident(cond, &names[0]) {
                                        kind_var = Some(names[0].clone());
                                        slot_var = Some(names[1].clone());
                                        kinds.kind_off = o0;
                                        kinds.slot_off = o1;
                                        kinds.len_off = 6 - o0 - o1;
                                    } else if cond_tests_ident(cond, &names[1]) {
                                        kind_var = Some(names[1].clone());
                                        slot_var = Some(names[0].clone());
                                        kinds.kind_off = o1;
                                        kinds.slot_off = o0;
                                        kinds.len_off = 6 - o0 - o1;
                                    }
                                }
                            }
                        }
                    }
                    if let (Some(ref kv), Some(ref sv)) = (&kind_var, &slot_var) {
                        if matches!(bs, Stmt::If { .. }) {
                            classify_upval_kind_branches(bs, kv, sv, roles, kinds);
                        }
                    }
                }
            }
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                extract_upval_kind_map(then_body, roles, kinds);
                for (_, b) in elseifs {
                    extract_upval_kind_map(b, roles, kinds);
                }
                if let Some(eb) = else_body {
                    extract_upval_kind_map(eb, roles, kinds);
                }
            }
            _ => {}
        }
    }
}

fn extract_plus_const(expr: &Expr) -> Option<usize> {
    if let Expr::Index { key, .. } = expr.strip_parens() {
        if let Expr::BinOp {
            op: BinOp::Add,
            left,
            right,
        } = key.strip_parens()
        {
            if let Some(k) = right.as_i64() {
                return Some(k as usize);
            }
            if let Some(k) = left.as_i64() {
                return Some(k as usize);
            }
        }
    }
    None
}

fn cond_tests_ident(cond: &Expr, name: &str) -> bool {
    if let Expr::BinOp {
        op: BinOp::Eq,
        left,
        right,
    } = cond.strip_parens()
    {
        return (left.as_ident() == Some(name) && right.as_i64().is_some())
            || (right.as_ident() == Some(name) && left.as_i64().is_some());
    }
    false
}

fn classify_upval_kind_branches(
    stmt: &Stmt,
    kind_var: &str,
    slot_var: &str,
    roles: &VmFactoryRoles,
    kinds: &mut UpvalKindMap,
) {
    let Stmt::If {
        cond,
        then_body,
        elseifs,
        else_body,
    } = stmt
    else {
        return;
    };
    let get_k = |c: &Expr| -> Option<i64> {
        if let Expr::BinOp {
            op: BinOp::Eq,
            left,
            right,
        } = c.strip_parens()
        {
            if left.as_ident() == Some(kind_var) {
                return right.as_i64();
            }
            if right.as_ident() == Some(kind_var) {
                return left.as_i64();
            }
        }
        None
    };

    if let Some(k) = get_k(cond) {
        classify_single_upval_arm(k, then_body, slot_var, roles, kinds);
    }
    for (ec, eb) in elseifs {
        if let Some(k) = get_k(ec) {
            classify_single_upval_arm(k, eb, slot_var, roles, kinds);
        }
    }
    if let Some(eb) = else_body {
        for s in eb {
            classify_upval_kind_branches(s, kind_var, slot_var, roles, kinds);
        }
    }
}

fn classify_single_upval_arm(
    k: i64,
    body: &[Stmt],
    slot_var: &str,
    roles: &VmFactoryRoles,
    kinds: &mut UpvalKindMap,
) {
    // Arm shapes:
    // - OpenReg: builds 2-field table `{[storage]=R, [index]=slot}`
    // - VarargRange: builds 3-field table `{[len]=CP[sP+len_off], [storage]=R, [index]=slot}`
    // - CopyReg: single assign `K[i] = R[slot]`
    // - ParentUpval: single assign `K[i] = U[slot]`
    if body.len() == 1 {
        if let Stmt::Assign { values, .. } = &body[0] {
            if let Some(Expr::Index { base, key }) = values.first().map(|e| e.strip_parens()) {
                if key.as_ident() == Some(slot_var) {
                    match base.as_ident().and_then(|n| roles.var_roles.get(n)) {
                        Some(VmRole::RegFile) => kinds.kind_copy = k,
                        Some(VmRole::Upvals) => kinds.kind_parent = k,
                        _ => {}
                    }
                    return;
                }
            }
        }
    }
    // Check table literal field count (2 = OpenReg, 3 = VarargRange)
    if let Some(nf) = find_table_literal_field_count(body) {
        if nf == 2 {
            kinds.kind_open = k;
        } else if nf == 3 {
            kinds.kind_vararg = k;
        }
    }
}

fn find_table_literal_field_count(stmts: &[Stmt]) -> Option<usize> {
    for s in stmts {
        match s {
            Stmt::Assign { values, .. } | Stmt::Local { values, .. } => {
                for v in values {
                    if let Expr::Table(fields) = v.strip_parens() {
                        if fields.len() == 2 || fields.len() == 3 {
                            return Some(fields.len());
                        }
                    }
                }
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                if let Some(n) = find_table_literal_field_count(then_body) {
                    return Some(n);
                }
                if let Some(eb) = else_body {
                    if let Some(n) = find_table_literal_field_count(eb) {
                        return Some(n);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Doc-hidden test helper: run the DynamicOpUnpack recognizer on a statement-block snippet
/// with synthetic column/key/builtin roles:
///   `g`=IntCol(0), `y`=IntCol(1), `p`=ConstCol(0), `k`=Pc, `U`=KeyReg(0),
///   `d`=Bit32Bxor, `l`=Bit32Band, `n`=Bit32Rshift, `S`=Bit32Lshift.
#[doc(hidden)]
pub fn test_try_lift_dynamic_unpack_from_src(src: &str) -> Option<VmHandlerSemantics> {
    let chunk = crate::luau::parse(src.as_bytes()).expect("test dyn-unpack source must parse");
    let mut roles = crate::vm::roles::test_minimal_roles();
    roles.var_roles.insert("g".to_string(), VmRole::IntCol(0));
    roles.var_roles.insert("y".to_string(), VmRole::IntCol(1));
    roles.var_roles.insert("p".to_string(), VmRole::ConstCol(0));
    roles.var_roles.insert("k".to_string(), VmRole::Pc);
    roles.var_roles.insert("U".to_string(), VmRole::KeyReg(0));
    roles
        .var_roles
        .insert("d".to_string(), VmRole::Builtin(BuiltinId::Bit32Bxor));
    roles
        .var_roles
        .insert("l".to_string(), VmRole::Builtin(BuiltinId::Bit32Band));
    roles
        .var_roles
        .insert("n".to_string(), VmRole::Builtin(BuiltinId::Bit32Rshift));
    roles
        .var_roles
        .insert("S".to_string(), VmRole::Builtin(BuiltinId::Bit32Lshift));
    try_lift_dynamic_unpack(&chunk.stmts, &roles)
}

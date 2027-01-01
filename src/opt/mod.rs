pub mod dataflow;
pub mod typing;

use std::collections::{HashMap, HashSet};

use crate::deser::{BuiltinId, ProtoId};
use crate::fast_hash::{FxHashMap, FxHashSet};
use crate::ir::{
    BasicBlock, CallArgs, CallRets, ConstVal, IrBinOp, IrCond, IrFunc, IrOp, IrUnOp, IrVal,
    ReturnVals, Terminator, UpvalCaptureSpec,
};

pub use dataflow::{collect_mutated_upvals, optimize_func, optimize_func_with};
pub use typing::{infer_module_semantics, FuncSemInfo};

pub const MAX_REG_RANGE: u32 = 256;

pub fn for_each_op_written_reg(op: &IrOp, mut f: impl FnMut(u32)) {
    match op {
        IrOp::Move { dst, .. }
        | IrOp::LoadGlobal { dst, .. }
        | IrOp::GetTable { dst, .. }
        | IrOp::NewTable { dst }
        | IrOp::BinOp { dst, .. }
        | IrOp::UnOp { dst, .. }
        | IrOp::PackRange { dst, .. }
        | IrOp::PackSlice { dst, .. }
        | IrOp::GetUpval { dst, .. }
        | IrOp::GetUpvalTable { dst, .. }
        | IrOp::NewClosure { dst, .. }
        | IrOp::GetKey { dst, .. } => f(*dst),
        IrOp::BuiltinCall { dst: Some(d), .. } => f(*d),
        IrOp::MethodPrep { dst_base, .. } => {
            f(*dst_base);
            f(dst_base.saturating_add(1));
        }
        IrOp::Call { rets, .. } | IrOp::MethodCall { rets, .. } => match rets {
            CallRets::None => {}
            CallRets::Single(r) | CallRets::Pack(r) => f(*r),
            CallRets::Multi(rs) => {
                for &r in rs {
                    f(r);
                }
            }
            CallRets::Range { base, count } => {
                let c = (*count).min(MAX_REG_RANGE);
                for r in *base..base.saturating_add(c) {
                    f(r);
                }
            }
        },
        IrOp::VarargLoad {
            base_reg,
            count,
            pack_rest,
        } => {
            let c = (*count).min(MAX_REG_RANGE);
            for r in *base_reg..base_reg.saturating_add(c + u32::from(*pack_rest)) {
                f(r);
            }
        }
        _ => {}
    }
}

pub fn op_written_regs(op: &IrOp) -> Vec<u32> {
    match op {
        IrOp::Move { dst, .. }
        | IrOp::LoadGlobal { dst, .. }
        | IrOp::GetTable { dst, .. }
        | IrOp::NewTable { dst }
        | IrOp::BinOp { dst, .. }
        | IrOp::UnOp { dst, .. }
        | IrOp::PackRange { dst, .. }
        | IrOp::PackSlice { dst, .. }
        | IrOp::GetUpval { dst, .. }
        | IrOp::GetUpvalTable { dst, .. }
        | IrOp::NewClosure { dst, .. }
        | IrOp::GetKey { dst, .. } => vec![*dst],
        IrOp::BuiltinCall { dst: Some(d), .. } => vec![*d],
        IrOp::MethodPrep { dst_base, .. } => vec![*dst_base, dst_base.saturating_add(1)],
        IrOp::Call { rets, .. } | IrOp::MethodCall { rets, .. } => match rets {
            CallRets::None => Vec::new(),
            CallRets::Single(r) | CallRets::Pack(r) => vec![*r],
            CallRets::Multi(rs) => rs.clone(),
            CallRets::Range { base, count } => {
                let c = (*count).min(MAX_REG_RANGE);
                (*base..base.saturating_add(c)).collect()
            }
        },
        IrOp::VarargLoad {
            base_reg,
            count,
            pack_rest,
        } => {
            let c = (*count).min(MAX_REG_RANGE);
            (*base_reg..base_reg.saturating_add(c + u32::from(*pack_rest))).collect()
        }
        _ => Vec::new(),
    }
}

fn collect_val_reads(v: &IrVal, out: &mut HashSet<u32>, has_dyn: &mut bool) {
    match v {
        IrVal::Reg(r) => {
            out.insert(*r);
        }
        IrVal::DynReg(a, b) => {
            *has_dyn = true;
            collect_val_reads(a, out, has_dyn);
            collect_val_reads(b, out, has_dyn);
        }
        _ => {}
    }
}

fn collect_call_args_reads(args: &CallArgs, out: &mut HashSet<u32>, has_dyn: &mut bool) {
    match args {
        CallArgs::Fixed(vs) => {
            for v in vs {
                collect_val_reads(v, out, has_dyn);
            }
        }
        CallArgs::Range { base, count } => {
            let c = (*count).min(MAX_REG_RANGE);
            for r in *base..base.saturating_add(c) {
                out.insert(r);
            }
        }
        CallArgs::RangeWithPack { fixed, pack_reg } => {
            for v in fixed {
                collect_val_reads(v, out, has_dyn);
            }
            out.insert(*pack_reg);
        }
        CallArgs::RangeOpen {
            base,
            fixed_count,
            pack_reg,
        } => {
            let c = (*fixed_count).min(MAX_REG_RANGE);
            for r in *base..base.saturating_add(c) {
                out.insert(r);
            }
            out.insert(*pack_reg);
        }
    }
}

pub fn collect_op_read_regs(op: &IrOp, out: &mut HashSet<u32>, has_dyn: &mut bool) {
    match op {
        IrOp::Move { src, .. } => collect_val_reads(src, out, has_dyn),
        IrOp::MoveDyn {
            dst_base,
            dst_off,
            src,
        } => {
            *has_dyn = true;
            collect_val_reads(dst_base, out, has_dyn);
            collect_val_reads(dst_off, out, has_dyn);
            collect_val_reads(src, out, has_dyn);
        }
        IrOp::LoadGlobal { key, .. } => collect_val_reads(key, out, has_dyn),
        IrOp::SetGlobal { key, val } => {
            collect_val_reads(key, out, has_dyn);
            collect_val_reads(val, out, has_dyn);
        }
        IrOp::GetTable { tbl, key, .. } => {
            collect_val_reads(tbl, out, has_dyn);
            collect_val_reads(key, out, has_dyn);
        }
        IrOp::SetTable { tbl, key, val } => {
            collect_val_reads(tbl, out, has_dyn);
            collect_val_reads(key, out, has_dyn);
            collect_val_reads(val, out, has_dyn);
        }
        IrOp::SetList {
            tbl_reg,
            start_reg,
            count,
            vararg_reg,
            ..
        } => {
            out.insert(*tbl_reg);
            let c = (*count).min(MAX_REG_RANGE);
            for r in *start_reg..start_reg.saturating_add(c) {
                out.insert(r);
            }
            if let Some(vr) = vararg_reg {
                out.insert(*vr);
            }
        }
        IrOp::SetListFixed {
            tbl,
            elems,
            vararg_reg,
            ..
        } => {
            collect_val_reads(tbl, out, has_dyn);
            for e in elems {
                collect_val_reads(e, out, has_dyn);
            }
            if let Some(vr) = vararg_reg {
                out.insert(*vr);
            }
        }
        IrOp::BinOp { lhs, rhs, .. } => {
            collect_val_reads(lhs, out, has_dyn);
            collect_val_reads(rhs, out, has_dyn);
        }
        IrOp::UnOp { val, .. } => collect_val_reads(val, out, has_dyn),
        IrOp::BuiltinCall { args, .. } => {
            for a in args {
                collect_val_reads(a, out, has_dyn);
            }
        }
        IrOp::MethodPrep { obj, method, .. } => {
            collect_val_reads(obj, out, has_dyn);
            collect_val_reads(method, out, has_dyn);
        }
        IrOp::Call { func, args, .. } => {
            collect_val_reads(func, out, has_dyn);
            collect_call_args_reads(args, out, has_dyn);
        }
        IrOp::MethodCall { obj, args, .. } => {
            collect_val_reads(obj, out, has_dyn);
            collect_call_args_reads(args, out, has_dyn);
        }
        IrOp::PackRange {
            start_reg, end_reg, ..
        } => {
            if start_reg <= end_reg {
                let cap_end = (*end_reg).min(start_reg.saturating_add(MAX_REG_RANGE));
                for r in *start_reg..=cap_end {
                    out.insert(r);
                }
            }
        }
        IrOp::PackSlice { src_pack_reg, .. } => {
            out.insert(*src_pack_reg);
        }
        IrOp::SetUpval { val, .. } => collect_val_reads(val, out, has_dyn),
        IrOp::GetUpvalTable { key, .. } => collect_val_reads(key, out, has_dyn),
        IrOp::SetUpvalTable { key, val, .. } => {
            collect_val_reads(key, out, has_dyn);
            collect_val_reads(val, out, has_dyn);
        }
        IrOp::NewClosure { upvals, .. } => {
            for uv in upvals {
                match uv {
                    UpvalCaptureSpec::OpenReg(r) | UpvalCaptureSpec::CopyReg(r) => {
                        out.insert(*r);
                    }
                    UpvalCaptureSpec::VarargRange { reg, len } => {
                        let c = (*len).min(MAX_REG_RANGE);
                        for r in *reg..reg.saturating_add(c) {
                            out.insert(r);
                        }
                    }
                    UpvalCaptureSpec::ParentUpval(_) => {}
                }
            }
        }
        IrOp::ForNumPrep { base_reg } | IrOp::ForGenPrep { base_reg, .. } => {
            out.insert(*base_reg);
            out.insert(*base_reg + 1);
            out.insert(*base_reg + 2);
        }
        IrOp::SetKey { val, .. } => collect_val_reads(val, out, has_dyn),
        _ => {}
    }
}

pub fn collect_term_read_regs(term: &Terminator, out: &mut HashSet<u32>, has_dyn: &mut bool) {
    match term {
        Terminator::CondJump { cond, .. } => match cond {
            IrCond::Truthy(v) | IrCond::Falsy(v) => collect_val_reads(v, out, has_dyn),
            IrCond::Cmp { lhs, rhs, .. } => {
                collect_val_reads(lhs, out, has_dyn);
                collect_val_reads(rhs, out, has_dyn);
            }
        },
        Terminator::Return(rv) => match rv {
            ReturnVals::Empty => {}
            ReturnVals::Fixed(vs) => {
                for v in vs {
                    collect_val_reads(v, out, has_dyn);
                }
            }
            ReturnVals::Range { base, end } => {
                if base <= end {
                    let cap_end = (*end).min(base.saturating_add(MAX_REG_RANGE));
                    for r in *base..=cap_end {
                        out.insert(r);
                    }
                }
            }
            ReturnVals::Pack(r) => {
                out.insert(*r);
            }
            ReturnVals::FixedPlusPack { fixed, pack_reg } => {
                for v in fixed {
                    collect_val_reads(v, out, has_dyn);
                }
                out.insert(*pack_reg);
            }
        },
        Terminator::TailCall { func, args } => {
            collect_val_reads(func, out, has_dyn);
            collect_call_args_reads(args, out, has_dyn);
        }
        Terminator::IndirectJump { reg, .. } => {
            out.insert(*reg);
        }
        Terminator::ForGenStep { base_reg, .. } => {
            out.insert(*base_reg);
            out.insert(*base_reg + 1);
            out.insert(*base_reg + 2);
        }
        _ => {}
    }
}

// ============================================================================
// High-Level Structured Expression & Statement IR (for Structurer + Luau Codegen)
// ============================================================================

#[derive(Debug, Clone)]
pub enum OutCapture {
    Var(String),
    ParentUpval(u32),
    VarargRegs(Vec<String>),
}

#[derive(Debug, Clone)]
pub enum OutExpr {
    Nil,
    Bool(bool),
    Num(f64),
    Str(Vec<u8>),
    Roblox(crate::deser::RobloxConst),
    Builtin(BuiltinId),
    GlobalPath(Vec<String>),
    Var(String),
    Global(String),
    Upval(u32),
    Env,
    Vararg,
    FnRef(ProtoId, String),
    Closure {
        proto_id: ProtoId,
        fallback_name: String,
        captures: Vec<OutCapture>,
    },
    BinOp {
        op: IrBinOp,
        lhs: Box<OutExpr>,
        rhs: Box<OutExpr>,
    },
    UnOp {
        op: IrUnOp,
        val: Box<OutExpr>,
    },
    Index {
        base: Box<OutExpr>,
        key: Box<OutExpr>,
    },
    Call {
        func: Box<OutExpr>,
        args: Vec<OutExpr>,
    },
    MethodCall {
        obj: Box<OutExpr>,
        method: String,
        args: Vec<OutExpr>,
    },
    Table(Vec<(Option<OutExpr>, OutExpr)>),
    UnpackPack(Box<OutExpr>),
    UnpackSlice(Box<OutExpr>, u32),
}

#[derive(Debug, Clone)]
pub enum OutLhs {
    Var(String),
    Global(String),
    Upval(u32),
    Index(OutExpr, OutExpr),
}

#[derive(Debug, Clone)]
pub enum OutStmt {
    LocalDecl(Vec<String>),
    LocalAssign {
        names: Vec<String>,
        values: Vec<OutExpr>,
    },
    Assign {
        targets: Vec<OutLhs>,
        values: Vec<OutExpr>,
    },
    ExprCall(OutExpr),
    Return(Vec<OutExpr>),
    Break,
    Continue,
    Comment(String),
    If {
        cond: OutExpr,
        then_body: Vec<OutStmt>,
        elseifs: Vec<(OutExpr, Vec<OutStmt>)>,
        else_body: Vec<OutStmt>,
    },
    While {
        cond: OutExpr,
        body: Vec<OutStmt>,
    },
    Repeat {
        body: Vec<OutStmt>,
        cond: OutExpr,
    },
    ForNum {
        var: String,
        start: OutExpr,
        limit: OutExpr,
        step: OutExpr,
        body: Vec<OutStmt>,
    },
    ForGen {
        vars: Vec<String>,
        iters: Vec<OutExpr>,
        body: Vec<OutStmt>,
    },
    Irreducible {
        state_var: String,
        init_state: usize,
        cases: Vec<(usize, Vec<OutStmt>)>,
    },
}

/// Result of lowering a single basic block's ops plus its terminator expressions
/// (allowing single-use expressions at the tail of a block to inline directly into
/// `if <cond> then` and `return <expr>`!).
pub struct LoweredBlock {
    pub stmts: Vec<OutStmt>,
    pub for_num_prep: Option<(u32, OutExpr, OutExpr, OutExpr)>,
    pub for_gen_prep: Option<(u32, Vec<OutExpr>)>,
    pub term_cond: Option<OutExpr>,
    pub term_return: Option<Vec<OutExpr>>,
    pub term_tailcall: Option<OutExpr>,
}

/// Ordered pending expression map preserving exact evaluation order when flushed.
struct PendingMap {
    map: HashMap<u32, OutExpr>,
    order: Vec<u32>,
}

impl PendingMap {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: Vec::new(),
        }
    }

    fn insert(&mut self, reg: u32, expr: OutExpr) {
        if !self.map.contains_key(&reg) {
            self.order.push(reg);
        }
        self.map.insert(reg, expr);
    }

    fn remove(&mut self, reg: &u32) -> Option<OutExpr> {
        let v = self.map.remove(reg);
        if v.is_some() {
            self.order.retain(|r| r != reg);
        }
        v
    }

    fn drain_ordered(&mut self) -> Vec<(u32, OutExpr)> {
        let ord = std::mem::take(&mut self.order);
        let mut out = Vec::with_capacity(ord.len());
        for r in ord {
            if let Some(e) = self.map.remove(&r) {
                out.push((r, e));
            }
        }
        out
    }

    fn drain_matching<F: Fn(u32, &OutExpr) -> bool>(&mut self, pred: F) -> Vec<(u32, OutExpr)> {
        let mut keep_ord = Vec::with_capacity(self.order.len());
        let mut drained = Vec::new();
        for r in std::mem::take(&mut self.order) {
            if let Some(e) = self.map.get(&r) {
                if pred(r, e) {
                    if let Some(val) = self.map.remove(&r) {
                        drained.push((r, val));
                    }
                    continue;
                }
                keep_ord.push(r);
            }
        }
        self.order = keep_ord;
        drained
    }
}

/// Context-aware register naming (Roblox Full API Dump + dense sequential fallbacks) &
/// single-use expression / pack-call / terminator folding for an `IrFunc`.
pub struct FuncLowerState<'p> {
    pub reg_names: FxHashMap<u32, String>,
    pub used_names: FxHashSet<String>,
    pub reserved_names: &'p FxHashSet<&'p str>,
    pub declared_regs: FxHashSet<u32>,
    pub proto_names: &'p HashMap<ProtoId, String>,
    pub param_names: Vec<String>,
    pub param_base: u32,
    pub is_vararg: bool,
    pub next_anon_id: u32,
}

impl<'p> FuncLowerState<'p> {
    pub fn build(
        func: &IrFunc,
        proto_names: &'p HashMap<ProtoId, String>,
        reserved_names: &'p FxHashSet<&'p str>,
        sem_info: Option<&FuncSemInfo>,
    ) -> Self {
        let mut reg_names = FxHashMap::default();
        let mut used_names = FxHashSet::default();
        let mut declared_regs = FxHashSet::default();

        // Reserve parameter registers with resolved Roblox event names or `arg1..N`
        let param_base = find_param_base(func);
        let nparams = func.num_params.min(MAX_REG_RANGE) as usize;
        let mut param_names = Vec::with_capacity(nparams);
        for i in 0..nparams {
            let r = param_base.saturating_add(i as u32);
            let raw_name = sem_info
                .and_then(|si| si.param_names.get(i))
                .cloned()
                .unwrap_or_else(|| format!("arg{}", i + 1));
            let unique = make_unique_ident(&raw_name, &mut used_names, reserved_names);
            param_names.push(unique.clone());
            reg_names.insert(r, unique);
            declared_regs.insert(r);
        }

        // Pre-seed semantic register names from Roblox Full-API-Dump typing (in deterministic order)
        if let Some(si) = sem_info {
            let mut hint_regs: Vec<u32> = si.reg_hints.keys().copied().collect();
            hint_regs.sort_unstable();
            for r in hint_regs {
                if !reg_names.contains_key(&r) {
                    if let Some(hint) = si.reg_hints.get(&r) {
                        let unique = make_unique_ident(hint, &mut used_names, reserved_names);
                        reg_names.insert(r, unique);
                    }
                }
            }
        }

        Self {
            reg_names,
            used_names,
            reserved_names,
            declared_regs,
            proto_names,
            param_names,
            param_base,
            is_vararg: func.is_vararg,
            next_anon_id: 1,
        }
    }

    pub fn name_for_reg(&mut self, r: u32) -> String {
        if let Some(n) = self.reg_names.get(&r) {
            return n.clone();
        }
        loop {
            let cand = format!("v{}", self.next_anon_id);
            self.next_anon_id += 1;
            if !self.reserved_names.contains(cand.as_str()) && self.used_names.insert(cand.clone()) {
                self.reg_names.insert(r, cand.clone());
                return cand;
            }
        }
    }

    /// Lower a single basic block's ops AND terminator expressions with single-use folding,
    /// pure Roblox constructor inlining, `CallRets::Pack` argument/table/return inlining,
    /// `MethodPrep` + `Call` fallback fusion, and `NewTable` + `SetTable`/`SetList` literal fusion!
    pub fn lower_block_ops(
        &mut self,
        bb: &BasicBlock,
        global_use_counts: &HashMap<u32, usize>,
    ) -> LoweredBlock {
        // Count intra-block uses of each register
        let mut local_uses: HashMap<u32, usize> = HashMap::new();
        let mut dummy_dyn = false;
        for (_, op) in &bb.ops {
            let mut s = HashSet::new();
            collect_op_read_regs(op, &mut s, &mut dummy_dyn);
            for r in s {
                *local_uses.entry(r).or_insert(0) += 1;
            }
        }
        {
            let mut s = HashSet::new();
            collect_term_read_regs(&bb.term, &mut s, &mut dummy_dyn);
            for r in s {
                *local_uses.entry(r).or_insert(0) += 1;
            }
        }

        let mut stmts: Vec<OutStmt> = Vec::new();
        let mut pending = PendingMap::new();
        // Single-use `CallRets::Pack(p)` calls awaiting direct inlining into a trailing call/table/return!
        let mut pending_packs = PendingMap::new();
        let mut pending_method: HashMap<u32, (OutExpr, String)> = HashMap::new();
        let mut for_num_prep: Option<(u32, OutExpr, OutExpr, OutExpr)> = None;
        let mut for_gen_prep: Option<(u32, Vec<OutExpr>)> = None;

        let ops = &bb.ops;
        let mut idx = 0usize;

        while idx < ops.len() {
            let (_, op) = &ops[idx];

            // Flush any `pending_method` entry before an op that reads/writes its method/self slots
            // or overwrites any register referenced inside its receiver expression!
            if !pending_method.is_empty() {
                let keep_for_call = match op {
                    IrOp::Call {
                        func: IrVal::Reg(freg),
                        ..
                    } if pending_method.contains_key(freg) => Some(*freg),
                    _ => None,
                };
                let mut r_reads = HashSet::new();
                let mut dummy_d = false;
                collect_op_read_regs(op, &mut r_reads, &mut dummy_d);
                let w_regs = op_written_regs(op);
                let flush_keys: Vec<u32> = pending_method
                    .iter()
                    .filter_map(|(&db, (obj_e, _))| {
                        if Some(db) == keep_for_call {
                            return None;
                        }
                        let touches_slot = r_reads.contains(&db)
                            || r_reads.contains(&(db + 1))
                            || w_regs.contains(&db)
                            || w_regs.contains(&(db + 1))
                            || w_regs.iter().any(|wr| {
                                self.reg_names
                                    .get(wr)
                                    .map_or(false, |wn| out_expr_uses_var(obj_e, wn))
                            });
                        if touches_slot
                            || matches!(
                                op,
                                IrOp::SetTable { .. }
                                    | IrOp::SetGlobal { .. }
                                    | IrOp::SetUpval { .. }
                                    | IrOp::SetUpvalTable { .. }
                                    | IrOp::Call { .. }
                                    | IrOp::MethodCall { .. }
                            )
                        {
                            Some(db)
                        } else {
                            None
                        }
                    })
                    .collect();
                for db in flush_keys {
                    if let Some((obj_e, mname)) = pending_method.remove(&db) {
                        flush_all(&mut pending, &mut pending_packs, &mut stmts, self);
                        let f_name = self.name_for_reg(db);
                        let s_name = self.name_for_reg(db + 1);
                        self.declared_regs.insert(db);
                        self.declared_regs.insert(db + 1);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(s_name)],
                            values: vec![obj_e.clone()],
                        });
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(f_name)],
                            values: vec![OutExpr::Index {
                                base: Box::new(obj_e),
                                key: Box::new(OutExpr::Str(mname.into_bytes())),
                            }],
                        });
                    }
                }
            }

            let can_inline = |dst: u32, expr: &OutExpr| -> bool {
                let g = global_use_counts.get(&dst).copied().unwrap_or(0);
                let l = local_uses.get(&dst).copied().unwrap_or(0);
                g == 1 && l == 1 && expr_complexity(expr) <= 28
            };

            match op {
                IrOp::VarargLoad {
                    base_reg,
                    count,
                    pack_rest,
                } => {
                    if bb.id == 0 && *base_reg == self.param_base && !*pack_rest && *count > 0 {
                        // Already represented by function signature `function(arg1, ...)`
                    } else if *pack_rest {
                        let pack_r = *base_reg + *count;
                        if global_use_counts.get(&pack_r).copied().unwrap_or(0) == 0 {
                            idx += 1;
                            continue;
                        }
                        flush_packs_all(&mut pending_packs, &mut stmts, self);
                        let pname = self.name_for_reg(pack_r);
                        self.declared_regs.insert(pack_r);
                        let args_expr = if self.is_vararg {
                            if *count == 0 {
                                OutExpr::Call {
                                    func: Box::new(OutExpr::Builtin(BuiltinId::TablePack)),
                                    args: vec![OutExpr::Vararg],
                                }
                            } else {
                                OutExpr::Call {
                                    func: Box::new(OutExpr::Builtin(BuiltinId::TablePack)),
                                    args: vec![OutExpr::Call {
                                        func: Box::new(OutExpr::Builtin(BuiltinId::Select)),
                                        args: vec![
                                            OutExpr::Num((*count + 1) as f64),
                                            OutExpr::Vararg,
                                        ],
                                    }],
                                }
                            }
                        } else {
                            OutExpr::Table(Vec::new())
                        };
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(pname)],
                            values: vec![args_expr],
                        });
                    }
                }
                IrOp::Move { dst, src } => {
                    let rhs = self.lower_ir_val(src, &mut pending);
                    if can_inline(*dst, &rhs) && is_pure_inlineable(&rhs) {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        pending.insert(*dst, rhs);
                    } else {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        let name = self.name_for_reg(*dst);
                        self.declared_regs.insert(*dst);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(name)],
                            values: vec![rhs],
                        });
                    }
                }
                IrOp::MoveDyn {
                    dst_base,
                    dst_off,
                    src,
                } => {
                    flush_all(&mut pending, &mut pending_packs, &mut stmts, self);
                    let b = self.lower_ir_val(dst_base, &mut pending);
                    let o = self.lower_ir_val(dst_off, &mut pending);
                    let s = self.lower_ir_val(src, &mut pending);
                    stmts.push(OutStmt::Assign {
                        targets: vec![OutLhs::Index(
                            OutExpr::Var("_regs".into()),
                            OutExpr::BinOp {
                                op: IrBinOp::Add,
                                lhs: Box::new(b),
                                rhs: Box::new(o),
                            },
                        )],
                        values: vec![s],
                    });
                }
                IrOp::LoadGlobal { dst, key } => {
                    let k = self.lower_ir_val(key, &mut pending);
                    let expr = match k {
                        OutExpr::Str(ref bs) if is_valid_luau_ident_bytes(bs) => {
                            OutExpr::Global(String::from_utf8_lossy(bs).into_owned())
                        }
                        other => OutExpr::Index {
                            base: Box::new(OutExpr::Env),
                            key: Box::new(other),
                        },
                    };
                    if can_inline(*dst, &expr) {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        pending.insert(*dst, expr);
                    } else {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        let name = self.name_for_reg(*dst);
                        self.declared_regs.insert(*dst);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(name)],
                            values: vec![expr],
                        });
                    }
                }
                IrOp::SetGlobal { key, val } => {
                    let k = self.lower_ir_val(key, &mut pending);
                    let v = self.lower_ir_val(val, &mut pending);
                    flush_all(&mut pending, &mut pending_packs, &mut stmts, self);
                    let lhs = match k {
                        OutExpr::Str(ref bs) if is_valid_luau_ident_bytes(bs) => {
                            OutLhs::Global(String::from_utf8_lossy(bs).into_owned())
                        }
                        other => OutLhs::Index(OutExpr::Env, other),
                    };
                    stmts.push(OutStmt::Assign {
                        targets: vec![lhs],
                        values: vec![v],
                    });
                }
                IrOp::GetTable { dst, tbl, key } => {
                    let t = self.lower_ir_val(tbl, &mut pending);
                    let k = self.lower_ir_val(key, &mut pending);
                    let expr = OutExpr::Index {
                        base: Box::new(t),
                        key: Box::new(k),
                    };
                    if can_inline(*dst, &expr) {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        pending.insert(*dst, expr);
                    } else {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        let name = self.name_for_reg(*dst);
                        self.declared_regs.insert(*dst);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(name)],
                            values: vec![expr],
                        });
                    }
                }
                IrOp::SetTable { tbl, key, val } => {
                    let t = self.lower_ir_val(tbl, &mut pending);
                    let k = self.lower_ir_val(key, &mut pending);
                    let v = self.lower_ir_val(val, &mut pending);
                    // Only flush pending exprs that might read mutated tables or have calls
                    flush_pending_on_table_write(&mut pending, &mut pending_packs, &mut stmts, self);
                    stmts.push(OutStmt::Assign {
                        targets: vec![OutLhs::Index(t, k)],
                        values: vec![v],
                    });
                }
                IrOp::NewTable { dst } => {
                    // Fuse consecutive `SetTable { tbl: Reg(dst), key, val }` into a table literal!
                    let mut fields: Vec<(Option<OutExpr>, OutExpr)> = Vec::new();
                    let mut next_arr = 1i64;
                    let mut j = idx + 1;
                    while j < ops.len() {
                        if let IrOp::SetTable {
                            tbl: IrVal::Reg(tr),
                            key,
                            val,
                        } = &ops[j].1
                        {
                            if *tr == *dst && !val_uses_reg(key, *dst) && !val_uses_reg(val, *dst) {
                                let ke = self.lower_ir_val(key, &mut pending);
                                let ve = self.lower_ir_val(val, &mut pending);
                                if let OutExpr::Num(n) = ke {
                                    if n == next_arr as f64 {
                                        fields.push((None, ve));
                                        next_arr += 1;
                                        j += 1;
                                        continue;
                                    }
                                }
                                fields.push((Some(ke), ve));
                                j += 1;
                                continue;
                            }
                        }
                        break;
                    }
                    idx = j - 1;
                    let expr = OutExpr::Table(fields);
                    if can_inline(*dst, &expr) {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        pending.insert(*dst, expr);
                    } else {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        let name = self.name_for_reg(*dst);
                        self.declared_regs.insert(*dst);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(name)],
                            values: vec![expr],
                        });
                    }
                }
                IrOp::SetListFixed {
                    tbl,
                    offset,
                    elems,
                    vararg_reg,
                } => {
                    let elem_exprs: Vec<OutExpr> = elems
                        .iter()
                        .map(|e| self.lower_ir_val(e, &mut pending))
                        .collect();
                    let inlined_tail_call = vararg_reg.and_then(|vr| pending_packs.remove(&vr));

                    // Case 1: `tbl` is still an empty `OutExpr::Table([])` inside `pending` and `offset == 0`!
                    if *offset == 0
                        && (vararg_reg.is_none() || inlined_tail_call.is_some())
                    {
                        if let IrVal::Reg(tr) = tbl {
                            let is_pending_empty_tbl = matches!(
                                pending.map.get(tr),
                                Some(OutExpr::Table(fs)) if fs.is_empty()
                            );
                            if is_pending_empty_tbl {
                                let mut fields: Vec<(Option<OutExpr>, OutExpr)> =
                                    elem_exprs.into_iter().map(|e| (None, e)).collect();
                                if let Some(tc) = inlined_tail_call {
                                    fields.push((None, tc));
                                }
                                pending.insert(*tr, OutExpr::Table(fields));
                                idx += 1;
                                continue;
                            }
                        }
                    }

                    // Case 2: Previous stmt is `t = {}` and `offset == 0` -> fuse straight into `t = { ... }`!
                    let t_expr = self.lower_ir_val(tbl, &mut pending);
                    flush_all(&mut pending, &mut pending_packs, &mut stmts, self);

                    let tname_opt = if let OutExpr::Var(ref n) = t_expr {
                        Some(n.clone())
                    } else {
                        None
                    };
                    let fused_into_prev = *offset == 0
                        && tname_opt.as_deref().map_or(false, |tn| {
                            matches!(
                                stmts.last(),
                                Some(OutStmt::Assign { targets, values })
                                if targets.len() == 1
                                    && matches!(&targets[0], OutLhs::Var(vn) if vn == tn)
                                    && values.len() == 1
                                    && matches!(&values[0], OutExpr::Table(fs) if fs.is_empty())
                            )
                        })
                        && (vararg_reg.is_none() || inlined_tail_call.is_some());

                    if fused_into_prev {
                        let mut fields: Vec<(Option<OutExpr>, OutExpr)> =
                            elem_exprs.into_iter().map(|e| (None, e)).collect();
                        if let Some(tc) = inlined_tail_call {
                            fields.push((None, tc));
                        }
                        if let Some(OutStmt::Assign { values, .. }) = stmts.last_mut() {
                            values[0] = OutExpr::Table(fields);
                        }
                    } else {
                        let safe_count = elem_exprs.len() as u32;
                        for (k, ve) in elem_exprs.into_iter().enumerate() {
                            stmts.push(OutStmt::Assign {
                                targets: vec![OutLhs::Index(
                                    t_expr.clone(),
                                    OutExpr::Num(
                                        (offset.saturating_add(k as u32).saturating_add(1)) as f64,
                                    ),
                                )],
                                values: vec![ve],
                            });
                        }
                        if let Some(tc) = inlined_tail_call {
                            let vr = vararg_reg.unwrap();
                            let vname = self.name_for_reg(vr);
                            self.declared_regs.insert(vr);
                            stmts.push(OutStmt::Assign {
                                targets: vec![OutLhs::Var(vname.clone())],
                                values: vec![OutExpr::Call {
                                    func: Box::new(OutExpr::Builtin(BuiltinId::TablePack)),
                                    args: vec![tc],
                                }],
                            });
                            let vexpr = OutExpr::Var(vname);
                            stmts.push(OutStmt::ExprCall(OutExpr::Call {
                                func: Box::new(OutExpr::Builtin(BuiltinId::TableMove)),
                                args: vec![
                                    vexpr.clone(),
                                    OutExpr::Num(1.0),
                                    OutExpr::Index {
                                        base: Box::new(vexpr),
                                        key: Box::new(OutExpr::Str(b"n".to_vec())),
                                    },
                                    OutExpr::Num(
                                        (offset.saturating_add(safe_count).saturating_add(1)) as f64,
                                    ),
                                    t_expr,
                                ],
                            }));
                        } else if let Some(vr) = vararg_reg {
                            let vexpr = OutExpr::Var(self.name_for_reg(*vr));
                            stmts.push(OutStmt::ExprCall(OutExpr::Call {
                                func: Box::new(OutExpr::Builtin(BuiltinId::TableMove)),
                                args: vec![
                                    vexpr.clone(),
                                    OutExpr::Num(1.0),
                                    OutExpr::Index {
                                        base: Box::new(vexpr),
                                        key: Box::new(OutExpr::Str(b"n".to_vec())),
                                    },
                                    OutExpr::Num(
                                        (offset.saturating_add(safe_count).saturating_add(1)) as f64,
                                    ),
                                    t_expr,
                                ],
                            }));
                        }
                    }
                }
                IrOp::SetList {
                    tbl_reg,
                    start_reg,
                    count,
                    offset,
                    vararg_reg,
                } => {
                    let safe_count = (*count).min(MAX_REG_RANGE);
                    // Grab inline elements before flushing
                    let elem_exprs: Vec<OutExpr> = (0..safe_count)
                        .map(|k| {
                            let r = start_reg.saturating_add(k);
                            pending
                                .remove(&r)
                                .unwrap_or_else(|| OutExpr::Var(self.name_for_reg(r)))
                        })
                        .collect();
                    let inlined_tail_call = vararg_reg.and_then(|vr| pending_packs.remove(&vr));
                    flush_all(&mut pending, &mut pending_packs, &mut stmts, self);

                    let tname_str = self.name_for_reg(*tbl_reg);
                    // Check if previous stmt was `t = {}` and `offset == 0` -> fuse into `{ e1, e2, ..., tail_call }`!
                    let fused_into_prev = *offset == 0
                        && matches!(
                            stmts.last(),
                            Some(OutStmt::Assign { targets, values })
                            if targets.len() == 1
                                && matches!(&targets[0], OutLhs::Var(vn) if vn == &tname_str)
                                && values.len() == 1
                                && matches!(&values[0], OutExpr::Table(fs) if fs.is_empty())
                        )
                        && (vararg_reg.is_none() || inlined_tail_call.is_some());

                    if fused_into_prev {
                        let mut fields: Vec<(Option<OutExpr>, OutExpr)> =
                            elem_exprs.into_iter().map(|e| (None, e)).collect();
                        if let Some(tc) = inlined_tail_call {
                            fields.push((None, tc));
                        }
                        if let Some(OutStmt::Assign { values, .. }) = stmts.last_mut() {
                            values[0] = OutExpr::Table(fields);
                        }
                    } else {
                        let tname = OutExpr::Var(tname_str);
                        for (k, ve) in elem_exprs.into_iter().enumerate() {
                            stmts.push(OutStmt::Assign {
                                targets: vec![OutLhs::Index(
                                    tname.clone(),
                                    OutExpr::Num(
                                        (offset.saturating_add(k as u32).saturating_add(1)) as f64,
                                    ),
                                )],
                                values: vec![ve],
                            });
                        }
                        if let Some(tc) = inlined_tail_call {
                            let pack_expr = OutExpr::Call {
                                func: Box::new(OutExpr::Builtin(BuiltinId::TablePack)),
                                args: vec![tc],
                            };
                            let vr = vararg_reg.unwrap();
                            let vname = self.name_for_reg(vr);
                            self.declared_regs.insert(vr);
                            stmts.push(OutStmt::Assign {
                                targets: vec![OutLhs::Var(vname.clone())],
                                values: vec![pack_expr],
                            });
                            let vexpr = OutExpr::Var(vname);
                            stmts.push(OutStmt::ExprCall(OutExpr::Call {
                                func: Box::new(OutExpr::Builtin(BuiltinId::TableMove)),
                                args: vec![
                                    vexpr.clone(),
                                    OutExpr::Num(1.0),
                                    OutExpr::Index {
                                        base: Box::new(vexpr),
                                        key: Box::new(OutExpr::Str(b"n".to_vec())),
                                    },
                                    OutExpr::Num(
                                        (offset.saturating_add(safe_count).saturating_add(1)) as f64,
                                    ),
                                    tname,
                                ],
                            }));
                        } else if let Some(vr) = vararg_reg {
                            let vexpr = OutExpr::Var(self.name_for_reg(*vr));
                            stmts.push(OutStmt::ExprCall(OutExpr::Call {
                                func: Box::new(OutExpr::Builtin(BuiltinId::TableMove)),
                                args: vec![
                                    vexpr.clone(),
                                    OutExpr::Num(1.0),
                                    OutExpr::Index {
                                        base: Box::new(vexpr),
                                        key: Box::new(OutExpr::Str(b"n".to_vec())),
                                    },
                                    OutExpr::Num(
                                        (offset.saturating_add(safe_count).saturating_add(1)) as f64,
                                    ),
                                    tname,
                                ],
                            }));
                        }
                    }
                }
                IrOp::BinOp {
                    dst,
                    op: bop,
                    lhs,
                    rhs,
                } => {
                    let l = self.lower_ir_val(lhs, &mut pending);
                    let r = self.lower_ir_val(rhs, &mut pending);
                    let expr = OutExpr::BinOp {
                        op: *bop,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    };
                    if can_inline(*dst, &expr) {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        pending.insert(*dst, expr);
                    } else {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        let name = self.name_for_reg(*dst);
                        self.declared_regs.insert(*dst);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(name)],
                            values: vec![expr],
                        });
                    }
                }
                IrOp::UnOp { dst, op: uop, val } => {
                    let v = self.lower_ir_val(val, &mut pending);
                    let expr = OutExpr::UnOp {
                        op: *uop,
                        val: Box::new(v),
                    };
                    if can_inline(*dst, &expr) {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        pending.insert(*dst, expr);
                    } else {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        let name = self.name_for_reg(*dst);
                        self.declared_regs.insert(*dst);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(name)],
                            values: vec![expr],
                        });
                    }
                }
                IrOp::BuiltinCall { dst, builtin, args } => {
                    let aexprs: Vec<OutExpr> = args
                        .iter()
                        .map(|a| self.lower_ir_val(a, &mut pending))
                        .collect();
                    let call_expr = OutExpr::Call {
                        func: Box::new(OutExpr::Builtin(*builtin)),
                        args: aexprs,
                    };
                    let is_pure = dataflow::is_pure_builtin(*builtin)
                        && !matches!(builtin, BuiltinId::TableCreate);
                    if let Some(d) = dst {
                        if is_pure && can_inline(*d, &call_expr) {
                            flush_pending_using(
                                *d,
                                &mut pending,
                                &mut pending_packs,
                                &mut stmts,
                                self,
                            );
                            pending.insert(*d, call_expr);
                        } else {
                            if !is_pure {
                                flush_all(&mut pending, &mut pending_packs, &mut stmts, self);
                            } else {
                                flush_pending_using(
                                    *d,
                                    &mut pending,
                                    &mut pending_packs,
                                    &mut stmts,
                                    self,
                                );
                            }
                            let name = self.name_for_reg(*d);
                            self.declared_regs.insert(*d);
                            stmts.push(OutStmt::Assign {
                                targets: vec![OutLhs::Var(name)],
                                values: vec![call_expr],
                            });
                        }
                    } else {
                        flush_all(&mut pending, &mut pending_packs, &mut stmts, self);
                        stmts.push(OutStmt::ExprCall(call_expr));
                    }
                }
                IrOp::MethodPrep {
                    dst_base,
                    obj,
                    method,
                } => {
                    let obj_e = self.lower_ir_val(obj, &mut pending);
                    let meth_e = self.lower_ir_val(method, &mut pending);
                    if let OutExpr::Str(ref bs) = meth_e {
                        if is_valid_luau_ident_bytes(bs) {
                            let mname = String::from_utf8_lossy(bs).into_owned();
                            pending_method.insert(*dst_base, (obj_e, mname));
                            idx += 1;
                            continue;
                        }
                    }
                    flush_all(&mut pending, &mut pending_packs, &mut stmts, self);
                    let f_name = self.name_for_reg(*dst_base);
                    let s_name = self.name_for_reg(*dst_base + 1);
                    self.declared_regs.insert(*dst_base);
                    self.declared_regs.insert(*dst_base + 1);
                    stmts.push(OutStmt::Assign {
                        targets: vec![OutLhs::Var(s_name)],
                        values: vec![obj_e.clone()],
                    });
                    stmts.push(OutStmt::Assign {
                        targets: vec![OutLhs::Var(f_name)],
                        values: vec![OutExpr::Index {
                            base: Box::new(obj_e),
                            key: Box::new(meth_e),
                        }],
                    });
                }
                IrOp::MethodCall {
                    obj,
                    method,
                    args,
                    rets,
                } => {
                    let obj_e = self.lower_ir_val(obj, &mut pending);
                    let a = self.lower_call_args(args, &mut pending, &mut pending_packs);
                    let call_expr = OutExpr::MethodCall {
                        obj: Box::new(obj_e),
                        method: method.clone(),
                        args: a,
                    };
                    self.emit_call_result(
                        call_expr,
                        rets,
                        false,
                        global_use_counts,
                        &local_uses,
                        &mut pending,
                        &mut pending_packs,
                        &mut stmts,
                    );
                }
                IrOp::Call { func, args, rets } => {
                    let call_expr = if let IrVal::Reg(freg) = func {
                        if let Some((obj_e, mname)) = pending_method.remove(freg) {
                            let raw_args =
                                self.lower_call_args(args, &mut pending, &mut pending_packs);
                            let method_args = if !raw_args.is_empty() {
                                raw_args[1..].to_vec()
                            } else {
                                Vec::new()
                            };
                            OutExpr::MethodCall {
                                obj: Box::new(obj_e),
                                method: mname,
                                args: method_args,
                            }
                        } else {
                            let f = self.lower_ir_val(func, &mut pending);
                            let a = self.lower_call_args(args, &mut pending, &mut pending_packs);
                            OutExpr::Call {
                                func: Box::new(f),
                                args: a,
                            }
                        }
                    } else {
                        let f = self.lower_ir_val(func, &mut pending);
                        let a = self.lower_call_args(args, &mut pending, &mut pending_packs);
                        OutExpr::Call {
                            func: Box::new(f),
                            args: a,
                        }
                    };
                    let is_pure_ctor = is_pure_call_expr(&call_expr);
                    self.emit_call_result(
                        call_expr,
                        rets,
                        is_pure_ctor,
                        global_use_counts,
                        &local_uses,
                        &mut pending,
                        &mut pending_packs,
                        &mut stmts,
                    );
                }
                IrOp::PackRange {
                    dst,
                    start_reg,
                    end_reg,
                } => {
                    flush_all(&mut pending, &mut pending_packs, &mut stmts, self);
                    let mut elems = Vec::new();
                    if start_reg <= end_reg {
                        let cap_end = (*end_reg).min(start_reg.saturating_add(MAX_REG_RANGE));
                        for r in *start_reg..=cap_end {
                            elems.push(OutExpr::Var(self.name_for_reg(r)));
                        }
                    }
                    let name = self.name_for_reg(*dst);
                    self.declared_regs.insert(*dst);
                    stmts.push(OutStmt::Assign {
                        targets: vec![OutLhs::Var(name)],
                        values: vec![OutExpr::Call {
                            func: Box::new(OutExpr::Builtin(BuiltinId::TablePack)),
                            args: elems,
                        }],
                    });
                }
                IrOp::PackSlice {
                    dst,
                    src_pack_reg,
                    start_idx,
                } => {
                    flush_all(&mut pending, &mut pending_packs, &mut stmts, self);
                    let src = OutExpr::Var(self.name_for_reg(*src_pack_reg));
                    let name = self.name_for_reg(*dst);
                    self.declared_regs.insert(*dst);
                    stmts.push(OutStmt::Assign {
                        targets: vec![OutLhs::Var(name)],
                        values: vec![OutExpr::Call {
                            func: Box::new(OutExpr::Builtin(BuiltinId::TablePack)),
                            args: vec![OutExpr::UnpackSlice(Box::new(src), *start_idx)],
                        }],
                    });
                }
                IrOp::GetUpval { dst, idx: uv, .. } => {
                    let expr = OutExpr::Upval(*uv);
                    if can_inline(*dst, &expr) {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        pending.insert(*dst, expr);
                    } else {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        let name = self.name_for_reg(*dst);
                        self.declared_regs.insert(*dst);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(name)],
                            values: vec![expr],
                        });
                    }
                }
                IrOp::SetUpval { idx: uv, val, .. } => {
                    let v = self.lower_ir_val(val, &mut pending);
                    flush_pending_using_upval(*uv, &mut pending, &mut pending_packs, &mut stmts, self);
                    stmts.push(OutStmt::Assign {
                        targets: vec![OutLhs::Upval(*uv)],
                        values: vec![v],
                    });
                }
                IrOp::GetUpvalTable {
                    dst, idx: uv, key, ..
                } => {
                    let k = self.lower_ir_val(key, &mut pending);
                    let expr = OutExpr::Index {
                        base: Box::new(OutExpr::Upval(*uv)),
                        key: Box::new(k),
                    };
                    if can_inline(*dst, &expr) {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        pending.insert(*dst, expr);
                    } else {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        let name = self.name_for_reg(*dst);
                        self.declared_regs.insert(*dst);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(name)],
                            values: vec![expr],
                        });
                    }
                }
                IrOp::SetUpvalTable {
                    idx: uv, key, val, ..
                } => {
                    let k = self.lower_ir_val(key, &mut pending);
                    let v = self.lower_ir_val(val, &mut pending);
                    flush_pending_on_table_write(&mut pending, &mut pending_packs, &mut stmts, self);
                    stmts.push(OutStmt::Assign {
                        targets: vec![OutLhs::Index(OutExpr::Upval(*uv), k)],
                        values: vec![v],
                    });
                }
                IrOp::NewClosure {
                    dst,
                    proto_id,
                    upvals,
                } => {
                    let fname = self
                        .proto_names
                        .get(proto_id)
                        .cloned()
                        .unwrap_or_else(|| format!("fn_{}", proto_id));
                    let expr = if upvals.is_empty() {
                        OutExpr::FnRef(*proto_id, fname)
                    } else {
                        // Materialize any pending expressions first so every captured parent local
                        // is declared and assigned before the nested closure captures it!
                        flush_all(&mut pending, &mut pending_packs, &mut stmts, self);
                        let mut captures = Vec::with_capacity(upvals.len());
                        for uv in upvals {
                            match uv {
                                UpvalCaptureSpec::OpenReg(r) | UpvalCaptureSpec::CopyReg(r) => {
                                    let vname = self.name_for_reg(*r);
                                    self.declared_regs.insert(*r);
                                    captures.push(OutCapture::Var(vname));
                                }
                                UpvalCaptureSpec::ParentUpval(pu) => {
                                    captures.push(OutCapture::ParentUpval(*pu));
                                }
                                UpvalCaptureSpec::VarargRange { reg, len } => {
                                    let c = (*len).min(MAX_REG_RANGE);
                                    let mut names = Vec::with_capacity(c as usize);
                                    for k in 0..c {
                                        let r = reg.saturating_add(k);
                                        let vname = self.name_for_reg(r);
                                        self.declared_regs.insert(r);
                                        names.push(vname);
                                    }
                                    captures.push(OutCapture::VarargRegs(names));
                                }
                            }
                        }
                        OutExpr::Closure {
                            proto_id: *proto_id,
                            fallback_name: fname,
                            captures,
                        }
                    };
                    if can_inline(*dst, &expr) {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        pending.insert(*dst, expr);
                    } else {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        let name = self.name_for_reg(*dst);
                        self.declared_regs.insert(*dst);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(name)],
                            values: vec![expr],
                        });
                    }
                }
                IrOp::ForNumPrep { base_reg } => {
                    let start = self.lower_ir_val(&IrVal::Reg(*base_reg), &mut pending);
                    let limit = self.lower_ir_val(&IrVal::Reg(*base_reg + 1), &mut pending);
                    let step = self.lower_ir_val(&IrVal::Reg(*base_reg + 2), &mut pending);
                    for_num_prep = Some((*base_reg, start, limit, step));
                }
                IrOp::ForGenPrep { base_reg, .. } => {
                    let iter = self.lower_ir_val(&IrVal::Reg(*base_reg), &mut pending);
                    let state = self.lower_ir_val(&IrVal::Reg(*base_reg + 1), &mut pending);
                    let ctrl = self.lower_ir_val(&IrVal::Reg(*base_reg + 2), &mut pending);
                    for_gen_prep = Some((*base_reg, vec![iter, state, ctrl]));
                }
                IrOp::GetKey { dst, key_idx } => {
                    let expr = OutExpr::Var(format!("_key{}", key_idx));
                    if can_inline(*dst, &expr) {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        pending.insert(*dst, expr);
                    } else {
                        flush_pending_using(*dst, &mut pending, &mut pending_packs, &mut stmts, self);
                        let name = self.name_for_reg(*dst);
                        self.declared_regs.insert(*dst);
                        stmts.push(OutStmt::Assign {
                            targets: vec![OutLhs::Var(name)],
                            values: vec![expr],
                        });
                    }
                }
                IrOp::Unlifted {
                    disp,
                    opcode,
                    pc,
                    note,
                } => {
                    stmts.push(OutStmt::Comment(format!(
                        "unlifted VM op: disp={} op={} pc={} ({})",
                        disp, opcode, pc, note
                    )));
                }
                _ => {}
            }

            idx += 1;
        }

        // Lower terminator expressions directly consuming any matching single-use `pending` / `pending_packs`
        // AND fuse `MethodPrep` into `Terminator::TailCall` before flushing leftover method preps!
        let mut term_cond = None;
        let mut term_return = None;
        let mut term_tailcall = None;

        if let Terminator::TailCall { func, args } = &bb.term {
            let tc = if let IrVal::Reg(freg) = func {
                if let Some((obj_e, mname)) = pending_method.remove(freg) {
                    let raw_args = self.lower_call_args(args, &mut pending, &mut pending_packs);
                    let method_args = if !raw_args.is_empty() {
                        raw_args[1..].to_vec()
                    } else {
                        Vec::new()
                    };
                    OutExpr::MethodCall {
                        obj: Box::new(obj_e),
                        method: mname,
                        args: method_args,
                    }
                } else {
                    let f = self.lower_ir_val(func, &mut pending);
                    let a = self.lower_call_args(args, &mut pending, &mut pending_packs);
                    OutExpr::Call {
                        func: Box::new(f),
                        args: a,
                    }
                }
            } else {
                let f = self.lower_ir_val(func, &mut pending);
                let a = self.lower_call_args(args, &mut pending, &mut pending_packs);
                OutExpr::Call {
                    func: Box::new(f),
                    args: a,
                }
            };
            term_tailcall = Some(tc);
        }

        // Flush any remaining pending method preps that weren't consumed in-block
        for (dst_base, (obj_e, mname)) in pending_method {
            let f_name = self.name_for_reg(dst_base);
            let s_name = self.name_for_reg(dst_base + 1);
            self.declared_regs.insert(dst_base);
            self.declared_regs.insert(dst_base + 1);
            stmts.push(OutStmt::Assign {
                targets: vec![OutLhs::Var(s_name)],
                values: vec![obj_e.clone()],
            });
            stmts.push(OutStmt::Assign {
                targets: vec![OutLhs::Var(f_name)],
                values: vec![OutExpr::Index {
                    base: Box::new(obj_e),
                    key: Box::new(OutExpr::Str(mname.into_bytes())),
                }],
            });
        }

        match &bb.term {
            Terminator::CondJump { cond, .. } => {
                term_cond = Some(self.lower_cond_with_pending(cond, &mut pending));
            }
            Terminator::Return(rv) => {
                term_return = Some(self.lower_return_with_pending(rv, &mut pending, &mut pending_packs));
            }
            Terminator::TailCall { .. } => {}
            _ => {}
        }

        // Flush any leftover pending expressions/packs not consumed by the terminator
        flush_all(&mut pending, &mut pending_packs, &mut stmts, self);

        LoweredBlock {
            stmts,
            for_num_prep,
            for_gen_prep,
            term_cond,
            term_return,
            term_tailcall,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_call_result(
        &mut self,
        call_expr: OutExpr,
        rets: &CallRets,
        is_pure_ctor: bool,
        global_use_counts: &HashMap<u32, usize>,
        local_uses: &HashMap<u32, usize>,
        pending: &mut PendingMap,
        pending_packs: &mut PendingMap,
        stmts: &mut Vec<OutStmt>,
    ) {
        if !is_pure_ctor {
            flush_all(pending, pending_packs, stmts, self);
        }
        match rets {
            CallRets::None => {
                flush_all(pending, pending_packs, stmts, self);
                stmts.push(OutStmt::ExprCall(call_expr));
            }
            CallRets::Single(d) => {
                let g = global_use_counts.get(d).copied().unwrap_or(0);
                let l = local_uses.get(d).copied().unwrap_or(0);
                if is_pure_ctor && g == 1 && l == 1 && expr_complexity(&call_expr) <= 28 {
                    flush_pending_using(*d, pending, pending_packs, stmts, self);
                    pending.insert(*d, call_expr);
                } else {
                    flush_pending_using(*d, pending, pending_packs, stmts, self);
                    let name = self.name_for_reg(*d);
                    self.declared_regs.insert(*d);
                    stmts.push(OutStmt::Assign {
                        targets: vec![OutLhs::Var(name)],
                        values: vec![call_expr],
                    });
                }
            }
            CallRets::Multi(ds) => {
                flush_all(pending, pending_packs, stmts, self);
                let targets: Vec<OutLhs> = ds
                    .iter()
                    .map(|&d| {
                        self.declared_regs.insert(d);
                        OutLhs::Var(self.name_for_reg(d))
                    })
                    .collect();
                stmts.push(OutStmt::Assign {
                    targets,
                    values: vec![call_expr],
                });
            }
            CallRets::Range { base, count } => {
                flush_all(pending, pending_packs, stmts, self);
                let safe_c = (*count).min(MAX_REG_RANGE);
                if safe_c == 0 {
                    stmts.push(OutStmt::ExprCall(call_expr));
                } else {
                    let targets: Vec<OutLhs> = (*base..base.saturating_add(safe_c))
                        .map(|d| {
                            self.declared_regs.insert(d);
                            OutLhs::Var(self.name_for_reg(d))
                        })
                        .collect();
                    stmts.push(OutStmt::Assign {
                        targets,
                        values: vec![call_expr],
                    });
                }
            }
            CallRets::Pack(d) => {
                let g = global_use_counts.get(d).copied().unwrap_or(0);
                let l = local_uses.get(d).copied().unwrap_or(0);
                if g == 1 && l == 1 && expr_complexity(&call_expr) <= 28 {
                    flush_pending_using(*d, pending, pending_packs, stmts, self);
                    pending_packs.insert(*d, call_expr);
                } else {
                    flush_all(pending, pending_packs, stmts, self);
                    let name = self.name_for_reg(*d);
                    self.declared_regs.insert(*d);
                    stmts.push(OutStmt::Assign {
                        targets: vec![OutLhs::Var(name)],
                        values: vec![OutExpr::Call {
                            func: Box::new(OutExpr::Builtin(BuiltinId::TablePack)),
                            args: vec![call_expr],
                        }],
                    });
                }
            }
        }
    }

    fn lower_cond_with_pending(&mut self, cond: &IrCond, pending: &mut PendingMap) -> OutExpr {
        match cond {
            IrCond::Truthy(v) => self.lower_ir_val(v, pending),
            IrCond::Falsy(v) => OutExpr::UnOp {
                op: IrUnOp::Not,
                val: Box::new(self.lower_ir_val(v, pending)),
            },
            IrCond::Cmp { op, lhs, rhs } => OutExpr::BinOp {
                op: *op,
                lhs: Box::new(self.lower_ir_val(lhs, pending)),
                rhs: Box::new(self.lower_ir_val(rhs, pending)),
            },
        }
    }

    pub fn lower_cond_expr(&mut self, cond: &IrCond) -> OutExpr {
        let mut empty = PendingMap::new();
        self.lower_cond_with_pending(cond, &mut empty)
    }

    fn lower_return_with_pending(
        &mut self,
        rv: &ReturnVals,
        pending: &mut PendingMap,
        pending_packs: &mut PendingMap,
    ) -> Vec<OutExpr> {
        match rv {
            ReturnVals::Empty => Vec::new(),
            ReturnVals::Fixed(vs) => vs.iter().map(|v| self.lower_ir_val(v, pending)).collect(),
            ReturnVals::Range { base, end } => {
                if base <= end {
                    let cap_end = (*end).min(base.saturating_add(MAX_REG_RANGE));
                    (*base..=cap_end)
                        .map(|r| {
                            pending
                                .remove(&r)
                                .unwrap_or_else(|| OutExpr::Var(self.name_for_reg(r)))
                        })
                        .collect()
                } else {
                    Vec::new()
                }
            }
            ReturnVals::Pack(r) => {
                if let Some(call_e) = pending_packs.remove(r) {
                    vec![call_e]
                } else {
                    vec![OutExpr::UnpackPack(Box::new(OutExpr::Var(
                        self.name_for_reg(*r),
                    )))]
                }
            }
            ReturnVals::FixedPlusPack { fixed, pack_reg } => {
                let mut out: Vec<OutExpr> = fixed
                    .iter()
                    .map(|v| self.lower_ir_val(v, pending))
                    .collect();
                if let Some(call_e) = pending_packs.remove(pack_reg) {
                    out.push(call_e);
                } else {
                    out.push(OutExpr::UnpackPack(Box::new(OutExpr::Var(
                        self.name_for_reg(*pack_reg),
                    ))));
                }
                out
            }
        }
    }

    pub fn lower_return_exprs(&mut self, rv: &ReturnVals) -> Vec<OutExpr> {
        let mut empty = PendingMap::new();
        let mut empty_p = PendingMap::new();
        self.lower_return_with_pending(rv, &mut empty, &mut empty_p)
    }

    pub fn lower_tailcall_expr(&mut self, func: &IrVal, args: &CallArgs) -> OutExpr {
        let mut empty = PendingMap::new();
        let mut empty_p = PendingMap::new();
        let f = self.lower_ir_val(func, &mut empty);
        let a = self.lower_call_args(args, &mut empty, &mut empty_p);
        OutExpr::Call {
            func: Box::new(f),
            args: a,
        }
    }

    fn lower_call_args(
        &mut self,
        args: &CallArgs,
        pending: &mut PendingMap,
        pending_packs: &mut PendingMap,
    ) -> Vec<OutExpr> {
        match args {
            CallArgs::Fixed(vs) => vs.iter().map(|v| self.lower_ir_val(v, pending)).collect(),
            CallArgs::Range { base, count } => {
                let c = (*count).min(MAX_REG_RANGE);
                (*base..base.saturating_add(c))
                    .map(|r| {
                        pending
                            .remove(&r)
                            .unwrap_or_else(|| OutExpr::Var(self.name_for_reg(r)))
                    })
                    .collect()
            }
            CallArgs::RangeWithPack { fixed, pack_reg } => {
                let mut out: Vec<OutExpr> = fixed
                    .iter()
                    .map(|v| self.lower_ir_val(v, pending))
                    .collect();
                if let Some(call_e) = pending_packs.remove(pack_reg) {
                    out.push(call_e);
                } else {
                    let pr = pending
                        .remove(pack_reg)
                        .unwrap_or_else(|| OutExpr::Var(self.name_for_reg(*pack_reg)));
                    out.push(OutExpr::UnpackPack(Box::new(pr)));
                }
                out
            }
            CallArgs::RangeOpen {
                base,
                fixed_count,
                pack_reg,
            } => {
                let c = (*fixed_count).min(MAX_REG_RANGE);
                let mut out: Vec<OutExpr> = (*base..base.saturating_add(c))
                    .map(|r| {
                        pending
                            .remove(&r)
                            .unwrap_or_else(|| OutExpr::Var(self.name_for_reg(r)))
                    })
                    .collect();
                if let Some(call_e) = pending_packs.remove(pack_reg) {
                    out.push(call_e);
                } else {
                    let pr = pending
                        .remove(pack_reg)
                        .unwrap_or_else(|| OutExpr::Var(self.name_for_reg(*pack_reg)));
                    out.push(OutExpr::UnpackPack(Box::new(pr)));
                }
                out
            }
        }
    }

    fn lower_ir_val(&mut self, val: &IrVal, pending: &mut PendingMap) -> OutExpr {
        match val {
            IrVal::Reg(r) => {
                if let Some(expr) = pending.remove(r) {
                    expr
                } else {
                    OutExpr::Var(self.name_for_reg(*r))
                }
            }
            IrVal::Const(c) => self.lower_const(c),
            IrVal::Upval { idx, .. } => OutExpr::Upval(*idx),
            IrVal::Env => OutExpr::Env,
            IrVal::Chunk => OutExpr::Var("_LPH_CHUNK".into()),
            IrVal::VmInternal(s) => OutExpr::Var(format!("_LPH_{}", s)),
            IrVal::RuntimeTable => OutExpr::Var("_LPH_RT".into()),
            IrVal::RuntimeField(k) => OutExpr::Index {
                base: Box::new(OutExpr::Var("_LPH_RT".into())),
                key: if let Ok(n) = k.parse::<i64>() {
                    Box::new(OutExpr::Num(n as f64))
                } else {
                    Box::new(OutExpr::Str(k.as_bytes().to_vec()))
                },
            },
            IrVal::Vararg => {
                if self.is_vararg {
                    OutExpr::Vararg
                } else {
                    OutExpr::Nil
                }
            }
            IrVal::KeyReg(k) => OutExpr::Var(format!("_key{}", k)),
            IrVal::DynReg(a, b) => {
                let ae = self.lower_ir_val(a, pending);
                let be = self.lower_ir_val(b, pending);
                OutExpr::Index {
                    base: Box::new(OutExpr::Var("_regs".into())),
                    key: Box::new(OutExpr::BinOp {
                        op: IrBinOp::Add,
                        lhs: Box::new(ae),
                        rhs: Box::new(be),
                    }),
                }
            }
        }
    }

    fn lower_const(&self, c: &ConstVal) -> OutExpr {
        match c {
            ConstVal::Nil => OutExpr::Nil,
            ConstVal::Bool(b) => OutExpr::Bool(*b),
            ConstVal::Num(n) => OutExpr::Num(*n),
            ConstVal::Str(s) => OutExpr::Str(s.clone()),
            ConstVal::Roblox(r) => OutExpr::Roblox(r.clone()),
            ConstVal::Builtin(b) => OutExpr::Builtin(*b),
            ConstVal::ProtoRef(pid) => {
                let fname = self
                    .proto_names
                    .get(pid)
                    .cloned()
                    .unwrap_or_else(|| format!("fn_{}", pid));
                OutExpr::FnRef(*pid, fname)
            }
            ConstVal::GlobalPath(parts) => OutExpr::GlobalPath(parts.clone()),
            ConstVal::RawOpaque(s) => OutExpr::Str(format!("<{}>", s).into_bytes()),
        }
    }
}

pub fn find_param_base(func: &IrFunc) -> u32 {
    if let Some(bb0) = func.blocks.first() {
        for (_, op) in &bb0.ops {
            if let IrOp::VarargLoad { base_reg, .. } = op {
                return *base_reg;
            }
        }
    }
    1
}

fn is_pure_inlineable(e: &OutExpr) -> bool {
    match e {
        OutExpr::Call { .. } => is_pure_call_expr(e),
        OutExpr::MethodCall { .. } => false,
        _ => true,
    }
}

fn is_pure_call_expr(e: &OutExpr) -> bool {
    let OutExpr::Call { func, .. } = e else {
        return false;
    };
    match func.as_ref() {
        OutExpr::Builtin(b) => {
            dataflow::is_pure_builtin(*b) && !matches!(b, BuiltinId::TableCreate)
        }
        OutExpr::GlobalPath(parts) => match parts.as_slice() {
            [a, _] => matches!(
                a.as_str(),
                "UDim"
                    | "UDim2"
                    | "Vector2"
                    | "Vector3"
                    | "CFrame"
                    | "Color3"
                    | "BrickColor"
                    | "TweenInfo"
                    | "Ray"
                    | "Rect"
                    | "Region3"
                    | "NumberRange"
                    | "NumberSequence"
                    | "NumberSequenceKeypoint"
                    | "ColorSequence"
                    | "ColorSequenceKeypoint"
                    | "Path2DControlPoint"
                    | "PathWaypoint"
                    | "PhysicalProperties"
                    | "Font"
                    | "bit32"
                    | "math"
                    | "string"
                    | "utf8"
            ),
            [a] => matches!(
                a.as_str(),
                "type" | "typeof" | "tonumber" | "tostring" | "select"
            ),
            _ => false,
        },
        _ => false,
    }
}

fn expr_complexity(e: &OutExpr) -> usize {
    match e {
        OutExpr::BinOp { lhs, rhs, .. } => 1 + expr_complexity(lhs) + expr_complexity(rhs),
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => 1 + expr_complexity(val),
        OutExpr::Index { base, key } => 1 + expr_complexity(base) + expr_complexity(key),
        OutExpr::Call { func, args } => {
            1 + expr_complexity(func) + args.iter().map(expr_complexity).sum::<usize>()
        }
        OutExpr::MethodCall { obj, args, .. } => {
            1 + expr_complexity(obj) + args.iter().map(expr_complexity).sum::<usize>()
        }
        OutExpr::Table(fs) => {
            1 + fs
                .iter()
                .map(|(k, v)| k.as_ref().map_or(0, expr_complexity) + expr_complexity(v))
                .sum::<usize>()
        }
        _ => 1,
    }
}

fn val_uses_reg(v: &IrVal, r: u32) -> bool {
    match v {
        IrVal::Reg(x) => *x == r,
        IrVal::DynReg(a, b) => val_uses_reg(a, r) || val_uses_reg(b, r),
        _ => false,
    }
}

fn flush_pending_using(
    written_reg: u32,
    pending: &mut PendingMap,
    pending_packs: &mut PendingMap,
    stmts: &mut Vec<OutStmt>,
    state: &mut FuncLowerState<'_>,
) {
    // Only resolve `wname` if `written_reg` already has a name or is actually in `pending`;
    // wait: calling `reg_names.get` avoids burning an anonymous `vN` ID if `written_reg` is never emitted!
    let wname_opt = state.reg_names.get(&written_reg).cloned();
    let drained = pending.drain_matching(|k, e| {
        k == written_reg
            || wname_opt
                .as_deref()
                .map_or(false, |wn| out_expr_uses_var(e, wn))
    });
    for (k, e) in drained {
        let name = state.name_for_reg(k);
        state.declared_regs.insert(k);
        stmts.push(OutStmt::Assign {
            targets: vec![OutLhs::Var(name)],
            values: vec![e],
        });
    }
    let p_drained = pending_packs.drain_matching(|k, e| {
        k == written_reg
            || wname_opt
                .as_deref()
                .map_or(false, |wn| out_expr_uses_var(e, wn))
    });
    for (k, call_e) in p_drained {
        let name = state.name_for_reg(k);
        state.declared_regs.insert(k);
        stmts.push(OutStmt::Assign {
            targets: vec![OutLhs::Var(name)],
            values: vec![OutExpr::Call {
                func: Box::new(OutExpr::Builtin(BuiltinId::TablePack)),
                args: vec![call_e],
            }],
        });
    }
}

fn flush_pending_using_upval(
    uv: u32,
    pending: &mut PendingMap,
    pending_packs: &mut PendingMap,
    stmts: &mut Vec<OutStmt>,
    state: &mut FuncLowerState<'_>,
) {
    let drained = pending.drain_matching(|_, e| out_expr_uses_upval(e, uv));
    for (k, e) in drained {
        let name = state.name_for_reg(k);
        state.declared_regs.insert(k);
        stmts.push(OutStmt::Assign {
            targets: vec![OutLhs::Var(name)],
            values: vec![e],
        });
    }
    let p_drained = pending_packs.drain_matching(|_, e| out_expr_uses_upval(e, uv));
    for (k, call_e) in p_drained {
        let name = state.name_for_reg(k);
        state.declared_regs.insert(k);
        stmts.push(OutStmt::Assign {
            targets: vec![OutLhs::Var(name)],
            values: vec![OutExpr::Call {
                func: Box::new(OutExpr::Builtin(BuiltinId::TablePack)),
                args: vec![call_e],
            }],
        });
    }
}

fn flush_pending_on_table_write(
    pending: &mut PendingMap,
    pending_packs: &mut PendingMap,
    stmts: &mut Vec<OutStmt>,
    state: &mut FuncLowerState<'_>,
) {
    let drained = pending.drain_matching(|_, e| out_expr_reads_table_or_call(e));
    for (k, e) in drained {
        let name = state.name_for_reg(k);
        state.declared_regs.insert(k);
        stmts.push(OutStmt::Assign {
            targets: vec![OutLhs::Var(name)],
            values: vec![e],
        });
    }
    flush_packs_all(pending_packs, stmts, state);
}

fn flush_packs_all(
    pending_packs: &mut PendingMap,
    stmts: &mut Vec<OutStmt>,
    state: &mut FuncLowerState<'_>,
) {
    for (k, call_e) in pending_packs.drain_ordered() {
        let name = state.name_for_reg(k);
        state.declared_regs.insert(k);
        stmts.push(OutStmt::Assign {
            targets: vec![OutLhs::Var(name)],
            values: vec![OutExpr::Call {
                func: Box::new(OutExpr::Builtin(BuiltinId::TablePack)),
                args: vec![call_e],
            }],
        });
    }
}

fn flush_all(
    pending: &mut PendingMap,
    pending_packs: &mut PendingMap,
    stmts: &mut Vec<OutStmt>,
    state: &mut FuncLowerState<'_>,
) {
    for (k, e) in pending.drain_ordered() {
        let name = state.name_for_reg(k);
        state.declared_regs.insert(k);
        stmts.push(OutStmt::Assign {
            targets: vec![OutLhs::Var(name)],
            values: vec![e],
        });
    }
    flush_packs_all(pending_packs, stmts, state);
}

fn out_expr_uses_var(e: &OutExpr, var: &str) -> bool {
    match e {
        OutExpr::Var(n) => n == var,
        OutExpr::Closure { captures, .. } => captures.iter().any(|c| match c {
            OutCapture::Var(n) => n == var,
            OutCapture::VarargRegs(ns) => ns.iter().any(|n| n == var),
            OutCapture::ParentUpval(_) => false,
        }),
        OutExpr::BinOp { lhs, rhs, .. } => {
            out_expr_uses_var(lhs, var) || out_expr_uses_var(rhs, var)
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => out_expr_uses_var(val, var),
        OutExpr::Index { base, key } => {
            out_expr_uses_var(base, var) || out_expr_uses_var(key, var)
        }
        OutExpr::Call { func, args } => {
            out_expr_uses_var(func, var) || args.iter().any(|a| out_expr_uses_var(a, var))
        }
        OutExpr::MethodCall { obj, args, .. } => {
            out_expr_uses_var(obj, var) || args.iter().any(|a| out_expr_uses_var(a, var))
        }
        OutExpr::Table(fs) => fs.iter().any(|(k, v)| {
            k.as_ref().map_or(false, |ke| out_expr_uses_var(ke, var)) || out_expr_uses_var(v, var)
        }),
        _ => false,
    }
}

fn out_expr_uses_upval(e: &OutExpr, uv: u32) -> bool {
    match e {
        OutExpr::Upval(u) => *u == uv,
        OutExpr::Closure { captures, .. } => captures
            .iter()
            .any(|c| matches!(c, OutCapture::ParentUpval(pu) if *pu == uv)),
        OutExpr::BinOp { lhs, rhs, .. } => {
            out_expr_uses_upval(lhs, uv) || out_expr_uses_upval(rhs, uv)
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => out_expr_uses_upval(val, uv),
        OutExpr::Index { base, key } => {
            out_expr_uses_upval(base, uv) || out_expr_uses_upval(key, uv)
        }
        OutExpr::Call { func, args } => {
            out_expr_uses_upval(func, uv) || args.iter().any(|a| out_expr_uses_upval(a, uv))
        }
        OutExpr::MethodCall { obj, args, .. } => {
            out_expr_uses_upval(obj, uv) || args.iter().any(|a| out_expr_uses_upval(a, uv))
        }
        OutExpr::Table(fs) => fs.iter().any(|(k, v)| {
            k.as_ref().map_or(false, |ke| out_expr_uses_upval(ke, uv)) || out_expr_uses_upval(v, uv)
        }),
        _ => false,
    }
}

fn out_expr_reads_table_or_call(e: &OutExpr) -> bool {
    match e {
        OutExpr::Index { .. } | OutExpr::Call { .. } | OutExpr::MethodCall { .. } => true,
        OutExpr::BinOp { lhs, rhs, .. } => {
            out_expr_reads_table_or_call(lhs) || out_expr_reads_table_or_call(rhs)
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => out_expr_reads_table_or_call(val),
        OutExpr::Table(fs) => fs.iter().any(|(k, v)| {
            k.as_ref().map_or(false, out_expr_reads_table_or_call)
                || out_expr_reads_table_or_call(v)
        }),
        _ => false,
    }
}

pub fn count_global_reg_uses(func: &IrFunc) -> HashMap<u32, usize> {
    let mut counts: HashMap<u32, usize> = HashMap::new();
    let mut dummy = false;
    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            let mut s = HashSet::new();
            collect_op_read_regs(op, &mut s, &mut dummy);
            for r in s {
                *counts.entry(r).or_insert(0) += 1;
            }
        }
        let mut s = HashSet::new();
        collect_term_read_regs(&bb.term, &mut s, &mut dummy);
        for r in s {
            *counts.entry(r).or_insert(0) += 1;
        }
    }
    counts
}

pub fn is_luau_keyword(s: &str) -> bool {
    matches!(
        s,
        "and"
            | "break"
            | "do"
            | "else"
            | "elseif"
            | "end"
            | "false"
            | "for"
            | "function"
            | "if"
            | "in"
            | "local"
            | "nil"
            | "not"
            | "or"
            | "repeat"
            | "return"
            | "then"
            | "true"
            | "until"
            | "while"
    )
}

pub fn is_valid_luau_ident_bytes(bs: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(bs) else {
        return false;
    };
    is_valid_luau_ident(s)
}

pub fn is_valid_luau_ident(s: &str) -> bool {
    if s.is_empty() || is_luau_keyword(s) {
        return false;
    }
    let mut chars = s.bytes();
    let first = chars.next().unwrap();
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    chars.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn make_unique_ident(
    base: &str,
    used: &mut FxHashSet<String>,
    reserved: &FxHashSet<&str>,
) -> String {
    let sanitized: String = if is_valid_luau_ident(base) && !typing::is_reserved_global_name(base) {
        base.to_string()
    } else if let Some(s) = typing::sanitize_semantic_ident(base) {
        s
    } else {
        format!("_{}", base)
    };
    if !reserved.contains(sanitized.as_str()) && used.insert(sanitized.clone()) {
        return sanitized;
    }
    for i in 2..100_000 {
        let cand = format!("{}{}", sanitized, i);
        if !reserved.contains(cand.as_str()) && used.insert(cand.clone()) {
            return cand;
        }
    }
    format!("{}X", sanitized)
}

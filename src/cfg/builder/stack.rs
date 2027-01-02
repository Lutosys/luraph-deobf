use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::rc::Rc;

use crate::deser::{ClosureTag, LuaTable, ProtoId, RawProtoCapture, Stage2Session, Val};
use crate::ir::{
    BasicBlock, BlockId, CallArgs, CallRets, ConstVal, IrBinOp, IrCond, IrFunc, IrOp, IrUnOp,
    IrVal, ReturnVals, Terminator,
};
use crate::luau::ast::*;
use crate::vm::{
    LiftedVmFactory, UpvalKindMap, VmHandlerSemantics, VmRole,
};
use crate::vm_exec::{BootstrapVm, FallbackHints};

use super::*;

const STACK_MAX_INSTRS_PER_PROTO: usize = 120_000;
const STACK_MAX_VISITS_PER_PC: usize = 8;
const STACK_MAX_SP_OFFSET: i64 = 512;
const STACK_MAX_DISTINCT_SP_PER_PC: usize = 32;
const STACK_MAX_SIGS_PER_SITE: usize = 256;
const STACK_MAX_SIGS_PER_INDIRECT_SITE: usize = 256;

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum StackRawTerm {
    Fallthrough { disp: u32, pc: usize, sp: i64 },
    Jump { disp: u32, pc: usize, sp: i64 },
    CondJump { cond: IrCond, then_t: (u32, usize, i64), else_t: (u32, usize, i64) },
    ForNumStep { var_reg: u32, body_t: (u32, usize, i64), exit_t: (u32, usize, i64) },
    ForGenStep { base_reg: u32, var_regs: Vec<u32>, body_t: (u32, usize, i64), exit_t: (u32, usize, i64) },
    Return(ReturnVals),
    TailCall { func: IrVal, args: CallArgs },
    IndirectJump { reg: u32, targets: Vec<(i64, u32, usize, i64)> },
    IndirectStackJump { slot: u32, sp_after: i64, targets: Vec<(i64, u32, usize, i64)> },
    Unreachable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotSig {
    const_v: Option<i64>,
    truthy: Option<bool>,
    any_fact: bool,
}

fn slot_sig(state: &RegState, slot: u32) -> SlotSig {
    let any_fact = state.consts.contains_key(&slot)
        || state.truthy.contains_key(&slot)
        || state.strs.contains_key(&slot)
        || state.table_id.contains_key(&slot)
        || state.obj_id.contains_key(&slot)
        || state.known_fn.contains_key(&slot)
        || state.known_builtin.contains_key(&slot)
        || state.proto_ref.contains_key(&slot)
        || state.floats.contains_key(&slot);
    SlotSig {
        const_v: state.consts.get(&slot).copied(),
        truthy: state.truthy.get(&slot).copied(),
        any_fact,
    }
}

fn site_deps_differ(site: &StackSite, state: &RegState) -> bool {
    !site.cond_deps.is_empty()
        && site
            .cond_deps
            .iter()
            .any(|(sl, sig)| slot_sig(state, *sl) != *sig)
}

fn needs_state_propagation(
    key: SiteKey,
    state: &RegState,
    decoded: &FxHashMap<SiteKey, StackSite>,
    stack: &mut Vec<SiteKey>,
    seen: &mut FxHashSet<SiteKey>,
) -> bool {
    stack.clear();
    seen.clear();
    stack.push(key);
    let mut budget = 512usize;
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        if budget == 0 {
            return true;
        }
        budget -= 1;
        let Some(site) = decoded.get(&cur) else {
            return true;
        };
        if site_deps_differ(site, state) {
            return true;
        }
        match &site.term {
            StackRawTerm::Fallthrough { disp, pc, sp }
            | StackRawTerm::Jump { disp, pc, sp } => {
                stack.push((*disp, *pc, *sp));
            }
            StackRawTerm::CondJump { then_t, else_t, .. } => {
                stack.push(*then_t);
                stack.push(*else_t);
            }
            StackRawTerm::ForNumStep { body_t, exit_t, .. }
            | StackRawTerm::ForGenStep { body_t, exit_t, .. } => {
                stack.push(*body_t);
                stack.push(*exit_t);
            }
            StackRawTerm::IndirectStackJump { targets, .. } => {
                if targets.is_empty() {
                    return true;
                }
                for &(_, d, p, sp) in targets {
                    stack.push((d, p, sp));
                }
            }
            StackRawTerm::IndirectJump { targets, .. } => {
                if targets.is_empty() {
                    return true;
                }
                for &(_, d, p, sp) in targets {
                    stack.push((d, p, sp));
                }
            }
            _ => {}
        }
    }
    false
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Zero-allocation, order-independent state fingerprint for `(RegState, keys)`.
fn state_fingerprint(state: &RegState, keys: [Option<u32>; 3]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |x: u64| {
        h ^= x;
        h = h.wrapping_mul(0x100000001b3);
    };
    mix(keys[0].map_or(0, |v| v as u64 + 1));
    mix(keys[1].map_or(0, |v| v as u64 + 1));
    mix(keys[2].map_or(0, |v| v as u64 + 1));

    let (mut c_sum, mut c_xor, mut c_cnt) = (0u64, 0u64, 0u64);
    for (&k, &v) in &state.consts {
        if k < 100_000 {
            let e = splitmix64(((k as u64) << 32) ^ splitmix64(v as u64));
            c_sum = c_sum.wrapping_add(e);
            c_xor ^= e.rotate_left(17);
            c_cnt += 1;
        }
    }
    mix(c_cnt);
    mix(c_sum);
    mix(c_xor);

    let (mut t_sum, mut t_xor, mut t_cnt) = (0u64, 0u64, 0u64);
    for (&k, &v) in &state.truthy {
        if k < 100_000 {
            let e = splitmix64(((k as u64) << 2) | if v { 1 } else { 2 });
            t_sum = t_sum.wrapping_add(e);
            t_xor ^= e.rotate_left(23);
            t_cnt += 1;
        }
    }
    mix(t_cnt);
    mix(t_sum);
    mix(t_xor);

    let (mut f_sum, mut f_xor, mut f_cnt) = (0u64, 0u64, 0u64);
    for (&k, &v) in &state.floats {
        if k < 100_000 {
            let e = splitmix64(((k as u64) << 32) ^ splitmix64(v.to_bits()));
            f_sum = f_sum.wrapping_add(e);
            f_xor ^= e.rotate_left(29);
            f_cnt += 1;
        }
    }
    mix(f_cnt);
    mix(f_sum);
    mix(f_xor);

    let (mut e_sum, mut e_xor) = (0u64, 0u64);
    let mut acc_tag = |k: u32, tag: u64| {
        if k < 100_000 {
            let e = splitmix64(((k as u64) << 6) | tag);
            e_sum = e_sum.wrapping_add(e);
            e_xor ^= e.rotate_left(31);
        }
    };
    for &k in state.strs.keys() { acc_tag(k, 1); }
    for &k in state.table_id.keys() { acc_tag(k, 2); }
    for &k in state.obj_id.keys() { acc_tag(k, 4); }
    for &k in state.known_fn.keys() { acc_tag(k, 8); }
    for &k in state.known_builtin.keys() { acc_tag(k, 16); }
    for &k in state.proto_ref.keys() { acc_tag(k, 32); }
    mix(e_sum);
    mix(e_xor);
    h
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct StackSite {
    ops: Vec<IrOp>,
    term: StackRawTerm,
    is_unlifted: bool,
    is_nop: bool,
    cond_deps: Vec<(u32, SlotSig)>,
}

#[derive(Clone)]
struct StackWorkItem {
    disp_id: u32,
    pc: usize,
    sp: i64,
    keys: [Option<u32>; 3],
    state: RegState,
    pred: Option<PredEdge>,
    forward_depth: u16,
    from: Option<SiteKey>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum PredEdge {
    Fallthrough(u32, usize),
    Jump(u32, usize),
    CondThen(u32, usize),
    CondElse(u32, usize),
    ForBody(u32, usize),
    ForExit(u32, usize),
}

type SiteKey = (u32, usize, i64);

#[derive(Clone, Copy)]
struct EdgePopInfo {
    unique: Option<i64>,
    conflict: bool,
}

impl EdgePopInfo {
    fn record(&mut self, tgts: &[i64]) {
        if tgts.len() != 1 {
            self.conflict = true;
            self.unique = None;
            return;
        }
        let k = tgts[0];
        match self.unique {
            None if !self.conflict => self.unique = Some(k),
            Some(prev) if prev != k => {
                self.conflict = true;
                self.unique = None;
            }
            _ => {}
        }
    }
}

enum EdgeRewrite {
    Replaced,
    AlreadyThere,
    NotFound,
}

fn rewrite_site_edge(
    decoded: &mut FxHashMap<SiteKey, StackSite>,
    from: SiteKey,
    old: SiteKey,
    new: SiteKey,
) -> EdgeRewrite {
    let Some(site) = decoded.get_mut(&from) else {
        return EdgeRewrite::NotFound;
    };
    let mut found_old = false;
    let mut already_new = false;
    match &mut site.term {
        StackRawTerm::Fallthrough { disp, pc, sp }
        | StackRawTerm::Jump { disp, pc, sp } => {
            let cur = (*disp, *pc, *sp);
            if cur == old {
                *disp = new.0;
                *pc = new.1;
                *sp = new.2;
                found_old = true;
            } else if cur == new {
                already_new = true;
            }
        }
        StackRawTerm::CondJump { then_t, else_t, .. } => {
            for t in [then_t, else_t] {
                if *t == old {
                    *t = new;
                    found_old = true;
                } else if *t == new {
                    already_new = true;
                }
            }
        }
        StackRawTerm::ForNumStep { body_t, exit_t, .. }
        | StackRawTerm::ForGenStep { body_t, exit_t, .. } => {
            for t in [body_t, exit_t] {
                if *t == old {
                    *t = new;
                    found_old = true;
                } else if *t == new {
                    already_new = true;
                }
            }
        }
        StackRawTerm::IndirectJump { targets, .. }
        | StackRawTerm::IndirectStackJump { targets, .. } => {
            for t in targets.iter_mut() {
                let cur = (t.1, t.2, t.3);
                if cur == old {
                    t.1 = new.0;
                    t.2 = new.1;
                    t.3 = new.2;
                    found_old = true;
                } else if cur == new {
                    already_new = true;
                }
            }
        }
        _ => {}
    }
    if found_old {
        EdgeRewrite::Replaced
    } else if already_new {
        EdgeRewrite::AlreadyThere
    } else {
        EdgeRewrite::NotFound
    }
}

#[allow(dead_code)]
struct StackBuilder<'a, 'b> {
    proto_id: ProtoId,
    root_pid: ProtoId,
    cap: &'a RawProtoCapture,
    factory: &'a LiftedVmFactory,
    outer: &'a OuterConsts,
    session: &'a mut Stage2Session,
    vm: Option<&'a mut BootstrapVm<'b>>,
    proto_summaries: &'a HashMap<ProtoId, ProtoReturnSummary>,
    cur_upvals: Option<&'a HashMap<u32, UpvalKnown>>,
    cur_param_consts: Option<&'a HashMap<usize, i64>>,
    observed_captures: &'a mut CaptureObs,
    proto_l2_args: &'a mut HashMap<ProtoId, Vec<Val>>,
    failed_consts: &'a mut FxHashMap<(u64, usize), bool>,
    const_pool_cache: &'a mut ConstPoolCache,
    stats: &'a mut CfgBuildStats,
    discovered_protos: &'a mut Vec<ProtoId>,
    next_temp_reg: &'a mut u32,
    chunk_id: u64,
    const_cols: [Option<Rc<RefCell<LuaTable>>>; 4],
    chunk_tbl: Option<Rc<RefCell<LuaTable>>>,
    factory_key: String,
    param_ints: HashMap<String, i64>,
    stack_base: i64,
    init_disp_arg: u32,
    reg_file_name: String,
    sp_name: String,
    pc_name: String,
    disp_name: String,
    outer_keys: [Option<u32>; 3],
    shadow_key_disp: Option<u32>,
    shadow_y_key: Option<u32>,
}

impl<'a, 'b> StackBuilder<'a, 'b> {
    fn alloc_tmp(&mut self) -> u32 {
        let r = *self.next_temp_reg;
        *self.next_temp_reg += 1;
        r
    }

    fn keys_for_disp(
        &self,
        from_disp: u32,
        to_disp: u32,
        cur_keys: [Option<u32>; 3],
    ) -> [Option<u32>; 3] {
        if let Some(sd) = self.shadow_key_disp {
            if to_disp == sd {
                if from_disp != sd {
                    return [
                        self.shadow_y_key,
                        self.outer_keys[1],
                        self.outer_keys[0],
                    ];
                }
            } else if from_disp == sd {
                return [self.outer_keys[0], self.outer_keys[1], self.outer_keys[2]];
            }
        }
        cur_keys
    }

    fn decode_const(&mut self, col: u8, idx: usize) -> Val {
        let Some(ref tbl) = self.const_cols.get(col as usize).and_then(|x| x.clone()) else {
            return Val::Nil;
        };
        let tbl_clone = tbl.clone();
        let (tbl_id, existing, pool_key) = {
            let tb = tbl_clone.borrow();
            let ex = tb.raw_get_int(idx as i64);
            let mut pk = None;
            if matches!(ex, Val::Nil) && self.chunk_id != 0 {
                let m1 = tb.raw_get_int(-1);
                let m2 = tb.raw_get_int(-2);
                let cid_from = |v: &Val| -> Option<i64> {
                    if let Val::Table(t) = v {
                        t.borrow().raw_get_int(idx as i64).as_i64()
                    } else {
                        None
                    }
                };
                if let Some(cid) = cid_from(&m1) {
                    pk = Some((self.chunk_id, cid, m2.to_table_key()));
                } else if let Some(cid) = cid_from(&m2) {
                    pk = Some((self.chunk_id, cid, m1.to_table_key()));
                }
            }
            (tb.id, ex, pk)
        };
        if !matches!(existing, Val::Nil) {
            self.stats.const_ok += 1;
            return existing;
        }
        if let Some(ref pk) = pool_key {
            if let Some(cached_opt) = self.const_pool_cache.get(pk) {
                match cached_opt {
                    Some(v) => {
                        self.stats.const_ok += 1;
                        return v.clone();
                    }
                    None => {
                        self.stats.const_timeout += 1;
                        return Val::Nil;
                    }
                }
            }
        }
        if self.failed_consts.contains_key(&(tbl_id, idx))
            || self.stats.const_eval_steps >= MAX_CONST_EVAL_STEPS_PER_MODULE
        {
            return Val::Nil;
        }
        let before = self.session.evaluator.steps;
        let before_vm = self.vm.as_ref().map(|v| v.vm_steps).unwrap_or(0);
        let saved_max = self.session.evaluator.max_steps;
        self.session.evaluator.max_steps = before.saturating_add(MAX_SINGLE_CONST_EVAL_STEPS);
        let res = if let Some(ref mut vm) = self.vm {
            vm.decode_const_hosted(&mut self.session.evaluator, &tbl_clone, idx)
        } else {
            self.session.decode_const_at(&tbl_clone, idx)
        };
        self.session.evaluator.max_steps = saved_max;
        let dt_ev = self.session.evaluator.steps - before;
        let dt_vm = self
            .vm
            .as_ref()
            .map(|v| v.vm_steps.saturating_sub(before_vm))
            .unwrap_or(0);
        self.stats.const_eval_steps += dt_ev.saturating_add(dt_vm.saturating_mul(4));
        match res {
            Ok(v) => {
                self.stats.const_ok += 1;
                if let Some(pk) = pool_key {
                    self.const_pool_cache.insert(pk, Some(v.clone()));
                }
                v
            }
            Err(crate::deser::EvalError::StepLimitExceeded) => {
                self.stats.const_timeout += 1;
                self.failed_consts.insert((tbl_id, idx), true);
                if let Some(pk) = pool_key {
                    self.const_pool_cache.insert(pk, None);
                }
                Val::Nil
            }
            Err(_) => {
                self.stats.const_err += 1;
                self.failed_consts.insert((tbl_id, idx), false);
                Val::Nil
            }
        }
    }

    fn val_to_const(&mut self, v: Val) -> ConstVal {
        match v {
            Val::Nil => ConstVal::Nil,
            Val::Bool(b) => ConstVal::Bool(b),
            Val::Num(n) => ConstVal::Num(n),
            Val::Str(s) => ConstVal::Str(s.into_vec()),
            Val::Roblox(r) => ConstVal::Roblox(r),
            Val::Builtin(b) => ConstVal::Builtin(b),
            Val::Closure(c) => {
                if let Some(pid) = self.closure_to_proto_id(&c) {
                    self.discovered_protos.push(pid);
                    ConstVal::ProtoRef(pid)
                } else {
                    ConstVal::RawOpaque(format!("closure_0x{:x}", c.id))
                }
            }
            Val::Table(t) => ConstVal::RawOpaque(format!("table_0x{:x}", t.borrow().id)),
            Val::Buf(id, _) => ConstVal::RawOpaque(format!("buf_0x{:x}", id)),
            Val::ForCoro(c) => ConstVal::RawOpaque(format!("coro_0x{:x}", c.borrow().id)),
            Val::HostFn(_, name) => ConstVal::RawOpaque(name.to_string()),
            Val::Thread(id, _) => ConstVal::RawOpaque(format!("thread_0x{:x}", id)),
            Val::Userdata(id, ty, _) => ConstVal::RawOpaque(format!("{}_0x{:x}", ty, id)),
            Val::EnvSentinel => ConstVal::RawOpaque("_ENV".into()),
        }
    }

    fn closure_to_proto_id(&self, c: &crate::deser::Closure) -> Option<ProtoId> {
        match &c.tag {
            Some(ClosureTag::ProtoCurried(pid))
            | Some(ClosureTag::ProtoInstance(pid))
            | Some(ClosureTag::NativeCurried { proto_id: pid, .. })
            | Some(ClosureTag::NativeInstance { proto_id: pid, .. }) => Some(*pid),
            _ => self.session.evaluator.closure_to_proto.get(&c.id).copied(),
        }
    }
}


#[derive(Clone, Debug)]
enum HVal {
    Int(i64),
    Bool(bool),
    Slot(u32),
    Ir(IrVal),
}

#[derive(Default)]
struct SiteDecScratch {
    env: FxHashMap<String, HVal>,
    written_slots: FxHashSet<u32>,
    local_consts: FxHashMap<u32, i64>,
    local_truthy: FxHashMap<u32, bool>,
    slot_origin: FxHashMap<String, u32>,
    pending_pack_locals: FxHashSet<String>,
    cond_dep_slots: FxHashSet<u32>,
}

impl SiteDecScratch {
    #[inline]
    fn clear(&mut self) {
        self.env.clear();
        self.written_slots.clear();
        self.local_consts.clear();
        self.local_truthy.clear();
        self.slot_origin.clear();
        self.pending_pack_locals.clear();
        self.cond_dep_slots.clear();
    }
}

#[allow(dead_code)]
struct SiteDec<'x, 'a, 'b> {
    ctx: &'x mut StackBuilder<'a, 'b>,
    cols: &'x [Vec<i64>; 4],
    state: &'x RegState,
    site_pc: usize,
    disp_id: u32,
    sp: i64,
    pc_cur: i64,
    env: &'x mut FxHashMap<String, HVal>,
    out_ops: Vec<IrOp>,
    term: Option<StackRawTerm>,
    next_sp: Option<i64>,
    written_slots: &'x mut FxHashSet<u32>,
    local_consts: &'x mut FxHashMap<u32, i64>,
    local_truthy: &'x mut FxHashMap<u32, bool>,
    slot_origin: &'x mut FxHashMap<String, u32>,
    pending_pack_locals: &'x mut FxHashSet<String>,
    cond_dep_slots: &'x mut FxHashSet<u32>,
    disable_static_cond: bool,
    disable_state_consts: bool,
}

#[derive(Clone, Copy, Debug)]
enum ScalarVal {
    Int(i64),
    Bool(bool),
}

impl ScalarVal {
    fn truthy(&self) -> bool {
        match self {
            ScalarVal::Int(_) => true,
            ScalarVal::Bool(b) => *b,
        }
    }
    fn as_int(&self) -> Option<i64> {
        match self {
            ScalarVal::Int(v) => Some(*v),
            ScalarVal::Bool(b) => Some(if *b { 1 } else { 0 }),
        }
    }
}

impl<'x, 'a, 'b> SiteDec<'x, 'a, 'b> {
    fn read_col(&self, col: u8, idx: i64) -> i64 {
        if idx < 0 {
            return 0;
        }
        self.cols
            .get(col as usize)
            .and_then(|v| v.get(idx as usize))
            .copied()
            .unwrap_or(0)
    }

    fn role_of(&self, name: &str) -> Option<VmRole> {
        if let Some(sh) = self.ctx.factory.roles.stack_shadow_key.as_ref() {
            if self.disp_id == sh.disp_id {
                if name == sh.shadow_name {
                    return Some(VmRole::KeyReg(0));
                }
                if !sh.alias_name.is_empty() && name == sh.alias_name {
                    return Some(VmRole::KeyReg(1));
                }
                if !sh.extra_name.is_empty() && name == sh.extra_name {
                    return Some(VmRole::KeyReg(2));
                }
            }
        }
        self.ctx.factory.roles.var_roles.get(name).copied()
    }

    fn alloc_tmp(&mut self) -> u32 {
        self.ctx.alloc_tmp()
    }

    fn is_regfile(&self, name: &str) -> bool {
        self.role_of(name) == Some(VmRole::RegFile)
    }

    fn is_pc(&self, name: &str) -> bool {
        self.role_of(name) == Some(VmRole::Pc)
    }

    fn is_sp(&self, name: &str) -> bool {
        self.role_of(name) == Some(VmRole::StackPtr)
    }

    fn key_role(&self, name: &str) -> Option<u8> {
        match self.role_of(name) {
            Some(VmRole::KeyReg(k)) => Some(k),
            _ => None,
        }
    }

    fn builtin_role(&self, name: &str) -> Option<BuiltinId> {
        match self.role_of(name) {
            Some(VmRole::Builtin(b)) => Some(b),
            _ => None,
        }
    }

    fn eval_int_expr(&mut self, expr: &Expr) -> Option<i64> {
        self.eval_scalar(expr)?.as_int()
    }

    fn eval_scalar(&mut self, expr: &Expr) -> Option<ScalarVal> {
        match expr.strip_parens() {
            Expr::Num(n) => {
                if n.is_finite() && n.fract() == 0.0 {
                    Some(ScalarVal::Int(*n as i64))
                } else {
                    None
                }
            }
            Expr::Bool(b) => Some(ScalarVal::Bool(*b)),
            Expr::Ident(id) => {
                match self.env.get(id) {
                    Some(HVal::Int(v)) => return Some(ScalarVal::Int(*v)),
                    Some(HVal::Bool(b)) => return Some(ScalarVal::Bool(*b)),
                    Some(_) => return None,
                    None => {}
                }
                match self.role_of(id) {
                    Some(VmRole::Pc) => Some(ScalarVal::Int(self.pc_cur)),
                    Some(VmRole::StackPtr) => Some(ScalarVal::Int(self.sp)),
                    Some(VmRole::DispId) => Some(ScalarVal::Int(self.disp_id as i64)),
                    _ => self.ctx.param_ints.get(id).copied().map(ScalarVal::Int),
                }
            }
            Expr::Index { base, key } => {
                if let Some(bn) = base.as_ident() {
                    match self.role_of(bn) {
                        Some(VmRole::IntCol(c)) => {
                            let off = extract_pc_offset(key, &self.ctx.factory.roles)?;
                            return Some(ScalarVal::Int(self.read_col(c, self.pc_cur + off as i64)));
                        }
                        Some(VmRole::ConstCol(c)) => {
                            let off = extract_pc_offset(key, &self.ctx.factory.roles)?;
                            let idx = (self.pc_cur + off as i64).max(0) as usize;
                            let v = self.ctx.decode_const(c, idx);
                            return v.as_i64().map(ScalarVal::Int);
                        }
                        _ => {}
                    }
                }
                None
            }
            Expr::UnOp { op, expr } => match op {
                UnOp::Neg => Some(ScalarVal::Int(self.eval_scalar(expr)?.as_int()?.wrapping_neg())),
                UnOp::Not => Some(ScalarVal::Bool(!self.eval_scalar(expr)?.truthy())),
                UnOp::Len => None,
            },
            Expr::BinOp { op, left, right } => match op {
                BinOp::And => {
                    let l = self.eval_scalar(left)?;
                    if l.truthy() { self.eval_scalar(right) } else { Some(l) }
                }
                BinOp::Or => {
                    let l = self.eval_scalar(left)?;
                    if l.truthy() { Some(l) } else { self.eval_scalar(right) }
                }
                _ => {
                    let l = self.eval_scalar(left)?.as_int()?;
                    let r = self.eval_scalar(right)?.as_int()?;
                    let v = match op {
                        BinOp::Add => ScalarVal::Int(l.wrapping_add(r)),
                        BinOp::Sub => ScalarVal::Int(l.wrapping_sub(r)),
                        BinOp::Mul => ScalarVal::Int(l.wrapping_mul(r)),
                        BinOp::Mod => {
                            if r == 0 { return None; }
                            ScalarVal::Int(if r > 0 { l.rem_euclid(r) } else {
                                let q = ((l as f64) / (r as f64)).floor() as i64;
                                l.wrapping_sub(r.wrapping_mul(q))
                            })
                        }
                        BinOp::FloorDiv => {
                            if r == 0 { return None; }
                            ScalarVal::Int(if r > 0 { l.div_euclid(r) } else {
                                ((l as f64) / (r as f64)).floor() as i64
                            })
                        }
                        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                            let ir = IrBinOp::from_ast(*op)?;
                            ScalarVal::Bool(match ir {
                                IrBinOp::Eq => l == r,
                                IrBinOp::Ne => l != r,
                                IrBinOp::Lt => l < r,
                                IrBinOp::Le => l <= r,
                                IrBinOp::Gt => l > r,
                                IrBinOp::Ge => l >= r,
                                _ => return None,
                            })
                        }
                        _ => ScalarVal::Int(IrBinOp::from_ast(*op).and_then(|o| eval_binop_i64(o, l, r))?),
                    };
                    Some(v)
                }
            },
            Expr::Call { func, args } => {
                let fname = func.as_ident()?;
                let bid = self.builtin_role(fname)?;
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.eval_scalar(a)?.as_int()?);
                }
                self.fold_builtin_int(bid, &vals).map(ScalarVal::Int)
            }
            _ => None,
        }
    }

    fn fold_builtin_int(&self, bid: BuiltinId, vals: &[i64]) -> Option<i64> {
        match bid {
            BuiltinId::Bit32Bxor => {
                let mut acc = 0i64;
                for v in vals { acc ^= v; }
                Some(acc)
            }
            BuiltinId::Bit32Band => {
                if vals.is_empty() { return None; }
                let mut acc = vals[0];
                for v in &vals[1..] { acc &= *v; }
                Some(acc)
            }
            BuiltinId::Bit32Bor => {
                let mut acc = 0i64;
                for v in vals { acc |= *v; }
                Some(acc)
            }
            BuiltinId::Bit32Bnot if vals.len() == 1 => Some((!vals[0]) & 0xFFFFFFFF),
            BuiltinId::Bit32Lshift if vals.len() == 2 => {
                Some(((vals[0] as u32).wrapping_shl(vals[1] as u32)) as i64)
            }
            BuiltinId::Bit32Rshift if vals.len() == 2 => {
                let sh = vals[1] as i64;
                let base = vals[0] as u32;
                if sh >= 0 {
                    Some(base.wrapping_shr(sh as u32) as i64)
                } else {
                    Some(base.wrapping_shl((-sh) as u32) as i64)
                }
            }
            BuiltinId::Bit32Arshift if vals.len() == 2 => {
                Some(((vals[0] as u32 as i32) >> (vals[1] as u32 & 31)) as i64)
            }
            BuiltinId::Bit32Lrotate if vals.len() == 2 => {
                Some((vals[0] as u32).rotate_left((vals[1] as u32) & 31) as i64)
            }
            BuiltinId::Bit32Rrotate if vals.len() == 2 => {
                Some((vals[0] as u32).rotate_right((vals[1] as u32) & 31) as i64)
            }
            BuiltinId::Bit32Extract if vals.len() >= 2 => {
                let field = vals[1] as u32;
                let width = vals.get(2).copied().unwrap_or(1) as u32;
                let mask = if width >= 32 { u32::MAX } else { (1u32 << width) - 1 };
                Some(((vals[0] as u32) >> (field & 31) & mask) as i64)
            }
            _ => None,
        }
    }

    fn eval_cond_bool(&mut self, expr: &Expr) -> Option<bool> {
        match expr.strip_parens() {
            Expr::Bool(b) => Some(*b),
            Expr::Nil => Some(false),
            Expr::Num(_) | Expr::Str(_) => Some(true),
            Expr::UnOp { op: UnOp::Not, expr } => Some(!self.eval_cond_bool(expr)?),
            Expr::BinOp { op, left, right } => {
                let ir_op = IrBinOp::from_ast(*op)?;
                if !ir_op.is_cmp() {
                    return None;
                }
                let l = self.eval_int_expr(left)?;
                let r = self.eval_int_expr(right)?;
                Some(match ir_op {
                    IrBinOp::Eq => l == r,
                    IrBinOp::Ne => l != r,
                    IrBinOp::Lt => l < r,
                    IrBinOp::Le => l <= r,
                    IrBinOp::Gt => l > r,
                    IrBinOp::Ge => l >= r,
                    _ => return None,
                })
            }
            Expr::Ident(id) => {
                if let Some(HVal::Bool(b)) = self.env.get(id) {
                    return Some(*b);
                }
                None
            }
            _ => None,
        }
    }

    fn snapshot_hval(&mut self, v: HVal) -> HVal {
        if let HVal::Slot(r) = v {
            if let Some(&c) = self.local_consts.get(&r) {
                return HVal::Int(c);
            }
            if !self.disable_state_consts && !self.written_slots.contains(&r) {
                if let Some(&c) = self.state.consts.get(&r) {
                    self.cond_dep_slots.insert(r);
                    return HVal::Int(c);
                }
            }
            let tmp = self.alloc_tmp();
            self.out_ops.push(IrOp::Move {
                dst: tmp,
                src: IrVal::Reg(r),
            });
            HVal::Ir(IrVal::Reg(tmp))
        } else {
            v
        }
    }

    fn hval_to_ir(&mut self, v: HVal) -> IrVal {
        match v {
            HVal::Int(i) => IrVal::Const(ConstVal::Num(i as f64)),
            HVal::Bool(b) => IrVal::Const(ConstVal::Bool(b)),
            HVal::Slot(r) => IrVal::Reg(r),
            HVal::Ir(v) => v,
        }
    }

    fn emit_store_slot(&mut self, dst: u32, v: HVal) {
        self.written_slots.insert(dst);
        match &v {
            HVal::Int(i) => {
                self.local_consts.insert(dst, *i);
                self.local_truthy.insert(dst, true);
            }
            HVal::Bool(b) => {
                self.local_consts.remove(&dst);
                self.local_truthy.insert(dst, *b);
            }
            HVal::Ir(IrVal::Const(ConstVal::Bool(b))) => {
                self.local_consts.remove(&dst);
                self.local_truthy.insert(dst, *b);
            }
            HVal::Ir(IrVal::Const(ConstVal::Nil)) => {
                self.local_consts.remove(&dst);
                self.local_truthy.insert(dst, false);
            }
            _ => {
                self.local_consts.remove(&dst);
                self.local_truthy.remove(&dst);
            }
        }
        match v {
            HVal::Int(i) => {
                self.out_ops.push(IrOp::Move {
                    dst,
                    src: IrVal::Const(ConstVal::Num(i as f64)),
                });
            }
            HVal::Bool(b) => {
                self.out_ops.push(IrOp::Move {
                    dst,
                    src: IrVal::Const(ConstVal::Bool(b)),
                });
            }
            HVal::Slot(r) => {
                if r == dst {
                    return;
                }
                self.out_ops.push(IrOp::Move {
                    dst,
                    src: IrVal::Reg(r),
                });
            }
            HVal::Ir(v) => {
                if matches!(&v, IrVal::Reg(r) if *r == dst) {
                    return;
                }
                self.out_ops.push(IrOp::Move { dst, src: v });
            }
        }
    }

    fn hval_known_int(&mut self, v: &HVal) -> Option<i64> {
        match v {
            HVal::Int(i) => Some(*i),
            HVal::Slot(r) => {
                if let Some(&c) = self.local_consts.get(r) {
                    Some(c)
                } else if !self.disable_state_consts && !self.written_slots.contains(r) {
                    let c = self.state.consts.get(r).copied();
                    if c.is_some() {
                        self.cond_dep_slots.insert(*r);
                    }
                    c
                } else {
                    None
                }
            }
            HVal::Ir(IrVal::Const(ConstVal::Num(n))) if n.is_finite() && n.fract() == 0.0 => {
                Some(*n as i64)
            }
            _ => None,
        }
    }

    fn binop_hval(&mut self, op: IrBinOp, lhs: HVal, rhs: HVal) -> HVal {
        let lhs = match self.hval_known_int(&lhs) {
            Some(v) => HVal::Int(v),
            None => lhs,
        };
        let rhs = match self.hval_known_int(&rhs) {
            Some(v) => HVal::Int(v),
            None => rhs,
        };
        if let (HVal::Int(a), HVal::Int(b)) = (&lhs, &rhs) {
            if op.is_cmp() {
                let res = match op {
                    IrBinOp::Eq => *a == *b,
                    IrBinOp::Ne => *a != *b,
                    IrBinOp::Lt => *a < *b,
                    IrBinOp::Le => *a <= *b,
                    IrBinOp::Gt => *a > *b,
                    IrBinOp::Ge => *a >= *b,
                    _ => false,
                };
                return HVal::Bool(res);
            }
            if let Some(v) = eval_binop_i64(op, *a, *b) {
                return HVal::Int(v);
            }
        }
        let l = self.hval_to_ir(lhs);
        let r = self.hval_to_ir(rhs);
        let tmp = self.alloc_tmp();
        self.out_ops.push(IrOp::BinOp {
            dst: tmp,
            op,
            lhs: l,
            rhs: r,
        });
        HVal::Ir(IrVal::Reg(tmp))
    }

    fn eval_const_expr(&mut self, expr: &Expr) -> Option<Val> {
        match expr.strip_parens() {
            Expr::Index { base, key } => {
                let bn = base.as_ident()?;
                match self.role_of(bn) {
                    Some(VmRole::ConstCol(c)) => {
                        let off = extract_pc_offset(key, &self.ctx.factory.roles)?;
                        let idx = (self.pc_cur + off as i64).max(0) as usize;
                        Some(self.ctx.decode_const(c, idx))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<HVal, String> {
        match expr.strip_parens() {
            Expr::Nil => Ok(HVal::Ir(IrVal::Const(ConstVal::Nil))),
            Expr::Bool(b) => Ok(HVal::Bool(*b)),
            Expr::Num(n) => {
                if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.0e15 {
                    Ok(HVal::Int(*n as i64))
                } else {
                    Ok(HVal::Ir(IrVal::Const(ConstVal::Num(*n))))
                }
            }
            Expr::Str(s) => Ok(HVal::Ir(IrVal::Const(ConstVal::Str(s.clone())))),
            Expr::Vararg => Ok(HVal::Ir(IrVal::Vararg)),
            Expr::Ident(id) => {
                if let Some(v) = self.env.get(id).cloned() {
                    return Ok(v);
                }
                match self.role_of(id) {
                    Some(VmRole::Pc) => return Ok(HVal::Int(self.pc_cur)),
                    Some(VmRole::StackPtr) => return Ok(HVal::Int(self.sp)),
                    Some(VmRole::DispId) => return Ok(HVal::Int(self.disp_id as i64)),
                    Some(VmRole::Env) => return Ok(HVal::Ir(IrVal::Env)),
                    Some(VmRole::Chunk) => return Ok(HVal::Ir(IrVal::Chunk)),
                    Some(VmRole::RuntimeTable) => return Ok(HVal::Ir(IrVal::RuntimeTable)),
                    Some(VmRole::KeyReg(k)) => return Ok(HVal::Ir(IrVal::KeyReg(k))),
                    Some(VmRole::IntCol(c)) => {
                        return Ok(HVal::Ir(IrVal::VmInternal(format!("INTCOL{}", c))));
                    }
                    Some(VmRole::ConstCol(c)) => {
                        return Ok(HVal::Ir(IrVal::VmInternal(format!("CONSTCOL{}", c))));
                    }
                    Some(VmRole::RegFile) => {
                        return Ok(HVal::Ir(IrVal::VmInternal("REGFILE".into())));
                    }
                    Some(VmRole::Builtin(_)) => {
                        return Err(format!("bare builtin '{}' in expression", id));
                    }
                    Some(VmRole::Upvals) | Some(VmRole::OpenUpvals)
                    | Some(VmRole::VarargUpvals) | Some(VmRole::ForIterHelper) => {
                        return Err(format!("special VM ident '{}' in generic expr", id));
                    }
                    _ => {}
                }
                if let Some(v) = self.ctx.param_ints.get(id) {
                    return Ok(HVal::Int(*v));
                }
                Err(format!("unresolved ident '{}' in expr", id))
            }
            Expr::UnOp { op, expr } => {
                let v = self.eval_expr(expr)?;
                match (op, &v) {
                    (UnOp::Neg, HVal::Int(i)) => Ok(HVal::Int(i.wrapping_neg())),
                    (UnOp::Not, HVal::Bool(b)) => Ok(HVal::Bool(!*b)),
                    (UnOp::Not, HVal::Int(_)) => Ok(HVal::Bool(false)),
                    _ => {
                        let val = self.hval_to_ir(v);
                        let tmp = self.alloc_tmp();
                        self.out_ops.push(IrOp::UnOp {
                            dst: tmp,
                            op: match op {
                                UnOp::Neg => IrUnOp::Neg,
                                UnOp::Not => IrUnOp::Not,
                                UnOp::Len => IrUnOp::Len,
                            },
                            val,
                        });
                        Ok(HVal::Ir(IrVal::Reg(tmp)))
                    }
                }
            }
            Expr::BinOp { op, left, right } => {
                let l = self.eval_expr(left)?;
                let r = self.eval_expr(right)?;
                if matches!(op, BinOp::And | BinOp::Or) {
                    let truthy = match &l {
                        HVal::Int(_) => Some(true),
                        HVal::Bool(b) => Some(*b),
                        HVal::Ir(IrVal::Const(ConstVal::Nil)) => Some(false),
                        HVal::Ir(IrVal::Const(ConstVal::Bool(b))) => Some(*b),
                        HVal::Ir(IrVal::Const(_)) => Some(true),
                        _ => None,
                    };
                    let Some(lt) = truthy else {
                        return Err("runtime short-circuit op in handler".into());
                    };
                    if *op == BinOp::And {
                        if lt { return self.eval_expr(right); } else { return Ok(l); }
                    } else {
                        if lt { return Ok(l); } else { return self.eval_expr(right); }
                    }
                }
                let ir_op = match op {
                    BinOp::Add => IrBinOp::Add,
                    BinOp::Sub => IrBinOp::Sub,
                    BinOp::Mul => IrBinOp::Mul,
                    BinOp::Div => IrBinOp::Div,
                    BinOp::FloorDiv => IrBinOp::FloorDiv,
                    BinOp::Mod => IrBinOp::Mod,
                    BinOp::Pow => IrBinOp::Pow,
                    BinOp::Concat => IrBinOp::Concat,
                    BinOp::Eq => IrBinOp::Eq,
                    BinOp::Ne => IrBinOp::Ne,
                    BinOp::Lt => IrBinOp::Lt,
                    BinOp::Le => IrBinOp::Le,
                    BinOp::Gt => IrBinOp::Gt,
                    BinOp::Ge => IrBinOp::Ge,
                    BinOp::And | BinOp::Or => unreachable!(),
                };
                Ok(self.binop_hval(ir_op, l, r))
            }
            Expr::Index { base, key } => {
                if let Some(bn) = base.as_ident() {
                    match self.role_of(bn) {
                        Some(VmRole::IntCol(c)) => {
                            let off = extract_pc_offset(key, &self.ctx.factory.roles)
                                .ok_or_else(|| "non-pc intcol index".to_string())?;
                            let v = self.read_col(c, self.pc_cur + off as i64);
                            return Ok(HVal::Int(v));
                        }
                        Some(VmRole::ConstCol(c)) => {
                            let off = extract_pc_offset(key, &self.ctx.factory.roles)
                                .ok_or_else(|| "non-pc constcol index".to_string())?;
                            let idx = (self.pc_cur + off as i64).max(0) as usize;
                            let v = self.ctx.decode_const(c, idx);
                            let cv = self.ctx.val_to_const(v);
                            return Ok(HVal::Ir(IrVal::Const(cv)));
                        }
                        Some(VmRole::RegFile) => {
                            let k = self
                                .eval_int_expr(key)
                                .ok_or_else(|| format!("non-constant regfile index {:?}", key))?;
                            if k < 0 {
                                // Out-of-frame negative stack slots read as Lua nil (`b[-k]` unset).
                                return Ok(HVal::Ir(IrVal::Const(ConstVal::Nil)));
                            }
                            return Ok(HVal::Slot(k as u32));
                        }
                        Some(VmRole::Upvals) => {
                            return Err("upvals index in generic expr".into());
                        }
                        _ => {}
                    }
                }
                let b = self.eval_expr(base)?;
                let k = self.eval_expr(key)?;
                let bv = self.hval_to_ir(b);
                let kv = self.hval_to_ir(k);
                if matches!(bv, IrVal::RuntimeTable) {
                    let key_str = match &kv {
                        IrVal::Const(ConstVal::Num(n))
                            if n.is_finite() && n.fract() == 0.0 =>
                        {
                            Some(format!("{}", *n as i64))
                        }
                        IrVal::Const(ConstVal::Str(s)) => {
                            Some(String::from_utf8_lossy(s).into_owned())
                        }
                        _ => None,
                    };
                    if let Some(ks) = key_str {
                        match self.ctx.session.outer_roles.get(&ks) {
                            Some(OuterEntryRole::Builtin(BuiltinId::Getfenv)) => {
                                return Ok(HVal::Ir(IrVal::Env));
                            }
                            Some(OuterEntryRole::Builtin(bid)) => {
                                return Ok(HVal::Ir(IrVal::Const(ConstVal::Builtin(*bid))));
                            }
                            _ => {
                                return Ok(HVal::Ir(IrVal::RuntimeField(ks)));
                            }
                        }
                    }
                }
                let tmp = self.alloc_tmp();
                if matches!(bv, IrVal::Env) {
                    self.out_ops.push(IrOp::LoadGlobal { dst: tmp, key: kv });
                } else {
                    self.out_ops.push(IrOp::GetTable { dst: tmp, tbl: bv, key: kv });
                }
                Ok(HVal::Ir(IrVal::Reg(tmp)))
            }
            Expr::Field { base, field } => {
                let b = self.eval_expr(base)?;
                let bv = self.hval_to_ir(b);
                if matches!(bv, IrVal::RuntimeTable) {
                    match self.ctx.session.outer_roles.get(field) {
                        Some(OuterEntryRole::Builtin(BuiltinId::Getfenv)) => {
                            return Ok(HVal::Ir(IrVal::Env));
                        }
                        Some(OuterEntryRole::Builtin(bid)) => {
                            return Ok(HVal::Ir(IrVal::Const(ConstVal::Builtin(*bid))));
                        }
                        _ => {
                            return Ok(HVal::Ir(IrVal::RuntimeField(field.clone())));
                        }
                    }
                }
                let tmp = self.alloc_tmp();
                let kv = IrVal::Const(ConstVal::Str(field.as_bytes().to_vec()));
                if matches!(bv, IrVal::Env) {
                    self.out_ops.push(IrOp::LoadGlobal { dst: tmp, key: kv });
                } else {
                    self.out_ops.push(IrOp::GetTable { dst: tmp, tbl: bv, key: kv });
                }
                Ok(HVal::Ir(IrVal::Reg(tmp)))
            }
            Expr::Table(fields) => {
                if fields.is_empty() {
                    let tmp = self.alloc_tmp();
                    self.out_ops.push(IrOp::NewTable { dst: tmp });
                    return Ok(HVal::Ir(IrVal::Reg(tmp)));
                }
                Err("non-empty table constructor in generic expr".into())
            }
            Expr::Call { func, args } => {
                if let Some(fname) = func.as_ident() {
                    if let Some(bid) = self.builtin_role(fname) {
                        let mut int_args = Vec::with_capacity(args.len());
                        let mut all_int = true;
                        for a in args {
                            if let Some(v) = self.eval_int_expr(a) {
                                int_args.push(v);
                            } else {
                                all_int = false;
                                break;
                            }
                        }
                        if all_int {
                            if let Some(v) = self.fold_builtin_int(bid, &int_args) {
                                return Ok(HVal::Int(v));
                            }
                        }
                        if let Some(bop) = IrBinOp::from_bit32(bid) {
                            if args.len() == 2 {
                                let l = self.eval_expr(&args[0])?;
                                let r = self.eval_expr(&args[1])?;
                                return Ok(self.binop_hval(bop, l, r));
                            }
                            if args.len() > 2
                                && matches!(
                                    bid,
                                    BuiltinId::Bit32Bxor | BuiltinId::Bit32Band | BuiltinId::Bit32Bor
                                )
                            {
                                let mut acc = self.eval_expr(&args[0])?;
                                for a in &args[1..] {
                                    let r = self.eval_expr(a)?;
                                    acc = self.binop_hval(bop, acc, r);
                                }
                                return Ok(acc);
                            }
                        }
                        if bid == BuiltinId::Bit32Bnot && args.len() == 1 {
                            let v = self.eval_expr(&args[0])?;
                            let iv = self.hval_to_ir(v);
                            let tmp = self.alloc_tmp();
                            self.out_ops.push(IrOp::UnOp {
                                dst: tmp,
                                op: IrUnOp::BitNot,
                                val: iv,
                            });
                            return Ok(HVal::Ir(IrVal::Reg(tmp)));
                        }
                        let mut iargs = Vec::with_capacity(args.len());
                        for a in args {
                            let v = self.eval_expr(a)?;
                            iargs.push(self.hval_to_ir(v));
                        }
                        let tmp = self.alloc_tmp();
                        self.out_ops.push(IrOp::BuiltinCall {
                            dst: Some(tmp),
                            builtin: bid,
                            args: iargs,
                        });
                        return Ok(HVal::Ir(IrVal::Reg(tmp)));
                    }
                }
                let f = self.eval_expr(func)?;
                let fv = self.hval_to_ir(f);
                let mut iargs = Vec::with_capacity(args.len());
                for a in args {
                    let v = self.eval_expr(a)?;
                    iargs.push(self.hval_to_ir(v));
                }
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::Call {
                    func: fv,
                    args: CallArgs::Fixed(iargs),
                    rets: CallRets::Single(tmp),
                });
                Ok(HVal::Ir(IrVal::Reg(tmp)))
            }
            Expr::MethodCall { .. } => Err("method call in generic handler".into()),
            Expr::IfExpr { cond, then_expr, elseifs, else_expr } => {
                if elseifs.is_empty() {
                    if let Some(c) = self.eval_cond_bool(cond) {
                        return if c {
                            self.eval_expr(then_expr)
                        } else {
                            self.eval_expr(else_expr)
                        };
                    }
                }
                Err("runtime if-expression in generic handler".into())
            }
            Expr::Paren(inner) => self.eval_expr(inner),
            Expr::Func(_) => Err("function literal in handler".into()),
        }
    }

    fn store_target(&mut self, target: &Expr, val: HVal) -> Result<(), String> {
        match target.strip_parens() {
            Expr::Ident(tn) => {
                if self.is_sp(tn) {
                    let iv = self.hval_as_int(&val)?;
                    self.sp = iv;
                    return Ok(());
                }
                if self.is_pc(tn) {
                    let iv = self.hval_as_int(&val)?;
                    self.pc_cur = iv;
                    return Ok(());
                }
                if self.role_of(tn) == Some(VmRole::DispId) {
                    return Err("direct DispId assignment".into());
                }
                if self.key_role(tn).is_some() {
                    let v = self.hval_to_ir(val);
                    let k = self.key_role(tn).unwrap_or(0);
                    self.out_ops.push(IrOp::SetKey { key_idx: k, val: v });
                    return Ok(());
                }
                let snap = self.snapshot_hval(val);
                self.env.insert(tn.to_string(), snap);
                Ok(())
            }
            Expr::Index { base, key } => {
                if let Some(bn) = base.as_ident() {
                    if self.is_regfile(bn) {
                        let idx = self
                            .eval_int_expr(key)
                            .ok_or_else(|| format!("non-constant regfile store idx {:?}", key))?;
                        if idx < 0 {
                            return Err(format!("negative regfile store idx {}", idx));
                        }
                        let dst = idx as u32;
                        self.emit_store_slot(dst, val);
                        return Ok(());
                    }
                    if self.role_of(bn) == Some(VmRole::Env) {
                        let kv = self.eval_expr(key)?;
                        let kvi = self.hval_to_ir(kv);
                        let vi = self.hval_to_ir(val);
                        self.out_ops.push(IrOp::SetGlobal { key: kvi, val: vi });
                        return Ok(());
                    }
                }
                let b = self.eval_expr(base)?;
                let k = self.eval_expr(key)?;
                let bv = self.hval_to_ir(b);
                let kv = self.hval_to_ir(k);
                let vv = self.hval_to_ir(val);
                if matches!(bv, IrVal::Env) {
                    self.out_ops.push(IrOp::SetGlobal { key: kv, val: vv });
                } else {
                    self.out_ops.push(IrOp::SetTable { tbl: bv, key: kv, val: vv });
                }
                Ok(())
            }
            Expr::Field { base, field } => {
                let b = self.eval_expr(base)?;
                let bv = self.hval_to_ir(b);
                let kvi = IrVal::Const(ConstVal::Str(field.as_bytes().to_vec()));
                let vi = self.hval_to_ir(val);
                if matches!(bv, IrVal::Env) {
                    self.out_ops.push(IrOp::SetGlobal { key: kvi, val: vi });
                } else {
                    self.out_ops.push(IrOp::SetTable { tbl: bv, key: kvi, val: vi });
                }
                Ok(())
            }
            _ => Err(format!("unsupported assign target {:?}", target)),
        }
    }

    fn hval_as_int(&self, v: &HVal) -> Result<i64, String> {
        match v {
            HVal::Int(i) => Ok(*i),
            HVal::Ir(IrVal::Const(ConstVal::Num(n))) if n.is_finite() && n.fract() == 0.0 => {
                Ok(*n as i64)
            }
            _ => Err(format!("expected compile-time int, got {:?}", v)),
        }
    }

    fn exec_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Local { names, values } => {
                let mut vals = Vec::with_capacity(names.len());
                for v in values.iter() {
                    vals.push(self.eval_expr(v)?);
                }
                for (i, n) in names.iter().enumerate() {
                    let hv = vals
                        .get(i)
                        .cloned()
                        .unwrap_or(HVal::Ir(IrVal::Const(ConstVal::Nil)));
                    let snap = self.snapshot_hval(hv);
                    self.env.insert(n.clone(), snap);
                }
                Ok(())
            }
            Stmt::Assign { targets, values } => {
                let mut rhs = Vec::with_capacity(targets.len());
                for (i, _) in targets.iter().enumerate() {
                    if let Some(v) = values.get(i) {
                        let hv = self.eval_expr(v)?;
                        let hv = if targets.len() > 1 || values.len() > 1 {
                            self.snapshot_hval(hv)
                        } else {
                            hv
                        };
                        rhs.push(hv);
                    } else {
                        rhs.push(HVal::Ir(IrVal::Const(ConstVal::Nil)));
                    }
                }
                for (i, t) in targets.iter().enumerate() {
                    let v = rhs
                        .get(i)
                        .cloned()
                        .unwrap_or(HVal::Ir(IrVal::Const(ConstVal::Nil)));
                    self.store_target(t, v)?;
                }
                Ok(())
            }
            Stmt::CompoundAssign { target, op, value } => {
                let rhs = self.eval_expr(value)?;
                match target.strip_parens() {
                    Expr::Ident(tn) if self.is_sp(tn) => {
                        let r = self.hval_as_int(&rhs)?;
                        self.sp = match op {
                            CompoundOp::Add => self.sp.wrapping_add(r),
                            CompoundOp::Sub => self.sp.wrapping_sub(r),
                            CompoundOp::Mul => self.sp.wrapping_mul(r),
                            others => {
                                return Err(format!("unsupported sp compound op {:?}", others))
                            }
                        };
                        Ok(())
                    }
                    Expr::Ident(tn) if self.is_pc(tn) => {
                        let r = self.hval_as_int(&rhs)?;
                        match op {
                            CompoundOp::Add => self.pc_cur = self.pc_cur.wrapping_add(r),
                            CompoundOp::Sub => self.pc_cur = self.pc_cur.wrapping_sub(r),
                            _ => return Err("unsupported pc compound op".into()),
                        }
                        Ok(())
                    }
                    Expr::Ident(tn) => {
                        let lhs = self
                            .env
                            .get(tn)
                            .cloned()
                            .ok_or_else(|| format!("compound assign to unknown '{}'", tn))?;
                        let bop = compound_to_binop(*op)
                            .ok_or_else(|| format!("unsupported compound op {:?}", op))?;
                        let res = self.binop_hval(bop, lhs, rhs);
                        let snap = self.snapshot_hval(res);
                        self.env.insert(tn.clone(), snap);
                        Ok(())
                    }
                    Expr::Index { .. } => {
                        let lhs = self.eval_expr(target)?;
                        let bop = compound_to_binop(*op)
                            .ok_or_else(|| format!("unsupported compound op {:?}", op))?;
                        let res = self.binop_hval(bop, lhs, rhs);
                        self.store_target(target, res)
                    }
                    _ => Err(format!("unsupported compound target {:?}", target)),
                }
            }
            Stmt::Do(b) => {
                for s in b {
                    self.exec_stmt(s)?;
                }
                Ok(())
            }
            _ => Err(format!(
                "unsupported stmt in straight-line handler: {:?}",
                stmt
            )),
        }
    }
}

fn compound_to_binop(op: CompoundOp) -> Option<IrBinOp> {
    Some(match op {
        CompoundOp::Add => IrBinOp::Add,
        CompoundOp::Sub => IrBinOp::Sub,
        CompoundOp::Mul => IrBinOp::Mul,
        CompoundOp::Div => IrBinOp::Div,
        CompoundOp::FloorDiv => IrBinOp::FloorDiv,
        CompoundOp::Mod => IrBinOp::Mod,
        CompoundOp::Pow => IrBinOp::Pow,
        CompoundOp::Concat => IrBinOp::Concat,
    })
}

impl<'x, 'a, 'b> SiteDec<'x, 'a, 'b> {
fn static_cond_value(&mut self, cond: &Expr) -> Option<bool> {
        match cond.strip_parens() {
            Expr::UnOp { op: UnOp::Not, expr } => Some(!self.static_cond_value(expr)?),
            Expr::Index { base, key } => {
                let bn = base.as_ident()?;
                if !self.is_regfile(bn) {
                    return None;
                }
                let k = self.eval_int_expr(key)?;
                if k < 0 {
                    return None;
                }
                let slot = k as u32;
                if self.disable_static_cond {
                    return None;
                }
                if let Some(&b) = self.local_truthy.get(&slot) {
                    return Some(b);
                }
                if let Some(&v) = self.local_consts.get(&slot) {
                    let _ = v;
                    return Some(true);
                }
                if !self.written_slots.contains(&slot) {
                    if self.state.consts.contains_key(&slot)
                        || self.state.strs.contains_key(&slot)
                        || self.state.table_id.contains_key(&slot)
                        || self.state.obj_id.contains_key(&slot)
                        || self.state.known_fn.contains_key(&slot)
                        || self.state.known_builtin.contains_key(&slot)
                        || self.state.proto_ref.contains_key(&slot)
                        || self.state.floats.contains_key(&slot)
                    {
                        self.cond_dep_slots.insert(slot);
                        return Some(true);
                    }
                    if let Some(&b) = self.state.truthy.get(&slot) {
                        self.cond_dep_slots.insert(slot);
                        return Some(b);
                    }
                }
                None
            }
            _ => None,
        }
    }

fn eval_stack_read_cond(&mut self, cond: &Expr) -> Option<IrCond> {
    match cond.strip_parens() {
        Expr::UnOp { op: UnOp::Not, expr } => {
            let c = self.eval_stack_read_cond(expr)?;
            Some(c.invert())
        }
        Expr::Index { base, key } => {
            let bn = base.as_ident()?;
            if self.is_regfile(bn) {
                let k = self.eval_int_expr(key)?;
                if k == self.sp {
                    return Some(IrCond::Truthy(IrVal::Reg(self.sp.max(0) as u32)));
                }
                return Some(IrCond::Truthy(IrVal::Reg(k.max(0) as u32)));
            }
            None
        }
        _ => None,
    }
}

fn branch_effect_scan(
    &mut self,
    stmts: &[Stmt],
    mut pc_v: i64,
    mut sp_v: i64,
) -> Option<(i64, i64)> {
    for s in stmts {
        match s {
            Stmt::Assign { targets, values } => {
                for (i, t) in targets.iter().enumerate() {
                    let Some(v) = values.get(i) else { continue };
                    if let Some(tn) = t.as_ident() {
                        if self.is_pc(tn) {
                            let saved_pc = self.pc_cur;
                            let saved_sp = self.sp;
                            self.pc_cur = pc_v;
                            self.sp = sp_v;
                            let nv = self.eval_int_expr(v);
                            self.pc_cur = saved_pc;
                            self.sp = saved_sp;
                            pc_v = nv?;
                        } else if self.is_sp(tn) {
                            let saved_pc = self.pc_cur;
                            let saved_sp = self.sp;
                            self.pc_cur = pc_v;
                            self.sp = sp_v;
                            let nv = self.eval_int_expr(v);
                            self.pc_cur = saved_pc;
                            self.sp = saved_sp;
                            sp_v = nv?;
                        }
                    }
                }
            }
            Stmt::CompoundAssign { target, op, value } => {
                if let Some(tn) = target.as_ident() {
                    if self.is_pc(tn) || self.is_sp(tn) {
                        let saved_pc = self.pc_cur;
                        let saved_sp = self.sp;
                        self.pc_cur = pc_v;
                        self.sp = sp_v;
                        let nv = self.eval_int_expr(value);
                        self.pc_cur = saved_pc;
                        self.sp = saved_sp;
                        let nv = nv?;
                        let delta = match op {
                            CompoundOp::Add => nv,
                            CompoundOp::Sub => -nv,
                            _ => return None,
                        };
                        if self.is_pc(tn) {
                            pc_v = pc_v + delta;
                        } else {
                            sp_v = sp_v + delta;
                        }
                    }
                } else {
                    return None;
                }
            }
            Stmt::Do(b) => {
                let (p, s) = self.branch_effect_scan(b, pc_v, sp_v)?;
                pc_v = p;
                sp_v = s;
            }
            Stmt::Local { .. } => {}
            _ => return None,
        }
    }
    Some((pc_v, sp_v))
}

fn simulate_branch_pc_sp(&mut self, stmts: &[Stmt]) -> Option<(i64, i64)> {
    // Allow assigning ordinary local variables as scratch (e.g., `o = 1`), but only track Pc / sp.
    let env_save = self.env.clone();
    let res = self.branch_effect_scan(stmts, self.pc_cur, self.sp);
    *self.env = env_save;
    res
}

fn try_cond_handler(&mut self, stmts: &[Stmt]) -> Result<Option<StackRawTerm>, String> {
    // Pattern A: single top-level `if cond then ... else ... end`
    if stmts.len() == 1 {
        if let Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        } = &stmts[0]
        {
            if elseifs.is_empty() {
                let Some(ir_cond) = self.eval_stack_read_cond(cond) else {
                    return Ok(None);
                };
                let (mut t_pc, mut t_sp) = (self.pc_cur, self.sp);
                let mut then_ok = true;
                if let Some((p, s)) = self.simulate_branch_pc_sp(then_body) {
                    t_pc = p;
                    t_sp = s;
                } else {
                    then_ok = false;
                }
                let (mut e_pc, mut e_sp) = (self.pc_cur, self.sp);
                let mut else_ok = true;
                if let Some(eb) = else_body {
                    if let Some((p, s)) = self.simulate_branch_pc_sp(eb) {
                        e_pc = p;
                        e_sp = s;
                    } else {
                        else_ok = false;
                    }
                }
                if then_ok && else_ok {
                    if let Some(tv) = self.static_cond_value(cond) {
                        return Ok(Some(StackRawTerm::Jump {
                            disp: self.disp_id,
                            pc: if tv { (t_pc + 1).max(0) as usize } else { (e_pc + 1).max(0) as usize },
                            sp: if tv { t_sp } else { e_sp },
                        }));
                    }
                    return Ok(Some(StackRawTerm::CondJump {
                        cond: ir_cond,
                        then_t: (self.disp_id, (t_pc + 1).max(0) as usize, t_sp),
                        else_t: (self.disp_id, (e_pc + 1).max(0) as usize, e_sp),
                    }));
                }
            }
        }
    }

    // Pattern B: `E, b = if C[b] then ... else ... end, ...` (multi-target with one IfExpr)
    for stmt in stmts {
        if let Stmt::Assign { targets, values } = stmt {
            for (i, v) in values.iter().enumerate() {
                if let Expr::IfExpr {
                    cond,
                    then_expr,
                    elseifs,
                    else_expr,
                } = v.strip_parens()
                {
                    if !elseifs.is_empty() {
                        continue;
                    }
                    let Some(tgt) = targets.get(i) else { continue };
                    let Some(tname) = tgt.as_ident() else { continue };
                    if !self.is_pc(tname) {
                        continue;
                    }
                    let Some(ir_cond) = self.eval_stack_read_cond(cond) else {
                        continue;
                    };
                    // Evaluate branch pc values relative to current pc.
                    let save_pc = self.pc_cur;
                    let then_pc = self.eval_int_expr(then_expr);
                    let else_pc = self.eval_int_expr(else_expr);
                    self.pc_cur = save_pc;
                    let (Some(tp), Some(ep)) = (then_pc, else_pc) else {
                        return Ok(None);
                    };
                    let mut t_sp = self.sp;
                    let mut e_sp = self.sp;
                    // Any remaining targets may include StackPtr; evaluate with each branch branch
                    // (currently stack delta expressions are branch-independent in these patterns).
                    for (j, t2) in targets.iter().enumerate() {
                        if j == i {
                            continue;
                        }
                        if let Some(tn2) = t2.as_ident() {
                            if self.is_sp(tn2) {
                                if let Some(v2) = values.get(j) {
                                    let save_sp = self.sp;
                                    let save_pc = self.pc_cur;
                                    if let Some(nv) = self.eval_int_expr(v2) {
                                        t_sp = nv;
                                        e_sp = nv;
                                    }
                                    self.sp = save_sp;
                                    self.pc_cur = save_pc;
                                }
                            }
                        }
                    }
                    if let Some(tv) = self.static_cond_value(cond) {
                        return Ok(Some(StackRawTerm::Jump {
                            disp: self.disp_id,
                            pc: if tv { (tp + 1).max(0) as usize } else { (ep + 1).max(0) as usize },
                            sp: if tv { t_sp } else { e_sp },
                        }));
                    }
                    return Ok(Some(StackRawTerm::CondJump {
                        cond: ir_cond,
                        then_t: (self.disp_id, (tp + 1).max(0) as usize, t_sp),
                        else_t: (self.disp_id, (ep + 1).max(0) as usize, e_sp),
                    }));
                }
            }
        }
    }

    // Pattern C: `E = if C[b] then ... else ... end` (no sp change)
    for stmt in stmts {
        if let Stmt::Assign { targets, values } = stmt {
            for (i, v) in values.iter().enumerate() {
                if let Expr::IfExpr {
                    cond,
                    then_expr,
                    elseifs,
                    else_expr,
                } = v.strip_parens()
                {
                    if !elseifs.is_empty() {
                        continue;
                    }
                    let Some(tname) = targets.get(i).and_then(|t| t.as_ident()) else { continue };
                    if !self.is_pc(tname) {
                        // Could be `E,b = IfExpr, ...` handled above; skip others here.
                        continue;
                    }
                    let Some(ir_cond) = self.eval_stack_read_cond(cond) else { continue };
                    let tp = self.eval_int_expr(then_expr);
                    let ep = self.eval_int_expr(else_expr);
                    if let (Some(tp), Some(ep)) = (tp, ep) {
                        if let Some(tv) = self.static_cond_value(cond) {
                            return Ok(Some(StackRawTerm::Jump {
                                disp: self.disp_id,
                                pc: if tv { (tp + 1).max(0) as usize } else { (ep + 1).max(0) as usize },
                                sp: self.sp,
                            }));
                        }
                        return Ok(Some(StackRawTerm::CondJump {
                            cond: ir_cond,
                            then_t: (self.disp_id, (tp + 1).max(0) as usize, self.sp),
                            else_t: (self.disp_id, (ep + 1).max(0) as usize, self.sp),
                        }));
                    }
                }
            }
        }
    }
    Ok(None)
}

fn stmt_contains_return(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Return(_) => true,
        Stmt::If { then_body, elseifs, else_body, .. } => {
            Self::stmt_contains_return(then_body)
                || elseifs.iter().any(|(_, b)| Self::stmt_contains_return(b))
                || else_body.as_ref().map_or(false, |b| Self::stmt_contains_return(b))
        }
        Stmt::Do(b) => Self::stmt_contains_return(b),
        _ => false,
    })
}

fn try_switch_handler(&mut self, stmts: &[Stmt]) -> Result<Option<StackRawTerm>, String> {
    if !matches!(stmts.last(), Some(Stmt::Break)) {
        return Ok(None);
    }
    let mut found_disp = false;
    let mut new_pc: Option<i64> = None;
    for s in stmts {
        if let Stmt::Assign { targets, values } = s {
            for (i, t) in targets.iter().enumerate() {
                let Some(tn) = t.as_ident() else { continue };
                if self.role_of(tn) == Some(VmRole::DispId) {
                    found_disp = true;
                } else if self.is_pc(tn) {
                    let saved_pc = self.pc_cur;
                    let saved_sp = self.sp;
                    if let Some(v) = values.get(i).and_then(|v| self.eval_int_expr(v)) {
                        new_pc = Some(v);
                    }
                    self.pc_cur = saved_pc;
                    self.sp = saved_sp;
                } else if self.is_sp(tn) {
                    let saved_pc = self.pc_cur;
                    let saved_sp = self.sp;
                    if let Some(v) = values.get(i).and_then(|v| self.eval_int_expr(v)) {
                        self.sp = v;
                    }
                    self.pc_cur = saved_pc;
                    self.sp = saved_sp;
                }
            }
        } else if let Stmt::CompoundAssign { target, op, value } = s {
            if let Some(tn) = target.as_ident() {
                if self.is_sp(tn) {
                    // switch handlers pop the new dispatcher id off the stack
                    if let Some(v) = self.eval_int_expr(value) {
                        let d = match op {
                            CompoundOp::Add => v,
                            CompoundOp::Sub => -v,
                            _ => 0,
                        };
                        // Consume stack pop (sp -= 1)
                        let _ = d;
                    }
                }
            }
        }
    }
    if !found_disp {
        return Ok(None);
    }
    let new_disp = self
        .state
        .consts
        .get(&(self.sp.max(0) as u32))
        .copied()
        .ok_or_else(|| format!("switch handler at pc {}: unknown dispatcher id in stack slot {}", self.site_pc, self.sp))?;
    let target_pc = new_pc.ok_or_else(|| "switch handler missing Pc assignment".to_string())?;
    let new_sp = self.sp - 1;
    Ok(Some(StackRawTerm::Jump {
        disp: new_disp as u32,
        pc: target_pc.max(0) as usize,
        sp: new_sp,
    }))
}

fn try_partial_close_handler(&mut self, stmts: &[Stmt]) -> Result<bool, String> {
    if stmts.len() != 1 {
        return Ok(false);
    }
    let Stmt::If {
        cond,
        then_body,
        elseifs,
        else_body: None,
    } = &stmts[0]
    else {
        return Ok(false);
    };
    if !elseifs.is_empty() {
        return Ok(false);
    }
    let is_open_uv = cond
        .as_ident()
        .map_or(false, |n| self.role_of(n) == Some(VmRole::OpenUpvals));
    if !is_open_uv {
        return Ok(false);
    }
    // Find the register operand: `local r = e[E]` / `local r = <decoded operand expr>`.
    if let Some(Stmt::Local { values, .. }) = then_body.first() {
        if let Some(v) = values.first() {
            if let Some(idx) = self.eval_int_expr(v) {
                self.out_ops.push(IrOp::CloseUpvals {
                    regs: vec![idx.max(0) as u32],
                });
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn try_return_handler(&mut self, stmts: &[Stmt]) -> Result<Option<StackRawTerm>, String> {
    if !matches!(stmts.last(), Some(Stmt::Return(_))) {
        return Ok(None);
    }
    // Only treat as return if there's a return-count variable compared to 0 (standard handler)
    // or the final return unpacks a stack slice.
    let mut count_var: Option<String> = None;
    for s in stmts {
        if let Stmt::If { cond, then_body, .. } = s {
            if matches!(then_body.as_slice(), [Stmt::Return(vals)] if vals.is_empty()) {
                if let Expr::BinOp { op: BinOp::Eq, left, right } = cond.strip_parens() {
                    if right.as_i64() == Some(0) {
                        if let Some(id) = left.as_ident() {
                            count_var = Some(id.to_string());
                        }
                    } else if left.as_i64() == Some(0) {
                        if let Some(id) = right.as_ident() {
                            count_var = Some(id.to_string());
                        }
                    }
                }
            }
        }
    }
    let last_vals = match stmts.last() {
        Some(Stmt::Return(v)) => v,
        _ => return Ok(None),
    };
    // Standard return: `return unpack(C, (b-o)+1, b)` where unpack receives 3 args.
    if last_vals.len() == 1 {
        if let Expr::Call { func, args } = last_vals[0].strip_parens() {
            if let Some(fname) = func.as_ident() {
                if matches!(
                    self.builtin_role(fname),
                    Some(BuiltinId::Unpack) | Some(BuiltinId::TableUnpack)
                ) && args.len() == 3
                {
                    // Evaluate count from variable assignment.
                    let mut count: Option<i64> = None;
                    if let Some(cvar) = &count_var {
                        for s in stmts {
                            match s {
                                Stmt::Assign { targets, values } => {
                                    for (i, t) in targets.iter().enumerate() {
                                        if t.as_ident() == Some(cvar.as_str()) {
                                            if let Some(v) = values.get(i) {
                                                let save_pc = self.pc_cur;
                                                let save_sp = self.sp;
                                                let c = self.eval_int_expr(v);
                                                self.pc_cur = save_pc;
                                                self.sp = save_sp;
                                                if let Some(c) = c {
                                                    count = Some(c);
                                                }
                                            }
                                        }
                                    }
                                }
                                Stmt::Local { names, values } => {
                                    for (i, n) in names.iter().enumerate() {
                                        if n == cvar {
                                            if let Some(v) = values.get(i) {
                                                let save_pc = self.pc_cur;
                                                let save_sp = self.sp;
                                                let c = self.eval_int_expr(v);
                                                self.pc_cur = save_pc;
                                                self.sp = save_sp;
                                                if let Some(c) = c {
                                                    count = Some(c);
                                                }
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    if count.is_none() {
                        // Maybe count expression is embedded directly in unpack base/end:
                        // `(b - o) + 1`: try resolve from args[1] and args[2] if they are constant.
                        if let Some(end) = self.eval_int_expr(&args[2]) {
                            if end == self.sp {
                                if let Some(base) = self.eval_int_expr(&args[1]) {
                                    count = Some(self.sp - base + 1);
                                }
                            }
                        }
                    }
                    let Some(cnt) = count else {
                        return Err(format!("return handler at pc {}: unresolved return count", self.site_pc));
                    };
                    if cnt <= 0 {
                        return Ok(Some(StackRawTerm::Return(ReturnVals::Empty)));
                    }
                    let cnt = cnt.min(256) as u32;
                    let base = (self.sp - cnt as i64 + 1).max(0) as u32;
                    let rv = if cnt == 1 {
                        ReturnVals::Fixed(vec![IrVal::Reg(base)])
                    } else {
                        ReturnVals::Fixed((base..base + cnt).map(IrVal::Reg).collect())
                    };
                    return Ok(Some(StackRawTerm::Return(rv)));
                }
            }
        }
    }
    // Tailcall pattern parsing is handled separately if encountered.
    Err(format!("unrecognized return handler at pc {}", self.site_pc))
}

fn try_tou32_handler(&mut self, stmts: &[Stmt]) -> bool {
    fn has_mod_4294967296(s: &Stmt) -> bool {
        match s {
            Stmt::Repeat { body, .. } => body.iter().any(has_mod_4294967296),
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                values.iter().any(|v| expr_contains_mod_4294967296(v))
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                expr_contains_mod_4294967296(cond)
                    || then_body.iter().any(has_mod_4294967296)
                    || else_body.as_ref().map_or(false, |b| b.iter().any(has_mod_4294967296))
            }
            _ => false,
        }
    }
    fn expr_contains_mod_4294967296(e: &Expr) -> bool {
        match e {
            Expr::BinOp { op: BinOp::Mod, right, .. } => right.as_i64() == Some(4294967296),
            Expr::BinOp { left, right, .. } => {
                expr_contains_mod_4294967296(left) || expr_contains_mod_4294967296(right)
            }
            Expr::UnOp { expr, .. } | Expr::Paren(expr) => expr_contains_mod_4294967296(expr),
            Expr::Call { func, args } => {
                expr_contains_mod_4294967296(func)
                    || args.iter().any(expr_contains_mod_4294967296)
            }
            _ => false,
        }
    }
    if stmts.iter().any(has_mod_4294967296) {
        let dst = self.sp.max(0) as u32;
        self.out_ops.push(IrOp::UnOp {
            dst,
            op: IrUnOp::ToU32,
            val: IrVal::Reg(dst),
        });
        return true;
    }
    false
}

fn expr_has_vararg_table(e: &Expr) -> bool {
    match e {
        Expr::Table(fields) => fields
            .iter()
            .any(|f| matches!(f, TableField::ArrayVal(Expr::Vararg))),
        Expr::Paren(inner) => Self::expr_has_vararg_table(inner),
        _ => false,
    }
}

fn stmts_contain_vararg_table(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
            values.iter().any(Self::expr_has_vararg_table)
        }
        _ => false,
    })
}

fn try_vararg_handler(&mut self, stmts: &[Stmt]) -> Result<bool, String> {
    if !Self::stmts_contain_vararg_table(stmts) {
        return Ok(false);
    }
    // Find a call to TablePack/Select (vararg pack form) or TableMove into RegFile (param copy).
    let mut is_pack = false;
    // Also evaluate operand expressions for move length / select index where non-literal.
    // Parse simple assignments `x = <operand>` to resolve variables.
    let mut simple_ints: HashMap<String, i64> = HashMap::new();
    for s in stmts {
        match s {
            Stmt::Local { names, values } => {
                for (i, v) in values.iter().enumerate() {
                    if let Some(n) = names.get(i) {
                        if let Some(iv) = self.eval_int_expr(v) {
                            simple_ints.insert(n.clone(), iv);
                        }
                    }
                }
            }
            Stmt::Assign { targets, values } => {
                for (i, v) in values.iter().enumerate() {
                    if let Some(n) = targets.get(i).and_then(|t| t.as_ident()) {
                        if let Some(iv) = self.eval_int_expr(v) {
                            simple_ints.insert(n.to_string(), iv);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // Handle nested expressions that reference simple_ints via a small substitution-free
    // recursive evaluator.
    fn eval_operand_in(
        d: &mut SiteDec,
        e: &Expr,
        ints: &HashMap<String, i64>,
    ) -> Option<i64> {
        match e.strip_parens() {
            Expr::Ident(id) => ints.get(id).copied().or_else(|| d.eval_int_expr(e)),
            Expr::Call { func, args } => {
                let fname = func.as_ident()?;
                let bid = d.builtin_role(fname)?;
                let mut vals = Vec::new();
                for a in args {
                    vals.push(eval_operand_in(d, a, ints)?);
                }
                d.fold_builtin_int(bid, &vals)
            }
            Expr::BinOp { op, left, right } => {
                let l = eval_operand_in(d, left, ints)?;
                let r = eval_operand_in(d, right, ints)?;
                match op {
                    BinOp::Add => Some(l + r),
                    BinOp::Sub => Some(l - r),
                    BinOp::Mul => Some(l * r),
                    _ => None,
                }
            }
            Expr::Index { .. } | Expr::Num(_) => d.eval_int_expr(e),
            _ => None,
        }
    }
    // Evaluate vararg length:
    let mut len_val: Option<i64> = None;
    // Pattern: `... table.move(o, 1, LEN, 1, RegFile)` or `table.pack(select(N, ...))`
    fn find_calls(
        d: &mut SiteDec,
        e: &Expr,
        ints: &HashMap<String, i64>,
        is_pack: &mut bool,
        len_val: &mut Option<i64>,
    ) {
        match e.strip_parens() {
            Expr::Call { func, args } => {
                if let Some(fname) = func.as_ident() {
                    match d.builtin_role(fname) {
                        Some(BuiltinId::TablePack) => *is_pack = true,
                        Some(BuiltinId::TableMove) if args.len() == 5 => {
                            if len_val.is_none() {
                                if let Some(n) = eval_operand_in(d, &args[2], ints) {
                                    *len_val = Some(n);
                                }
                            }
                        }
                        Some(BuiltinId::Select) if args.len() >= 2 => {
                            if len_val.is_none() {
                                if let Some(n) = eval_operand_in(d, &args[0], ints) {
                                    *len_val = Some(n);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                for a in args {
                    find_calls(d, a, ints, is_pack, len_val);
                }
            }
            Expr::BinOp { left, right, .. } => {
                find_calls(d, left, ints, is_pack, len_val);
                find_calls(d, right, ints, is_pack, len_val);
            }
            Expr::UnOp { expr, .. } | Expr::Paren(expr) => {
                find_calls(d, expr, ints, is_pack, len_val);
            }
            Expr::Index { base, key } => {
                find_calls(d, base, ints, is_pack, len_val);
                find_calls(d, key, ints, is_pack, len_val);
            }
            Expr::Table(fields) => {
                for f in fields {
                    match f {
                        TableField::ArrayVal(v) | TableField::NameVal(_, v) => {
                            find_calls(d, v, ints, is_pack, len_val);
                        }
                        TableField::KeyVal(k, v) => {
                            find_calls(d, k, ints, is_pack, len_val);
                            find_calls(d, v, ints, is_pack, len_val);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for s in stmts {
        match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                for v in values {
                    find_calls(self, v, &simple_ints, &mut is_pack, &mut len_val);
                }
            }
            Stmt::Call(e) => find_calls(self, e, &simple_ints, &mut is_pack, &mut len_val),
            Stmt::If { cond, then_body, else_body, .. } => {
                // e.g. `if (Z < 128)` shouldn't appear in vararg; skip
                let _ = cond;
                for st in then_body {
                    if let Stmt::Call(e) = st { find_calls(self, e, &simple_ints, &mut is_pack, &mut len_val); }
                    if let Stmt::Local { values, .. } | Stmt::Assign { values, .. } = st {
                        for v in values { find_calls(self, v, &simple_ints, &mut is_pack, &mut len_val); }
                    }
                }
                if let Some(eb) = else_body {
                    for st in eb {
                        if let Stmt::Call(e) = st { find_calls(self, e, &simple_ints, &mut is_pack, &mut len_val); }
                        if let Stmt::Local { values, .. } | Stmt::Assign { values, .. } = st {
                            for v in values { find_calls(self, v, &simple_ints, &mut is_pack, &mut len_val); }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if is_pack {
        // In op6, Select(n, ...) takes n = o (1-based vararg index); fixed count = n - 1.
        let n = len_val.ok_or_else(|| "vararg pack handler: unresolved select/o operand".to_string())?;
        let count = (n - 1).max(0) as u32;
        self.out_ops.push(IrOp::VarargLoad {
            base_reg: 1,
            count,
            pack_rest: true,
        });
    } else {
        let len = len_val.ok_or_else(|| "param-copy handler: unresolved vararg count".to_string())?;
        self.out_ops.push(IrOp::VarargLoad {
            base_reg: 1,
            count: len.max(0) as u32,
            pack_rest: false,
        });
    }
    Ok(true)
}
}




fn extract_pc_offset(expr: &Expr, roles: &crate::vm::VmFactoryRoles) -> Option<i32> {
    match expr.strip_parens() {
        Expr::Ident(id) if roles.var_roles.get(id) == Some(&VmRole::Pc) => Some(0),
        Expr::BinOp { op: BinOp::Add, left, right } => {
            if left.as_ident().and_then(|s| roles.var_roles.get(s)) == Some(&VmRole::Pc) {
                return right.as_i64().map(|n| n as i32);
            }
            if right.as_ident().and_then(|s| roles.var_roles.get(s)) == Some(&VmRole::Pc) {
                return left.as_i64().map(|n| n as i32);
            }
            None
        }
        Expr::BinOp { op: BinOp::Sub, left, right } => {
            if left.as_ident().and_then(|s| roles.var_roles.get(s)) == Some(&VmRole::Pc) {
                return right.as_i64().map(|n| -(n as i32));
            }
            None
        }
        _ => None,
    }
}

impl<'x, 'a, 'b> SiteDec<'x, 'a, 'b> {
    fn expr_find_upvals_index(&self, e: &Expr) -> Option<Expr> {
        match e {
            Expr::Index { base, key } => {
                if let Some(bn) = base.as_ident() {
                    if self.role_of(bn) == Some(VmRole::Upvals) {
                        return Some((**key).clone());
                    }
                }
                self.expr_find_upvals_index(base).or_else(|| self.expr_find_upvals_index(key))
            }
            Expr::BinOp { left, right, .. } => self
                .expr_find_upvals_index(left)
                .or_else(|| self.expr_find_upvals_index(right)),
            Expr::UnOp { expr, .. } | Expr::Paren(expr) => self.expr_find_upvals_index(expr),
            Expr::Call { func, args } => self
                .expr_find_upvals_index(func)
                .or_else(|| args.iter().find_map(|a| self.expr_find_upvals_index(a))),
            _ => None,
        }
    }

    fn stmt_has_cell_store(e: &Expr) -> bool {
        match e {
            Expr::Index { base, key } => {
                if let Some(b) = base.as_ident() {
                    if matches!(key.strip_parens(), Expr::Num(n) if *n == 6.0) {
                        if let Expr::Index { key: k2, .. } = base.strip_parens() {
                            if matches!(k2.strip_parens(), Expr::Num(n) if *n == 4.0) {
                                return true;
                            }
                        }
                    }
                    let _ = b;
                }
                false
            }
            _ => false,
        }
    }

    fn expr_is_cell_read(e: &Expr) -> bool {
        if let Expr::Index { base, key } = e.strip_parens() {
            if matches!(key.strip_parens(), Expr::Num(n) if *n == 6.0) {
                if let Expr::Index { key: k2, .. } = base.strip_parens() {
                    if matches!(k2.strip_parens(), Expr::Num(n) if *n == 4.0) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn try_upval_handler(&mut self, stmts: &[Stmt]) -> Result<bool, String> {
        // Locate any P[index] expression.
        let mut idx_expr: Option<Expr> = None;
        let mut has_cell_store = false;
        let mut has_cell_read = false;
        for s in stmts {
            match s {
                Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                    for v in values {
                        if idx_expr.is_none() {
                            idx_expr = self.expr_find_upvals_index(v);
                        }
                        if Self::expr_is_cell_read(v) {
                            has_cell_read = true;
                        }
                    }
                }
                _ => {}
            }
        }
        // Check assignment targets for `cell[4][6] = v` and `C[b] = cell[4][cell[6]]`.
        fn scan_targets(e: &Expr, has_store: &mut bool) {
            if SiteDec::stmt_has_cell_store(e) {
                *has_store = true;
            }
        }
        for s in stmts {
            match s {
                Stmt::Assign { targets, values } => {
                    for (i, t) in targets.iter().enumerate() {
                        scan_targets(t, &mut has_cell_store);
                        if let Some(v) = values.get(i) {
                            if SiteDec::expr_is_cell_read(v) {
                                has_cell_read = true;
                            }
                        }
                    }
                }
                Stmt::Local { names, values } => {
                    let _ = names;
                    for v in values {
                        if SiteDec::expr_is_cell_read(v) {
                            has_cell_read = true;
                        }
                    }
                }
                Stmt::Call(e) => {
                    if let Expr::Call { func, args } = e.strip_parens() {
                        let _ = func;
                        for a in args {
                            if SiteDec::expr_is_cell_read(a) {
                                has_cell_read = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let Some(idx_expr) = idx_expr else {
            return Ok(false);
        };
        // Exclude closure handlers (they contain `P[...]`? no, closure uses P[cY] inside loop but
        // also `h[(-2)]`; those are handled before this).
        let idx = self
            .eval_int_expr(&idx_expr)
            .ok_or_else(|| format!("upval handler: unresolved upval index {:?}", idx_expr))?;
        let idx = idx.max(0) as u32;
        if has_cell_store {
            let dst_sp = self.sp.max(0) as u32;
            self.out_ops.push(IrOp::SetUpval {
                idx,
                is_cell: true,
                val: IrVal::Reg(dst_sp),
            });
            self.sp -= 1;
            return Ok(true);
        }
        if has_cell_read {
            let dst = (self.sp + 1).max(0) as u32;
            self.out_ops.push(IrOp::GetUpval {
                dst,
                idx,
                is_cell: true,
            });
            self.sp += 1;
            self.written_slots.insert(dst);
            return Ok(true);
        }
        // Push raw upvalue cell table: `b += 1; C[b] = P[idx]`.
        let dst = (self.sp + 1).max(0) as u32;
        self.out_ops.push(IrOp::GetUpval {
            dst,
            idx,
            is_cell: false,
        });
        self.sp += 1;
        self.written_slots.insert(dst);
        Ok(true)
    }

    fn expr_is_int_val(expr: &Expr, target: i64) -> bool {
        match expr.strip_parens() {
            Expr::Num(n) => n.is_finite() && n.fract() == 0.0 && (*n as i64) == target,
            Expr::UnOp { op: UnOp::Neg, expr: inner } => match inner.strip_parens() {
                Expr::Num(n) if n.is_finite() && n.fract() == 0.0 => (-(*n as i64)) == target,
                _ => false,
            },
            _ => false,
        }
    }

    fn try_closure_handler(&mut self, stmts: &[Stmt]) -> Result<bool, String> {
        // Detect the stack-VM closure builder by a `[-2]` index access plus an Unpack builtin call.
        let mut saw_minus2 = false;
        fn scan_minus2(e: &Expr, saw: &mut bool) {
            match e {
                Expr::Index { base, key } => {
                    if SiteDec::expr_is_int_val(key, -2) {
                        *saw = true;
                    }
                    scan_minus2(base, saw);
                    scan_minus2(key, saw);
                }
                Expr::BinOp { left, right, .. } => {
                    scan_minus2(left, saw);
                    scan_minus2(right, saw);
                }
                Expr::UnOp { expr, .. } | Expr::Paren(expr) => scan_minus2(expr, saw),
                Expr::Call { func, args } => {
                    scan_minus2(func, saw);
                    for a in args { scan_minus2(a, saw); }
                }
                _ => {}
            }
        }
        for s in stmts {
            match s {
                Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                    for v in values { scan_minus2(v, &mut saw_minus2); }
                }
                _ => {}
            }
        }
        if !saw_minus2 {
            return Ok(false);
        }
        let mut found_stack_top = false;
        let mut desc_val: Option<Val> = None;
        for s in stmts {
            if let Stmt::Local { values, .. } | Stmt::Assign { values, .. } = s {
                for v in values {
                    if !found_stack_top {
                        if let Expr::Index { base, key } = v.strip_parens() {
                            if let Some(bn) = base.as_ident() {
                                if self.is_regfile(bn) {
                                    if let Some(k) = self.eval_int_expr(key) {
                                        if k == self.sp {
                                            found_stack_top = true;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if desc_val.is_none() {
                        if let Some(vv) = self.eval_const_expr(v) {
                            desc_val = Some(vv);
                        }
                    }
                }
            }
        }
        let Some(desc_val) = desc_val else {
            if !found_stack_top {
                return Ok(false);
            }
            return Err("closure handler: descriptor table constant not found".into());
        };
        let slot = self.sp.max(0) as u32;
        let child_pid = self
            .state
            .proto_ref
            .get(&slot)
            .copied()
            .ok_or_else(|| format!("closure handler at pc {}: stack slot {} has no proto_ref in state", self.site_pc, slot))?;
        let desc_tbl = match desc_val {
            Val::Table(t) => t,
            other => return Err(format!("closure handler: descriptor constant is not a table ({:?})", other.type_name())),
        };
        let kinds = UpvalKindMap {
            kind_open: 1,
            kind_copy: 0,
            kind_parent: 3,
            kind_vararg: 2,
            slot_off: 2,
            kind_off: 3,
            len_off: 1,
        };
        let upval_desc = desc_tbl.borrow().raw_get_int(-2);
        let upvals = parse_upval_specs(&upval_desc, kinds);
        // Record level-2 constructor args (slots 1..=16) for the child proto.
        {
            let d = desc_tbl.borrow();
            let mut l2 = Vec::with_capacity(16);
            for i in 1..=16i64 {
                l2.push(d.raw_get_int(i));
            }
            // If the upvals slot (`h[-1]`) is nil in the descriptor, leave it; downstream key/upval
            // extraction uses the numeric slots.
            self.ctx.proto_l2_args.entry(child_pid).or_insert(l2);
        }
        self.out_ops.push(IrOp::NewClosure {
            dst: slot,
            proto_id: child_pid,
            upvals,
        });
        self.ctx.discovered_protos.push(child_pid);
        Ok(true)
    }

    fn try_for_prep_handler(&mut self, stmts: &[Stmt]) -> Result<bool, String> {
        // Pattern: assignment target C[V+4] = false and C[V+3] = <operand expr>, with base = sp - 2.
        #[allow(dead_code)]
        fn key_is_var_plus(e: &Expr, var: &str, off: i64) -> bool {
            if let Expr::BinOp { op: BinOp::Add, left, right } = e.strip_parens() {
                if left.as_ident() == Some(var) && right.as_i64() == Some(off) {
                    return true;
                }
                if right.as_ident() == Some(var) && left.as_i64() == Some(off) {
                    return true;
                }
            }
            false
        }
        let mut writes_false = false;
        let mut var_reg_operand: Option<Expr> = None;
        for s in stmts {
            if let Stmt::Assign { targets, values } = s {
                for (i, t) in targets.iter().enumerate() {
                    if let Expr::Index { base, key } = t.strip_parens() {
                        if let Some(bn) = base.as_ident() {
                            if self.is_regfile(bn) {
                                if let Some(v) = values.get(i) {
                                    if matches!(v.strip_parens(), Expr::Bool(false)) {
                                        writes_false = true;
                                    }
                                }
                            }
                        }
                        let _ = key;
                    }
                }
            }
        }
        if !writes_false {
            return Ok(false);
        }
        // Find the assignment whose RHS is `e[E]` / `I[E]` or encoded operand assigned to some
        // frame slot `C[...+3]`; identify by AST key expression containing numeric +3.
        for s in stmts {
            if let Stmt::Assign { targets, values } = s {
                for (i, t) in targets.iter().enumerate() {
                    if let Expr::Index { base, key } = t.strip_parens() {
                        if let Some(bn) = base.as_ident() {
                            if self.is_regfile(bn) {
                                if let Expr::BinOp { op: BinOp::Add, right, .. } = key.strip_parens() {
                                    if right.as_i64() == Some(3) {
                                        if let Some(v) = values.get(i) {
                                            var_reg_operand = Some(v.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let Some(vreg_expr) = var_reg_operand else {
            return Err("for-prep handler: missing var-reg operand".into());
        };
        let var_reg = self
            .eval_int_expr(&vreg_expr)
            .ok_or_else(|| format!("for-prep handler: unresolved var-reg expr {:?}", vreg_expr))?;
        let base = self.sp - 2;
        if base < 1 {
            return Err(format!("for-prep: invalid stack base {}", base));
        }
        self.out_ops.push(IrOp::ForNumPrep {
            base_reg: base as u32,
        });
        // Store frame var-reg slot C[base+3] as a constant so the FORLOOP step handler can recover it.
        let frame_var_slot = (base + 3).max(0) as u32;
        self.out_ops.push(IrOp::Move {
            dst: frame_var_slot,
            src: IrVal::Const(ConstVal::Num(var_reg as f64)),
        });
        self.sp = base + 4;
        Ok(true)
    }

    fn try_for_step_handler(&mut self, stmts: &[Stmt]) -> Result<bool, String> {
        // Detect the numeric FORLOOP handler: it contains an IfExpr `if a <= 0 then J >= u else J <= u end`
        // and a conditional `if s then ... E = ... else b = b - 5 end`.
        let mut saw_step_cond = false;
        fn expr_has_step_cond(e: &Expr) -> bool {
            match e {
                Expr::IfExpr { cond, then_expr, elseifs, else_expr } => {
                    if elseifs.is_empty() {
                        if let Expr::BinOp { op: BinOp::Le, right, .. } = cond.strip_parens() {
                            if right.as_i64() == Some(0) {
                                let t_ok = matches!(then_expr.strip_parens(), Expr::BinOp { op: BinOp::Ge, .. });
                                let e_ok = matches!(else_expr.strip_parens(), Expr::BinOp { op: BinOp::Le, .. });
                                if t_ok && e_ok {
                                    return true;
                                }
                            }
                        }
                    }
                    expr_has_step_cond(cond)
                        || expr_has_step_cond(then_expr)
                        || expr_has_step_cond(else_expr)
                }
                Expr::BinOp { left, right, .. } => {
                    expr_has_step_cond(left) || expr_has_step_cond(right)
                }
                Expr::UnOp { expr, .. } | Expr::Paren(expr) => expr_has_step_cond(expr),
                Expr::Call { func, args } => {
                    expr_has_step_cond(func) || args.iter().any(expr_has_step_cond)
                }
                _ => false,
            }
        }
        for s in stmts {
            match s {
                Stmt::Assign { values, .. } | Stmt::Local { values, .. } => {
                    for v in values {
                        if expr_has_step_cond(v) {
                            saw_step_cond = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if !saw_step_cond {
            return Ok(false);
        }
        // Extract body target from the branch that sets Pc (`E = e[E]` / encoded operand).
        let mut body_raw_pc: Option<i64> = None;
        let mut pop5 = false;
        fn scan_step_branch(
            d: &mut SiteDec,
            body: &[Stmt],
            body_pc: &mut Option<i64>,
            pop5: &mut bool,
        ) {
            for s in body {
                match s {
                    Stmt::Assign { targets, values } => {
                        for (i, t) in targets.iter().enumerate() {
                            if let Some(tn) = t.as_ident() {
                                if d.is_pc(tn) {
                                    if let Some(v) = values.get(i) {
                                        let saved_pc = d.pc_cur;
                                        let saved_sp = d.sp;
                                        if let Some(vv) = d.eval_int_expr(v) {
                                            *body_pc = Some(vv);
                                        }
                                        d.pc_cur = saved_pc;
                                        d.sp = saved_sp;
                                    }
                                } else if d.is_sp(tn) {
                                    if let Some(v) = values.get(i) {
                                        let saved_pc = d.pc_cur;
                                        let saved_sp = d.sp;
                                        if let Some(vv) = d.eval_int_expr(v) {
                                            if vv == d.sp - 5 {
                                                *pop5 = true;
                                            }
                                        }
                                        d.pc_cur = saved_pc;
                                        d.sp = saved_sp;
                                    }
                                }
                            }
                        }
                    }
                    Stmt::CompoundAssign { target, op, value } => {
                        if let Some(tn) = target.as_ident() {
                            if d.is_sp(tn) {
                                if let (CompoundOp::Sub, Some(5)) = (op, value.as_i64()) {
                                    *pop5 = true;
                                }
                            }
                        }
                    }
                    Stmt::If { then_body, else_body, .. } => {
                        scan_step_branch(d, then_body, body_pc, pop5);
                        if let Some(eb) = else_body {
                            scan_step_branch(d, eb, body_pc, pop5);
                        }
                    }
                    Stmt::Do(b) => scan_step_branch(d, b, body_pc, pop5),
                    _ => {}
                }
            }
        }
        for s in stmts {
            if let Stmt::If { then_body, else_body, .. } = s {
                scan_step_branch(self, then_body, &mut body_raw_pc, &mut pop5);
                if let Some(eb) = else_body {
                    scan_step_branch(self, eb, &mut body_raw_pc, &mut pop5);
                }
            }
        }
        let Some(raw_pc) = body_raw_pc else {
            return Err("for-step handler: missing body target".into());
        };
        if !pop5 {
            return Err("for-step handler: missing exit sp -= 5".into());
        }
        let var_slot = (self.sp - 1).max(0) as u32;
        let var_reg = self
            .state
            .consts
            .get(&var_slot)
            .copied()
            .unwrap_or(0)
            .max(0) as u32;
        if var_reg == 0 {
            return Err(format!("for-step handler: unresolved var_reg in frame slot {} at pc {}", var_slot, self.site_pc));
        }
        let body_sp = self.sp;
        let exit_sp = self.sp - 5;
        self.term = Some(StackRawTerm::ForNumStep {
            var_reg,
            body_t: (self.disp_id, (raw_pc + 1).max(0) as usize, body_sp),
            exit_t: (self.disp_id, self.site_pc + 1, exit_sp),
        });
        Ok(true)
    }

    fn try_exec_tablemove_call(&mut self, expr: &Expr) -> Result<bool, String> {
        let Expr::Call { func, args } = expr.strip_parens() else {
            return Ok(false);
        };
        let Some(fname) = func.as_ident() else { return Ok(false) };
        if self.builtin_role(fname) != Some(BuiltinId::TableMove) || args.len() != 5 {
            return Ok(false);
        }
        // Check if source is RegFile → SetList.
        let src_is_regfile = args[0]
            .as_ident()
            .map_or(false, |n| self.is_regfile(n));
        if !src_is_regfile {
            // Internal packed-arg table shuffle or call-result copy: already represented by Call IR.
            return Ok(true);
        }
        if args[4]
            .as_ident()
            .map_or(false, |n| self.is_regfile(n))
        {
            let a1 = self.eval_int_expr(&args[1]);
            let a2 = self.eval_int_expr(&args[2]);
            let a3 = self.eval_int_expr(&args[3]);
            let (Some(s_start), Some(s_end), Some(d_start)) = (a1, a2, a3) else {
                return Err(format!("TableMove stack copy: unresolved bounds {:?}", args));
            };
            if s_end >= s_start && s_start >= 0 && d_start >= 0 {
                let cnt = (s_end - s_start + 1).min(256);
                let mut moved = Vec::new();
                for i in 0..cnt {
                    let src_r = (s_start + i) as u32;
                    let tmp = self.alloc_tmp();
                    self.out_ops.push(IrOp::Move {
                        dst: tmp,
                        src: IrVal::Reg(src_r),
                    });
                    moved.push((tmp, (d_start + i) as u32));
                }
                for (tmp, dst_r) in moved {
                    self.emit_store_slot(dst_r, HVal::Ir(IrVal::Reg(tmp)));
                }
            }
            return Ok(true);
        }
        let a1 = self.eval_int_expr(&args[1]);
        let a2 = self.eval_int_expr(&args[2]);
        let a3 = self.eval_int_expr(&args[3]);
        let tbl = self.eval_expr(&args[4])?;
        let (Some(start), Some(end), Some(dest_idx)) = (a1, a2, a3) else {
            return Err(format!("TableMove setlist: unresolved bounds {:?}", args));
        };
        let tblv = self.hval_to_ir(tbl);
        let mut elems = Vec::new();
        if end >= start {
            let cnt = (end - start + 1).min(256);
            for i in 0..cnt {
                elems.push(IrVal::Reg((start + i).max(0) as u32));
            }
        }
        if dest_idx < 1 {
            return Err(format!("TableMove setlist: invalid dest index {}", dest_idx));
        }
        self.out_ops.push(IrOp::SetListFixed {
            tbl: tblv,
            offset: (dest_idx - 1).max(0) as u32,
            elems,
            vararg_reg: None,
        });
        Ok(true)
    }

    fn find_callpack_in_values(&self, values: &[Expr]) -> Option<usize> {
        fn is_tablepack_call(d: &SiteDec, e: &Expr) -> bool {
            if let Expr::Call { func, args } = e.strip_parens() {
                if let Some(fname) = func.as_ident() {
                    if d.builtin_role(fname) == Some(BuiltinId::TablePack) && args.len() == 1 {
                        return true;
                    }
                }
            }
            false
        }
        values.iter().position(|v| is_tablepack_call(self, v))
    }

    fn try_exec_callpack_assign(
        &mut self,
        targets: &[Expr],
        values: &[Expr],
        is_local: bool,
    ) -> Result<bool, String> {
        let Some(pi) = self.find_callpack_in_values(values) else {
            return Ok(false);
        };
        let Expr::Call { args: pack_args, .. } = values[pi].strip_parens() else {
            return Ok(false);
        };
        let inner = &pack_args[0];
        let Expr::Call { func, args: call_args } = inner.strip_parens() else {
            return Err("callpack: inner value is not a call".into());
        };
        let Expr::Index { base, key } = func.strip_parens() else {
            return Err("callpack: call target is not a register".into());
        };
        let Some(bn) = base.as_ident() else {
            return Err("callpack: call base is not RegFile".into());
        };
        if !self.is_regfile(bn) {
            return Err("callpack: call base is not RegFile".into());
        }
        let func_slot_i = self
            .eval_int_expr(key)
            .ok_or_else(|| format!("callpack: unresolved func slot {:?}", key))?;
        if func_slot_i < 0 {
            return Err(format!("callpack: negative func slot {}", func_slot_i));
        }
        let func_slot = func_slot_i as u32;
        // Parse unpack argument list.
        if call_args.len() != 1 {
            return Err(format!("callpack: unexpected arg count {}", call_args.len()));
        }
        let Expr::Call { func: uf, args: uargs } = call_args[0].strip_parens() else {
            return Err("callpack: argument is not an unpack call".into());
        };
        let Some(ufn) = uf.as_ident() else {
            return Err("callpack: unpack callee is not ident".into());
        };
        if !matches!(
            self.builtin_role(ufn),
            Some(BuiltinId::Unpack) | Some(BuiltinId::TableUnpack)
        ) || uargs.len() != 3
        {
            return Err("callpack: unexpected unpack pattern".into());
        }
        let call_args_ir = if uargs[0].as_ident().map_or(false, |n| self.is_regfile(n)) {
            let start = self.eval_int_expr(&uargs[1]);
            let end = self.eval_int_expr(&uargs[2]);
            let (Some(s), Some(e)) = (start, end) else {
                return Err("callpack: unresolved unpack slice".into());
            };
            if s < 0 {
                return Err(format!("callpack: negative stack slice start {}", s));
            }
            let cnt = if e >= s { (e - s + 1).max(0) as u32 } else { 0 };
            CallArgs::Range {
                base: s as u32,
                count: cnt,
            }
        } else if let Some(src_name) = uargs[0].as_ident() {
            let pack_reg = self
                .slot_origin
                .get(src_name)
                .copied()
                .ok_or_else(|| format!("callpack: no slot origin for pack var '{}'", src_name))?;
            let fixed_count = (pack_reg as i64 - func_slot as i64 - 1).max(0) as u32;
            CallArgs::RangeOpen {
                base: func_slot + 1,
                fixed_count,
                pack_reg,
            }
        } else {
            return Err("callpack: unpack source not recognised".into());
        };
        // Determine result count / placement:
        let pack_target = targets.get(pi);
        // Evaluate other RHS values (e.g. new sp expression) before emitting.
        let mut other_vals: Vec<Option<HVal>> = Vec::new();
        for (i, v) in values.iter().enumerate() {
            if i == pi {
                other_vals.push(None);
            } else {
                other_vals.push(Some(self.eval_expr(v)?));
            }
        }
        let mut pack_dummy_name: Option<String> = None;
        let call_op = if let Some(t) = pack_target {
            if let Expr::Index { base: tb, key: tk } = t.strip_parens() {
                if tb.as_ident().map_or(false, |n| self.is_regfile(n)) {
                    let dst = self
                        .eval_int_expr(tk)
                        .ok_or_else(|| "callpack: unresolved storage slot".to_string())?;
                    if targets.len() == 1 && other_vals.is_empty() {
                        Some(IrOp::Call {
                            func: IrVal::Reg(func_slot),
                            args: call_args_ir.clone(),
                            rets: CallRets::Pack(dst.max(0) as u32),
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let mut new_sp: Option<i64> = None;
        for (i, t) in targets.iter().enumerate() {
            if i == pi {
                if let Some(tn) = t.as_ident() {
                    // Pack table variable: mark as dummy; actual results are placed by Call IR.
                    self.pending_pack_locals.insert(tn.to_string());
                    self.env.insert(
                        tn.to_string(),
                        HVal::Ir(IrVal::Reg(func_slot)),
                    );
                    pack_dummy_name = Some(tn.to_string());
                } else if expr_is_regfile_index(self, t) {
                    // Handled below via Pack rets.
                }
                continue;
            }
            let val = other_vals
                .get(i)
                .cloned()
                .flatten()
                .unwrap_or(HVal::Ir(IrVal::Const(ConstVal::Nil)));
            if let Some(tn) = t.as_ident() {
                if self.is_sp(tn) {
                    if let Some(HVal::Int(nv)) = other_vals.get(i).cloned().flatten() {
                        new_sp = Some(nv);
                    }
                }
            }
            self.store_target(t, val)?;
        }
        // If a register `C[a] = pack(call)` single-target assignment, emit Pack(dst).
        if let Some(op) = call_op {
            if let IrOp::Call { ref rets, .. } = op {
                if let CallRets::Pack(d) = rets {
                    self.written_slots.insert(*d);
                }
            }
            self.out_ops.push(op);
            return Ok(true);
        }
        // Emit call with results placed at func_slot .. new_sp.
        let (base, count) = if let Some(nsp) = new_sp {
            if nsp >= func_slot as i64 {
                let raw = (nsp - func_slot as i64 + 1).max(0) as u64;
                (func_slot, raw.min(256) as u32)
            } else {
                (func_slot, 0)
            }
        } else {
            // Single-destination call stored directly to local: use a packed result temp.
            (func_slot, 0)
        };
        let rets = if count == 0 {
            if let Some(t) = pack_target {
                if expr_is_regfile_index(self, t) {
                    if let Expr::Index { base: tb, key: tk } = t.strip_parens() {
                        let _ = tb;
                        let dst = self.eval_int_expr(tk).unwrap_or(0).max(0) as u32;
                        CallRets::Pack(dst)
                    } else {
                        CallRets::None
                    }
                } else if pack_target.and_then(|t| t.as_ident()).is_some() {
                    // Target is a register array element? handled above; fallback Single temp.
                    CallRets::Single(func_slot)
                } else {
                    CallRets::None
                }
            } else {
                CallRets::None
            }
        } else if count == 1 {
            CallRets::Single(base)
        } else {
            CallRets::Range { base, count }
        };
        self.out_ops.push(IrOp::Call {
            func: IrVal::Reg(func_slot),
            args: call_args_ir,
            rets,
        });
        for r in base..base.saturating_add(count) {
            self.written_slots.insert(r);
        }
        if let Some(d) = match self.out_ops.last() {
            Some(IrOp::Call { rets: CallRets::Pack(d), .. }) => Some(*d),
            _ => None,
        } {
            self.written_slots.insert(d);
        }
        let _ = pack_dummy_name;
        let _ = is_local;
        Ok(true)
    }

    fn expr_is_foriter_wrap(&self, e: &Expr) -> bool {
        if let Expr::Call { func, args } = e.strip_parens() {
            if let Some(fname) = func.as_ident() {
                if self.builtin_role(fname) == Some(BuiltinId::CoroutineWrap) && !args.is_empty() {
                    if let Some(arg) = args[0].as_ident() {
                        if self.role_of(arg) == Some(VmRole::ForIterHelper) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn try_forgen_prep_handler(&mut self, stmts: &[Stmt]) -> Result<bool, String> {
        let mut has_wrap = false;
        fn scan(e: &Expr, d: &SiteDec, found: &mut bool) {
            if *found { return; }
            if d.expr_is_foriter_wrap(e) {
                *found = true;
                return;
            }
            match e {
                Expr::Call { func, args } => {
                    scan(func, d, found);
                    for a in args { scan(a, d, found); }
                }
                Expr::BinOp { left, right, .. } => { scan(left, d, found); scan(right, d, found); }
                Expr::UnOp { expr, .. } | Expr::Paren(expr) => scan(expr, d, found),
                Expr::Index { base, key } => { scan(base, d, found); scan(key, d, found); }
                Expr::Table(fs) => for f in fs {
                    match f {
                        TableField::ArrayVal(v) | TableField::NameVal(_, v) => scan(v, d, found),
                        TableField::KeyVal(k, v) => { scan(k, d, found); scan(v, d, found); }
                    }
                },
                _ => {}
            }
        }
        for st in stmts {
            match st {
                Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                    for v in values { scan(v, self, &mut has_wrap); }
                }
                Stmt::CompoundAssign { value, .. } => scan(value, self, &mut has_wrap),
                Stmt::Call(e) => scan(e, self, &mut has_wrap),
                _ => {}
            }
        }
        if !has_wrap {
            return Ok(false);
        }
        // Find operand cell read (`e[E]` / `I[E]`) assigned to a RegFile slot (frame slot +4).
        fn find_operand_rhs(
            d: &mut SiteDec,
            e: &Expr,
            out: &mut Option<i64>,
        ) {
            if out.is_some() { return; }
            match e.strip_parens() {
                Expr::Index { base, key } => {
                    if let Some(bn) = base.as_ident() {
                        if let Some(VmRole::IntCol(c)) = d.role_of(bn) {
                            if extract_pc_offset(key, &d.ctx.factory.roles) == Some(0) {
                                if let Some(v) = d.eval_int_expr(e) {
                                    let _ = c;
                                    *out = Some(v);
                                    return;
                                }
                            }
                        }
                    }
                    find_operand_rhs(d, base, out);
                    find_operand_rhs(d, key, out);
                }
                Expr::BinOp { left, right, .. } => {
                    find_operand_rhs(d, left, out);
                    find_operand_rhs(d, right, out);
                }
                Expr::UnOp { expr, .. } | Expr::Paren(expr) => find_operand_rhs(d, expr, out),
                Expr::Call { func, args } => {
                    find_operand_rhs(d, func, out);
                    for a in args { find_operand_rhs(d, a, out); }
                }
                _ => {}
            }
        }
        let mut dest_base: Option<i64> = None;
        for st in stmts {
            if let Stmt::Assign { targets, values } = st {
                for (i, t) in targets.iter().enumerate() {
                    if let Expr::Index { base, .. } = t.strip_parens() {
                        if base.as_ident().map_or(false, |n| self.is_regfile(n)) {
                            if let Some(v) = values.get(i) {
                                find_operand_rhs(self, v, &mut dest_base);
                            }
                        }
                    }
                }
            }
        }
        if dest_base.is_none() {
            // Also look at local assignments RHS in case operand was bound to a local first.
            for st in stmts {
                match st {
                    Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                        for v in values { find_operand_rhs(self, v, &mut dest_base); }
                    }
                    _ => {}
                }
            }
        }
        let dest_base = dest_base.ok_or_else(|| "forgen prep: unresolved dest base operand".to_string())?;
        let nvars = self
            .state
            .consts
            .get(&(self.sp.max(0) as u32))
            .copied()
            .ok_or_else(|| format!("forgen prep: unknown var_count at stack slot {}", self.sp))?;
        let base = self.sp - 3;
        if base < 1 || nvars <= 0 {
            return Err(format!("forgen prep: invalid frame base={} nvars={}", base, nvars));
        }
        self.out_ops.push(IrOp::ForGenPrep {
            base_reg: base as u32,
            var_count: nvars as u32,
        });
        // Record the frame's destination base register constant for the matching step handler.
        let frame_dest_slot = (self.sp + 1).max(0) as u32;
        self.out_ops.push(IrOp::Move {
            dst: frame_dest_slot,
            src: IrVal::Const(ConstVal::Num(dest_base as f64)),
        });
        self.sp = self.sp + 1;
        Ok(true)
    }

    fn try_forgen_step_handler(&mut self, stmts: &[Stmt]) -> Result<Option<StackRawTerm>, String> {
        // Detect the 5-slot generic-for step frame handler: contains `C[b-4]`..`C[b]` read and
        // a branch that pops 5 slots on iterator exhaustion.
        let mut has_bminus4 = false;
        fn scan_bm4(e: &Expr, d: &SiteDec, found: &mut bool) {
            if *found { return; }
            if let Expr::Index { base, key } = e.strip_parens() {
                if let Some(bn) = base.as_ident() {
                    if d.is_regfile(bn) {
                        if let Expr::BinOp { op: BinOp::Sub, left, right } = key.strip_parens() {
                            if left.as_ident().map_or(false, |n| d.is_sp(n)) && right.as_i64() == Some(4) {
                                *found = true;
                                return;
                            }
                        }
                    }
                }
                scan_bm4(base, d, found);
                scan_bm4(key, d, found);
            }
        }
        for st in stmts {
            match st {
                Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                    for v in values { scan_bm4(v, self, &mut has_bminus4); }
                }
                _ => {}
            }
        }
        if !has_bminus4 {
            return Ok(None);
        }
        // Find branch setting Pc (body target) and branch popping 5 slots (exit).
        let mut body_raw: Option<i64> = None;
        let mut pop5 = false;
        fn scan_fg_branch(
            d: &mut SiteDec,
            body: &[Stmt],
            body_pc: &mut Option<i64>,
            pop5: &mut bool,
        ) {
            for st in body {
                match st {
                    Stmt::Assign { targets, values } => {
                        for (i, t) in targets.iter().enumerate() {
                            if let Some(tn) = t.as_ident() {
                                if d.is_pc(tn) {
                                    if let Some(v) = values.get(i) {
                                        let sp_save = d.sp;
                                        let pc_save = d.pc_cur;
                                        if let Some(vv) = d.eval_int_expr(v) {
                                            *body_pc = Some(vv);
                                        }
                                        d.sp = sp_save;
                                        d.pc_cur = pc_save;
                                    }
                                } else if d.is_sp(tn) {
                                    if let Some(v) = values.get(i) {
                                        let sp_save = d.sp;
                                        let pc_save = d.pc_cur;
                                        if let Some(vv) = d.eval_int_expr(v) {
                                            if vv == d.sp - 5 { *pop5 = true; }
                                        }
                                        d.sp = sp_save;
                                        d.pc_cur = pc_save;
                                    }
                                }
                            }
                        }
                    }
                    Stmt::CompoundAssign { target, op, value } => {
                        if let Some(tn) = target.as_ident() {
                            if d.is_sp(tn) {
                                if let (CompoundOp::Sub, Some(5)) = (op, value.as_i64()) {
                                    *pop5 = true;
                                }
                            }
                        }
                    }
                    Stmt::If { then_body, else_body, .. } => {
                        scan_fg_branch(d, then_body, body_pc, pop5);
                        if let Some(eb) = else_body {
                            scan_fg_branch(d, eb, body_pc, pop5);
                        }
                    }
                    Stmt::ForNum { body, .. } => scan_fg_branch(d, body, body_pc, pop5),
                    Stmt::Do(b) => scan_fg_branch(d, b, body_pc, pop5),
                    _ => {}
                }
            }
        }
        for st in stmts {
            if let Stmt::If { then_body, else_body, .. } = st {
                scan_fg_branch(self, then_body, &mut body_raw, &mut pop5);
                if let Some(eb) = else_body {
                    scan_fg_branch(self, eb, &mut body_raw, &mut pop5);
                }
            }
        }
        let Some(raw_pc) = body_raw else { return Ok(None) };
        if !pop5 {
            return Ok(None);
        }
        let nvars = self
            .state
            .consts
            .get(&((self.sp - 1).max(0) as u32))
            .copied();
        let dest_base = self.state.consts.get(&(self.sp.max(0) as u32)).copied();
        let (Some(nvars), Some(dest_base)) = (nvars, dest_base) else {
            return Err(format!(
                "forgen step: unknown frame vars at pc {} sp={} nvars={:?} dest={:?}",
                self.site_pc, self.sp, nvars, dest_base
            ));
        };
        if dest_base <= 0 || dest_base > 65_536 || nvars <= 0 || nvars > 256 {
            return Err(format!("forgen step: invalid dest_base={} nvars={}", dest_base, nvars));
        }
        let base = self.sp - 4;
        let var_regs: Vec<u32> = (0..nvars as u32).map(|i| (dest_base as u32) + i).collect();
        let body_sp = self.sp;
        let exit_sp = self.sp - 5;
        Ok(Some(StackRawTerm::ForGenStep {
            base_reg: base.max(0) as u32,
            var_regs,
            body_t: (self.disp_id, (raw_pc + 1).max(0) as usize, body_sp),
            exit_t: (self.disp_id, self.site_pc + 1, exit_sp),
        }))
    }

    fn try_tailcall_handler(&mut self, stmts: &[Stmt]) -> Result<Option<StackRawTerm>, String> {
        let Some(Stmt::Return(vals)) = stmts.last() else {
            return Ok(None);
        };
        if vals.len() != 1 {
            return Ok(None);
        }
        let Expr::Call { func, args: call_args } = vals[0].strip_parens() else {
            return Ok(None);
        };
        let Expr::Index { base, key: fkey } = func.strip_parens() else {
            return Ok(None);
        };
        let Some(base_name) = base.as_ident() else { return Ok(None) };
        if !self.is_regfile(base_name) {
            return Ok(None);
        }
        let save_env = self.env.clone();
        let save_sp = self.sp;
        let save_pc = self.pc_cur;
        let save_ops_len = self.out_ops.len();
        let save_written = self.written_slots.clone();
        let save_local_consts = self.local_consts.clone();
        let save_local_truthy = self.local_truthy.clone();
        let save_slot_origin = self.slot_origin.clone();
        let save_pending = self.pending_pack_locals.clone();
        let mut dry_ok = true;
        for st in &stmts[..stmts.len() - 1] {
            if let Stmt::If { cond, .. } = st {
                if let Some(id) = cond.as_ident() {
                    if matches!(
                        self.role_of(id),
                        Some(VmRole::OpenUpvals) | Some(VmRole::VarargUpvals)
                    ) {
                        continue;
                    }
                }
            }
            if matches!(st, Stmt::Return(_)) {
                continue;
            }
            if self.exec_one_stmt(st).is_err() {
                dry_ok = false;
                break;
            }
        }
        let mut result: Option<StackRawTerm> = None;
        if dry_ok {
            let func_slot = self.eval_int_expr(fkey);
            if let Some(fs) = func_slot {
                if fs >= 0 {
                    let args_ir = if call_args.is_empty() {
                        Some(CallArgs::Fixed(Vec::new()))
                    } else if call_args.len() == 1 {
                        if let Expr::Call { func: uf, args: uargs } = call_args[0].strip_parens() {
                            let is_unpack = uf.as_ident().map_or(false, |n| {
                                matches!(
                                    self.builtin_role(n),
                                    Some(BuiltinId::Unpack) | Some(BuiltinId::TableUnpack)
                                )
                            });
                            if is_unpack && uargs.len() == 3 {
                                if uargs[0].as_ident().map_or(false, |n| self.is_regfile(n)) {
                                    let st_v = self.eval_int_expr(&uargs[1]);
                                    let en_v = self.eval_int_expr(&uargs[2]);
                                    if let (Some(s), Some(e)) = (st_v, en_v) {
                                        let cnt = if e >= s { (e - s + 1).max(0) as u32 } else { 0 };
                                        Some(CallArgs::Range {
                                            base: s.max(0) as u32,
                                            count: cnt,
                                        })
                                    } else {
                                        None
                                    }
                                } else if let Some(pn) = uargs[0].as_ident() {
                                    if let Some(&pack_reg) = self.slot_origin.get(pn) {
                                        let fixed = (pack_reg as i64 - fs - 1).max(0) as u32;
                                        Some(CallArgs::RangeOpen {
                                            base: (fs + 1).max(0) as u32,
                                            fixed_count: fixed,
                                            pack_reg,
                                        })
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(args) = args_ir {
                        result = Some(StackRawTerm::TailCall {
                            func: IrVal::Reg(fs as u32),
                            args,
                        });
                    }
                }
            }
        }
        *self.env = save_env;
        self.sp = save_sp;
        self.pc_cur = save_pc;
        self.out_ops.truncate(save_ops_len);
        *self.written_slots = save_written;
        *self.local_consts = save_local_consts;
        *self.local_truthy = save_local_truthy;
        *self.slot_origin = save_slot_origin;
        *self.pending_pack_locals = save_pending;
        Ok(result)
    }

    fn try_clear_slots_handler(&mut self, stmts: &[Stmt]) -> Result<bool, String> {
        let Some(Stmt::ForNum { var, start, end, step, body }) = stmts.first() else {
            return Ok(false);
        };
        if start.as_i64() != Some(1) || step.as_ref().and_then(|e| e.as_i64()) != Some(1) {
            return Ok(false);
        }
        let body_ok = body.len() == 1
            && matches!(
                &body[0],
                Stmt::Assign { targets, values }
                    if targets.len() == 1
                        && values.len() == 1
                        && matches!(values[0].strip_parens(), Expr::Nil)
                        && matches!(
                            targets[0].strip_parens(),
                            Expr::Index { base, .. }
                                if base.as_ident().map_or(false, |n| self.is_regfile(n))
                        )
            );
        if !body_ok {
            return Ok(false);
        }
        fn expr_has_ident(e: &Expr, name: &str) -> bool {
            match e.strip_parens() {
                Expr::Ident(id) => id == name,
                Expr::BinOp { left, right, .. } => {
                    expr_has_ident(left, name) || expr_has_ident(right, name)
                }
                Expr::UnOp { expr, .. } | Expr::Paren(expr) => expr_has_ident(expr, name),
                Expr::Index { base, key } => {
                    expr_has_ident(base, name) || expr_has_ident(key, name)
                }
                Expr::Call { func, args } => {
                    expr_has_ident(func, name) || args.iter().any(|a| expr_has_ident(a, name))
                }
                _ => false,
            }
        }
        let var_name = var.as_str();
        let uses_var = body.iter().any(|st| match st {
            Stmt::Assign { targets, .. } => targets.iter().any(|t| match t.strip_parens() {
                Expr::Index { key, .. } => expr_has_ident(key, var_name),
                _ => false,
            }),
            _ => false,
        });
        if !uses_var {
            return Ok(false);
        }
        let old_sp = self.sp;
        let Some(count) = self.eval_int_expr(end) else {
            return Ok(false);
        };
        if count < 0 || count > 4096 {
            return Ok(false);
        }
        // Validate any trailing statement only advances the stack pointer by `count`.
        let mut matched_tail = false;
        for st in &stmts[1..] {
            match st {
                Stmt::CompoundAssign { target, op, value } => {
                    if target.as_ident().map_or(false, |n| self.is_sp(n))
                        && *op == CompoundOp::Add
                        && self.eval_int_expr(value) == Some(count)
                    {
                        matched_tail = true;
                    } else {
                        return Ok(false);
                    }
                }
                Stmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
                    if targets[0].as_ident().map_or(false, |n| self.is_sp(n))
                        && self.eval_int_expr(&values[0]) == Some(old_sp + count)
                    {
                        matched_tail = true;
                    } else {
                        return Ok(false);
                    }
                }
                _ => return Ok(false),
            }
        }
        if stmts.len() > 1 && !matched_tail {
            return Ok(false);
        }
        if count > 0 {
            self.out_ops.push(IrOp::ClearRegs {
                start: (old_sp + 1).max(0) as u32,
                end: (old_sp + count).max(0) as u32,
            });
        }
        self.sp = old_sp + count;
        Ok(true)
    }

    fn try_pop_jump_handler(&mut self, stmts: &[Stmt]) -> Result<Option<StackRawTerm>, String> {
        // Supports both 2-statement (`n = j[V]; E, V = n, V - 1` or `n, V = j[V], V - 1; E = n`)
        // and 3-statement (`n = j[V]; V -= 1; E = n` / `n = j[V]; E = n; V -= 1`) pop-jump forms.
        if stmts.len() != 2 && stmts.len() != 3 {
            return Ok(None);
        }
        let saved_sp = self.sp;
        let mut var_name: Option<String> = None;
        let mut slot: Option<i64> = None;
        let mut sp_cur = self.sp;
        let mut sp_updated = false;
        let mut pc_ok = false;

        // First statement: read `var_name = RegFile[slot_expr]` (optionally paired with `sp` update).
        match &stmts[0] {
            Stmt::Local { names, values } if names.len() == 1 && values.len() == 1 => {
                if let Expr::Index { base, key } = values[0].strip_parens() {
                    if base.as_ident().map_or(false, |bn| self.is_regfile(bn)) {
                        slot = self.eval_int_expr(key);
                        var_name = Some(names[0].clone());
                    }
                }
            }
            Stmt::Assign { targets, values } if !targets.is_empty() && targets.len() == values.len() => {
                for (t, v) in targets.iter().zip(values.iter()) {
                    let Some(tn) = t.as_ident() else { return Ok(None) };
                    if self.is_sp(tn) {
                        let Some(nv) = self.eval_int_expr(v) else { return Ok(None) };
                        sp_cur = nv;
                        sp_updated = true;
                    } else if var_name.is_none() {
                        if let Expr::Index { base, key } = v.strip_parens() {
                            if base.as_ident().map_or(false, |bn| self.is_regfile(bn)) {
                                slot = self.eval_int_expr(key);
                                var_name = Some(tn.to_string());
                                continue;
                            }
                        }
                        return Ok(None);
                    } else {
                        return Ok(None);
                    }
                }
            }
            _ => return Ok(None),
        }
        let (Some(var_name), Some(slot)) = (var_name, slot) else {
            return Ok(None);
        };

        // Remaining statements (1 or 2): must only update `Pc = var_name` and/or `StackPtr`.
        for st in &stmts[1..] {
            match st {
                Stmt::Assign { targets, values }
                    if !targets.is_empty() && targets.len() == values.len() =>
                {
                    let mut next_sp = sp_cur;
                    for (t, v) in targets.iter().zip(values.iter()) {
                        let Some(tn) = t.as_ident() else {
                            self.sp = saved_sp;
                            return Ok(None);
                        };
                        if self.is_pc(tn) {
                            if v.as_ident() == Some(var_name.as_str()) {
                                pc_ok = true;
                            } else {
                                self.sp = saved_sp;
                                return Ok(None);
                            }
                        } else if self.is_sp(tn) {
                            self.sp = sp_cur;
                            let nv = self.eval_int_expr(v);
                            self.sp = saved_sp;
                            let Some(nv) = nv else { return Ok(None) };
                            next_sp = nv;
                            sp_updated = true;
                        } else {
                            self.sp = saved_sp;
                            return Ok(None);
                        }
                    }
                    sp_cur = next_sp;
                }
                Stmt::CompoundAssign { target, op, value } => {
                    let Some(tn) = target.as_ident() else {
                        self.sp = saved_sp;
                        return Ok(None);
                    };
                    if !self.is_sp(tn) {
                        self.sp = saved_sp;
                        return Ok(None);
                    }
                    self.sp = sp_cur;
                    let dv = self.eval_int_expr(value);
                    self.sp = saved_sp;
                    let Some(dv) = dv else { return Ok(None) };
                    match op {
                        CompoundOp::Add => sp_cur = sp_cur.wrapping_add(dv),
                        CompoundOp::Sub => sp_cur = sp_cur.wrapping_sub(dv),
                        _ => return Ok(None),
                    }
                    sp_updated = true;
                }
                _ => {
                    self.sp = saved_sp;
                    return Ok(None);
                }
            }
        }

        self.sp = saved_sp;
        if !pc_ok {
            return Ok(None);
        }
        let sp_after = if sp_updated { sp_cur } else { saved_sp - 1 };
        if slot < 0 {
            return Err(format!("negative indirect jump slot {}", slot));
        }
        self.sp = sp_after;
        Ok(Some(StackRawTerm::IndirectStackJump {
            slot: slot as u32,
            sp_after,
            targets: Vec::new(),
        }))
    }

    fn decode_handler(&mut self, stmts: &[Stmt]) -> Result<StackRawTerm, String> {
        if stmts.is_empty() {
            return Ok(StackRawTerm::Fallthrough {
                disp: self.disp_id,
                pc: self.site_pc + 1,
                sp: self.sp,
            });
        }
        if self.try_clear_slots_handler(stmts)? {
            return Ok(StackRawTerm::Fallthrough {
                disp: self.disp_id,
                pc: (self.pc_cur + 1).max(0) as usize,
                sp: self.sp,
            });
        }
        if let Some(t) = self.try_pop_jump_handler(stmts)? {
            return Ok(t);
        }
        if let Some(t) = self.try_switch_handler(stmts)? {
            return Ok(t);
        }
        if self.try_partial_close_handler(stmts)? {
            return Ok(StackRawTerm::Fallthrough {
                disp: self.disp_id,
                pc: (self.pc_cur + 1).max(0) as usize,
                sp: self.sp,
            });
        }
        if Self::stmt_contains_return(stmts) {
            if let Some(t) = self.try_tailcall_handler(stmts)? {
                return Ok(t);
            }
            if let Some(t) = self.try_return_handler(stmts)? {
                return Ok(t);
            }
        }
        match self.try_closure_handler(stmts) {
            Ok(true) => {
                return Ok(StackRawTerm::Fallthrough {
                    disp: self.disp_id,
                    pc: (self.pc_cur + 1).max(0) as usize,
                    sp: self.sp,
                });
            }
            Ok(false) => {}
            Err(e)
                if e.contains("descriptor constant is not a table")
                    || e.contains("has no proto_ref in state")
                    || e.contains("descriptor table constant not found") =>
            {
                // Invalid closure descriptor on an unreachable/decoy path.
                return Ok(StackRawTerm::Unreachable);
            }
            Err(e) => return Err(e),
        }
        if self.try_vararg_handler(stmts)? {
            return Ok(StackRawTerm::Fallthrough {
                disp: self.disp_id,
                pc: (self.pc_cur + 1).max(0) as usize,
                sp: self.sp,
            });
        }
        if self.try_forgen_prep_handler(stmts)? {
            return Ok(StackRawTerm::Fallthrough {
                disp: self.disp_id,
                pc: (self.pc_cur + 1).max(0) as usize,
                sp: self.sp,
            });
        }
        if self.try_for_prep_handler(stmts)? {
            return Ok(StackRawTerm::Fallthrough {
                disp: self.disp_id,
                pc: (self.pc_cur + 1).max(0) as usize,
                sp: self.sp,
            });
        }
        if self.try_for_step_handler(stmts)? {
            return self.term.take().ok_or_else(|| "for-step missing term".to_string());
        }
        if let Some(t) = self.try_forgen_step_handler(stmts)? {
            return Ok(t);
        }
        if self.try_upval_handler(stmts)? {
            return Ok(StackRawTerm::Fallthrough {
                disp: self.disp_id,
                pc: (self.pc_cur + 1).max(0) as usize,
                sp: self.sp,
            });
        }
        if self.try_tou32_handler(stmts) {
            return Ok(StackRawTerm::Fallthrough {
                disp: self.disp_id,
                pc: (self.pc_cur + 1).max(0) as usize,
                sp: self.sp,
            });
        }
        if let Some(t) = self.try_cond_handler(stmts)? {
            return Ok(t);
        }
        // General statement-by-statement execution (covers simple ops & fused superinstructions).
        for s in stmts.iter() {
            match s {
                Stmt::If { .. } => {
                    return Err(format!("unhandled if in stack handler at pc {}", self.site_pc));
                }
                Stmt::ForNum { .. } | Stmt::ForGen { .. } | Stmt::While { .. } | Stmt::Repeat { .. } => {
                    return Err(format!("unhandled loop in stack handler at pc {}", self.site_pc));
                }
                Stmt::Return(_) | Stmt::Break => {
                    return Err(format!("unhandled control in stack handler at pc {}", self.site_pc));
                }
                _ => {}
            }
            self.exec_one_stmt(s)?;
        }
        let final_pc = (self.pc_cur + 1).max(0) as usize;
        Ok(StackRawTerm::Fallthrough {
            disp: self.disp_id,
            pc: final_pc,
            sp: self.sp,
        })
    }

    fn exec_one_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Assign { targets, values } => {
                if self.try_exec_callpack_assign(targets, values, false)? {
                    return Ok(());
                }
                self.exec_assign_like(stmt)
            }
            Stmt::Local { .. } => self.exec_assign_like(stmt),
            Stmt::Call(e) => {
                if self.try_exec_tablemove_call(e)? {
                    return Ok(());
                }
                // Generic builtin call statements (e.g. closeupval helpers) are not supported yet.
                Err(format!("unhandled call stmt in stack handler at pc {}: {:?}", self.site_pc, e))
            }
            _ => self.exec_stmt(stmt),
        }
    }

    fn exec_assign_like(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Local { names, values } => {
                let mut hvals = Vec::with_capacity(names.len());
                for v in values.iter() {
                    hvals.push(self.eval_expr(v)?);
                }
                for (i, n) in names.iter().enumerate() {
                    let hv = hvals
                        .get(i)
                        .cloned()
                        .unwrap_or(HVal::Ir(IrVal::Const(ConstVal::Nil)));
                    if let HVal::Slot(r) = hv {
                        self.slot_origin.insert(n.clone(), r);
                    } else {
                        self.slot_origin.remove(n);
                    }
                    let snap = self.snapshot_hval(hv);
                    self.env.insert(n.clone(), snap);
                }
                Ok(())
            }
            Stmt::Assign { targets, values } => {
                let mut raw_vals = Vec::with_capacity(targets.len());
                for (i, _) in targets.iter().enumerate() {
                    if let Some(v) = values.get(i) {
                        raw_vals.push(self.eval_expr(v)?);
                    } else {
                        raw_vals.push(HVal::Ir(IrVal::Const(ConstVal::Nil)));
                    }
                }
                let mut stored_vals = Vec::with_capacity(raw_vals.len());
                for hv in raw_vals {
                    let hv2 = if targets.len() > 1 || values.len() > 1 {
                        self.snapshot_hval(hv.clone())
                    } else {
                        hv.clone()
                    };
                    stored_vals.push((hv, hv2));
                }
                for (i, t) in targets.iter().enumerate() {
                    let (raw_hv, snap_hv) = stored_vals
                        .get(i)
                        .cloned()
                        .unwrap_or((HVal::Ir(IrVal::Const(ConstVal::Nil)), HVal::Ir(IrVal::Const(ConstVal::Nil))));
                    if let Some(tn) = t.as_ident() {
                        if let HVal::Slot(r) = raw_hv {
                            self.slot_origin.insert(tn.to_string(), r);
                        } else if !self.is_sp(tn) && !self.is_pc(tn) {
                            self.slot_origin.remove(tn);
                        }
                    }
                    self.store_target(t, snap_hv)?;
                }
                Ok(())
            }
            _ => self.exec_stmt(stmt),
        }
    }
}

fn expr_is_regfile_index(d: &SiteDec, e: &Expr) -> bool {
    if let Expr::Index { base, .. } = e.strip_parens() {
        if let Some(bn) = base.as_ident() {
            return d.is_regfile(bn);
        }
    }
    false
}

pub(super) fn build_stack_vm_proto_cfg<'b>(
    proto_id: ProtoId,
    root_pid: ProtoId,
    cap: &RawProtoCapture,
    factory: &LiftedVmFactory,
    outer: &OuterConsts,
    session: &mut Stage2Session,
    vm: Option<&mut BootstrapVm<'b>>,
    init_keys_override: Option<[Option<u32>; 3]>,
    _fallback_hints: Option<&FallbackHints>,
    proto_summaries: &HashMap<ProtoId, ProtoReturnSummary>,
    cur_upvals: Option<&HashMap<u32, UpvalKnown>>,
    cur_param_consts: Option<&HashMap<usize, i64>>,
    observed_captures: &mut CaptureObs,
    pristine_cols: &mut FxHashMap<ProtoId, [Vec<i64>; 4]>,
    proto_l2_args: &mut HashMap<ProtoId, Vec<Val>>,
    decrypted_consts: &mut FxHashSet<(u64, i64)>,
    failed_consts: &mut FxHashMap<(u64, usize), bool>,
    const_pool_cache: &mut ConstPoolCache,
    stats: &mut CfgBuildStats,
) -> (IrFunc, Vec<ProtoId>) {
    let roles = &factory.roles;
    let mut cols: [Vec<i64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut int_col_tables: [Option<Rc<RefCell<LuaTable>>>; 4] = [None, None, None, None];
    for c in 0..4 {
        if let Some(aidx) = roles.int_col_arg_idx[c] {
            if let Some(v) = cap.factory_args.get(aidx) {
                cols[c] = extract_int_col(v);
                if let Val::Table(t) = v {
                    int_col_tables[c] = Some(t.clone());
                }
            }
        }
    }
    if let Some(pristine) = pristine_cols.get(&proto_id) {
        cols = pristine.clone();
        let max_len0 = cols.iter().map(|c| c.len()).max().unwrap_or(0);
        if max_len0 > 1 {
            sync_int_cols_to_tables(&cols, &int_col_tables, 1, max_len0);
        }
    } else {
        pristine_cols.insert(proto_id, cols.clone());
    }

    let mut const_cols: [Option<Rc<RefCell<LuaTable>>>; 4] = [None, None, None, None];
    for c in 0..4 {
        if let Some(aidx) = roles.const_col_arg_idx[c] {
            if let Some(Val::Table(t)) = cap.factory_args.get(aidx) {
                const_cols[c] = Some(t.clone());
            }
        }
    }
    let chunk_tbl: Option<Rc<RefCell<LuaTable>>> = roles.chunk_arg_idx.and_then(|aidx| {
        if let Some(Val::Table(t)) = cap.factory_args.get(aidx) {
            Some(t.clone())
        } else {
            None
        }
    });
    let chunk_id: u64 = chunk_tbl.as_ref().map(|t| t.borrow().id).unwrap_or(0);

    let entry_pc: usize = roles
        .entry_pc_arg_idx
        .and_then(|aidx| cap.factory_args.get(aidx)?.as_i64())
        .map(|n| n.max(1) as usize)
        .unwrap_or(1);
    let init_disp: u32 = roles
        .init_disp_arg_idx
        .and_then(|aidx| cap.factory_args.get(aidx)?.as_i64())
        .map(|n| n as u32)
        .unwrap_or(0);

    let mut init_keys: [Option<u32>; 3] = init_keys_override.unwrap_or([None, None, None]);
    if let Some(karg) = roles.keys_arg_idx {
        if let Some(Val::Table(kt)) = cap.factory_args.get(karg) {
            let kb = kt.borrow();
            if init_keys[0].is_none() {
                if let Some(v0) = kb.raw_get_int(1).as_i64() {
                    init_keys[0] = Some(v0 as u32);
                }
            }
            if init_keys[1].is_none() {
                if let Some(v1) = kb.raw_get_int(2).as_i64() {
                    init_keys[1] = Some(v1 as u32);
                }
            }
        }
    }
    let l2_args_opt = cap
        .upval_args
        .as_deref()
        .or_else(|| proto_l2_args.get(&proto_id).map(|v| v.as_slice()));
    if let Some(l2_args) = l2_args_opt {
        for kidx in 0..3 {
            if init_keys[kidx].is_none() {
                if let Some(aidx) = roles.key_l2_arg_idx[kidx] {
                    if let Some(v) = l2_args.get(aidx).and_then(|x| x.as_i64()) {
                        init_keys[kidx] = Some(v as u32);
                    }
                }
            }
        }
    }

    let outer_keys = init_keys;
    let shadow_key_disp = roles.stack_shadow_key.as_ref().map(|s| s.disp_id);
    let shadow_y_key = roles.stack_shadow_key.as_ref().and_then(|sh| {
        l2_args_opt
            .and_then(|l2| l2.get(sh.l2_arg_idx))
            .and_then(|v| v.as_i64())
            .map(|v| v as u32)
    });
    if shadow_key_disp == Some(init_disp) {
        init_keys = [shadow_y_key, outer_keys[1], outer_keys[0]];
    }
    let stack_base: i64 = roles
        .stack_top_arg_idx
        .and_then(|aidx| cap.factory_args.get(aidx)?.as_i64())
        .unwrap_or(0);

    let mut param_ints: HashMap<String, i64> = HashMap::new();
    for (name, &pidx) in &roles.param_indices {
        if let Some(v) = cap.factory_args.get(pidx).and_then(|v| v.as_i64()) {
            param_ints.insert(name.clone(), v);
        }
    }
    let reg_file_name = roles
        .var_roles
        .iter()
        .find_map(|(k, r)| if *r == VmRole::RegFile { Some(k.clone()) } else { None })
        .unwrap_or_default();
    let sp_name = roles
        .var_roles
        .iter()
        .find_map(|(k, r)| if *r == VmRole::StackPtr { Some(k.clone()) } else { None })
        .unwrap_or_default();
    let pc_name = roles
        .var_roles
        .iter()
        .find_map(|(k, r)| if *r == VmRole::Pc { Some(k.clone()) } else { None })
        .unwrap_or_default();
    let disp_name = roles
        .var_roles
        .iter()
        .find_map(|(k, r)| if *r == VmRole::DispId { Some(k.clone()) } else { None })
        .unwrap_or_default();

    let mut next_temp_reg: u32 = 100_000;
    let mut discovered_protos: Vec<ProtoId> = Vec::new();
    let mut decoded: FxHashMap<SiteKey, StackSite> = FxHashMap::default();
    let mut jump_targets: BTreeSet<SiteKey> = BTreeSet::new();
    let mut edge_pop_targets: FxHashMap<(SiteKey, SiteKey), EdgePopInfo> = FxHashMap::default();
    let mut fired_skip: FxHashMap<(u32, usize), usize> = FxHashMap::default();

    let mut builder = StackBuilder {
        proto_id,
        root_pid,
        cap,
        factory,
        outer,
        session,
        vm,
        proto_summaries,
        cur_upvals,
        cur_param_consts,
        observed_captures,
        proto_l2_args,
        failed_consts,
        const_pool_cache,
        stats,
        discovered_protos: &mut discovered_protos,
        next_temp_reg: &mut next_temp_reg,
        chunk_id,
        const_cols,
        chunk_tbl,
        factory_key: factory.factory_key.clone(),
        param_ints,
        stack_base,
        init_disp_arg: init_disp,
        reg_file_name,
        sp_name,
        pc_name,
        disp_name,
        outer_keys,
        shadow_key_disp,
        shadow_y_key,
    };

    let mut queue: VecDeque<StackWorkItem> = VecDeque::new();
    let mut visited_states: FxHashSet<(u32, usize, i64, [Option<u32>; 3])> = FxHashSet::default();
    let mut visit_counts: FxHashMap<SiteKey, usize> = FxHashMap::default();
    let mut pc_distinct_sps: FxHashMap<(u32, usize), FxHashSet<i64>> = FxHashMap::default();
    let mut site_seen_sigs: FxHashMap<SiteKey, FxHashSet<u64>> = FxHashMap::default();
    let mut unresolved_ij_sites: FxHashSet<SiteKey> = FxHashSet::default();
    let mut deferred_pop_reprops: Vec<StackWorkItem> = Vec::new();
    let mut deferred_pop_counts: FxHashMap<SiteKey, u8> = FxHashMap::default();
    let mut sd_scratch = SiteDecScratch::default();
    let mut prop_stack: Vec<SiteKey> = Vec::new();
    let mut prop_seen: FxHashSet<SiteKey> = FxHashSet::default();
    let mut total_steps = 0usize;
    jump_targets.insert((init_disp, entry_pc, stack_base));
    queue.push_back(StackWorkItem {
        disp_id: init_disp,
        pc: entry_pc,
        sp: stack_base,
        keys: init_keys,
        state: RegState::default(),
        pred: None,
        forward_depth: 0,
        from: None,
    });
    let dbg_slow_st = std::env::var("LURAPH_DBG_SLOW").is_ok();
    let t_st = std::time::Instant::now();
    while let Some(mut item) = queue.pop_front() {
        loop {
            total_steps += 1;
            if dbg_slow_st && total_steps % 2000 == 0 {
                eprintln!("[SLOW STACK] pid={} steps={} disp={} pc={} sp={} q={} vis={} dec={} const_steps={} ms={}", proto_id, total_steps, item.disp_id, item.pc, item.sp, queue.len(), visited_states.len(), decoded.len(), builder.stats.const_eval_steps, t_st.elapsed().as_millis());
            }
            if total_steps > STACK_MAX_INSTRS_PER_PROTO {
                break;
            }
            if item.sp < 0 || item.sp > stack_base.saturating_add(STACK_MAX_SP_OFFSET) {
                break;
            }
            let disp_id = item.disp_id;
            let pc = item.pc;
            let Some(disp) = builder
                .factory
                .dispatchers
                .get(&disp_id)
                .or_else(|| builder.factory.dispatchers.get(&crate::vm::UNRESOLVED_DISP_ID))
            else {
                builder.stats.smc_errors.push(format!(
                    "stack proto#{}: unknown dispatcher {} at pc {}",
                    proto_id, disp_id, pc
                ));
                break;
            };
            let op_col = disp.op_col as usize;
            if pc == 0 || pc >= cols[op_col].len() {
                builder.stats.smc_errors.push(format!(
                    "stack proto#{} disp={}: pc={} out of range (len={})",
                    proto_id,
                    disp_id,
                    pc,
                    cols[op_col].len()
                ));
                break;
            }
            if let Some(&skip_pc) = fired_skip.get(&(disp_id, pc)) {
                if !decoded.contains_key(&(disp_id, pc, item.sp)) {
                    decoded.insert(
                        (disp_id, pc, item.sp),
                        StackSite {
                            ops: Vec::new(),
                            term: StackRawTerm::Fallthrough {
                                disp: disp_id,
                                pc: skip_pc,
                                sp: item.sp,
                            },
                            is_unlifted: false,
                            is_nop: true,
                            cond_deps: Vec::new(),
                        },
                    );
                }
                item.forward_depth += 1;
                item.pc = skip_pc;
                continue;
            }
            if item.forward_depth >= MAX_FORWARD_DEPTH {
                builder.stats.smc_errors.push(format!(
                    "stack proto#{} disp={}: forward_depth limit at pc={}",
                    proto_id, disp_id, pc
                ));
                break;
            }
            // Resolve DynamicOpUnpack loop in place.
            let mut unpack_iters = 0usize;
            let mut smc_halted = false;
            let mut dyn_pre_cell: Option<[i64; 4]> = None;
            let mut dyn_patched = false;
            loop {
                let raw_op = cols[op_col][pc] as u32;
                let sem = disp.get_handler(raw_op);
                match sem {
                    Some(VmHandlerSemantics::DynamicOpUnpack {
                        key_idx,
                        key_init_disp,
                        packed_col,
                        split_mode,
                        patches,
                    }) => {
                        if unpack_iters >= MAX_DYNAMIC_UNPACK_ITERS {
                            builder.stats.smc_errors.push(format!(
                                "stack proto#{}: dynamic unpack exceeded iters at disp={} pc={}",
                                proto_id, disp_id, pc
                            ));
                            smc_halted = true;
                            break;
                        }
                        let eff_keys = item.keys;
                        let eff_key_idx = if *key_init_disp { 2 } else { *key_idx };
                        if dyn_pre_cell.is_none() {
                            let mut pre = [0i64; 4];
                            for c in 0..4 {
                                pre[c] = cols[c].get(pc).copied().unwrap_or(0);
                            }
                            dyn_pre_cell = Some(pre);
                        }
                        let dyn_res = apply_dynamic_unpack(
                            &mut cols,
                            pc,
                            eff_key_idx,
                            *packed_col,
                            *split_mode,
                            patches,
                            eff_keys,
                        );
                        match dyn_res {
                            Ok(()) => {
                                sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                                builder.stats.smc_dyn_unpacks += 1;
                                dyn_patched = true;
                                unpack_iters += 1;
                                continue;
                            }
                            Err(e) => {
                                builder.stats.smc_errors.push(format!(
                                    "stack proto#{} disp={} pc={}: {}",
                                    proto_id, disp_id, pc, e
                                ));
                                smc_halted = true;
                                break;
                            }
                        }
                    }
                    _ => break,
                }
            }
            if smc_halted {
                break;
            }
            let opcode = cols[op_col][pc] as u32;
            // Structured meta handlers (xorshift / lazy buffer xor / nop / switch fallthrough).
            if let Some(sem) = disp.get_handler(opcode) {
                match sem {
                    VmHandlerSemantics::Nop => {
                        if !decoded.contains_key(&(disp_id, pc, item.sp)) {
                            decoded.insert(
                                (disp_id, pc, item.sp),
                                StackSite {
                                    ops: Vec::new(),
                                    term: StackRawTerm::Fallthrough {
                                        disp: disp_id,
                                        pc: pc + 1,
                                        sp: item.sp,
                                    },
                                    is_unlifted: false,
                                    is_nop: true,
                                    cond_deps: Vec::new(),
                                },
                            );
                        }
                        item.forward_depth += 1;
                        item.pc = pc + 1;
                        continue;
                    }
                    VmHandlerSemantics::XorshiftBlockDecrypt {
                        start_col,
                        start_add,
                        len_col,
                        len_off,
                        seed_off,
                        seed_source,
                        col_shifts,
                        nop_col,
                        nop_val,
                        pc_extra_advance,
                    } => {
                        let start_raw = cols[*start_col as usize].get(pc).copied().unwrap_or(-1);
                        match apply_xorshift29(
                            &mut cols,
                            pc,
                            *start_col,
                            *start_add,
                            *len_col,
                            *len_off,
                            *seed_off,
                            *seed_source,
                            col_shifts,
                            *nop_col,
                            *nop_val,
                            item.keys,
                        ) {
                            Ok((s, e)) => {
                                sync_int_cols_to_tables(&cols, &int_col_tables, s, e);
                                sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                                builder.stats.smc_xorshifts += 1;
                                for ctbl in builder.const_cols.iter().flatten() {
                                    let mut tb = ctbl.borrow_mut();
                                    let tbl_id = tb.id;
                                    let is_lazy = tb.metatable.is_some()
                                        && matches!(tb.raw_get_int(-1), Val::Table(_));
                                    for target_pc in s..e {
                                        builder.failed_consts.remove(&(tbl_id, target_pc));
                                        if is_lazy
                                            && !matches!(
                                                tb.raw_get_int(target_pc as i64),
                                                Val::Nil | Val::Closure(_) | Val::Table(_)
                                            )
                                        {
                                            let _ = tb.raw_set(
                                                Val::Num(target_pc as f64),
                                                Val::Nil,
                                            );
                                        }
                                    }
                                }
                                let next_pc = ((pc as i64) + 1 + *pc_extra_advance as i64).max(0)
                                    as usize;
                                fired_skip.insert((disp_id, pc), next_pc);
                                if e > s {
                                    let keys_to_drop: Vec<SiteKey> = decoded
                                        .keys()
                                        .copied()
                                        .filter(|&(_, p, _)| p >= s && p < e)
                                        .collect();
                                    for k in keys_to_drop {
                                        decoded.remove(&k);
                                        visit_counts.remove(&k);
                                    }
                                    visited_states.retain(|&(_, p, _, _)| !(p >= s && p < e));
                                }
                                if !decoded.contains_key(&(disp_id, pc, item.sp)) {
                                    decoded.insert(
                                        (disp_id, pc, item.sp),
                                        StackSite {
                                            ops: Vec::new(),
                                            term: StackRawTerm::Fallthrough {
                                                disp: disp_id,
                                                pc: next_pc,
                                                sp: item.sp,
                                            },
                                            is_unlifted: false,
                                            is_nop: true,
                                            cond_deps: Vec::new(),
                                        },
                                    );
                                }
                                item.forward_depth += 1;
                                item.pc = next_pc;
                                continue;
                            }
                            Err(e) => {
                                builder.stats.smc_errors.push(format!(
                                    "stack proto#{} disp={} pc={}: {}",
                                    proto_id, disp_id, pc, e
                                ));
                                if start_raw >= 0 {
                                    break;
                                }
                                item.forward_depth += 1;
                                item.pc = pc + 1;
                                continue;
                            }
                        }
                    }
                    VmHandlerSemantics::LazyBufferXor {
                        const_id_col,
                        key_source,
                        packed_shift8,
                        off_slot,
                        buf_slot,
                        magic_xor,
                        varint,
                        patches,
                    } => {
                        let prev_dec_len = decrypted_consts.len();
                        let res = apply_lazy_buf_xor(
                            &mut cols,
                            pc,
                            builder.chunk_tbl.as_ref(),
                            *const_id_col,
                            *key_source,
                            *packed_shift8,
                            *off_slot,
                            *buf_slot,
                            *magic_xor,
                            *varint,
                            patches,
                            item.keys,
                            decrypted_consts,
                        );
                        match res {
                            Ok(cid) => {
                                fired_skip.insert((disp_id, pc), pc + 1);
                                builder
                                    .const_pool_cache
                                    .invalidate_cid(chunk_id, cid);
                                if let Some(ref mut vm) = builder.vm {
                                    vm.decrypted_consts.insert((chunk_id, cid));
                                }
                                if decrypted_consts.len() > prev_dec_len {
                                    builder.failed_consts.clear();
                                }
                                sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                                builder.stats.smc_lazy_xors += 1;
                                if !decoded.contains_key(&(disp_id, pc, item.sp)) {
                                    decoded.insert(
                                        (disp_id, pc, item.sp),
                                        StackSite {
                                            ops: Vec::new(),
                                            term: StackRawTerm::Fallthrough {
                                                disp: disp_id,
                                                pc: pc + 1,
                                                sp: item.sp,
                                            },
                                            is_unlifted: false,
                                            is_nop: true,
                                            cond_deps: Vec::new(),
                                        },
                                    );
                                }
                                item.forward_depth += 1;
                                item.pc = pc + 1;
                                continue;
                            }
                            Err(e) => {
                                builder.stats.smc_errors.push(format!(
                                    "stack proto#{} disp={} pc={}: {}",
                                    proto_id, disp_id, pc, e
                                ));
                                item.forward_depth += 1;
                                item.pc = pc + 1;
                                continue;
                            }
                        }
                    }
                    VmHandlerSemantics::DispatchSwitch { .. } => {}
                    VmHandlerSemantics::DynamicOpUnpack { .. } => unreachable!(),
                    VmHandlerSemantics::Generic { .. } | VmHandlerSemantics::Unlifted(_) => {}
                }
            }
            // Non-meta stack handler.
            let handler_ast = disp
                .stack_handlers
                .get(&opcode)
                .or(disp.stack_default_handler.as_ref());
            let Some(ast) = handler_ast else {
                // An opcode with no handler in this dispatcher is invalid/decoy bytecode on a
                // statically-overapproximated path; terminate that path instead of emitting an
                // unlifted marker that pollutes the output.
                if !disp.handlers.contains_key(&opcode) && !disp.stack_handlers.contains_key(&opcode) {
                    if !decoded.contains_key(&(disp_id, pc, item.sp)) {
                        decoded.insert(
                            (disp_id, pc, item.sp),
                            StackSite {
                                ops: Vec::new(),
                                term: StackRawTerm::Unreachable,
                                is_unlifted: false,
                                is_nop: true,
                                cond_deps: Vec::new(),
                            },
                        );
                    }
                    break;
                }
                let note = format!("no stack handler for disp={} op={}", disp_id, opcode);
                builder.stats.smc_errors.push(format!(
                    "stack proto#{} disp={} pc={}: {}",
                    proto_id, disp_id, pc, note
                ));
                let sp_set = pc_distinct_sps.entry((disp_id, pc)).or_default();
                if !sp_set.contains(&item.sp) && sp_set.len() >= STACK_MAX_DISTINCT_SP_PER_PC {
                    if dyn_patched {
                        if let Some(pre) = dyn_pre_cell {
                            for c in 0..4 {
                                if pc < cols[c].len() {
                                    cols[c][pc] = pre[c];
                                }
                            }
                            sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                        }
                    }
                    break;
                }
                sp_set.insert(item.sp);
                if !visited_states.insert((disp_id, pc, item.sp, item.keys)) {
                    break;
                }
                if decoded.get(&(disp_id, pc, item.sp)).is_none() {
                    decoded.insert(
                        (disp_id, pc, item.sp),
                        StackSite {
                            ops: vec![IrOp::Unlifted {
                                disp: disp_id,
                                opcode,
                                pc,
                                note,
                            }],
                            term: StackRawTerm::Fallthrough {
                                disp: disp_id,
                                pc: pc + 1,
                                sp: item.sp,
                            },
                            is_unlifted: true,
                            is_nop: false,
                            cond_deps: Vec::new(),
                        },
                    );
                }
                item.pc = pc + 1;
                item.forward_depth += 1;
                continue;
            };
            if ast.stmts.is_empty() {
                if !decoded.contains_key(&(disp_id, pc, item.sp)) {
                    decoded.insert(
                        (disp_id, pc, item.sp),
                        StackSite {
                            ops: Vec::new(),
                            term: StackRawTerm::Fallthrough {
                                disp: disp_id,
                                pc: pc + 1,
                                sp: item.sp,
                            },
                            is_unlifted: false,
                            is_nop: true,
                            cond_deps: Vec::new(),
                        },
                    );
                }
                item.forward_depth += 1;
                item.pc = pc + 1;
                continue;
            }
            if let Some(existing) = decoded.get(&(disp_id, pc, item.sp)) {
                let is_ind = matches!(existing.term, StackRawTerm::IndirectStackJump { .. });
                let deps_changed = !existing.cond_deps.is_empty()
                    && existing
                        .cond_deps
                        .iter()
                        .any(|(slot, sig)| slot_sig(&item.state, *slot) != *sig);
                let entry_sig = state_fingerprint(&item.state, item.keys);
                static DBG_ST_PC_PID: OnceLock<Option<usize>> = OnceLock::new();
                static DBG_ST_PCS: OnceLock<HashSet<usize>> = OnceLock::new();
                let dbg_st_watch = *DBG_ST_PC_PID.get_or_init(|| {
                    std::env::var("LURAPH_DBG_PID").ok().and_then(|s| s.parse().ok())
                }) == Some(proto_id)
                    && DBG_ST_PCS
                        .get_or_init(|| {
                            std::env::var("LURAPH_DBG_ST_PCS")
                                .ok()
                                .map(|s| {
                                    s.split(',')
                                        .filter_map(|t| t.trim().parse::<usize>().ok())
                                        .collect()
                                })
                                .unwrap_or_default()
                        })
                        .contains(&pc);
                if dbg_st_watch {
                    let sc = site_seen_sigs
                        .get(&(disp_id, pc, item.sp))
                        .map_or(0, |ss| ss.len());
                    let sa = site_seen_sigs
                        .get(&(disp_id, pc, item.sp))
                        .map_or(false, |ss| ss.contains(&entry_sig));
                    eprintln!(
                        "[DBG ST-EX] pid={} pc={} sp={} ind={} seen_already={} seen_cnt={} r31={:?} r26={:?} r32={:?}",
                        proto_id,
                        pc,
                        item.sp,
                        is_ind,
                        sa,
                        sc,
                        item.state.consts.get(&31),
                        item.state.consts.get(&26),
                        item.state.consts.get(&32)
                    );
                }
                if is_ind {
                    let seen_already = site_seen_sigs
                        .get(&(disp_id, pc, item.sp))
                        .map_or(false, |ss| ss.contains(&entry_sig));
                    if seen_already {
                        break;
                    }
                    let seen_cnt = site_seen_sigs
                        .get(&(disp_id, pc, item.sp))
                        .map_or(0, |ss| ss.len());
                    let allow_reprop = seen_cnt < STACK_MAX_SIGS_PER_INDIRECT_SITE;
                    if let StackRawTerm::IndirectStackJump { slot, sp_after, .. } = existing.term {
                        let existing_ops = existing.ops.clone();
                        for op in &existing_ops {
                            step_const_prop(
                                op,
                                &mut item.state,
                                &mut item.keys,
                                builder.proto_summaries,
                                builder.cur_upvals,
                                builder.cur_param_consts,
                                &mut *builder.observed_captures,
                                builder.outer,
                            );
                        }
                        let keys_hint = item.state.consts.get(&slot).copied();
                        let tgts = resolve_jump_reg_targets(slot, &item.state, &item.keys)
                            .or_else(|| keys_hint.map(|k| vec![k]));
                        if let Some(from) = item.from {
                            let pop_key = (disp_id, pc, item.sp);
                            let ent = edge_pop_targets
                                .entry((from, pop_key))
                                .or_insert(EdgePopInfo { unique: None, conflict: false });
                            match &tgts {
                                Some(tv) => ent.record(tv),
                                None => ent.conflict = true,
                            }
                        }
                        // Never drop newly discovered indirect targets just because the shared
                        // CFF pop-jump site has already seen >64 states; only cap redundant
                        // state re-propagation into targets that were already discovered.
                        if let Some(tgts) = tgts {
                            let mut any_new = false;
                            for k in tgts {
                                let target_pc = (k + 1).max(0) as usize;
                                let target_sp = sp_after;
                                let mut add = false;
                                if let Some(site) = decoded.get_mut(&(disp_id, pc, item.sp)) {
                                    if let StackRawTerm::IndirectStackJump { ref mut targets, .. } = site.term {
                                        if !targets.iter().any(|&(tv, _, _, _)| tv == k) {
                                            targets.push((k, disp_id, target_pc, target_sp));
                                            add = true;
                                            any_new = true;
                                        }
                                    }
                                }
                                if add {
                                    unresolved_ij_sites.remove(&(disp_id, pc, item.sp));
                                    jump_targets.insert((disp_id, target_pc, target_sp));
                                }
                                let target_key = (disp_id, target_pc, target_sp);
                                let next_sig = state_fingerprint(&item.state, item.keys);
                                let target_seen = site_seen_sigs
                                    .get(&target_key)
                                    .map_or(false, |ss| ss.contains(&next_sig));
                                let target_seen_cnt = site_seen_sigs
                                    .get(&target_key)
                                    .map_or(0, |ss| ss.len());
                                let allow_target_reprop = allow_reprop
                                    || (!unresolved_ij_sites.is_empty()
                                        && target_seen_cnt < STACK_MAX_SIGS_PER_SITE);
                                let needs_state = allow_target_reprop
                                    && !target_seen
                                    && needs_state_propagation(
                                        target_key,
                                        &item.state,
                                        &decoded,
                                        &mut prop_stack,
                                        &mut prop_seen,
                                    );
                                if dbg_st_watch {
                                    eprintln!(
                                        "[DBG ST-IND] pid={} pc={} sp={} -> tgt=({},{},{}) add={} tseen={} allow={} needs={}",
                                        proto_id, pc, item.sp, disp_id, target_pc, target_sp, add, target_seen, allow_target_reprop, needs_state
                                    );
                                }
                                if (add && !target_seen) || needs_state {
                                    queue.push_back(StackWorkItem {
                                        disp_id,
                                        pc: target_pc,
                                        sp: target_sp,
                                        keys: item.keys,
                                        state: item.state.clone(),
                                        pred: None,
                                        forward_depth: 0,
                                        from: Some((disp_id, pc, item.sp)),
                                    });
                                } else if !allow_target_reprop
                                    && !target_seen
                                    && deferred_pop_reprops.len() < 256
                                    && *deferred_pop_counts.get(&target_key).unwrap_or(&0) < 64
                                {
                                    *deferred_pop_counts.entry(target_key).or_insert(0) += 1;
                                    deferred_pop_reprops.push(StackWorkItem {
                                        disp_id,
                                        pc: target_pc,
                                        sp: target_sp,
                                        keys: item.keys,
                                        state: item.state.clone(),
                                        pred: None,
                                        forward_depth: 0,
                                        from: Some((disp_id, pc, item.sp)),
                                    });
                                }
                            }
                            if any_new || allow_reprop || !unresolved_ij_sites.is_empty() {
                                let ss = site_seen_sigs
                                    .entry((disp_id, pc, item.sp))
                                    .or_default();
                                if ss.len() < 2048 {
                                    ss.insert(entry_sig);
                                }
                            }
                        } else if allow_reprop {
                            site_seen_sigs
                                .entry((disp_id, pc, item.sp))
                                .or_default()
                                .insert(entry_sig);
                        }
                    }
                    break;
                }
                let seen_set = site_seen_sigs
                    .entry((disp_id, pc, item.sp))
                    .or_default();
                if seen_set.contains(&entry_sig) {
                    break;
                }
                if !deps_changed && seen_set.len() >= STACK_MAX_SIGS_PER_SITE {
                    break;
                }
                seen_set.insert(entry_sig);
                if deps_changed {
                    sd_scratch.clear();
                    let mut sd = SiteDec {
                        ctx: &mut builder,
                        cols: &cols,
                        state: &item.state,
                        site_pc: pc,
                        disp_id,
                        sp: item.sp,
                        pc_cur: pc as i64,
                        env: &mut sd_scratch.env,
                        out_ops: Vec::new(),
                        term: None,
                        next_sp: None,
                        written_slots: &mut sd_scratch.written_slots,
                        local_consts: &mut sd_scratch.local_consts,
                        local_truthy: &mut sd_scratch.local_truthy,
                        slot_origin: &mut sd_scratch.slot_origin,
                        pending_pack_locals: &mut sd_scratch.pending_pack_locals,
                        cond_dep_slots: &mut sd_scratch.cond_dep_slots,
                        disable_static_cond: true,
                        disable_state_consts: true,
                    };
                    if let Ok(new_term) = sd.decode_handler(&ast.stmts) {
                        let new_ops = std::mem::take(&mut sd.out_ops);
                        if let Some(site) = decoded.get_mut(&(disp_id, pc, item.sp)) {
                            site.ops = new_ops;
                            site.term = new_term;
                            site.cond_deps.clear();
                        }
                    }
                }
                let site_ref = &decoded[&(disp_id, pc, item.sp)];
                for op in &site_ref.ops {
                    step_const_prop(
                        op,
                        &mut item.state,
                        &mut item.keys,
                        builder.proto_summaries,
                        builder.cur_upvals,
                        builder.cur_param_consts,
                        &mut *builder.observed_captures,
                        builder.outer,
                    );
                }
                let term_act = transition_stack_term(
                    &site_ref.term,
                    &mut item,
                    &mut builder,
                    &mut jump_targets,
                    &mut queue,
                );
                match term_act {
                    StackTermAction::Continue => continue,
                    StackTermAction::Stop => break,
                }
            }
            let sp_set = pc_distinct_sps.entry((disp_id, pc)).or_default();
            if !sp_set.contains(&item.sp) && sp_set.len() >= STACK_MAX_DISTINCT_SP_PER_PC {
                if dyn_patched {
                    if let Some(pre) = dyn_pre_cell {
                        for c in 0..4 {
                            if pc < cols[c].len() {
                                cols[c][pc] = pre[c];
                            }
                        }
                        sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                    }
                }
                break;
            }
            sp_set.insert(item.sp);
            if !visited_states.insert((disp_id, pc, item.sp, item.keys)) {
                if dyn_patched {
                    if let Some(pre) = dyn_pre_cell {
                        for c in 0..4 {
                            if pc < cols[c].len() {
                                cols[c][pc] = pre[c];
                            }
                        }
                        sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                    }
                }
                break;
            }
            let vc = visit_counts.entry((disp_id, pc, item.sp)).or_insert(0);
            if *vc >= STACK_MAX_VISITS_PER_PC {
                if dyn_patched {
                    if let Some(pre) = dyn_pre_cell {
                        for c in 0..4 {
                            if pc < cols[c].len() {
                                cols[c][pc] = pre[c];
                            }
                        }
                        sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                    }
                }
                break;
            }
            *vc += 1;
            site_seen_sigs
                .entry((disp_id, pc, item.sp))
                .or_default()
                .insert(state_fingerprint(&item.state, item.keys));
            let (decode_res, out_ops, term, dep_slots) = {
                sd_scratch.clear();
                let mut sd = SiteDec {
                    ctx: &mut builder,
                    cols: &cols,
                    state: &item.state,
                    site_pc: pc,
                    disp_id,
                    sp: item.sp,
                    pc_cur: pc as i64,
                    env: &mut sd_scratch.env,
                    out_ops: Vec::new(),
                    term: None,
                    next_sp: None,
                    written_slots: &mut sd_scratch.written_slots,
                    local_consts: &mut sd_scratch.local_consts,
                    local_truthy: &mut sd_scratch.local_truthy,
                    slot_origin: &mut sd_scratch.slot_origin,
                    pending_pack_locals: &mut sd_scratch.pending_pack_locals,
                    cond_dep_slots: &mut sd_scratch.cond_dep_slots,
                    disable_static_cond: false,
                    disable_state_consts: false,
                };
                let res = sd.decode_handler(&ast.stmts);
                let term_out = match &res {
                    Ok(t) => t.clone(),
                    Err(_) => StackRawTerm::Fallthrough {
                        disp: disp_id,
                        pc: pc + 1,
                        sp: item.sp,
                    },
                };
                let ops = std::mem::take(&mut sd.out_ops);
                let dep_slots: Vec<u32> = sd.cond_dep_slots.iter().copied().collect();
                (res, ops, term_out, dep_slots)
            };
            let (site_ops, site_term, is_unlifted) = match decode_res {
                Ok(_) => (out_ops, term, false),
                Err(e) => {
                    if dyn_patched && e.starts_with("callpack: negative") {
                        if let Some(pre) = dyn_pre_cell {
                            for c in 0..4 {
                                if pc < cols[c].len() {
                                    cols[c][pc] = pre[c];
                                }
                            }
                            sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                        }
                        break;
                    }
                    if builder.stats.unlifted_details.len() < 64 {
                        builder.stats.unlifted_details.push(format!(
                            "stack proto#{} [{}] disp={} op={} pc={}: {}",
                            proto_id, builder.factory_key, disp_id, opcode, pc, e
                        ));
                    }
                    // Invalid-state / decoy path: terminate this path without emitting an
                    // unlifted marker (the remaining opcodes are unreachable at runtime).
                    (Vec::new(), StackRawTerm::Unreachable, false)
                }
            };
            // Capture entry-state signatures for any conditional-dependency slots BEFORE
            // applying `site_ops`, then apply `step_const_prop` BEFORE resolving
            // `IndirectStackJump` so fused writes to the jump slot (e.g. `Move { dst: slot }`)
            // are visible to `resolve_jump_reg_targets`.
            let cond_deps: Vec<(u32, SlotSig)> = dep_slots
                .iter()
                .map(|&sl| (sl, slot_sig(&item.state, sl)))
                .collect();
            let mut hit_noreturn = false;
            static DBG_ST_PID: OnceLock<Option<u32>> = OnceLock::new();
            let dbg_st_pid = *DBG_ST_PID.get_or_init(|| {
                std::env::var("LURAPH_DBG_PID")
                    .ok()
                    .and_then(|x| x.parse().ok())
            });
            for op in &site_ops {
                if op_is_luau_noreturn(op, &item.state) {
                    if dbg_st_pid == Some(proto_id as u32) {
                        eprintln!(
                            "[DBG ST NORET] pid={} disp={} pc={} sp={} op={:?}",
                            proto_id, disp_id, pc, item.sp, op
                        );
                    }
                    hit_noreturn = true;
                }
                step_const_prop(
                    op,
                    &mut item.state,
                    &mut item.keys,
                    builder.proto_summaries,
                    builder.cur_upvals,
                    builder.cur_param_consts,
                    &mut *builder.observed_captures,
                    builder.outer,
                );
            }
            if dbg_st_pid == Some(proto_id as u32) {
                static DBG_ST_CNT: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                if DBG_ST_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 120 {
                    eprintln!(
                        "[DBG ST SITE] pid={} disp={} pc={} sp={} op={} hit_noret={} keys={:?} ops={:?} term={:?}",
                        proto_id, disp_id, pc, item.sp, opcode, hit_noreturn, item.keys, site_ops, site_term
                    );
                }
            }
            // Resolve stack indirect jump target from the post-`site_ops` state.
            let mut site_term = if hit_noreturn
                || matches!(&site_term, StackRawTerm::CondJump { cond, .. } if cond_is_luau_noreturn(cond, &item.state))
            {
                StackRawTerm::Unreachable
            } else {
                site_term
            };
            if let StackRawTerm::IndirectStackJump { slot, sp_after, .. } = &site_term {
                let slot = *slot;
                let sp_after = *sp_after;
                let mut targets = Vec::new();
                let tgts = resolve_jump_reg_targets(slot, &item.state, &item.keys).unwrap_or_default();
                static DBG_ST_IJ: OnceLock<bool> = OnceLock::new();
                if tgts.is_empty()
                    && *DBG_ST_IJ.get_or_init(|| std::env::var("LURAPH_DBG_IJ_TRACE").is_ok())
                {
                    eprintln!(
                        "[DBG ST-IJ] pid={} disp={} pc={} sp={} slot={} keys={:?} consts_s={:?} abs_s={:?} ops={:?}",
                        proto_id,
                        disp_id,
                        pc,
                        item.sp,
                        slot,
                        item.keys,
                        item.state.consts.get(&slot),
                        item.state.abs.get(&slot),
                        site_ops
                    );
                }
                if let Some(from) = item.from {
                    let pop_key = (disp_id, pc, item.sp);
                    let ent = edge_pop_targets.entry((from, pop_key)).or_insert(EdgePopInfo { unique: None, conflict: false });
                    ent.record(&tgts);
                }
                for k in tgts {
                    let target_pc = (k + 1).max(0) as usize;
                    targets.push((k, disp_id, target_pc, sp_after));
                    jump_targets.insert((disp_id, target_pc, sp_after));
                    queue.push_back(StackWorkItem {
                        disp_id,
                        pc: target_pc,
                        sp: sp_after,
                        keys: item.keys,
                        state: item.state.clone(),
                        pred: None,
                        forward_depth: 0,
                        from: Some((disp_id, pc, item.sp)),
                    });
                }
                if targets.is_empty() {
                    unresolved_ij_sites.insert((disp_id, pc, item.sp));
                }
                site_term = StackRawTerm::IndirectStackJump {
                    slot,
                    sp_after,
                    targets,
                };
            }
            match &site_term {
                StackRawTerm::Return(_) | StackRawTerm::TailCall { .. } => {
                    let open = item.state.captured_open.clone();
                    for (&r, targets) in &open {
                        let known = lookup_reg_known(&item.state, r);
                        for &(cpid, s1) in targets {
                            builder.observed_captures.record_return_closed(cpid, s1, known);
                        }
                    }
                }
                _ => {}
            }
            let cur_sp = item.sp;
            let action = transition_stack_term(
                &site_term,
                &mut item,
                &mut builder,
                &mut jump_targets,
                &mut queue,
            );
            decoded.insert(
                (disp_id, pc, cur_sp),
                StackSite {
                    ops: site_ops,
                    term: site_term,
                    is_unlifted,
                    is_nop: false,
                    cond_deps,
                },
            );
            match action {
                StackTermAction::Continue => continue,
                StackTermAction::Stop => break,
            }
        }
        if queue.is_empty()
            && !unresolved_ij_sites.is_empty()
            && !deferred_pop_reprops.is_empty()
        {
            let pending = std::mem::take(&mut deferred_pop_reprops);
            for d_item in pending {
                let tkey = (d_item.disp_id, d_item.pc, d_item.sp);
                let sig = state_fingerprint(&d_item.state, d_item.keys);
                let tseen = site_seen_sigs
                    .get(&tkey)
                    .map_or(false, |ss| ss.contains(&sig));
                if !tseen
                    && needs_state_propagation(
                        tkey,
                        &d_item.state,
                        &decoded,
                        &mut prop_stack,
                        &mut prop_seen,
                    )
                {
                    queue.push_back(d_item);
                }
            }
        }
    } // end while
    let total_lifted = decoded.values().filter(|s| !s.is_unlifted).count();
    let unlifted_cnt = decoded.values().filter(|s| s.is_unlifted).count();
    // Second pass: safely thread pop-jump sites whose every recorded incoming edge resolves
    // to one and the same target value.
    {
        let rewrites: Vec<((SiteKey, SiteKey), i64)> = edge_pop_targets
            .iter()
            .filter_map(|(&(from, pop_key), info)| {
                if info.conflict {
                    return None;
                }
                info.unique.map(|k| ((from, pop_key), k))
            })
            .collect();
        for ((from, pop_key), k) in rewrites {
            let sp_after = match decoded.get(&pop_key).map(|s| &s.term) {
                Some(StackRawTerm::IndirectStackJump { sp_after, .. }) => *sp_after,
                _ => continue,
            };
            let new_key: SiteKey = (pop_key.0, (k + 1).max(0) as usize, sp_after);
            if new_key == pop_key {
                continue;
            }
            if let EdgeRewrite::Replaced = rewrite_site_edge(&mut decoded, from, pop_key, new_key) {
                jump_targets.insert(new_key);
            }
        }
    }
    // Ensure branch/merge targets become block starts.
    {
        let mut incoming: HashMap<SiteKey, usize> = HashMap::new();
        for site in decoded.values() {
            match &site.term {
                StackRawTerm::Fallthrough { disp, pc, sp } | StackRawTerm::Jump { disp, pc, sp } => {
                    *incoming.entry((*disp, *pc, *sp)).or_insert(0) += 1;
                }
                StackRawTerm::CondJump { then_t, else_t, .. } => {
                    *incoming.entry(*then_t).or_insert(0) += 1;
                    *incoming.entry(*else_t).or_insert(0) += 1;
                }
                StackRawTerm::ForNumStep { body_t, exit_t, .. }
                | StackRawTerm::ForGenStep { body_t, exit_t, .. } => {
                    *incoming.entry(*body_t).or_insert(0) += 1;
                    *incoming.entry(*exit_t).or_insert(0) += 1;
                }
                _ => {}
            }
        }
        for site in decoded.values() {
            match &site.term {
                StackRawTerm::Fallthrough { disp, pc, sp } | StackRawTerm::Jump { disp, pc, sp } => {
                    let tgt = (*disp, *pc, *sp);
                    if matches!(site.term, StackRawTerm::Jump { .. })
                        || incoming.get(&tgt).copied().unwrap_or(0) > 1
                        || decoded.contains_key(&tgt) == false
                    {
                        jump_targets.insert(tgt);
                    }
                }
                StackRawTerm::CondJump { then_t, else_t, .. } => {
                    jump_targets.insert(*then_t);
                    jump_targets.insert(*else_t);
                }
                StackRawTerm::ForNumStep { body_t, exit_t, .. }
                | StackRawTerm::ForGenStep { body_t, exit_t, .. } => {
                    jump_targets.insert(*body_t);
                    jump_targets.insert(*exit_t);
                }
                StackRawTerm::IndirectJump { targets, .. } => {
                    for &(_, d, p, sp) in targets {
                        jump_targets.insert((d, p, sp));
                    }
                }
                StackRawTerm::IndirectStackJump { targets, .. } => {
                    for &(_, d, p, sp) in targets {
                        jump_targets.insert((d, p, sp));
                    }
                }
                _ => {}
            }
        }
        // Backward fallthrough/jump edges (loop back-edges) must start a block.
        for (&(sd, spc, ssp), site) in decoded.iter() {
            if let StackRawTerm::Fallthrough { disp, pc, sp }
            | StackRawTerm::Jump { disp, pc, sp } = &site.term
            {
                if *disp < sd
                    || (*disp == sd && (*pc < spc || (*pc == spc && *sp <= ssp)))
                {
                    jump_targets.insert((*disp, *pc, *sp));
                }
            }
        }
    }
    // Partition into basic blocks.
    let mut block_starts: Vec<SiteKey> = Vec::new();
    let mut start_to_bb: HashMap<SiteKey, BlockId> = HashMap::new();
    if decoded.contains_key(&(init_disp, entry_pc, stack_base)) {
        start_to_bb.insert((init_disp, entry_pc, stack_base), 0);
        block_starts.push((init_disp, entry_pc, stack_base));
    }
    for &jt in &jump_targets {
        if decoded.contains_key(&jt) && !start_to_bb.contains_key(&jt) {
            let id = block_starts.len();
            start_to_bb.insert(jt, id);
            block_starts.push(jt);
        }
    }
    if block_starts.is_empty() {
        if let Some(&k) = decoded.keys().next() {
            start_to_bb.insert(k, 0);
            block_starts.push(k);
        }
    }

    let mut blocks: Vec<BasicBlock> = Vec::with_capacity(block_starts.len());
    for (bb_id, &(disp_id, start_pc, _start_sp)) in block_starts.iter().enumerate() {
        let mut bb_ops: Vec<(usize, IrOp)> = Vec::new();
        let mut cur: SiteKey = (disp_id, start_pc, _start_sp);
        let mut seen_in_bb: HashSet<SiteKey> = HashSet::new();
        let term = loop {
            if !seen_in_bb.insert(cur) {
                if let Some(&tb) = start_to_bb.get(&cur) {
                    break Terminator::Jump(tb);
                } else {
                    break Terminator::Unreachable;
                }
            }
            let Some(site) = decoded.get(&cur) else {
                break Terminator::Unreachable;
            };
            for op in &site.ops {
                if !matches!(op, IrOp::Nop) {
                    bb_ops.push((cur.1, op.clone()));
                }
            }
            match &site.term {
                StackRawTerm::Fallthrough { disp, pc, sp } => {
                    let next: SiteKey = (*disp, *pc, *sp);
                    if let Some(&tb) = start_to_bb.get(&next) {
                        break Terminator::Jump(tb);
                    }
                    if !decoded.contains_key(&next) {
                        break Terminator::Unreachable;
                    }
                    cur = next;
                }
                StackRawTerm::Jump { disp, pc, sp } => {
                    break start_to_bb
                        .get(&(*disp, *pc, *sp))
                        .copied()
                        .map(Terminator::Jump)
                        .unwrap_or(Terminator::Unreachable);
                }
                StackRawTerm::CondJump {
                    cond,
                    then_t,
                    else_t,
                } => {
                    let t_bb = start_to_bb.get(&(then_t.0, then_t.1, then_t.2)).copied();
                    let e_bb = start_to_bb.get(&(else_t.0, else_t.1, else_t.2)).copied();
                    match (t_bb, e_bb) {
                        (Some(tb), Some(eb)) => {
                            break Terminator::CondJump {
                                cond: cond.clone(),
                                then_bb: tb,
                                else_bb: eb,
                            };
                        }
                        (Some(tb), None) => break Terminator::Jump(tb),
                        (None, Some(eb)) => break Terminator::Jump(eb),
                        (None, None) => break Terminator::Unreachable,
                    }
                }
                StackRawTerm::ForNumStep {
                    var_reg,
                    body_t,
                    exit_t,
                } => {
                    let b_bb = start_to_bb.get(&(body_t.0, body_t.1, body_t.2)).copied().unwrap_or(bb_id);
                    let e_bb = start_to_bb.get(&(exit_t.0, exit_t.1, exit_t.2)).copied().unwrap_or(bb_id);
                    break Terminator::ForNumStep {
                        var_reg: *var_reg,
                        body_bb: b_bb,
                        exit_bb: e_bb,
                    };
                }
                StackRawTerm::ForGenStep {
                    base_reg,
                    var_regs,
                    body_t,
                    exit_t,
                } => {
                    let b_bb = start_to_bb.get(&(body_t.0, body_t.1, body_t.2)).copied().unwrap_or(bb_id);
                    let e_bb = start_to_bb.get(&(exit_t.0, exit_t.1, exit_t.2)).copied().unwrap_or(bb_id);
                    break Terminator::ForGenStep {
                        base_reg: *base_reg,
                        var_regs: var_regs.clone(),
                        body_bb: b_bb,
                        exit_bb: e_bb,
                    };
                }
                StackRawTerm::Return(rv) => break Terminator::Return(rv.clone()),
                StackRawTerm::TailCall { func, args } => {
                    break Terminator::TailCall {
                        func: func.clone(),
                        args: args.clone(),
                    }
                }
                StackRawTerm::IndirectJump { reg, targets } => {
                    let mapped: Vec<(i64, BlockId)> = targets
                        .iter()
                        .filter_map(|&(k, td, tp, tsp)| {
                            start_to_bb.get(&(td, tp, tsp)).map(|&b| (k, b))
                        })
                        .collect();
                    if mapped.is_empty() && !targets.is_empty() {
                        break Terminator::Unreachable;
                    }
                    if mapped.len() == 1 {
                        break Terminator::Jump(mapped[0].1);
                    }
                    break Terminator::IndirectJump {
                        reg: *reg,
                        targets: mapped,
                    };
                }
                StackRawTerm::IndirectStackJump { slot, targets, .. } => {
                    let mapped: Vec<(i64, BlockId)> = targets
                        .iter()
                        .filter_map(|&(k, td, tp, tsp)| {
                            start_to_bb.get(&(td, tp, tsp)).map(|&b| (k, b))
                        })
                        .collect();
                    if mapped.is_empty() && !targets.is_empty() {
                        break Terminator::Unreachable;
                    }
                    if mapped.len() == 1 {
                        break Terminator::Jump(mapped[0].1);
                    }
                    break Terminator::IndirectJump {
                        reg: *slot,
                        targets: mapped,
                    };
                }
                StackRawTerm::Unreachable => break Terminator::Unreachable,
            }
        };
        blocks.push(BasicBlock {
            id: bb_id,
            start_pc,
            disp_id,
            ops: bb_ops,
            term,
        });
    }

    let (mut num_params, mut is_vararg) = (0u32, true);
    if let Some(entry_bb) = blocks.first() {
        for (_, op) in &entry_bb.ops {
            if let IrOp::VarargLoad {
                count, pack_rest, ..
            } = op
            {
                num_params = *count;
                is_vararg = *pack_rest;
                break;
            }
        }
    }

    let mut seen_child = HashSet::new();
    discovered_protos.retain(|p| seen_child.insert(*p));

    let func = IrFunc {
        proto_id,
        name: if proto_id == root_pid {
            "main".to_string()
        } else {
            format!("fn_{}", proto_id)
        },
        num_params,
        is_vararg,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks,
        total_instrs_lifted: total_lifted,
        unlifted_instrs: unlifted_cnt,
    };
    (func, discovered_protos)
}

enum StackTermAction {
    Continue,
    Stop,
}

fn transition_stack_term(
    term: &StackRawTerm,
    item: &mut StackWorkItem,
    builder: &mut StackBuilder<'_, '_>,
    jump_targets: &mut BTreeSet<SiteKey>,
    queue: &mut VecDeque<StackWorkItem>,
) -> StackTermAction {
    let cur_disp = item.disp_id;
    let cur_pc = item.pc;
    let cur_sp = item.sp;
    match term {
        StackRawTerm::Fallthrough { disp, pc, sp } => {
            if *disp != cur_disp {
                item.keys = builder.keys_for_disp(cur_disp, *disp, item.keys);
            }
            item.disp_id = *disp;
            item.pc = *pc;
            item.sp = *sp;
            item.pred = None;
            item.forward_depth += 1;
            item.from = Some((cur_disp, cur_pc, cur_sp));
            StackTermAction::Continue
        }
        StackRawTerm::Jump { disp, pc, sp } => {
            jump_targets.insert((*disp, *pc, *sp));
            let state = std::mem::take(&mut item.state);
            queue.push_back(StackWorkItem {
                disp_id: *disp,
                pc: *pc,
                sp: *sp,
                keys: builder.keys_for_disp(cur_disp, *disp, item.keys),
                state,
                pred: None,
                forward_depth: 0,
                from: Some((cur_disp, cur_pc, cur_sp)),
            });
            StackTermAction::Stop
        }
        StackRawTerm::CondJump {
            cond,
            then_t,
            else_t,
        } => {
            let folded = eval_const_cond(cond, &item.state, &item.keys);
            let push_then = folded != Some(false);
            let push_else = folded != Some(true);
            let orig_state = std::mem::take(&mut item.state);
            if push_then {
                jump_targets.insert((then_t.0, then_t.1, then_t.2));
                let mut then_state = if push_else {
                    orig_state.clone()
                } else {
                    orig_state.clone()
                };
                refine_branch_cond(&mut then_state, cond, true);
                queue.push_back(StackWorkItem {
                    disp_id: then_t.0,
                    pc: then_t.1,
                    sp: then_t.2,
                    keys: builder.keys_for_disp(cur_disp, then_t.0, item.keys),
                    state: then_state,
                    pred: None,
                    forward_depth: 0,
                    from: Some((cur_disp, cur_pc, cur_sp)),
                });
            }
            if push_else {
                jump_targets.insert((else_t.0, else_t.1, else_t.2));
                let mut else_state = orig_state;
                refine_branch_cond(&mut else_state, cond, false);
                queue.push_back(StackWorkItem {
                    disp_id: else_t.0,
                    pc: else_t.1,
                    sp: else_t.2,
                    keys: builder.keys_for_disp(cur_disp, else_t.0, item.keys),
                    state: else_state,
                    pred: None,
                    forward_depth: 0,
                    from: Some((cur_disp, cur_pc, cur_sp)),
                });
            }
            StackTermAction::Stop
        }
        StackRawTerm::ForNumStep {
            var_reg,
            body_t,
            exit_t,
        } => {
            jump_targets.insert((body_t.0, body_t.1, body_t.2));
            jump_targets.insert((exit_t.0, exit_t.1, exit_t.2));
            let mut body_state = std::mem::take(&mut item.state);
            if let Some((_, Some(la))) = body_state.for_num_stack.last().cloned() {
                body_state.set_abs(*var_reg, la);
            } else {
                body_state.invalidate(*var_reg);
            }
            let mut exit_state = body_state.clone();
            exit_state.invalidate(*var_reg);
            exit_state.for_num_stack.pop();
            queue.push_back(StackWorkItem {
                disp_id: body_t.0,
                pc: body_t.1,
                sp: body_t.2,
                keys: builder.keys_for_disp(cur_disp, body_t.0, item.keys),
                state: body_state,
                pred: None,
                forward_depth: 0,
                from: Some((cur_disp, cur_pc, cur_sp)),
            });
            queue.push_back(StackWorkItem {
                disp_id: exit_t.0,
                pc: exit_t.1,
                sp: exit_t.2,
                keys: builder.keys_for_disp(cur_disp, exit_t.0, item.keys),
                state: exit_state,
                pred: None,
                forward_depth: 0,
                from: Some((cur_disp, cur_pc, cur_sp)),
            });
            StackTermAction::Stop
        }
        StackRawTerm::ForGenStep {
            base_reg,
            var_regs,
            body_t,
            exit_t,
        } => {
            jump_targets.insert((body_t.0, body_t.1, body_t.2));
            jump_targets.insert((exit_t.0, exit_t.1, exit_t.2));
            let mut body_state = std::mem::take(&mut item.state);
            for r in 0..3 { body_state.invalidate(*base_reg + r); }
            for r in var_regs { body_state.invalidate(*r); }
            let exit_state = body_state.clone();
            queue.push_back(StackWorkItem {
                disp_id: body_t.0,
                pc: body_t.1,
                sp: body_t.2,
                keys: builder.keys_for_disp(cur_disp, body_t.0, item.keys),
                state: body_state,
                pred: None,
                forward_depth: 0,
                from: Some((cur_disp, cur_pc, cur_sp)),
            });
            queue.push_back(StackWorkItem {
                disp_id: exit_t.0,
                pc: exit_t.1,
                sp: exit_t.2,
                keys: builder.keys_for_disp(cur_disp, exit_t.0, item.keys),
                state: exit_state,
                pred: None,
                forward_depth: 0,
                from: Some((cur_disp, cur_pc, cur_sp)),
            });
            StackTermAction::Stop
        }
        StackRawTerm::Return(_) | StackRawTerm::TailCall { .. } => StackTermAction::Stop,
        StackRawTerm::IndirectJump { .. } | StackRawTerm::IndirectStackJump { .. } => {
            StackTermAction::Stop
        }
        StackRawTerm::Unreachable => StackTermAction::Stop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_needs_state_propagation_empty_indirect_jumps() {
        let mut decoded: FxHashMap<SiteKey, StackSite> = FxHashMap::default();
        // (0, 1, 0) -> (0, 2, 1) -> IndirectStackJump with empty targets (unresolved IJ).
        decoded.insert(
            (0, 1, 0),
            StackSite {
                ops: Vec::new(),
                term: StackRawTerm::Jump { disp: 0, pc: 2, sp: 1 },
                is_unlifted: false,
                is_nop: false,
                cond_deps: Vec::new(),
            },
        );
        decoded.insert(
            (0, 2, 1),
            StackSite {
                ops: Vec::new(),
                term: StackRawTerm::IndirectStackJump {
                    slot: 1,
                    sp_after: 0,
                    targets: Vec::new(),
                },
                is_unlifted: false,
                is_nop: false,
                cond_deps: Vec::new(),
            },
        );

        let st = RegState::default();
        let mut stack = Vec::new();
        let mut seen = FxHashSet::default();
        assert!(
            needs_state_propagation((0, 1, 0), &st, &decoded, &mut stack, &mut seen),
            "must keep propagating through paths that reach an unresolved IndirectStackJump"
        );

        // Once IndirectStackJump has a resolved target ending in Return, propagation can stop.
        decoded.insert(
            (0, 3, 0),
            StackSite {
                ops: Vec::new(),
                term: StackRawTerm::Return(ReturnVals::Empty),
                is_unlifted: false,
                is_nop: false,
                cond_deps: Vec::new(),
            },
        );
        if let Some(s) = decoded.get_mut(&(0, 2, 1)) {
            s.term = StackRawTerm::IndirectStackJump {
                slot: 1,
                sp_after: 0,
                targets: vec![(2, 0, 3, 0)],
            };
        }
        assert!(
            !needs_state_propagation((0, 1, 0), &st, &decoded, &mut stack, &mut seen),
            "once all reachable IndirectStackJump targets are resolved and deps match, propagation stops"
        );

        // Same rule for IndirectJump with empty targets.
        if let Some(s) = decoded.get_mut(&(0, 2, 1)) {
            s.term = StackRawTerm::IndirectJump {
                reg: 1,
                targets: Vec::new(),
            };
        }
        assert!(
            needs_state_propagation((0, 1, 0), &st, &decoded, &mut stack, &mut seen),
            "must keep propagating through paths that reach an unresolved IndirectJump"
        );
    }
}

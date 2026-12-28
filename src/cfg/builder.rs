use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::rc::Rc;

use crate::deser::value::TableKeyVal;
use crate::deser::{BuiltinId, ClosureTag, LuaTable, OuterEntryRole, ProtoId, RawProtoKind, Stage2Session, Val};
use crate::ir::{
    BasicBlock, BlockId, CallArgs, CallRets, ConstVal, IrBinOp, IrCond, IrFunc, IrModule, IrOp,
    IrUnOp, IrVal, ReturnVals, Terminator, UpvalCaptureSpec,
};
use crate::vm::{
    LiftedVmFactory, TmplCallArgs, TmplCallRets, TmplCond, TmplOp, TmplReturnVals, TmplTerm,
    TmplVal, UpvalKindMap, VmHandlerSemantics,
};
use crate::vm_exec::{BootstrapVm, FallbackHints, UnpackReport};

use super::smc::{apply_dynamic_unpack, apply_lazy_buf_xor, apply_xorshift29};
use super::unicode_norm::{nfc_normalize, nfd_normalize};

const MAX_DYNAMIC_UNPACK_ITERS: usize = 8;
const MAX_INSTRS_PER_PROTO: usize = 45_000;
const MAX_VISITS_PER_PC: usize = 4;
const MAX_FORWARD_DEPTH: u16 = 2048;
const MAX_PROTOS_PER_MODULE: usize = 512;
const MAX_CONST_EVAL_STEPS_PER_MODULE: u64 = 400_000_000;

#[derive(Debug, Clone)]
pub struct CfgBuildStats {
    pub protos_lifted: usize,
    pub vm_protos_lifted: usize,
    pub native_protos_discovered: usize,
    pub total_blocks: usize,
    pub total_instrs: usize,
    pub unlifted_instrs: usize,
    pub smc_xorshifts: usize,
    pub smc_dyn_unpacks: usize,
    pub smc_lazy_xors: usize,
    pub const_ok: usize,
    pub const_err: usize,
    pub const_timeout: usize,
    pub const_eval_steps: u64,
    pub unpacked_chunk2: bool,
    pub unpack_vm_steps: u64,
    pub unpack_note: Option<String>,
    pub smc_errors: Vec<String>,
    pub unlifted_details: Vec<String>,
}

impl Default for CfgBuildStats {
    fn default() -> Self {
        Self {
            protos_lifted: 0,
            vm_protos_lifted: 0,
            native_protos_discovered: 0,
            total_blocks: 0,
            total_instrs: 0,
            unlifted_instrs: 0,
            smc_xorshifts: 0,
            smc_dyn_unpacks: 0,
            smc_lazy_xors: 0,
            const_ok: 0,
            const_err: 0,
            const_timeout: 0,
            const_eval_steps: 0,
            unpacked_chunk2: false,
            unpack_vm_steps: 0,
            unpack_note: None,
            smc_errors: Vec::new(),
            unlifted_details: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
enum RawEdgeTerm {
    Fallthrough(u32, usize),
    Jump(u32, usize),
    CondJump {
        cond: IrCond,
        then_target: (u32, usize),
        else_target: (u32, usize),
    },
    ForNumStep {
        var_reg: u32,
        body_target: (u32, usize),
        exit_target: (u32, usize),
    },
    ForGenStep {
        base_reg: u32,
        var_regs: Vec<u32>,
        body_target: (u32, usize),
        exit_target: (u32, usize),
    },
    Return(ReturnVals),
    TailCall {
        func: IrVal,
        args: CallArgs,
    },
    IndirectJump {
        reg: u32,
        targets: Vec<(i64, u32, usize)>,
    },
    Unreachable,
}

#[derive(Debug, Clone)]
struct DecodedSite {
    ops: Vec<IrOp>,
    term: RawEdgeTerm,
    is_unlifted: bool,
    is_nop: bool,
}

/// Build the full `IrModule` starting from `session.root_proto_id` (and every reachable child
/// VM prototype discovered via `NewClosure` or constant tables).
pub fn build_module_cfg(
    session: &mut Stage2Session,
    lifted_factories: &HashMap<String, LiftedVmFactory>,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    build_module_cfg_with_vm(session, lifted_factories, None, false)
}

/// Build the full `IrModule` on fallback using runtime-resolved `JumpReg` and dynamic-unpack hints recorded during Stage-2.5.
pub fn build_module_cfg_with_hints<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    fallback_hints: Option<&FallbackHints>,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    build_module_cfg_inner(session, lifted_factories, None, false, fallback_hints)
}

/// Build the full `IrModule`, optionally anchored at a Stage-2.5 unpacked Chunk #2 user entry
/// and routing lazy constant decoding through the live `BootstrapVm`.
pub fn build_module_cfg_with_vm<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    unpacked: Option<(&mut BootstrapVm<'a>, &UnpackReport)>,
    keep_bootstrap: bool,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    build_module_cfg_inner(session, lifted_factories, unpacked, keep_bootstrap, None)
}

fn build_module_cfg_inner<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    unpacked: Option<(&mut BootstrapVm<'a>, &UnpackReport)>,
    keep_bootstrap: bool,
    fallback_hints: Option<&FallbackHints>,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    let mut stats = CfgBuildStats::default();
    let mut worklist: VecDeque<ProtoId> = VecDeque::new();
    let mut queued: HashSet<ProtoId> = HashSet::new();
    let mut proto_l2_args: HashMap<ProtoId, Vec<Val>> = HashMap::new();
    let mut init_keys_override: HashMap<ProtoId, [Option<u32>; 2]> = HashMap::new();
    let mut decrypted_consts: HashSet<(u64, i64)> = HashSet::new();
    let mut failed_consts: HashSet<(u64, usize)> = HashSet::new();
    // Memoize M:cO(chunk, const_id, tag) across all PCs & protos sharing the same chunk!
    let mut const_pool_cache: HashMap<(u64, i64, Option<TableKeyVal>), Val> = HashMap::new();

    let (mut vm_opt, bootstrap_ids, root_pid) = match unpacked {
        Some((vm, rep)) => {
            stats.unpacked_chunk2 = true;
            stats.unpack_vm_steps = rep.vm_steps;
            let rpid = rep.user_root_proto_id;
            for (pid, args) in vm.all_inst_l2_args(&session.evaluator) {
                proto_l2_args.insert(pid, args);
            }
            if let Some(args) =
                vm.extract_closure_l2_args(&session.evaluator, &rep.user_root_closure, rpid)
            {
                proto_l2_args.insert(rpid, args);
            }
            let rkeys =
                vm.resolve_closure_init_keys(&session.evaluator, &rep.user_root_closure, rpid);
            if rkeys[0].is_some() || rkeys[1].is_some() {
                init_keys_override.insert(rpid, rkeys);
            }
            let mut bset = rep.bootstrap_proto_ids.clone();
            if let Some(c1_root) = session.root_proto_id {
                if c1_root != rpid {
                    bset.insert(c1_root);
                }
            }
            (Some(vm), bset, rpid)
        }
        None => (None, HashSet::new(), session.root_proto_id.unwrap_or(0)),
    };

    if root_pid < session.evaluator.captured_protos.len() {
        worklist.push_back(root_pid);
        queued.insert(root_pid);
    }
    if keep_bootstrap {
        if let Some(c1_root) = session.root_proto_id {
            if c1_root < session.evaluator.captured_protos.len() && queued.insert(c1_root) {
                worklist.push_back(c1_root);
            }
        }
    }

    let mut funcs: Vec<IrFunc> = Vec::new();
    let mut native_pids: Vec<ProtoId> = Vec::new();
    let mut proto_summaries: HashMap<ProtoId, ProtoReturnSummary> = HashMap::new();
    let mut proto_called_children: HashMap<ProtoId, HashSet<ProtoId>> = HashMap::new();
    let mut func_idx_by_pid: HashMap<ProtoId, usize> = HashMap::new();
    // Upvalue constant & ProtoRef tracking for read-only captured keys/helpers:
    let mut proto_upval_obs: HashMap<(ProtoId, u32), Option<UpvalKnown>> = HashMap::new();
    let mut proto_upval_mutated: HashSet<(ProtoId, u32)> = HashSet::new();
    let mut proto_parent_uv_links: Vec<(ProtoId, ProtoId, u32, u32)> = Vec::new(); // (parent, child, child_s1, parent_u1)
    let mut proto_upval_known: HashMap<ProtoId, HashMap<u32, UpvalKnown>> = HashMap::new();
    let mut prev_relift_summaries: HashMap<ProtoId, ProtoReturnSummary> = HashMap::new();
    let mut prev_relift_upvals: HashMap<ProtoId, HashMap<u32, UpvalKnown>> = HashMap::new();

    // Helper: run CFG construction for every queued VM proto using current summaries & known upvalues.
    let mut pass = 0usize;
    loop {
        while let Some(pid) = worklist.pop_front() {
            if stats.protos_lifted >= MAX_PROTOS_PER_MODULE && !func_idx_by_pid.contains_key(&pid) {
                break;
            }
            if !keep_bootstrap && pid != root_pid && bootstrap_ids.contains(&pid) {
                continue;
            }
            let Some(cap) = session.evaluator.captured_protos.get(pid).cloned() else {
                continue;
            };
            match cap.kind {
                RawProtoKind::Vm => {
                    let Some(factory) = lifted_factories.get(&cap.factory_key) else {
                        stats.smc_errors.push(format!(
                            "proto#{}: missing lifted VM factory '{}'",
                            pid, cap.factory_key
                        ));
                        continue;
                    };
                    let cur_uv_map = proto_upval_known.get(&pid);
                    let mut observed_captures = CaptureObs::default();
                    let (mut func, discovered) = build_vm_proto_cfg(
                        pid,
                        root_pid,
                        &cap,
                        factory,
                        session,
                        vm_opt.as_deref_mut(),
                        init_keys_override.get(&pid).copied(),
                        fallback_hints,
                        &proto_summaries,
                        cur_uv_map,
                        &mut observed_captures,
                        &mut proto_l2_args,
                        &mut decrypted_consts,
                        &mut failed_consts,
                        &mut const_pool_cache,
                        &mut stats,
                    );
                    if pid != root_pid && bootstrap_ids.contains(&pid) {
                        func.is_bootstrap = true;
                    }

                    // Track SetUpval mutations & register write counts in `func` so only truly
                    // read-only (or finalized-before-close) captured upvalue values propagate!
                    let mut reg_writes: HashMap<u32, usize> = HashMap::new();
                    let mut has_zero_uv = false;
                    for bb in &func.blocks {
                        for (_, op) in &bb.ops {
                            for wr in crate::opt::op_written_regs(op) {
                                *reg_writes.entry(wr).or_insert(0) += 1;
                            }
                            match op {
                                IrOp::GetUpval { idx: 0, .. }
                                | IrOp::SetUpval { idx: 0, .. }
                                | IrOp::GetUpvalTable { idx: 0, .. }
                                | IrOp::SetUpvalTable { idx: 0, .. } => has_zero_uv = true,
                                _ => {}
                            }
                        }
                    }
                    for bb in &func.blocks {
                        for (_, op) in &bb.ops {
                            match op {
                                IrOp::SetUpval { idx, .. } => {
                                    let norm = if has_zero_uv { idx + 1 } else { *idx };
                                    proto_upval_mutated.insert((pid, norm));
                                }
                                IrOp::NewClosure {
                                    proto_id: cpid,
                                    upvals,
                                    ..
                                } => {
                                    for (s0, spec) in upvals.iter().enumerate() {
                                        if let UpvalCaptureSpec::ParentUpval(pu) = spec {
                                            let p_norm = if has_zero_uv { pu + 1 } else { *pu };
                                            proto_parent_uv_links.push((
                                                pid,
                                                *cpid,
                                                (s0 as u32) + 1,
                                                p_norm,
                                            ));
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    for (cpid, s1, known_opt, open_info) in observed_captures.immediate {
                        let safe_val = match open_info {
                            None => known_opt,
                            Some((r, pre_writes)) => {
                                // 1. Explicit `CloseUpvals(r)` observed: exact Luau upvalue final value.
                                if let Some(&closed_val) =
                                    observed_captures.explicit_closed.get(&(cpid, s1))
                                {
                                    closed_val
                                } else if let Some(&Some(ret_val)) =
                                    observed_captures.return_closed.get(&(cpid, s1))
                                {
                                    // 2. Reached Return/TailCall with a single consistent constant.
                                    Some(ret_val)
                                } else if let Some(&(pr, post_cnt, Some(post_val))) =
                                    observed_captures.post_writes.get(&(cpid, s1))
                                {
                                    // 3. Post-NewClosure key finalization (e.g. `r = r ^ k` right
                                    //    after NewClosure) with all writes to `r` accounted for.
                                    if pr == r
                                        && reg_writes.get(&r).copied().unwrap_or(0)
                                            <= pre_writes.saturating_add(post_cnt)
                                    {
                                        Some(post_val)
                                    } else {
                                        None
                                    }
                                } else if reg_writes.get(&r).copied().unwrap_or(0) <= 1 {
                                    // 4. Single-write OpenReg never updated after NewClosure.
                                    known_opt
                                } else {
                                    None
                                }
                            }
                        };
                        match proto_upval_obs.get_mut(&(cpid, s1)) {
                            None => {
                                proto_upval_obs.insert((cpid, s1), safe_val);
                            }
                            Some(slot) => {
                                if *slot != safe_val {
                                    *slot = None;
                                }
                            }
                        }
                    }

                    let summary = extract_proto_return_summary(&func, cur_uv_map);
                    if !summary.slots.is_empty() {
                        proto_summaries.insert(pid, summary);
                    }
                    let mut called_set = HashSet::new();
                    for &c in &discovered {
                        called_set.insert(c);
                    }
                    proto_called_children.insert(pid, called_set);

                    if let Some(&old_idx) = func_idx_by_pid.get(&pid) {
                        let old = &funcs[old_idx];
                        stats.total_blocks = stats
                            .total_blocks
                            .saturating_sub(old.blocks.len())
                            + func.blocks.len();
                        stats.total_instrs = stats
                            .total_instrs
                            .saturating_sub(old.total_instrs_lifted)
                            + func.total_instrs_lifted;
                        stats.unlifted_instrs = stats
                            .unlifted_instrs
                            .saturating_sub(old.unlifted_instrs)
                            + func.unlifted_instrs;
                        funcs[old_idx] = func;
                    } else {
                        stats.protos_lifted += 1;
                        stats.vm_protos_lifted += 1;
                        stats.total_blocks += func.blocks.len();
                        stats.total_instrs += func.total_instrs_lifted;
                        stats.unlifted_instrs += func.unlifted_instrs;
                        func_idx_by_pid.insert(pid, funcs.len());
                        funcs.push(func);
                    }

                    for child in discovered {
                        if !keep_bootstrap && child != root_pid && bootstrap_ids.contains(&child) {
                            continue;
                        }
                        if queued.insert(child) {
                            worklist.push_back(child);
                        }
                    }
                }
                RawProtoKind::NativeJit => {
                    if !native_pids.contains(&pid) {
                        stats.native_protos_discovered += 1;
                        native_pids.push(pid);
                    }
                }
            }
        }

        // Propagate SetUpval mutations transitively up `ParentUpval` chains and rebuild
        // the read-only `proto_upval_known` map.
        for _ in 0..8 {
            let mut m_changed = false;
            for &(parent, child, cs1, pu1) in &proto_parent_uv_links {
                if proto_upval_mutated.contains(&(child, cs1)) {
                    if proto_upval_mutated.insert((parent, pu1)) {
                        m_changed = true;
                    }
                }
            }
            if !m_changed {
                break;
            }
        }
        proto_upval_known.clear();
        for (&(cpid, s1), val_opt) in &proto_upval_obs {
            if let Some(v) = val_opt {
                if !proto_upval_mutated.contains(&(cpid, s1)) {
                    proto_upval_known.entry(cpid).or_default().insert(s1, *v);
                }
            }
        }

        // Interprocedural key-weaving & upvalue-key refinement pass (at most 4 passes):
        // re-lift any proto whose child gained a new return summary OR whose own read-only
        // captured upvalues gained new constants/proto-refs!
        pass += 1;
        if pass > 4 {
            break;
        }
        let mut to_relift_set: HashSet<ProtoId> = HashSet::new();
        for (&caller_pid, children) in &proto_called_children {
            let child_summary_changed = children.iter().any(|c| {
                proto_summaries
                    .get(c)
                    .map_or(false, |cur| prev_relift_summaries.get(c) != Some(cur))
            });
            if child_summary_changed {
                to_relift_set.insert(caller_pid);
            }
        }
        for (&cpid, uv_map) in &proto_upval_known {
            if prev_relift_upvals.get(&cpid) != Some(uv_map) && func_idx_by_pid.contains_key(&cpid)
            {
                to_relift_set.insert(cpid);
            }
        }
        if to_relift_set.is_empty() {
            break;
        }
        prev_relift_summaries = proto_summaries.clone();
        prev_relift_upvals = proto_upval_known.clone();
        failed_consts.clear();
        let mut to_relift: Vec<ProtoId> = to_relift_set.into_iter().collect();
        to_relift.sort_unstable();
        for pid in to_relift {
            worklist.push_back(pid);
        }
    }

    // Also collect any captured UserJitFactory native protos that were created during deserialization
    // even if not yet queued (omitting Chunk-1 bootstrap JIT helpers unless `--keep-bootstrap`).
    for cap in &session.evaluator.captured_protos {
        if cap.kind == RawProtoKind::NativeJit
            && session.outer_roles.get(&cap.factory_key) == Some(&OuterEntryRole::UserJitFactory)
            && (keep_bootstrap || !bootstrap_ids.contains(&cap.id))
            && !native_pids.contains(&cap.id)
        {
            native_pids.push(cap.id);
        }
    }

    (
        IrModule {
            root_proto_id: root_pid,
            funcs,
        },
        native_pids,
        stats,
    )
}

fn extract_int_col(val: &Val) -> Vec<i64> {
    let Val::Table(t) = val else {
        return Vec::new();
    };
    let tb = t.borrow();
    let mut max_idx = tb.array.len();
    for (k, _, v) in &tb.entries {
        if !matches!(v, Val::Nil) {
            if let TableKeyVal::Int(i) = k {
                if *i >= 1 && (*i as usize) <= 5_000_000 {
                    max_idx = max_idx.max(*i as usize);
                }
            }
        }
    }
    let mut out = vec![0i64; max_idx + 1];
    for (i, v) in tb.array.iter().enumerate() {
        if let Some(n) = v.as_i64() {
            out[i + 1] = n;
        } else if let Val::Num(f) = v {
            out[i + 1] = *f as i64;
        }
    }
    for (k, _, v) in &tb.entries {
        if let TableKeyVal::Int(i) = k {
            if *i >= 1 && (*i as usize) < out.len() {
                if let Some(n) = v.as_i64() {
                    out[*i as usize] = n;
                } else if let Val::Num(f) = v {
                    out[*i as usize] = *f as i64;
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
enum PredEdge {
    Fallthrough(u32, usize),
    Jump(u32, usize),
    CondThen(u32, usize),
    CondElse(u32, usize),
    ForBody(u32, usize),
    ForExit(u32, usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum KeyRetExpr {
    Const(i64),
    Param(usize),
    BinOp(IrBinOp, Box<KeyRetExpr>, Box<KeyRetExpr>),
    UnOp(IrUnOp, Box<KeyRetExpr>),
}

impl KeyRetExpr {
    fn eval(&self, args: &[Option<i64>]) -> Option<i64> {
        match self {
            KeyRetExpr::Const(c) => Some(*c),
            KeyRetExpr::Param(i) => args.get(*i).copied().flatten(),
            KeyRetExpr::BinOp(op, l, r) => eval_binop_i64(*op, l.eval(args)?, r.eval(args)?),
            KeyRetExpr::UnOp(op, v) => {
                let a = v.eval(args)?;
                match op {
                    IrUnOp::Neg => Some(-a),
                    IrUnOp::BitNot => Some((!(a as u32)) as i64),
                    IrUnOp::ToU32 => Some((a as u32) as i64),
                    _ => None,
                }
            }
        }
    }
}

#[derive(Clone, Default, PartialEq, Eq)]
struct ProtoReturnSummary {
    slots: HashMap<usize, KeyRetExpr>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum UpvalKnown {
    Int(i64),
    Proto(ProtoId),
}

#[derive(Default)]
struct CaptureObs {
    /// Immediate captures at NewClosure: `(child_pid, slot_1based, known_now, open_reg_and_pre_writes)`
    immediate: Vec<(ProtoId, u32, Option<UpvalKnown>, Option<(u32, usize)>)>,
    /// Values observed at explicit `CloseUpvals(r)` for open-captured upvalues
    explicit_closed: HashMap<(ProtoId, u32), Option<UpvalKnown>>,
    /// Values observed at `Return` / `TailCall` for still-open captured upvalues
    return_closed: HashMap<(ProtoId, u32), Option<UpvalKnown>>,
    /// Post-NewClosure writes to captured `OpenReg(r)`: `(reg, write_count, last_known)`
    post_writes: HashMap<(ProtoId, u32), (u32, usize, Option<UpvalKnown>)>,
}

impl CaptureObs {
    fn record_explicit_closed(&mut self, cpid: ProtoId, s1: u32, known: Option<UpvalKnown>) {
        match self.explicit_closed.get_mut(&(cpid, s1)) {
            None => {
                self.explicit_closed.insert((cpid, s1), known);
            }
            Some(prev) => {
                if *prev != known {
                    *prev = None;
                }
            }
        }
    }

    fn record_return_closed(&mut self, cpid: ProtoId, s1: u32, known: Option<UpvalKnown>) {
        match self.return_closed.get_mut(&(cpid, s1)) {
            None => {
                self.return_closed.insert((cpid, s1), known);
            }
            Some(prev) => {
                if *prev != known {
                    *prev = None;
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KnownFn {
    Utf8Lib,
    StringLib,
    TableLib,
    InstanceLib,
    UDim2Lib,
    Path2DCPLib,
    Utf8Nfd,
    Utf8Nfc,
    StringByte,
    TableCreate,
    TableMove,
    TablePack,
    InstanceNew,
    UDim2New,
    Path2DCPNew,
    Path2DSetCP,
    Path2DGetLen,
}

#[derive(Clone)]
enum RegObj {
    UDim2(f64, f64, f64, f64),
    Path2DCP {
        pos: (f64, f64, f64, f64),
        lt: (f64, f64, f64, f64),
        rt: (f64, f64, f64, f64),
    },
    Frame {
        w: f64,
        h: f64,
    },
    Path2D {
        parent_oid: Option<u32>,
        cps: Vec<((f64, f64, f64, f64), (f64, f64, f64, f64), (f64, f64, f64, f64))>,
    },
}

#[derive(Clone, Copy)]
enum TableElem {
    Int(i64),
    Obj(u32),
    Proto(ProtoId),
}

#[derive(Clone, Default)]
struct RegState {
    consts: HashMap<u32, i64>,
    floats: HashMap<u32, f64>,
    truthy: HashMap<u32, bool>,
    alias: HashMap<u32, u32>,
    negated: HashMap<u32, u32>,
    strs: HashMap<u32, Vec<u8>>,
    known_fn: HashMap<u32, KnownFn>,
    proto_ref: HashMap<u32, ProtoId>,
    table_id: HashMap<u32, u32>,
    table_store: HashMap<u32, HashMap<i64, TableElem>>,
    table_str_store: HashMap<u32, HashMap<Vec<u8>, TableElem>>,
    table_lens: HashMap<u32, usize>,
    obj_id: HashMap<u32, u32>,
    obj_store: HashMap<u32, RegObj>,
    /// Registers currently open-captured by child closures along this path: `reg -> [(child_pid, s1)]`
    captured_open: HashMap<u32, Vec<(ProtoId, u32)>>,
    /// Count of writes to each register observed along this path (for post-capture finalization checks)
    write_counts: HashMap<u32, usize>,
    next_tid: u32,
}

impl RegState {
    fn invalidate(&mut self, r: u32) {
        self.consts.remove(&r);
        self.floats.remove(&r);
        self.truthy.remove(&r);
        self.strs.remove(&r);
        self.known_fn.remove(&r);
        self.proto_ref.remove(&r);
        self.table_id.remove(&r);
        self.obj_id.remove(&r);
        self.alias.remove(&r);
        self.negated.remove(&r);
        self.alias.retain(|_, v| *v != r);
        self.negated.retain(|_, v| *v != r);
    }

    fn alloc_table(&mut self, r: u32) -> u32 {
        self.invalidate(r);
        let tid = self.next_tid;
        self.next_tid = self.next_tid.wrapping_add(1);
        if self.table_store.len() < 128 {
            self.table_id.insert(r, tid);
            self.table_store.insert(tid, HashMap::new());
            self.table_lens.insert(tid, 0);
            self.truthy.insert(r, true);
        }
        tid
    }

    fn alloc_obj(&mut self, r: u32, obj: RegObj) -> u32 {
        self.invalidate(r);
        let oid = self.next_tid;
        self.next_tid = self.next_tid.wrapping_add(1);
        if self.obj_store.len() < 128 {
            self.obj_id.insert(r, oid);
            self.obj_store.insert(oid, obj);
            self.truthy.insert(r, true);
        }
        oid
    }

    fn set_const(&mut self, r: u32, v: i64) {
        self.invalidate(r);
        self.consts.insert(r, v);
        self.floats.insert(r, v as f64);
        self.truthy.insert(r, true); // numbers are always truthy in Luau
    }

    fn set_float(&mut self, r: u32, f: f64) {
        self.invalidate(r);
        if f.is_finite() {
            self.floats.insert(r, f);
            if f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
                self.consts.insert(r, f as i64);
            }
        }
        self.truthy.insert(r, true);
    }

    fn set_str(&mut self, r: u32, bs: Vec<u8>) {
        self.invalidate(r);
        if bs.len() <= 4096 {
            self.strs.insert(r, bs);
        }
        self.truthy.insert(r, true);
    }

    fn set_fn(&mut self, r: u32, f: KnownFn) {
        self.invalidate(r);
        self.known_fn.insert(r, f);
        self.truthy.insert(r, true);
    }

    fn set_truthy(&mut self, r: u32, b: bool) {
        self.invalidate(r);
        self.truthy.insert(r, b);
    }

    fn refine_truthy(&mut self, r: u32, b: bool) {
        self.truthy.insert(r, b);
        let aliases: Vec<u32> = self
            .alias
            .iter()
            .filter_map(|(&k, &v)| {
                if k == r {
                    Some(v)
                } else if v == r {
                    Some(k)
                } else {
                    None
                }
            })
            .collect();
        for a in aliases {
            self.truthy.insert(a, b);
        }
        let negs: Vec<u32> = self
            .negated
            .iter()
            .filter_map(|(&k, &v)| {
                if k == r {
                    Some(v)
                } else if v == r {
                    Some(k)
                } else {
                    None
                }
            })
            .collect();
        for n in negs {
            self.truthy.insert(n, !b);
        }
    }
}

#[derive(Clone)]
struct WorkItem {
    disp_id: u32,
    pc: usize,
    keys: [Option<u32>; 2],
    state: RegState,
    pred: Option<PredEdge>,
    forward_depth: u16,
}

#[allow(clippy::too_many_arguments)]
fn build_vm_proto_cfg<'b>(
    proto_id: ProtoId,
    root_pid: ProtoId,
    cap: &crate::deser::RawProtoCapture,
    factory: &LiftedVmFactory,
    session: &mut Stage2Session,
    mut vm: Option<&mut BootstrapVm<'b>>,
    init_keys_override: Option<[Option<u32>; 2]>,
    fallback_hints: Option<&FallbackHints>,
    proto_summaries: &HashMap<ProtoId, ProtoReturnSummary>,
    cur_upvals: Option<&HashMap<u32, UpvalKnown>>,
    observed_captures: &mut CaptureObs,
    proto_l2_args: &mut HashMap<ProtoId, Vec<Val>>,
    decrypted_consts: &mut HashSet<(u64, i64)>,
    failed_consts: &mut HashSet<(u64, usize)>,
    const_pool_cache: &mut HashMap<(u64, i64, Option<TableKeyVal>), Val>,
    stats: &mut CfgBuildStats,
) -> (IrFunc, Vec<ProtoId>) {
    let roles = &factory.roles;

    // 1. Extract the 4 integer columns (plus live LuaTable handles so SMC syncs back for `Q[-1][pc]`!),
    //    and the 4 lazy constant column tables.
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
    let mut const_cols: [Option<Rc<RefCell<LuaTable>>>; 4] = [None, None, None, None];
    for c in 0..4 {
        if let Some(aidx) = roles.const_col_arg_idx[c] {
            if let Some(Val::Table(t)) = cap.factory_args.get(aidx) {
                const_cols[c] = Some(t.clone());
            }
        }
    }

    // 2. Extract chunk table
    let chunk_tbl: Option<Rc<RefCell<LuaTable>>> = roles.chunk_arg_idx.and_then(|aidx| {
        if let Some(Val::Table(t)) = cap.factory_args.get(aidx) {
            Some(t.clone())
        } else {
            None
        }
    });
    let chunk_id: u64 = chunk_tbl.as_ref().map(|t| t.borrow().id).unwrap_or(0);

    // 3. Determine initial dispatcher ID and entry PC
    let entry_pc: usize = roles
        .entry_pc_arg_idx
        .and_then(|aidx| cap.factory_args.get(aidx)?.as_i64())
        .map(|n| n.max(1) as usize)
        .unwrap_or(1);

    let init_disp: u32 = {
        let from_arg = roles
            .init_disp_arg_idx
            .and_then(|aidx| cap.factory_args.get(aidx)?.as_i64())
            .map(|n| n as u32);
        if let Some(d) = from_arg {
            if factory.dispatchers.contains_key(&d) {
                d
            } else if factory.dispatchers.contains_key(&0) {
                0
            } else {
                factory.dispatchers.keys().copied().next().unwrap_or(0)
            }
        } else if factory.dispatchers.contains_key(&0) {
            0
        } else {
            factory.dispatchers.keys().copied().next().unwrap_or(0)
        }
    };

    // 4. Determine initial KeyH / KeyL from either Style A (`keys` table) or Style B (Level-2 args)
    let mut init_keys: [Option<u32>; 2] = init_keys_override.unwrap_or([None, None]);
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
        for kidx in 0..2 {
            if init_keys[kidx].is_none() {
                if let Some(aidx) = roles.key_l2_arg_idx[kidx] {
                    if let Some(v) = l2_args.get(aidx).and_then(|x| x.as_i64()) {
                        init_keys[kidx] = Some(v as u32);
                    }
                }
            }
        }
    }

    // 5. Phase A: Key-aware multi-dispatcher worklist decode & static SMC execution
    let mut decoded: HashMap<(u32, usize), DecodedSite> = HashMap::new();
    let mut visited_states: HashSet<(u32, usize, [Option<u32>; 2])> = HashSet::new();
    let mut indirect_targets: HashMap<(u32, usize), Vec<(i64, u32, usize)>> = HashMap::new();
    let mut visit_counts: HashMap<(u32, usize), usize> = HashMap::new();
    let mut xorshift_done: HashSet<usize> = HashSet::new();
    let mut jump_targets: BTreeSet<(u32, usize)> = BTreeSet::new();
    let mut discovered_protos: Vec<ProtoId> = Vec::new();
    let mut next_temp_reg: u32 = 100_000;
    let mut actual_entry: (u32, usize) = (init_disp, entry_pc);
    let mut entry_locked = false;

    let mut queue: VecDeque<WorkItem> = VecDeque::new();
    jump_targets.insert((init_disp, entry_pc));
    queue.push_back(WorkItem {
        disp_id: init_disp,
        pc: entry_pc,
        keys: init_keys,
        state: RegState::default(),
        pred: None,
        forward_depth: 0,
    });

    let mut total_steps = 0usize;

    while let Some(mut item) = queue.pop_front() {
        // Straight-line run along fallthrough edges for optimal SMC ordering & constant propagation
        loop {
            total_steps += 1;
            if total_steps > MAX_INSTRS_PER_PROTO {
                break;
            }
            let disp_id = item.disp_id;
            let pc = item.pc;

            let Some(disp) = factory.dispatchers.get(&disp_id) else {
                stats.smc_errors.push(format!(
                    "proto#{}: unknown dispatcher {} at pc {}",
                    proto_id, disp_id, pc
                ));
                break;
            };
            let op_col = disp.op_col as usize;
            if pc == 0 || pc >= cols[op_col].len() {
                stats.smc_errors.push(format!(
                    "proto#{} disp={}: pc={} out of range (len={})",
                    proto_id, disp_id, pc, cols[op_col].len()
                ));
                break;
            }
            if item.forward_depth >= MAX_FORWARD_DEPTH {
                stats.smc_errors.push(format!(
                    "proto#{} disp={}: forward_depth limit hit at pc={}",
                    proto_id, disp_id, pc
                ));
                break;
            }

            // Resolve DynamicOpUnpack loop in-place at `pc` before reading final handler
            let mut unpack_iters = 0usize;
            let mut smc_halted = false;
            loop {
                let raw_op = cols[op_col][pc] as u32;
                let Some(sem) = disp.get_handler(raw_op) else {
                    break;
                };
                if let VmHandlerSemantics::DynamicOpUnpack {
                    key_idx,
                    packed_col,
                    split_mode,
                    patches,
                } = sem
                {
                    if unpack_iters >= MAX_DYNAMIC_UNPACK_ITERS {
                        stats.smc_errors.push(format!(
                            "proto#{}: dynamic unpack exceeded {} iters at disp={} pc={}",
                            proto_id, MAX_DYNAMIC_UNPACK_ITERS, disp_id, pc
                        ));
                        smc_halted = true;
                        break;
                    }
                    if item.keys[*key_idx as usize].is_none() {
                        if let Some(&hk) =
                            fallback_hints.and_then(|h| h.dyn_keys.get(&(proto_id, pc)))
                        {
                            if item.keys[0].is_none() {
                                item.keys[0] = hk[0];
                            }
                            if item.keys[1].is_none() {
                                item.keys[1] = hk[1];
                            }
                        }
                    }
                    match apply_dynamic_unpack(
                        &mut cols,
                        pc,
                        *key_idx,
                        *packed_col,
                        *split_mode,
                        patches,
                        item.keys,
                    ) {
                        Ok(()) => {
                            sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                            stats.smc_dyn_unpacks += 1;
                            unpack_iters += 1;
                            continue;
                        }
                        Err(e) => {
                            stats.smc_errors.push(format!(
                                "proto#{} disp={} pc={}: {}",
                                proto_id, disp_id, pc, e
                            ));
                            smc_halted = true;
                            break;
                        }
                    }
                }
                break;
            }
            if smc_halted {
                if item.forward_depth > 0 {
                    if let Some(pred) = item.pred {
                        retarget_pred_edge(&mut decoded, pred, (disp_id, pc));
                    } else if !entry_locked {
                        actual_entry = (disp_id, pc);
                        entry_locked = true;
                    }
                    jump_targets.insert((disp_id, pc));
                }
                decoded.insert(
                    (disp_id, pc),
                    DecodedSite {
                        ops: vec![IrOp::Unlifted {
                            disp: disp_id,
                            opcode: cols[op_col][pc] as u32,
                            pc,
                            note: "dynamic unpack failed (missing key)".into(),
                        }],
                        term: RawEdgeTerm::Unreachable,
                        is_unlifted: true,
                        is_nop: false,
                    },
                );
                break;
            }

            let opcode = cols[op_col][pc] as u32;
            let Some(sem) = disp.get_handler(opcode) else {
                if item.forward_depth > 0 {
                    if let Some(pred) = item.pred {
                        retarget_pred_edge(&mut decoded, pred, (disp_id, pc));
                    } else if !entry_locked {
                        actual_entry = (disp_id, pc);
                        entry_locked = true;
                    }
                    jump_targets.insert((disp_id, pc));
                    item.forward_depth = 0;
                }
                if !visited_states.insert((disp_id, pc, item.keys)) {
                    break;
                }
                let note = format!("no handler for disp={} op={}", disp_id, opcode);
                if stats.unlifted_details.len() < 32 {
                    stats.unlifted_details.push(format!(
                        "proto#{} pc={}: {}",
                        proto_id, pc, note
                    ));
                }
                decoded.insert(
                    (disp_id, pc),
                    DecodedSite {
                        ops: vec![IrOp::Unlifted {
                            disp: disp_id,
                            opcode,
                            pc,
                            note,
                        }],
                        term: RawEdgeTerm::Fallthrough(disp_id, pc + 1),
                        is_unlifted: true,
                        is_nop: false,
                    },
                );
                item.pred = Some(PredEdge::Fallthrough(disp_id, pc));
                item.pc = pc + 1;
                continue;
            };

            match sem {
                VmHandlerSemantics::DynamicOpUnpack { .. } => break,
                // ---- Transparent forwarders: NEVER blocked by `visited_states`, carry `item.pred` straight through! ----
                VmHandlerSemantics::Nop => {
                    item.forward_depth += 1;
                    item.pc = pc + 1;
                }
                VmHandlerSemantics::DispatchSwitch {
                    disp_col,
                    pc_col,
                    pc_add,
                } => {
                    let new_disp = *cols[*disp_col as usize].get(pc).unwrap_or(&0) as u32;
                    let new_pc = (*cols[*pc_col as usize].get(pc).unwrap_or(&0) + *pc_add).max(0) as usize;
                    item.forward_depth += 1;
                    item.disp_id = new_disp;
                    item.pc = new_pc;
                }
                VmHandlerSemantics::XorshiftBlockDecrypt {
                    start_col,
                    start_add,
                    len_col,
                    seed_source,
                    col_shifts,
                    nop_col,
                    nop_val,
                } => {
                    if xorshift_done.insert(pc) {
                        match apply_xorshift29(
                            &mut cols,
                            pc,
                            *start_col,
                            *start_add,
                            *len_col,
                            *seed_source,
                            col_shifts,
                            *nop_col,
                            *nop_val,
                            item.keys,
                        ) {
                            Ok((s, e)) => {
                                sync_int_cols_to_tables(&cols, &int_col_tables, s, e);
                                sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                                stats.smc_xorshifts += 1;
                                if e > s {
                                    // Clear any stale cached consts decoded prior to Xorshift decryption
                                    for ctbl in const_cols.iter().flatten() {
                                        let mut tb = ctbl.borrow_mut();
                                        let tbl_id = tb.id;
                                        for target_pc in s..e {
                                            failed_consts.remove(&(tbl_id, target_pc));
                                            let _ = tb.raw_set(Val::Num(target_pc as f64), Val::Nil);
                                        }
                                    }
                                    let mut any_prev = false;
                                    let keys_to_drop: Vec<(u32, usize)> = decoded
                                        .keys()
                                        .copied()
                                        .filter(|&(_, p)| p >= s && p < e)
                                        .collect();
                                    for k in keys_to_drop {
                                        decoded.remove(&k);
                                        visit_counts.remove(&k);
                                        any_prev = true;
                                    }
                                    if any_prev {
                                        visited_states.retain(|&(_, p, _)| !(p >= s && p < e));
                                    }
                                }
                            }
                            Err(e) => {
                                stats.smc_errors.push(format!(
                                    "proto#{} disp={} pc={}: {}",
                                    proto_id, disp_id, pc, e
                                ));
                            }
                        }
                    }
                    item.forward_depth += 1;
                    item.pc = pc + 1;
                }
                VmHandlerSemantics::LazyBufferXor {
                    const_id_col,
                    key_source,
                    off_slot,
                    buf_slot,
                    magic_xor,
                    varint,
                    patches,
                } => {
                    if let Err(e) = apply_lazy_buf_xor(
                        &mut cols,
                        pc,
                        chunk_tbl.as_ref(),
                        *const_id_col,
                        *key_source,
                        *off_slot,
                        *buf_slot,
                        *magic_xor,
                        *varint,
                        patches,
                        item.keys,
                        decrypted_consts,
                    ) {
                        stats.smc_errors.push(format!(
                            "proto#{} disp={} pc={}: {}",
                            proto_id, disp_id, pc, e
                        ));
                    } else {
                        if let Some(&cid) = cols[*const_id_col as usize].get(pc) {
                            const_pool_cache.retain(|(ch, c, _), _| !(*ch == chunk_id && *c == cid));
                        }
                        sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                        stats.smc_lazy_xors += 1;
                    }
                    item.forward_depth += 1;
                    item.pc = pc + 1;
                }
                VmHandlerSemantics::Unlifted(note) => {
                    if item.forward_depth > 0 {
                        if let Some(pred) = item.pred {
                            retarget_pred_edge(&mut decoded, pred, (disp_id, pc));
                        } else if !entry_locked {
                            actual_entry = (disp_id, pc);
                            entry_locked = true;
                        }
                        jump_targets.insert((disp_id, pc));
                        item.forward_depth = 0;
                    }
                    if !visited_states.insert((disp_id, pc, item.keys)) {
                        break;
                    }
                    if stats.unlifted_details.len() < 32 {
                        stats.unlifted_details.push(format!(
                            "proto#{} [{}] disp={} op={} pc={}: {}",
                            proto_id, cap.factory_key, disp_id, opcode, pc, note
                        ));
                    }
                    decoded.insert(
                        (disp_id, pc),
                        DecodedSite {
                            ops: vec![IrOp::Unlifted {
                                disp: disp_id,
                                opcode,
                                pc,
                                note: note.clone(),
                            }],
                            term: RawEdgeTerm::Fallthrough(disp_id, pc + 1),
                            is_unlifted: true,
                            is_nop: false,
                        },
                    );
                    item.pred = Some(PredEdge::Fallthrough(disp_id, pc));
                    item.pc = pc + 1;
                }
                VmHandlerSemantics::Generic {
                    ops: tmpl_ops,
                    term: tmpl_term,
                    pc_extra_advance,
                } => {
                    // Fast transparent check BEFORE touching `visited_states`:
                    // 1) Pure unconditional `Jump` (no ops) -> forward directly!
                    if tmpl_ops.is_empty() {
                        if let TmplTerm::Jump(ref tgt_tv) = tmpl_term {
                            let tgt_pc = {
                                let mut dummy = Vec::new();
                                let mut c2 = InstCtx {
                                    pc,
                                    chunk_id,
                                    cols: &cols,
                                    const_cols: &const_cols,
                                    session,
                                    vm: vm.as_deref_mut(),
                                    proto_l2_args,
                                    failed_consts,
                                    const_pool_cache,
                                    stats,
                                    discovered_protos: &mut discovered_protos,
                                    next_temp_reg: &mut next_temp_reg,
                                    out_ops: &mut dummy,
                                };
                                (c2.eval_const_i64(tgt_tv).unwrap_or(-1) + 1).max(0) as usize
                            };
                            item.forward_depth += 1;
                            item.pc = tgt_pc;
                            continue;
                        }
                        // 2) Pure `JumpReg(reg)` with known constant register -> forward directly!
                        if let TmplTerm::JumpReg(ref r_tv) = tmpl_term {
                            let reg = {
                                let mut dummy = Vec::new();
                                let mut c2 = InstCtx {
                                    pc,
                                    chunk_id,
                                    cols: &cols,
                                    const_cols: &const_cols,
                                    session,
                                    vm: vm.as_deref_mut(),
                                    proto_l2_args,
                                    failed_consts,
                                    const_pool_cache,
                                    stats,
                                    discovered_protos: &mut discovered_protos,
                                    next_temp_reg: &mut next_temp_reg,
                                    out_ops: &mut dummy,
                                };
                                c2.eval_u32(r_tv)
                            };
                            if let Some(&tgt_raw) = item.state.consts.get(&reg) {
                                let tgt_pc = (tgt_raw + 1).max(0) as usize;
                                item.forward_depth += 1;
                                item.pc = tgt_pc;
                                continue;
                            }
                        }
                    }

                    // Instantiate ops and terminator
                    let mut out_ops = Vec::with_capacity(tmpl_ops.len());
                    let mut ctx = InstCtx {
                        pc,
                        chunk_id,
                        cols: &cols,
                        const_cols: &const_cols,
                        session,
                        vm: vm.as_deref_mut(),
                        proto_l2_args,
                        failed_consts,
                        const_pool_cache,
                        stats,
                        discovered_protos: &mut discovered_protos,
                        next_temp_reg: &mut next_temp_reg,
                        out_ops: &mut out_ops,
                    };
                    for top in tmpl_ops {
                        ctx.inst_op(top);
                    }
                    let fallthrough_pc = ((pc as i64) + 1 + (*pc_extra_advance as i64)).max(0) as usize;
                    let raw_term = ctx.inst_term(
                        tmpl_term,
                        disp_id,
                        fallthrough_pc,
                        &item.state.consts,
                    );

                    // 3) Pure CondJump with statically decidable condition (CFF dispatch tree or opaque predicate!) -> forward directly!
                    if out_ops.is_empty() {
                        if let RawEdgeTerm::CondJump {
                            ref cond,
                            then_target,
                            else_target,
                        } = raw_term
                        {
                            if let Some(const_branch) = eval_const_cond(cond, &item.state, &item.keys) {
                                let chosen = if const_branch { then_target } else { else_target };
                                item.forward_depth += 1;
                                item.disp_id = chosen.0;
                                item.pc = chosen.1;
                                continue;
                            }
                        }
                    }

                    // 4) Obfuscated unconditional jump stub: `Move { dst: r, src: Const(Num(tgt)) }`
                    // immediately followed (via 0..4 Nop/Jump steps) by `JumpReg(r)`!
                    // Treat as a transparent forwarder straight to `tgt + 1` so CFF state trees
                    // routed through `r86 = NEXT; goto r86` never block distinct CFF state values!
                    if out_ops.len() == 1 {
                        if let IrOp::Move {
                            dst: jreg,
                            src: IrVal::Const(ConstVal::Num(n)),
                        } = &out_ops[0]
                        {
                            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 {
                                let next_after = match raw_term {
                                    RawEdgeTerm::Fallthrough(nd, np) | RawEdgeTerm::Jump(nd, np)
                                        if nd == disp_id =>
                                    {
                                        Some(np)
                                    }
                                    _ => None,
                                };
                                if let Some(np) = next_after {
                                    if peek_reaches_jump_reg(disp, &cols, np, *jreg, 6) {
                                        let tgt_raw = *n as i64;
                                        item.state.set_const(*jreg, tgt_raw);
                                        item.forward_depth += 1;
                                        item.pc = (tgt_raw + 1).max(0) as usize;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    // We have landed on a REAL non-forwarding instruction!
                    // Retarget our predecessor straight across any forwarded Nop/Jump/CFF/JumpReg chain!
                    if item.forward_depth > 0 {
                        if let Some(pred) = item.pred {
                            retarget_pred_edge(&mut decoded, pred, (disp_id, pc));
                        } else if !entry_locked {
                            actual_entry = (disp_id, pc);
                            entry_locked = true;
                        }
                        jump_targets.insert((disp_id, pc));
                        item.forward_depth = 0;
                    } else if item.pred.is_none() && !entry_locked {
                        actual_entry = (disp_id, pc);
                        entry_locked = true;
                    }

                    // Handle multi-target JumpReg and multi-path CondJump BEFORE `visited_states` drops a second path!
                    let already_visited = !visited_states.insert((disp_id, pc, item.keys));
                    if already_visited {
                        // 1) If this site is a JumpReg and this path brings a NEW resolved target, add & explore it!
                        if let TmplTerm::JumpReg(ref r_tv) = tmpl_term {
                            for op in &out_ops {
                                step_const_prop(
                                    op,
                                    &mut item.state,
                                    &mut item.keys,
                                    proto_summaries,
                                    cur_upvals,
                                    observed_captures,
                                );
                            }
                            let reg = {
                                let mut dummy = Vec::new();
                                let mut c2 = InstCtx {
                                    pc,
                                    chunk_id,
                                    cols: &cols,
                                    const_cols: &const_cols,
                                    session,
                                    vm: vm.as_deref_mut(),
                                    proto_l2_args,
                                    failed_consts,
                                    const_pool_cache,
                                    stats,
                                    discovered_protos: &mut discovered_protos,
                                    next_temp_reg: &mut next_temp_reg,
                                    out_ops: &mut dummy,
                                };
                                c2.eval_u32(r_tv)
                            };
                            if let Some(&tgt_raw) = item.state.consts.get(&reg) {
                                let tgt_pc = (tgt_raw + 1).max(0) as usize;
                                let ent = indirect_targets.entry((disp_id, pc)).or_default();
                                if !ent
                                    .iter()
                                    .any(|&(k, d, p)| k == tgt_raw && d == disp_id && p == tgt_pc)
                                    && ent.len() < 128
                                {
                                    ent.push((tgt_raw, disp_id, tgt_pc));
                                    let targets_snapshot = ent.clone();
                                    if let Some(site) = decoded.get_mut(&(disp_id, pc)) {
                                        site.term = if targets_snapshot.len() == 1 {
                                            RawEdgeTerm::Jump(disp_id, tgt_pc)
                                        } else {
                                            RawEdgeTerm::IndirectJump {
                                                reg,
                                                targets: targets_snapshot,
                                            }
                                        };
                                    }
                                    jump_targets.insert((disp_id, tgt_pc));
                                    queue.push_back(WorkItem {
                                        disp_id,
                                        pc: tgt_pc,
                                        keys: item.keys,
                                        state: item.state,
                                        pred: Some(PredEdge::Jump(disp_id, pc)),
                                        forward_depth: 0,
                                    });
                                }
                            } else if let Some(hints) = fallback_hints
                                .and_then(|h| h.jump_regs.get(&(proto_id, disp_id, pc)))
                                .filter(|h| !h.is_empty())
                            {
                                let ent = indirect_targets.entry((disp_id, pc)).or_default();
                                let mut added = Vec::new();
                                for &(tgt_raw, hint_keys) in hints {
                                    let tgt_pc = (tgt_raw + 1).max(0) as usize;
                                    if !ent
                                        .iter()
                                        .any(|&(k, d, p)| k == tgt_raw && d == disp_id && p == tgt_pc)
                                        && ent.len() < 512
                                    {
                                        ent.push((tgt_raw, disp_id, tgt_pc));
                                        added.push((tgt_pc, hint_keys));
                                    }
                                }
                                if !added.is_empty() {
                                    let targets_snapshot = ent.clone();
                                    if let Some(site) = decoded.get_mut(&(disp_id, pc)) {
                                        site.term = if targets_snapshot.len() == 1 {
                                            RawEdgeTerm::Jump(disp_id, targets_snapshot[0].2)
                                        } else {
                                            RawEdgeTerm::IndirectJump {
                                                reg,
                                                targets: targets_snapshot,
                                            }
                                        };
                                    }
                                    for (tgt_pc, hint_keys) in added {
                                        jump_targets.insert((disp_id, tgt_pc));
                                        let merged_keys = [
                                            hint_keys[0].or(item.keys[0]),
                                            hint_keys[1].or(item.keys[1]),
                                        ];
                                        queue.push_back(WorkItem {
                                            disp_id,
                                            pc: tgt_pc,
                                            keys: merged_keys,
                                            state: item.state.clone(),
                                            pred: Some(PredEdge::Jump(disp_id, pc)),
                                            forward_depth: 0,
                                        });
                                    }
                                }
                            }
                        } else if let RawEdgeTerm::CondJump {
                            ref cond,
                            then_target,
                            else_target,
                        } = raw_term
                        {
                            // 2) If a previous path folded this CondJump to Jump(A), and this path takes B != A,
                            //    widen it back to CondJump and explore B!
                            if let Some(RawEdgeTerm::Jump(prev_d, prev_p)) =
                                decoded.get(&(disp_id, pc)).map(|s| s.term.clone())
                            {
                                for op in &out_ops {
                                    step_const_prop(
                                        op,
                                        &mut item.state,
                                        &mut item.keys,
                                        proto_summaries,
                                        cur_upvals,
                                        observed_captures,
                                    );
                                }
                                let new_choice = eval_const_cond(cond, &item.state, &item.keys);
                                let other_target = match new_choice {
                                    Some(true) if then_target != (prev_d, prev_p) => Some(then_target),
                                    Some(false) if else_target != (prev_d, prev_p) => Some(else_target),
                                    None => {
                                        if then_target != (prev_d, prev_p) {
                                            Some(then_target)
                                        } else if else_target != (prev_d, prev_p) {
                                            Some(else_target)
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                };
                                if let Some(ot) = other_target {
                                    if let Some(site) = decoded.get_mut(&(disp_id, pc)) {
                                        site.term = raw_term.clone();
                                    }
                                    jump_targets.insert(then_target);
                                    jump_targets.insert(else_target);
                                    let is_then = ot == then_target;
                                    let mut st = item.state;
                                    refine_branch_cond(&mut st, cond, is_then);
                                    queue.push_back(WorkItem {
                                        disp_id: ot.0,
                                        pc: ot.1,
                                        keys: item.keys,
                                        state: st,
                                        pred: Some(if is_then {
                                            PredEdge::CondThen(disp_id, pc)
                                        } else {
                                            PredEdge::CondElse(disp_id, pc)
                                        }),
                                        forward_depth: 0,
                                    });
                                }
                            }
                        }
                        break;
                    }
                    let vc = visit_counts.entry((disp_id, pc)).or_insert(0);
                    if *vc >= MAX_VISITS_PER_PC {
                        break;
                    }
                    *vc += 1;

                    // Update lightweight constant, truthiness & key tracking from emitted ops
                    for op in &out_ops {
                        step_const_prop(
                            op,
                            &mut item.state,
                            &mut item.keys,
                            proto_summaries,
                            cur_upvals,
                            observed_captures,
                        );
                    }

                    // Handle JumpReg with non-empty ops OR unresolved target
                    if let TmplTerm::JumpReg(ref r_tv) = tmpl_term {
                        let reg = {
                            let mut dummy = Vec::new();
                            let mut c2 = InstCtx {
                                pc,
                                chunk_id,
                                cols: &cols,
                                const_cols: &const_cols,
                                session,
                                vm: vm.as_deref_mut(),
                                proto_l2_args,
                                failed_consts,
                                const_pool_cache,
                                stats,
                                discovered_protos: &mut discovered_protos,
                                next_temp_reg: &mut next_temp_reg,
                                out_ops: &mut dummy,
                            };
                            c2.eval_u32(r_tv)
                        };
                        if let Some(&tgt_raw) = item.state.consts.get(&reg) {
                            let tgt_pc = (tgt_raw + 1).max(0) as usize;
                            let ent = indirect_targets.entry((disp_id, pc)).or_default();
                            if !ent.iter().any(|&(k, d, p)| k == tgt_raw && d == disp_id && p == tgt_pc) {
                                ent.push((tgt_raw, disp_id, tgt_pc));
                            }
                            let targets_snapshot = ent.clone();
                            decoded.insert(
                                (disp_id, pc),
                                DecodedSite {
                                    ops: out_ops,
                                    term: if targets_snapshot.len() == 1 {
                                        RawEdgeTerm::Jump(disp_id, tgt_pc)
                                    } else {
                                        RawEdgeTerm::IndirectJump {
                                            reg,
                                            targets: targets_snapshot,
                                        }
                                    },
                                    is_unlifted: false,
                                    is_nop: false,
                                },
                            );
                            jump_targets.insert((disp_id, tgt_pc));
                            queue.push_back(WorkItem {
                                disp_id,
                                pc: tgt_pc,
                                keys: item.keys,
                                state: item.state,
                                pred: Some(PredEdge::Jump(disp_id, pc)),
                                forward_depth: 0,
                            });
                            break;
                        } else if let Some(hints) = fallback_hints
                            .and_then(|h| h.jump_regs.get(&(proto_id, disp_id, pc)))
                            .filter(|h| !h.is_empty())
                        {
                            let ent = indirect_targets.entry((disp_id, pc)).or_default();
                            for &(tgt_raw, hint_keys) in hints {
                                let tgt_pc = (tgt_raw + 1).max(0) as usize;
                                if !ent
                                    .iter()
                                    .any(|&(k, d, p)| k == tgt_raw && d == disp_id && p == tgt_pc)
                                {
                                    ent.push((tgt_raw, disp_id, tgt_pc));
                                }
                                jump_targets.insert((disp_id, tgt_pc));
                                let merged_keys = [
                                    hint_keys[0].or(item.keys[0]),
                                    hint_keys[1].or(item.keys[1]),
                                ];
                                queue.push_back(WorkItem {
                                    disp_id,
                                    pc: tgt_pc,
                                    keys: merged_keys,
                                    state: item.state.clone(),
                                    pred: Some(PredEdge::Jump(disp_id, pc)),
                                    forward_depth: 0,
                                });
                            }
                            let targets_snapshot = ent.clone();
                            decoded.insert(
                                (disp_id, pc),
                                DecodedSite {
                                    ops: out_ops,
                                    term: if targets_snapshot.len() == 1 {
                                        RawEdgeTerm::Jump(disp_id, targets_snapshot[0].2)
                                    } else {
                                        RawEdgeTerm::IndirectJump {
                                            reg,
                                            targets: targets_snapshot,
                                        }
                                    },
                                    is_unlifted: false,
                                    is_nop: false,
                                },
                            );
                            break;
                        } else {
                            let targets_snapshot =
                                indirect_targets.get(&(disp_id, pc)).cloned().unwrap_or_default();
                            decoded.insert(
                                (disp_id, pc),
                                DecodedSite {
                                    ops: out_ops,
                                    term: RawEdgeTerm::IndirectJump {
                                        reg,
                                        targets: targets_snapshot,
                                    },
                                    is_unlifted: false,
                                    is_nop: false,
                                },
                            );
                            break;
                        }
                    }

                    // Fold constant CondJump when ops were non-empty
                    let final_term = match raw_term {
                        RawEdgeTerm::CondJump {
                            ref cond,
                            then_target,
                            else_target,
                        } => {
                            if let Some(const_branch) =
                                eval_const_cond(cond, &item.state, &item.keys)
                            {
                                let chosen = if const_branch { then_target } else { else_target };
                                RawEdgeTerm::Jump(chosen.0, chosen.1)
                            } else {
                                raw_term
                            }
                        }
                        other => other,
                    };

                    let site = DecodedSite {
                        ops: out_ops,
                        term: final_term.clone(),
                        is_unlifted: false,
                        is_nop: false,
                    };
                    decoded.insert((disp_id, pc), site);

                    match final_term {
                        RawEdgeTerm::Fallthrough(nd, np) => {
                            item.pred = Some(PredEdge::Fallthrough(disp_id, pc));
                            item.disp_id = nd;
                            item.pc = np;
                        }
                        RawEdgeTerm::Jump(nd, np) => {
                            jump_targets.insert((nd, np));
                            queue.push_back(WorkItem {
                                disp_id: nd,
                                pc: np,
                                keys: item.keys,
                                state: item.state,
                                pred: Some(PredEdge::Jump(disp_id, pc)),
                                forward_depth: 0,
                            });
                            break;
                        }
                        RawEdgeTerm::CondJump {
                            ref cond,
                            then_target,
                            else_target,
                        } => {
                            jump_targets.insert(then_target);
                            jump_targets.insert(else_target);
                            let mut then_state = item.state.clone();
                            refine_branch_cond(&mut then_state, cond, true);
                            let mut else_state = item.state;
                            refine_branch_cond(&mut else_state, cond, false);
                            queue.push_back(WorkItem {
                                disp_id: then_target.0,
                                pc: then_target.1,
                                keys: item.keys,
                                state: then_state,
                                pred: Some(PredEdge::CondThen(disp_id, pc)),
                                forward_depth: 0,
                            });
                            queue.push_back(WorkItem {
                                disp_id: else_target.0,
                                pc: else_target.1,
                                keys: item.keys,
                                state: else_state,
                                pred: Some(PredEdge::CondElse(disp_id, pc)),
                                forward_depth: 0,
                            });
                            break;
                        }
                        RawEdgeTerm::ForNumStep {
                            body_target,
                            exit_target,
                            ..
                        }
                        | RawEdgeTerm::ForGenStep {
                            body_target,
                            exit_target,
                            ..
                        } => {
                            jump_targets.insert(body_target);
                            jump_targets.insert(exit_target);
                            queue.push_back(WorkItem {
                                disp_id: body_target.0,
                                pc: body_target.1,
                                keys: item.keys,
                                state: RegState::default(),
                                pred: Some(PredEdge::ForBody(disp_id, pc)),
                                forward_depth: 0,
                            });
                            queue.push_back(WorkItem {
                                disp_id: exit_target.0,
                                pc: exit_target.1,
                                keys: item.keys,
                                state: RegState::default(),
                                pred: Some(PredEdge::ForExit(disp_id, pc)),
                                forward_depth: 0,
                            });
                            break;
                        }
                        RawEdgeTerm::IndirectJump { targets, .. } => {
                            for (_, td, tp) in targets {
                                jump_targets.insert((td, tp));
                                queue.push_back(WorkItem {
                                    disp_id: td,
                                    pc: tp,
                                    keys: item.keys,
                                    state: RegState::default(),
                                    pred: None,
                                    forward_depth: 0,
                                });
                            }
                            break;
                        }
                        RawEdgeTerm::Return(_)
                        | RawEdgeTerm::TailCall { .. } => {
                            for (&r, targets) in &item.state.captured_open {
                                let known = item
                                    .state
                                    .consts
                                    .get(&r)
                                    .map(|&v| UpvalKnown::Int(v))
                                    .or_else(|| {
                                        item.state.proto_ref.get(&r).map(|&p| UpvalKnown::Proto(p))
                                    });
                                for &(cpid, s1) in targets {
                                    observed_captures.record_return_closed(cpid, s1, known);
                                }
                            }
                            break;
                        }
                        RawEdgeTerm::Unreachable => {
                            break;
                        }
                    }
                }
            }
        }
    }

    // 6. Phase B: Partition decoded instructions into BasicBlocks at jump targets
    // Ensure entry block is ALWAYS BlockId(0)
    let mut block_starts: Vec<(u32, usize)> = Vec::new();
    let mut start_to_bb: HashMap<(u32, usize), BlockId> = HashMap::new();

    if decoded.contains_key(&actual_entry) {
        start_to_bb.insert(actual_entry, 0);
        block_starts.push(actual_entry);
    } else if decoded.contains_key(&(init_disp, entry_pc)) {
        start_to_bb.insert((init_disp, entry_pc), 0);
        block_starts.push((init_disp, entry_pc));
    }
    for &jt in &jump_targets {
        if decoded.contains_key(&jt) && !start_to_bb.contains_key(&jt) {
            let id = block_starts.len();
            start_to_bb.insert(jt, id);
            block_starts.push(jt);
        }
    }

    let mut blocks: Vec<BasicBlock> = Vec::with_capacity(block_starts.len());
    let mut total_lifted = 0usize;
    let mut unlifted_cnt = 0usize;

    for (bb_id, &(disp_id, start_pc)) in block_starts.iter().enumerate() {
        let mut bb_ops: Vec<(usize, IrOp)> = Vec::new();
        let mut cur = (disp_id, start_pc);
        let mut seen_in_bb: HashSet<(u32, usize)> = HashSet::new();

        let term = loop {
            if !seen_in_bb.insert(cur) {
                if let Some(&target_bb) = start_to_bb.get(&cur) {
                    break Terminator::Jump(target_bb);
                } else {
                    break Terminator::Unreachable;
                }
            }
            let Some(site) = decoded.get(&cur) else {
                break Terminator::Unreachable;
            };
            if site.is_unlifted {
                unlifted_cnt += 1;
            } else if !site.is_nop {
                total_lifted += 1;
            }
            for op in &site.ops {
                if !matches!(op, IrOp::Nop) {
                    bb_ops.push((cur.1, op.clone()));
                }
            }

            match &site.term {
                RawEdgeTerm::Fallthrough(nd, np) => {
                    let next = (*nd, *np);
                    if let Some(&target_bb) = start_to_bb.get(&next) {
                        break Terminator::Jump(target_bb);
                    }
                    if !decoded.contains_key(&next) {
                        break Terminator::Unreachable;
                    }
                    cur = next;
                }
                RawEdgeTerm::Jump(nd, np) => {
                    break start_to_bb
                        .get(&(*nd, *np))
                        .copied()
                        .map(Terminator::Jump)
                        .unwrap_or(Terminator::Unreachable);
                }
                RawEdgeTerm::CondJump {
                    cond,
                    then_target,
                    else_target,
                } => {
                    let t_bb = start_to_bb.get(then_target).copied();
                    let e_bb = start_to_bb.get(else_target).copied();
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
                RawEdgeTerm::ForNumStep {
                    var_reg,
                    body_target,
                    exit_target,
                } => {
                    let b_bb = start_to_bb.get(body_target).copied().unwrap_or(bb_id);
                    let e_bb = start_to_bb.get(exit_target).copied().unwrap_or(bb_id);
                    break Terminator::ForNumStep {
                        var_reg: *var_reg,
                        body_bb: b_bb,
                        exit_bb: e_bb,
                    };
                }
                RawEdgeTerm::ForGenStep {
                    base_reg,
                    var_regs,
                    body_target,
                    exit_target,
                } => {
                    let b_bb = start_to_bb.get(body_target).copied().unwrap_or(bb_id);
                    let e_bb = start_to_bb.get(exit_target).copied().unwrap_or(bb_id);
                    break Terminator::ForGenStep {
                        base_reg: *base_reg,
                        var_regs: var_regs.clone(),
                        body_bb: b_bb,
                        exit_bb: e_bb,
                    };
                }
                RawEdgeTerm::Return(rv) => break Terminator::Return(rv.clone()),
                RawEdgeTerm::TailCall { func, args } => {
                    break Terminator::TailCall {
                        func: func.clone(),
                        args: args.clone(),
                    };
                }
                RawEdgeTerm::IndirectJump { reg, targets } => {
                    let mapped: Vec<(i64, BlockId)> = targets
                        .iter()
                        .filter_map(|&(k, td, tp)| start_to_bb.get(&(td, tp)).map(|&b| (k, b)))
                        .collect();
                    break Terminator::IndirectJump {
                        reg: *reg,
                        targets: mapped,
                    };
                }
                RawEdgeTerm::Unreachable => break Terminator::Unreachable,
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

    // Infer num_params & is_vararg from entry VarargLoad if present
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

    // Deduplicate discovered child prototypes preserving discovery order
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

// ============================================================================
// Template -> Concrete IR instantiation
// ============================================================================

struct InstCtx<'a, 'b> {
    pc: usize,
    chunk_id: u64,
    cols: &'a [Vec<i64>; 4],
    const_cols: &'a [Option<Rc<RefCell<LuaTable>>>; 4],
    session: &'a mut Stage2Session,
    vm: Option<&'a mut BootstrapVm<'b>>,
    proto_l2_args: &'a mut HashMap<ProtoId, Vec<Val>>,
    failed_consts: &'a mut HashSet<(u64, usize)>,
    const_pool_cache: &'a mut HashMap<(u64, i64, Option<TableKeyVal>), Val>,
    stats: &'a mut CfgBuildStats,
    discovered_protos: &'a mut Vec<ProtoId>,
    next_temp_reg: &'a mut u32,
    out_ops: &'a mut Vec<IrOp>,
}

impl<'a, 'b> InstCtx<'a, 'b> {
    fn alloc_tmp(&mut self) -> u32 {
        let r = *self.next_temp_reg;
        *self.next_temp_reg += 1;
        r
    }

    fn read_int_col(&self, col: u8, off: i32) -> i64 {
        let idx = (self.pc as i64 + off as i64).max(0) as usize;
        *self.cols[col as usize].get(idx).unwrap_or(&0)
    }

    fn decode_raw_const(&mut self, col: u8, off: i32) -> Val {
        let idx = (self.pc as i64 + off as i64).max(0) as usize;
        let Some(ref tbl) = self.const_cols[col as usize] else {
            return Val::Nil;
        };
        let tbl_clone = tbl.clone();
        let (tbl_id, existing, pool_key) = {
            let tb = tbl_clone.borrow();
            let ex = tb.raw_get_int(idx as i64);
            let pk = if matches!(ex, Val::Nil) && self.chunk_id != 0 {
                if let Val::Table(id_tbl) = tb.raw_get_int(-1) {
                    id_tbl.borrow().raw_get_int(idx as i64).as_i64().map(|cid| {
                        let tag = tb.raw_get_int(-2).to_table_key();
                        (self.chunk_id, cid, tag)
                    })
                } else {
                    None
                }
            } else {
                None
            };
            (tb.id, ex, pk)
        };
        if !matches!(existing, Val::Nil) {
            self.stats.const_ok += 1;
            return existing;
        }
        if let Some(ref pk) = pool_key {
            if let Some(cached) = self.const_pool_cache.get(pk) {
                self.stats.const_ok += 1;
                return cached.clone();
            }
        }
        if self.failed_consts.contains(&(tbl_id, idx))
            || self.stats.const_eval_steps >= MAX_CONST_EVAL_STEPS_PER_MODULE
        {
            return Val::Nil;
        }
        // Cap per-constant decode steps so a corrupt/undecrypted offset cannot stall!
        let before = self.session.evaluator.steps;
        let saved_max = self.session.evaluator.max_steps;
        self.session.evaluator.max_steps = before.saturating_add(40_000_000);
        let res = if let Some(ref mut vm) = self.vm {
            vm.decode_const_hosted(&mut self.session.evaluator, &tbl_clone, idx)
        } else {
            self.session.decode_const_at(&tbl_clone, idx)
        };
        self.session.evaluator.max_steps = saved_max;
        self.stats.const_eval_steps += self.session.evaluator.steps - before;
        match res {
            Ok(v) => {
                self.stats.const_ok += 1;
                if let Some(pk) = pool_key {
                    self.const_pool_cache.insert(pk, v.clone());
                }
                v
            }
            Err(crate::deser::EvalError::StepLimitExceeded) => {
                self.stats.const_timeout += 1;
                self.failed_consts.insert((tbl_id, idx));
                Val::Nil
            }
            Err(_) => {
                self.stats.const_err += 1;
                self.failed_consts.insert((tbl_id, idx));
                Val::Nil
            }
        }
    }

    fn val_to_const(&mut self, v: Val) -> ConstVal {
        match v {
            Val::Nil => ConstVal::Nil,
            Val::Bool(b) => ConstVal::Bool(b),
            Val::Num(n) => ConstVal::Num(n),
            Val::Str(s) => ConstVal::Str(s),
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

    fn eval_const_i64(&mut self, tv: &TmplVal) -> Option<i64> {
        match tv {
            TmplVal::IntCol(c, off) => Some(self.read_int_col(*c, *off)),
            TmplVal::Lit(c) => c.as_i64(),
            TmplVal::Add(a, b) => Some(self.eval_const_i64(a)?.wrapping_add(self.eval_const_i64(b)?)),
            TmplVal::Sub(a, b) => Some(self.eval_const_i64(a)?.wrapping_sub(self.eval_const_i64(b)?)),
            TmplVal::ConstCol(c, off) => {
                let v = self.decode_raw_const(*c, *off);
                v.as_i64()
            }
            _ => None,
        }
    }

    fn eval_u32(&mut self, tv: &TmplVal) -> u32 {
        self.eval_const_i64(tv).unwrap_or(0).max(0) as u32
    }

    fn inst_val(&mut self, tv: &TmplVal) -> IrVal {
        match tv {
            TmplVal::IntCol(c, off) => IrVal::Const(ConstVal::Num(self.read_int_col(*c, *off) as f64)),
            TmplVal::ConstCol(c, off) => {
                let raw = self.decode_raw_const(*c, *off);
                let cv = self.val_to_const(raw);
                IrVal::Const(cv)
            }
            TmplVal::Reg(inner) => {
                if let Some(r) = self.eval_const_i64(inner) {
                    IrVal::Reg(r.max(0) as u32)
                } else if let TmplVal::Add(a, b) = inner.as_ref() {
                    let av = self.inst_val(a);
                    let bv = self.inst_val(b);
                    IrVal::DynReg(Box::new(av), Box::new(bv))
                } else {
                    let iv = self.inst_val(inner);
                    IrVal::DynReg(Box::new(IrVal::Const(ConstVal::Num(0.0))), Box::new(iv))
                }
            }
            TmplVal::Add(a, b) => {
                if let (Some(av), Some(bv)) = (self.eval_const_i64(a), self.eval_const_i64(b)) {
                    IrVal::Const(ConstVal::Num((av + bv) as f64))
                } else {
                    let lhs = self.inst_val(a);
                    let rhs = self.inst_val(b);
                    let tmp = self.alloc_tmp();
                    self.out_ops.push(IrOp::BinOp {
                        dst: tmp,
                        op: IrBinOp::Add,
                        lhs,
                        rhs,
                    });
                    IrVal::Reg(tmp)
                }
            }
            TmplVal::Sub(a, b) => {
                if let (Some(av), Some(bv)) = (self.eval_const_i64(a), self.eval_const_i64(b)) {
                    IrVal::Const(ConstVal::Num((av - bv) as f64))
                } else {
                    let lhs = self.inst_val(a);
                    let rhs = self.inst_val(b);
                    let tmp = self.alloc_tmp();
                    self.out_ops.push(IrOp::BinOp {
                        dst: tmp,
                        op: IrBinOp::Sub,
                        lhs,
                        rhs,
                    });
                    IrVal::Reg(tmp)
                }
            }
            TmplVal::Lit(c) => IrVal::Const(c.clone()),
            TmplVal::UpvalCell(inner) => IrVal::Upval {
                idx: self.eval_u32(inner),
                is_cell: true,
            },
            TmplVal::UpvalRaw(inner) => IrVal::Upval {
                idx: self.eval_u32(inner),
                is_cell: false,
            },
            TmplVal::Env => IrVal::Env,
            TmplVal::Chunk => IrVal::Chunk,
            TmplVal::VmInternal(s) => IrVal::VmInternal(s.clone()),
            TmplVal::RuntimeTable => IrVal::RuntimeTable,
            TmplVal::RuntimeIndex(key_tv) => {
                let kv = self.inst_val(key_tv);
                let key_str = match &kv {
                    IrVal::Const(ConstVal::Num(n)) => format!("{}", *n as i64),
                    IrVal::Const(ConstVal::Str(s)) => String::from_utf8_lossy(s).into_owned(),
                    _ => format!("{}", kv),
                };
                if let Some(OuterEntryRole::Builtin(bid)) = self.session.outer_roles.get(&key_str) {
                    IrVal::Const(ConstVal::Builtin(*bid))
                } else {
                    IrVal::RuntimeField(key_str)
                }
            }
            TmplVal::KeyReg(k) => IrVal::KeyReg(*k),
            TmplVal::Vararg => IrVal::Vararg,
            TmplVal::Index(tbl_tv, key_tv) => {
                let tbl = self.inst_val(tbl_tv);
                let key = self.inst_val(key_tv);
                let tmp = self.alloc_tmp();
                if matches!(tbl, IrVal::Env) {
                    self.out_ops.push(IrOp::LoadGlobal { dst: tmp, key });
                } else {
                    self.out_ops.push(IrOp::GetTable { dst: tmp, tbl, key });
                }
                IrVal::Reg(tmp)
            }
            TmplVal::BinOp(op, l, r) => {
                let lhs = self.inst_val(l);
                let rhs = self.inst_val(r);
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::BinOp {
                    dst: tmp,
                    op: *op,
                    lhs,
                    rhs,
                });
                IrVal::Reg(tmp)
            }
            TmplVal::UnOp(op, v) => {
                let val = self.inst_val(v);
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::UnOp {
                    dst: tmp,
                    op: *op,
                    val,
                });
                IrVal::Reg(tmp)
            }
            TmplVal::BuiltinCall(bid, args) => {
                let iargs: Vec<IrVal> = args.iter().map(|a| self.inst_val(a)).collect();
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::BuiltinCall {
                    dst: Some(tmp),
                    builtin: *bid,
                    args: iargs,
                });
                IrVal::Reg(tmp)
            }
            TmplVal::NewTable => {
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::NewTable { dst: tmp });
                IrVal::Reg(tmp)
            }
            TmplVal::CallResult { func, args, packed } => {
                let f = self.inst_val(func);
                let cargs = self.inst_call_args(args);
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::Call {
                    func: f,
                    args: cargs,
                    rets: if *packed {
                        CallRets::Pack(tmp)
                    } else {
                        CallRets::Single(tmp)
                    },
                });
                IrVal::Reg(tmp)
            }
            TmplVal::UnpackPack(r) => IrVal::Reg(self.eval_u32(r)),
            TmplVal::UnpackPackFrom(r, _) => IrVal::Reg(self.eval_u32(r)),
            TmplVal::UnpackRegRange(a, _) => IrVal::Reg(self.eval_u32(a)),
        }
    }

    fn inst_call_args(&mut self, args: &TmplCallArgs) -> CallArgs {
        match args {
            TmplCallArgs::Fixed(vs) => {
                CallArgs::Fixed(vs.iter().map(|v| self.inst_val(v)).collect())
            }
            TmplCallArgs::Range { base, count } => CallArgs::Range {
                base: self.eval_u32(base),
                count: self.eval_u32(count).min(256),
            },
            TmplCallArgs::RangeWithPack { fixed, pack_reg } => CallArgs::RangeWithPack {
                fixed: fixed.iter().map(|v| self.inst_val(v)).collect(),
                pack_reg: self.eval_u32(pack_reg),
            },
            TmplCallArgs::RangeOpen {
                base,
                fixed_count,
                pack_reg,
            } => CallArgs::RangeOpen {
                base: self.eval_u32(base),
                fixed_count: self.eval_u32(fixed_count).min(256),
                pack_reg: self.eval_u32(pack_reg),
            },
        }
    }

    fn inst_call_rets(&mut self, rets: &TmplCallRets) -> CallRets {
        match rets {
            TmplCallRets::None => CallRets::None,
            TmplCallRets::Single(r) => CallRets::Single(self.eval_u32(r)),
            TmplCallRets::Multi(rs) => {
                CallRets::Multi(rs.iter().map(|r| self.eval_u32(r)).collect())
            }
            TmplCallRets::Range { base, count } => CallRets::Range {
                base: self.eval_u32(base),
                count: self.eval_u32(count).min(256),
            },
            TmplCallRets::Pack(r) => CallRets::Pack(self.eval_u32(r)),
        }
    }

    fn inst_return_vals(&mut self, rv: &TmplReturnVals) -> ReturnVals {
        match rv {
            TmplReturnVals::Empty => ReturnVals::Empty,
            TmplReturnVals::Fixed(vs) => {
                ReturnVals::Fixed(vs.iter().map(|v| self.inst_val(v)).collect())
            }
            TmplReturnVals::Range { base, end } => {
                let b = self.eval_u32(base);
                let e = self.eval_u32(end).min(b.saturating_add(256));
                ReturnVals::Range { base: b, end: e }
            }
            TmplReturnVals::Pack(r) => ReturnVals::Pack(self.eval_u32(r)),
            TmplReturnVals::FixedPlusPack { fixed, pack_reg } => ReturnVals::FixedPlusPack {
                fixed: fixed.iter().map(|v| self.inst_val(v)).collect(),
                pack_reg: self.eval_u32(pack_reg),
            },
        }
    }

    fn inst_cond(&mut self, cond: &TmplCond) -> IrCond {
        match cond {
            TmplCond::Truthy(v) => IrCond::Truthy(self.inst_val(v)),
            TmplCond::Falsy(v) => IrCond::Falsy(self.inst_val(v)),
            TmplCond::Cmp { op, lhs, rhs } => IrCond::Cmp {
                op: *op,
                lhs: self.inst_val(lhs),
                rhs: self.inst_val(rhs),
            },
        }
    }

    fn inst_op(&mut self, op: &TmplOp) {
        match op {
            TmplOp::Move { dst, src } => {
                let dst_r = self.eval_u32(dst);
                let src_v = self.inst_val(src);
                self.out_ops.push(IrOp::Move {
                    dst: dst_r,
                    src: src_v,
                });
            }
            TmplOp::MoveDyn {
                dst_base,
                dst_off,
                src,
            } => {
                let b = self.inst_val(dst_base);
                let o = self.inst_val(dst_off);
                let s = self.inst_val(src);
                self.out_ops.push(IrOp::MoveDyn {
                    dst_base: b,
                    dst_off: o,
                    src: s,
                });
            }
            TmplOp::LoadGlobal { dst, key } => {
                let d = self.eval_u32(dst);
                let k = self.inst_val(key);
                self.out_ops.push(IrOp::LoadGlobal { dst: d, key: k });
            }
            TmplOp::SetGlobal { key, val } => {
                let k = self.inst_val(key);
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::SetGlobal { key: k, val: v });
            }
            TmplOp::GetTable { dst, tbl, key } => {
                let d = self.eval_u32(dst);
                let t = self.inst_val(tbl);
                let k = self.inst_val(key);
                self.out_ops.push(IrOp::GetTable {
                    dst: d,
                    tbl: t,
                    key: k,
                });
            }
            TmplOp::SetTable { tbl, key, val } => {
                let t = self.inst_val(tbl);
                let k = self.inst_val(key);
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::SetTable {
                    tbl: t,
                    key: k,
                    val: v,
                });
            }
            TmplOp::NewTable { dst } => {
                let d = self.eval_u32(dst);
                self.out_ops.push(IrOp::NewTable { dst: d });
            }
            TmplOp::SetList {
                tbl_reg,
                start_reg,
                count,
                offset,
                vararg_reg,
            } => {
                let tr = self.eval_u32(tbl_reg);
                let sr = self.eval_u32(start_reg);
                let raw_cnt = self.eval_u32(count);
                let cnt = if raw_cnt > 256 { 0 } else { raw_cnt };
                let off = self.eval_u32(offset);
                let vr = vararg_reg.as_ref().map(|r| self.eval_u32(r));
                self.out_ops.push(IrOp::SetList {
                    tbl_reg: tr,
                    start_reg: sr,
                    count: cnt,
                    offset: off,
                    vararg_reg: vr,
                });
            }
            TmplOp::BinOp { dst, op, lhs, rhs } => {
                let d = self.eval_u32(dst);
                let l = self.inst_val(lhs);
                let r = self.inst_val(rhs);
                self.out_ops.push(IrOp::BinOp {
                    dst: d,
                    op: *op,
                    lhs: l,
                    rhs: r,
                });
            }
            TmplOp::UnOp { dst, op, val } => {
                let d = self.eval_u32(dst);
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::UnOp {
                    dst: d,
                    op: *op,
                    val: v,
                });
            }
            TmplOp::BuiltinCall { dst, builtin, args } => {
                let d = dst.as_ref().map(|x| self.eval_u32(x));
                let iargs = args.iter().map(|a| self.inst_val(a)).collect();
                self.out_ops.push(IrOp::BuiltinCall {
                    dst: d,
                    builtin: *builtin,
                    args: iargs,
                });
            }
            TmplOp::MethodPrep {
                dst_base,
                obj,
                method,
            } => {
                let d = self.eval_u32(dst_base);
                let o = self.inst_val(obj);
                let m = self.inst_val(method);
                self.out_ops.push(IrOp::MethodPrep {
                    dst_base: d,
                    obj: o,
                    method: m,
                });
            }
            TmplOp::Call { func, args, rets } => {
                let f = self.inst_val(func);
                let a = self.inst_call_args(args);
                let r = self.inst_call_rets(rets);
                self.out_ops.push(IrOp::Call {
                    func: f,
                    args: a,
                    rets: r,
                });
            }
            TmplOp::PackRange {
                dst,
                start_reg,
                end_reg,
            } => {
                let d = self.eval_u32(dst);
                let s = self.eval_u32(start_reg);
                let e = self.eval_u32(end_reg).min(s.saturating_add(256));
                self.out_ops.push(IrOp::PackRange {
                    dst: d,
                    start_reg: s,
                    end_reg: e,
                });
            }
            TmplOp::PackSlice {
                dst,
                src_pack_reg,
                start_idx,
            } => {
                let d = self.eval_u32(dst);
                let s = self.eval_u32(src_pack_reg);
                let i = self.eval_u32(start_idx);
                self.out_ops.push(IrOp::PackSlice {
                    dst: d,
                    src_pack_reg: s,
                    start_idx: i,
                });
            }
            TmplOp::VarargLoad {
                base_reg,
                count,
                pack_rest,
            } => {
                let b = self.eval_u32(base_reg);
                let c = self.eval_u32(count).min(256);
                self.out_ops.push(IrOp::VarargLoad {
                    base_reg: b,
                    count: c,
                    pack_rest: *pack_rest,
                });
            }
            TmplOp::GetUpval { dst, idx, is_cell } => {
                let d = self.eval_u32(dst);
                let i = self.eval_u32(idx);
                self.out_ops.push(IrOp::GetUpval {
                    dst: d,
                    idx: i,
                    is_cell: *is_cell,
                });
            }
            TmplOp::SetUpval { idx, is_cell, val } => {
                let i = self.eval_u32(idx);
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::SetUpval {
                    idx: i,
                    is_cell: *is_cell,
                    val: v,
                });
            }
            TmplOp::GetUpvalTable {
                dst,
                idx,
                is_cell,
                key,
            } => {
                let d = self.eval_u32(dst);
                let i = self.eval_u32(idx);
                let k = self.inst_val(key);
                self.out_ops.push(IrOp::GetUpvalTable {
                    dst: d,
                    idx: i,
                    is_cell: *is_cell,
                    key: k,
                });
            }
            TmplOp::SetUpvalTable {
                idx,
                is_cell,
                key,
                val,
            } => {
                let i = self.eval_u32(idx);
                let k = self.inst_val(key);
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::SetUpvalTable {
                    idx: i,
                    is_cell: *is_cell,
                    key: k,
                    val: v,
                });
            }
            TmplOp::NewClosure {
                dst_col,
                proto_col,
                desc_col,
                is_args_table,
                kinds,
                pc_off,
            } => {
                let dst = self.read_int_col(*dst_col, *pc_off).max(0) as u32;
                let proto_val = self.decode_raw_const(*proto_col, *pc_off);
                let desc_val = self.decode_raw_const(*desc_col, *pc_off);

                let child_pid = match &proto_val {
                    Val::Closure(c) => self.closure_to_proto_id(c),
                    _ => None,
                };

                let upval_desc = if *is_args_table {
                    if let Val::Table(ref args_tbl) = desc_val {
                        let ab = args_tbl.borrow();
                        let uv_m2 = ab.raw_get_int(-2);
                        let uv_m1 = ab.raw_get_int(-1);
                        let uv_0 = ab.raw_get_int(0);
                        let uv_tbl = if matches!(uv_m2, Val::Table(_)) {
                            uv_m2
                        } else if matches!(uv_m1, Val::Table(_)) {
                            uv_m1
                        } else if matches!(uv_0, Val::Table(_)) {
                            uv_0
                        } else {
                            Val::Nil
                        };
                        if let Some(cpid) = child_pid {
                            // Always scan slots 1..=16 (ignoring nil holes where the runtime upval table is plugged in,
                            // and ignoring whether length is stored in dL[0] vs dL[-2])!
                            let mut l2 = Vec::with_capacity(16);
                            for i in 1..=16i64 {
                                l2.push(ab.raw_get_int(i));
                            }
                            self.proto_l2_args.entry(cpid).or_insert(l2);
                        }
                        uv_tbl
                    } else {
                        Val::Nil
                    }
                } else {
                    desc_val
                };

                let upvals = parse_upval_specs(&upval_desc, *kinds);

                if let Some(cpid) = child_pid {
                    self.discovered_protos.push(cpid);
                    self.out_ops.push(IrOp::NewClosure {
                        dst,
                        proto_id: cpid,
                        upvals,
                    });
                } else {
                    let cv = self.val_to_const(proto_val);
                    self.out_ops.push(IrOp::Move {
                        dst,
                        src: IrVal::Const(cv),
                    });
                }
            }
            TmplOp::CloseUpvals { regs } => {
                let rs = regs.iter().map(|r| self.eval_u32(r)).collect();
                self.out_ops.push(IrOp::CloseUpvals { regs: rs });
            }
            TmplOp::SetKey { key_idx, val } => {
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::SetKey {
                    key_idx: *key_idx,
                    val: v,
                });
            }
            TmplOp::GetKey { dst, key_idx } => {
                let d = self.eval_u32(dst);
                self.out_ops.push(IrOp::GetKey {
                    dst: d,
                    key_idx: *key_idx,
                });
            }
            TmplOp::ForNumPrep { base_reg } => {
                let b = self.eval_u32(base_reg);
                self.out_ops.push(IrOp::ForNumPrep { base_reg: b });
            }
            TmplOp::ForGenPrep {
                base_reg,
                var_count,
            } => {
                let b = self.eval_u32(base_reg);
                let vc = self.eval_u32(var_count).min(64);
                self.out_ops.push(IrOp::ForGenPrep {
                    base_reg: b,
                    var_count: vc,
                });
            }
            TmplOp::ForPop => {
                self.out_ops.push(IrOp::ForPop);
            }
            TmplOp::ClearRegs { start, end } => {
                let s = self.eval_u32(start);
                let e = self.eval_u32(end).min(s.saturating_add(256));
                self.out_ops.push(IrOp::ClearRegs { start: s, end: e });
            }
        }
    }

    fn inst_term(
        &mut self,
        term: &TmplTerm,
        disp_id: u32,
        fallthrough_pc: usize,
        reg_consts: &HashMap<u32, i64>,
    ) -> RawEdgeTerm {
        match term {
            TmplTerm::Fallthrough => RawEdgeTerm::Fallthrough(disp_id, fallthrough_pc),
            TmplTerm::Jump(tgt) => {
                let t = (self.eval_const_i64(tgt).unwrap_or(-1) + 1).max(0) as usize;
                RawEdgeTerm::Jump(disp_id, t)
            }
            TmplTerm::JumpReg(r) => {
                let reg = self.eval_u32(r);
                if let Some(&tgt_raw) = reg_consts.get(&reg) {
                    RawEdgeTerm::Jump(disp_id, (tgt_raw + 1).max(0) as usize)
                } else {
                    RawEdgeTerm::IndirectJump {
                        reg,
                        targets: Vec::new(),
                    }
                }
            }
            TmplTerm::CondJump {
                cond,
                then_target,
                else_target,
            } => {
                let ic = self.inst_cond(cond);
                let t_pc = match then_target {
                    Some(tv) => (self.eval_const_i64(tv).unwrap_or(-1) + 1).max(0) as usize,
                    None => fallthrough_pc,
                };
                let e_pc = match else_target {
                    Some(tv) => (self.eval_const_i64(tv).unwrap_or(-1) + 1).max(0) as usize,
                    None => fallthrough_pc,
                };
                RawEdgeTerm::CondJump {
                    cond: ic,
                    then_target: (disp_id, t_pc),
                    else_target: (disp_id, e_pc),
                }
            }
            TmplTerm::ForNumStep {
                var_reg,
                body_target,
                exit_target,
            } => {
                let vr = self.eval_u32(var_reg);
                let b_pc = (self.eval_const_i64(body_target).unwrap_or(-1) + 1).max(0) as usize;
                let e_pc = (self.eval_const_i64(exit_target).unwrap_or(-1) + 1).max(0) as usize;
                RawEdgeTerm::ForNumStep {
                    var_reg: vr,
                    body_target: (disp_id, b_pc),
                    exit_target: (disp_id, e_pc),
                }
            }
            TmplTerm::ForGenStep {
                base_reg,
                num_vars,
                body_target,
                exit_target,
            } => {
                let br = self.eval_u32(base_reg);
                let var_regs = (0..*num_vars as u32).map(|i| br + i).collect();
                let b_pc = (self.eval_const_i64(body_target).unwrap_or(-1) + 1).max(0) as usize;
                let e_pc = (self.eval_const_i64(exit_target).unwrap_or(-1) + 1).max(0) as usize;
                RawEdgeTerm::ForGenStep {
                    base_reg: br,
                    var_regs,
                    body_target: (disp_id, b_pc),
                    exit_target: (disp_id, e_pc),
                }
            }
            TmplTerm::Return(rv) => RawEdgeTerm::Return(self.inst_return_vals(rv)),
            TmplTerm::TailCall { func, args } => RawEdgeTerm::TailCall {
                func: self.inst_val(func),
                args: self.inst_call_args(args),
            },
        }
    }
}

fn parse_upval_specs(desc: &Val, kinds: UpvalKindMap) -> Vec<UpvalCaptureSpec> {
    let Val::Table(t) = desc else {
        return Vec::new();
    };
    let tb = t.borrow();
    let count = tb.raw_len() / 3;
    let mut specs = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * 3;
        let slot = tb
            .raw_get_int((base + kinds.slot_off) as i64)
            .as_i64()
            .unwrap_or(0)
            .max(0) as u32;
        let kind = tb
            .raw_get_int((base + kinds.kind_off) as i64)
            .as_i64()
            .unwrap_or(-1);
        let len = tb
            .raw_get_int((base + kinds.len_off) as i64)
            .as_i64()
            .unwrap_or(0)
            .max(0) as u32;
        if kind == kinds.kind_open {
            specs.push(UpvalCaptureSpec::OpenReg(slot));
        } else if kind == kinds.kind_copy {
            specs.push(UpvalCaptureSpec::CopyReg(slot));
        } else if kind == kinds.kind_parent {
            specs.push(UpvalCaptureSpec::ParentUpval(slot));
        } else if kind == kinds.kind_vararg {
            specs.push(UpvalCaptureSpec::VarargRange { reg: slot, len });
        } else {
            specs.push(UpvalCaptureSpec::OpenReg(slot));
        }
    }
    specs
}

// ============================================================================
// Lightweight per-block constant propagation for KeyReg & JumpReg resolution
// ============================================================================

fn resolve_i64(val: &IrVal, regs: &HashMap<u32, i64>, keys: &[Option<u32>; 2]) -> Option<i64> {
    match val {
        IrVal::Const(c) => c.as_i64(),
        IrVal::Reg(r) => regs.get(r).copied(),
        IrVal::KeyReg(k) => keys[*k as usize].map(|v| v as i64),
        _ => None,
    }
}

fn eval_binop_i64(op: IrBinOp, a: i64, b: i64) -> Option<i64> {
    let au = a as u32;
    let bu = b as u32;
    Some(match op {
        IrBinOp::Add => a.wrapping_add(b),
        IrBinOp::Sub => a.wrapping_sub(b),
        IrBinOp::Mul => a.wrapping_mul(b),
        IrBinOp::FloorDiv if b != 0 => {
            if b > 0 {
                a.div_euclid(b)
            } else {
                ((a as f64) / (b as f64)).floor() as i64
            }
        }
        IrBinOp::Mod if b != 0 => {
            if b > 0 {
                a.rem_euclid(b)
            } else {
                let q = ((a as f64) / (b as f64)).floor() as i64;
                a.wrapping_sub(b.wrapping_mul(q))
            }
        }
        IrBinOp::BitXor => (au ^ bu) as i64,
        IrBinOp::BitAnd => (au & bu) as i64,
        IrBinOp::BitOr => (au | bu) as i64,
        IrBinOp::BitLshift => {
            if b < 0 {
                let s = (-b) as u32;
                if s >= 32 { 0 } else { (au >> s) as i64 }
            } else {
                let s = b as u32;
                if s >= 32 { 0 } else { (au << s) as i64 }
            }
        }
        IrBinOp::BitRshift => {
            if b < 0 {
                let s = (-b) as u32;
                if s >= 32 { 0 } else { (au << s) as i64 }
            } else {
                let s = b as u32;
                if s >= 32 { 0 } else { (au >> s) as i64 }
            }
        }
        IrBinOp::BitArshift => {
            let s = (b.clamp(0, 31)) as u32;
            (((au as i32) >> s) as u32) as i64
        }
        IrBinOp::BitLrotate => au.rotate_left((b.rem_euclid(32)) as u32) as i64,
        IrBinOp::BitRrotate => au.rotate_right((b.rem_euclid(32)) as u32) as i64,
        IrBinOp::Imul32 => au.wrapping_mul(bu) as i64,
        _ => return None,
    })
}

fn eval_val_truthy(val: &IrVal, state: &RegState, keys: &[Option<u32>; 2]) -> Option<bool> {
    match val {
        IrVal::Const(ConstVal::Nil) | IrVal::Const(ConstVal::Bool(false)) => Some(false),
        IrVal::Const(ConstVal::Bool(true))
        | IrVal::Const(ConstVal::Num(_))
        | IrVal::Const(ConstVal::Str(_)) => Some(true),
        IrVal::Reg(r) => state
            .truthy
            .get(r)
            .copied()
            .or_else(|| state.consts.get(r).map(|_| true)),
        IrVal::KeyReg(k) => keys[*k as usize].map(|_| true),
        _ => None,
    }
}

fn resolve_f64(val: &IrVal, state: &RegState, keys: &[Option<u32>; 2]) -> Option<f64> {
    match val {
        IrVal::Const(ConstVal::Num(n)) if n.is_finite() => Some(*n),
        IrVal::Reg(r) => state
            .floats
            .get(r)
            .copied()
            .or_else(|| state.consts.get(r).map(|&v| v as f64)),
        IrVal::KeyReg(k) => keys[*k as usize].map(|v| v as f64),
        _ => None,
    }
}

fn resolve_obj<'a>(val: &IrVal, state: &'a RegState) -> Option<(u32, &'a RegObj)> {
    if let IrVal::Reg(r) = val {
        let oid = *state.obj_id.get(r)?;
        return Some((oid, state.obj_store.get(&oid)?));
    }
    None
}

fn resolve_call_arg_obj(args: &CallArgs, idx: usize, state: &RegState) -> Option<u32> {
    match args {
        CallArgs::RangeWithPack { fixed, pack_reg } if idx >= fixed.len() => {
            let p_idx = (idx - fixed.len() + 1) as i64;
            let tid = *state.table_id.get(pack_reg)?;
            match state.table_store.get(&tid)?.get(&p_idx) {
                Some(TableElem::Obj(oid)) => Some(*oid),
                _ => None,
            }
        }
        CallArgs::RangeOpen {
            base: _,
            fixed_count,
            pack_reg,
        } if idx >= (*fixed_count).min(256) as usize => {
            let p_idx = (idx - (*fixed_count).min(256) as usize + 1) as i64;
            let tid = *state.table_id.get(pack_reg)?;
            match state.table_store.get(&tid)?.get(&p_idx) {
                Some(TableElem::Obj(oid)) => Some(*oid),
                _ => None,
            }
        }
        _ => {
            let v = resolve_call_arg_val(args, idx)?;
            if let IrVal::Reg(r) = v {
                state.obj_id.get(&r).copied()
            } else {
                None
            }
        }
    }
}

fn eval_path2d_length(
    w: f64,
    h: f64,
    cps: &[((f64, f64, f64, f64), (f64, f64, f64, f64), (f64, f64, f64, f64))],
) -> f64 {
    if cps.len() < 2 {
        return 0.0;
    }
    let to_px = |u: (f64, f64, f64, f64)| (u.0 * w + u.1, u.2 * h + u.3);
    let mut total = 0.0f64;
    for i in 0..cps.len() - 1 {
        let p0 = to_px(cps[i].0);
        let rt = to_px(cps[i].2);
        let p1 = (p0.0 + rt.0, p0.1 + rt.1);
        let p3 = to_px(cps[i + 1].0);
        let lt = to_px(cps[i + 1].1);
        let p2 = (p3.0 + lt.0, p3.1 + lt.1);
        // 256-subdivision chord integration (accurate to < 1e-5 px, fast & zero-dep)
        let n = 256;
        let mut px = p0.0;
        let mut py = p0.1;
        for k in 1..=n {
            let t = (k as f64) / (n as f64);
            let mt = 1.0 - t;
            let mt2 = mt * mt;
            let t2 = t * t;
            let x = mt2 * mt * p0.0 + 3.0 * mt2 * t * p1.0 + 3.0 * mt * t2 * p2.0 + t2 * t * p3.0;
            let y = mt2 * mt * p0.1 + 3.0 * mt2 * t * p1.1 + 3.0 * mt * t2 * p2.1 + t2 * t * p3.1;
            total += (x - px).hypot(y - py);
            px = x;
            py = y;
        }
    }
    total
}

fn resolve_bytes(val: &IrVal, state: &RegState) -> Option<Vec<u8>> {
    match val {
        IrVal::Const(ConstVal::Str(bs)) => Some(bs.clone()),
        IrVal::Reg(r) => state.strs.get(r).cloned(),
        _ => None,
    }
}

fn resolve_known_fn(val: &IrVal, state: &RegState) -> Option<KnownFn> {
    match val {
        IrVal::Const(ConstVal::Builtin(BuiltinId::StringByte)) => Some(KnownFn::StringByte),
        IrVal::Const(ConstVal::Builtin(BuiltinId::TableCreate)) => Some(KnownFn::TableCreate),
        IrVal::Const(ConstVal::Builtin(BuiltinId::TableMove)) => Some(KnownFn::TableMove),
        IrVal::Const(ConstVal::Builtin(BuiltinId::TablePack)) => Some(KnownFn::TablePack),
        IrVal::Const(ConstVal::Builtin(BuiltinId::UDim2New)) => Some(KnownFn::UDim2New),
        IrVal::Reg(r) => state.known_fn.get(r).copied(),
        _ => None,
    }
}

fn resolve_call_arg_val(args: &CallArgs, idx: usize) -> Option<IrVal> {
    match args {
        CallArgs::Fixed(vs) => vs.get(idx).cloned(),
        CallArgs::Range { base, count } => {
            if idx < (*count).min(256) as usize {
                Some(IrVal::Reg(base.saturating_add(idx as u32)))
            } else {
                None
            }
        }
        CallArgs::RangeWithPack { fixed, .. } => fixed.get(idx).cloned(),
        CallArgs::RangeOpen { base, fixed_count, .. } => {
            if idx < (*fixed_count).min(256) as usize {
                Some(IrVal::Reg(base.saturating_add(idx as u32)))
            } else {
                None
            }
        }
    }
}

fn eval_lua_string_byte(bs: &[u8], i_opt: Option<i64>, j_opt: Option<i64>) -> Vec<i64> {
    let len = bs.len() as i64;
    if len == 0 {
        return Vec::new();
    }
    let norm = |pos: i64| -> i64 {
        if pos < 0 {
            len + pos + 1
        } else {
            pos
        }
    };
    let i = norm(i_opt.unwrap_or(1)).max(1);
    let j = norm(j_opt.unwrap_or(i)).min(len);
    if i > j {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(((j - i + 1) as usize).min(4096));
    for p in i..=j {
        if out.len() >= 4096 {
            break;
        }
        out.push(bs[(p - 1) as usize] as i64);
    }
    out
}

fn extract_proto_return_summary(
    func: &IrFunc,
    cur_upvals: Option<&HashMap<u32, UpvalKnown>>,
) -> ProtoReturnSummary {
    if func.blocks.is_empty() {
        return ProtoReturnSummary::default();
    }
    let param_base = crate::opt::find_param_base(func);
    let mut entry_sym: HashMap<u32, KeyRetExpr> = HashMap::new();
    for i in 0..func.num_params {
        entry_sym.insert(param_base + i, KeyRetExpr::Param(i as usize));
    }

    let n = func.blocks.len();
    let mut in_states: Vec<Option<HashMap<u32, KeyRetExpr>>> = vec![None; n];
    in_states[func.entry] = Some(entry_sym);
    let mut work: VecDeque<usize> = VecDeque::new();
    work.push_back(func.entry);
    let mut iters = 0usize;

    let mut return_maps: Vec<HashMap<usize, KeyRetExpr>> = Vec::new();
    let mut has_unknown_return = false;

    while let Some(bid) = work.pop_front() {
        iters += 1;
        if iters > n.saturating_mul(6).max(32) {
            break;
        }
        let Some(mut st) = in_states[bid].clone() else {
            continue;
        };
        let resolve_sym = |v: &IrVal, s: &HashMap<u32, KeyRetExpr>| -> Option<KeyRetExpr> {
            match v {
                IrVal::Const(c) => c.as_i64().map(KeyRetExpr::Const),
                IrVal::Reg(r) => s.get(r).cloned(),
                _ => None,
            }
        };
        for (_, op) in &func.blocks[bid].ops {
            match op {
                IrOp::Move { dst, src } => {
                    if let Some(e) = resolve_sym(src, &st) {
                        st.insert(*dst, e);
                    } else {
                        st.remove(dst);
                    }
                }
                IrOp::GetUpval { dst, idx, .. } => {
                    if let Some(UpvalKnown::Int(v)) = cur_upvals.and_then(|m| m.get(idx)) {
                        st.insert(*dst, KeyRetExpr::Const(*v));
                    } else {
                        st.remove(dst);
                    }
                }
                IrOp::BinOp { dst, op, lhs, rhs } if !op.is_cmp() => {
                    if let (Some(l), Some(r)) = (resolve_sym(lhs, &st), resolve_sym(rhs, &st)) {
                        st.insert(*dst, KeyRetExpr::BinOp(*op, Box::new(l), Box::new(r)));
                    } else {
                        st.remove(dst);
                    }
                }
                IrOp::UnOp { dst, op, val }
                    if matches!(op, IrUnOp::Neg | IrUnOp::BitNot | IrUnOp::ToU32) =>
                {
                    if let Some(v) = resolve_sym(val, &st) {
                        st.insert(*dst, KeyRetExpr::UnOp(*op, Box::new(v)));
                    } else {
                        st.remove(dst);
                    }
                }
                IrOp::BuiltinCall {
                    dst: Some(dst),
                    builtin,
                    args,
                } => {
                    if let Some(bop) = IrBinOp::from_bit32(*builtin) {
                        if args.len() == 2 {
                            if let (Some(l), Some(r)) =
                                (resolve_sym(&args[0], &st), resolve_sym(&args[1], &st))
                            {
                                st.insert(*dst, KeyRetExpr::BinOp(bop, Box::new(l), Box::new(r)));
                                continue;
                            }
                        }
                    } else if *builtin == BuiltinId::Bit32Bnot && args.len() == 1 {
                        if let Some(v) = resolve_sym(&args[0], &st) {
                            st.insert(*dst, KeyRetExpr::UnOp(IrUnOp::BitNot, Box::new(v)));
                            continue;
                        }
                    }
                    st.remove(dst);
                }
                IrOp::VarargLoad { .. } => {}
                other => {
                    for w in crate::opt::op_written_regs(other) {
                        st.remove(&w);
                    }
                }
            }
        }

        let term = &func.blocks[bid].term;
        match term {
            Terminator::Return(ReturnVals::Fixed(vs))
            | Terminator::Return(ReturnVals::FixedPlusPack { fixed: vs, .. }) => {
                let mut rmap = HashMap::new();
                for (slot, v) in vs.iter().enumerate() {
                    if let Some(e) = resolve_sym(v, &st) {
                        rmap.insert(slot, e);
                    }
                }
                return_maps.push(rmap);
            }
            Terminator::Return(ReturnVals::Range { base, end }) if base <= end => {
                let mut rmap = HashMap::new();
                let cap_end = (*end).min(base.saturating_add(32));
                for (slot, r) in (*base..=cap_end).enumerate() {
                    if let Some(e) = st.get(&r) {
                        rmap.insert(slot, e.clone());
                    }
                }
                return_maps.push(rmap);
            }
            Terminator::Return(_) | Terminator::TailCall { .. } => {
                has_unknown_return = true;
            }
            _ => {}
        }

        let succs = term.successors();
        for s in succs {
            if s >= n {
                continue;
            }
            match &mut in_states[s] {
                None => {
                    in_states[s] = Some(st.clone());
                    work.push_back(s);
                }
                Some(existing) => {
                    let old_len = existing.len();
                    existing.retain(|k, v| st.get(k) == Some(v));
                    if existing.len() != old_len {
                        work.push_back(s);
                    }
                }
            }
        }
    }

    if has_unknown_return || return_maps.is_empty() {
        return ProtoReturnSummary::default();
    }
    let mut agreed = return_maps[0].clone();
    for rm in &return_maps[1..] {
        agreed.retain(|slot, expr| rm.get(slot) == Some(expr));
    }
    ProtoReturnSummary { slots: agreed }
}

fn step_const_prop(
    op: &IrOp,
    state: &mut RegState,
    keys: &mut [Option<u32>; 2],
    proto_summaries: &HashMap<ProtoId, ProtoReturnSummary>,
    cur_upvals: Option<&HashMap<u32, UpvalKnown>>,
    observed_captures: &mut CaptureObs,
) {
    apply_op_to_state_inner(op, state, keys, proto_summaries, cur_upvals, observed_captures);
    let is_new_closure = matches!(op, IrOp::NewClosure { .. });
    for wr in crate::opt::op_written_regs(op) {
        *state.write_counts.entry(wr).or_insert(0) += 1;
        if !is_new_closure {
            if let Some(targets) = state.captured_open.get(&wr) {
                let known = state
                    .consts
                    .get(&wr)
                    .map(|&v| UpvalKnown::Int(v))
                    .or_else(|| state.proto_ref.get(&wr).map(|&p| UpvalKnown::Proto(p)));
                for &(cpid, s1) in targets {
                    let ent = observed_captures
                        .post_writes
                        .entry((cpid, s1))
                        .or_insert((wr, 0, known));
                    if ent.0 == wr {
                        ent.1 += 1;
                        ent.2 = known;
                    }
                }
            }
        }
    }
}

fn apply_op_to_state_inner(
    op: &IrOp,
    state: &mut RegState,
    keys: &mut [Option<u32>; 2],
    proto_summaries: &HashMap<ProtoId, ProtoReturnSummary>,
    cur_upvals: Option<&HashMap<u32, UpvalKnown>>,
    observed_captures: &mut CaptureObs,
) {
    match op {
        IrOp::Move { dst, src } => {
            if let Some(v) = resolve_i64(src, &state.consts, keys) {
                state.set_const(*dst, v);
            } else if let Some(f) = resolve_f64(src, state, keys) {
                state.set_float(*dst, f);
            } else if let Some(bs) = resolve_bytes(src, state) {
                state.set_str(*dst, bs);
            } else if let Some(kf) = resolve_known_fn(src, state) {
                state.set_fn(*dst, kf);
            } else if let IrVal::Reg(s) = src {
                if *s != *dst {
                    let tid = state.table_id.get(s).copied();
                    let oid = state.obj_id.get(s).copied();
                    let tr = state.truthy.get(s).copied();
                    let pr = state.proto_ref.get(s).copied();
                    state.invalidate(*dst);
                    if let Some(t) = tid {
                        state.table_id.insert(*dst, t);
                    }
                    if let Some(o) = oid {
                        state.obj_id.insert(*dst, o);
                    }
                    if let Some(b) = tr {
                        state.truthy.insert(*dst, b);
                    }
                    if let Some(pid) = pr {
                        state.proto_ref.insert(*dst, pid);
                    }
                    state.alias.insert(*dst, *s);
                }
            } else if let Some(b) = eval_val_truthy(src, state, keys) {
                state.set_truthy(*dst, b);
            } else {
                state.invalidate(*dst);
            }
        }
        IrOp::LoadGlobal { dst, key } => {
            if let IrVal::Const(ConstVal::Str(bs)) = key {
                match bs.as_slice() {
                    b"utf8" => {
                        state.set_fn(*dst, KnownFn::Utf8Lib);
                        return;
                    }
                    b"string" => {
                        state.set_fn(*dst, KnownFn::StringLib);
                        return;
                    }
                    b"table" => {
                        state.set_fn(*dst, KnownFn::TableLib);
                        return;
                    }
                    b"Instance" => {
                        state.set_fn(*dst, KnownFn::InstanceLib);
                        return;
                    }
                    b"UDim2" => {
                        state.set_fn(*dst, KnownFn::UDim2Lib);
                        return;
                    }
                    b"Path2DControlPoint" => {
                        state.set_fn(*dst, KnownFn::Path2DCPLib);
                        return;
                    }
                    _ => {}
                }
            }
            state.invalidate(*dst);
        }
        IrOp::NewTable { dst } => {
            state.alloc_table(*dst);
        }
        IrOp::SetTable { tbl, key, val } => {
            if let IrVal::Reg(tr) = tbl {
                // Handle `frame.Size = udim2` and `path2d.Parent = frame`!
                if let (Some(&oid), IrVal::Const(ConstVal::Str(prop))) =
                    (state.obj_id.get(tr), key)
                {
                    if prop == b"Size" {
                        if let Some((_, RegObj::UDim2(_, xo, _, yo))) = resolve_obj(val, state) {
                            let (w, h) = (*xo, *yo);
                            if let Some(RegObj::Frame { w: fw, h: fh }) = state.obj_store.get_mut(&oid)
                            {
                                *fw = w;
                                *fh = h;
                            }
                        }
                    } else if prop == b"Parent" {
                        if let IrVal::Reg(pr) = val {
                            if let Some(&poid) = state.obj_id.get(pr) {
                                if let Some(RegObj::Path2D { parent_oid, .. }) =
                                    state.obj_store.get_mut(&oid)
                                {
                                    *parent_oid = Some(poid);
                                }
                            }
                        }
                    }
                }
                if let Some(&tid) = state.table_id.get(tr) {
                    if let Some(k) = resolve_i64(key, &state.consts, keys) {
                        // Track sequential array length `#t` even when inserted values are closures/tables!
                        if let Some(cur_len) = state.table_lens.get_mut(&tid) {
                            if matches!(val, IrVal::Const(ConstVal::Nil)) {
                                if k >= 1 && (k as usize) <= *cur_len {
                                    *cur_len = (k - 1) as usize;
                                }
                            } else if k == (*cur_len as i64) + 1 {
                                *cur_len = k as usize;
                            }
                        }
                        let elem = if let Some(v) = resolve_i64(val, &state.consts, keys) {
                            Some(TableElem::Int(v))
                        } else if let IrVal::Const(ConstVal::ProtoRef(pid)) = val {
                            Some(TableElem::Proto(*pid))
                        } else if let IrVal::Reg(vr) = val {
                            if let Some(&pid) = state.proto_ref.get(vr) {
                                Some(TableElem::Proto(pid))
                            } else {
                                state.obj_id.get(vr).copied().map(TableElem::Obj)
                            }
                        } else {
                            None
                        };
                        if let Some(el) = elem {
                            if let Some(map) = state.table_store.get_mut(&tid) {
                                // Only track initial writes to a slot; overwriting an already-populated
                                // slot signals runtime mutation (e.g., loop counter update) -> invalidate!
                                if map.contains_key(&k) {
                                    map.remove(&k);
                                } else if map.len() < 4096 {
                                    map.insert(k, el);
                                }
                            }
                        } else if let Some(map) = state.table_store.get_mut(&tid) {
                            map.remove(&k);
                        }
                    } else if let IrVal::Const(ConstVal::Str(ks)) = key {
                        state.table_lens.remove(&tid);
                        if ks.len() <= 128 {
                            let elem = if let Some(v) = resolve_i64(val, &state.consts, keys) {
                                Some(TableElem::Int(v))
                            } else if let IrVal::Const(ConstVal::ProtoRef(pid)) = val {
                                Some(TableElem::Proto(*pid))
                            } else if let IrVal::Reg(vr) = val {
                                state.proto_ref.get(vr).copied().map(TableElem::Proto)
                            } else {
                                None
                            };
                            let smap = state.table_str_store.entry(tid).or_default();
                            if let Some(el) = elem {
                                if smap.contains_key(ks) {
                                    smap.remove(ks);
                                } else if smap.len() < 256 {
                                    smap.insert(ks.clone(), el);
                                }
                            } else {
                                smap.remove(ks);
                            }
                        }
                    } else {
                        state.table_lens.remove(&tid);
                    }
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
            if let Some(&dst_tid) = state.table_id.get(tbl_reg) {
                let c = (*count).min(256);
                let mut writes: Vec<(i64, TableElem)> = Vec::new();
                for k in 0..c {
                    let sr = start_reg.saturating_add(k);
                    if let Some(&v) = state.consts.get(&sr) {
                        writes.push(((*offset + k + 1) as i64, TableElem::Int(v)));
                    } else if let Some(&oid) = state.obj_id.get(&sr) {
                        writes.push(((*offset + k + 1) as i64, TableElem::Obj(oid)));
                    }
                }
                if let Some(vr) = vararg_reg {
                    if let Some(&src_tid) = state.table_id.get(vr) {
                        let slen = state.table_lens.get(&src_tid).copied().unwrap_or(0);
                        if let Some(src_map) = state.table_store.get(&src_tid) {
                            for idx in 1..=(slen as i64) {
                                if let Some(&v) = src_map.get(&idx) {
                                    writes.push(((*offset + c) as i64 + idx, v));
                                }
                            }
                        }
                    }
                }
                if let Some(dst_map) = state.table_store.get_mut(&dst_tid) {
                    for (k, v) in writes {
                        if dst_map.len() < 4096 {
                            dst_map.insert(k, v);
                        }
                    }
                }
            }
        }
        IrOp::GetTable { dst, tbl, key } => {
            if let IrVal::Const(ConstVal::Str(bs)) = key {
                match (resolve_known_fn(tbl, state), bs.as_slice()) {
                    (Some(KnownFn::Utf8Lib), b"nfdnormalize") => {
                        state.set_fn(*dst, KnownFn::Utf8Nfd);
                        return;
                    }
                    (Some(KnownFn::Utf8Lib), b"nfcnormalize") => {
                        state.set_fn(*dst, KnownFn::Utf8Nfc);
                        return;
                    }
                    (Some(KnownFn::StringLib), b"byte") => {
                        state.set_fn(*dst, KnownFn::StringByte);
                        return;
                    }
                    (Some(KnownFn::TableLib), b"create") => {
                        state.set_fn(*dst, KnownFn::TableCreate);
                        return;
                    }
                    (Some(KnownFn::TableLib), b"move") => {
                        state.set_fn(*dst, KnownFn::TableMove);
                        return;
                    }
                    (Some(KnownFn::TableLib), b"pack") => {
                        state.set_fn(*dst, KnownFn::TablePack);
                        return;
                    }
                    (Some(KnownFn::InstanceLib), b"new") => {
                        state.set_fn(*dst, KnownFn::InstanceNew);
                        return;
                    }
                    (Some(KnownFn::UDim2Lib), b"new") => {
                        state.set_fn(*dst, KnownFn::UDim2New);
                        return;
                    }
                    (Some(KnownFn::Path2DCPLib), b"new") => {
                        state.set_fn(*dst, KnownFn::Path2DCPNew);
                        return;
                    }
                    _ => {}
                }
            }
            if let IrVal::Reg(tr) = tbl {
                if let Some(&tid) = state.table_id.get(tr) {
                    if let Some(k) = resolve_i64(key, &state.consts, keys) {
                        if let Some(&el) = state.table_store.get(&tid).and_then(|m| m.get(&k)) {
                            match el {
                                TableElem::Int(v) => state.set_const(*dst, v),
                                TableElem::Obj(oid) => {
                                    state.invalidate(*dst);
                                    state.obj_id.insert(*dst, oid);
                                    state.truthy.insert(*dst, true);
                                }
                                TableElem::Proto(pid) => {
                                    state.invalidate(*dst);
                                    state.proto_ref.insert(*dst, pid);
                                    state.truthy.insert(*dst, true);
                                }
                            }
                            return;
                        }
                    } else if let IrVal::Const(ConstVal::Str(ks)) = key {
                        if let Some(&el) = state.table_str_store.get(&tid).and_then(|m| m.get(ks)) {
                            match el {
                                TableElem::Int(v) => state.set_const(*dst, v),
                                TableElem::Proto(pid) => {
                                    state.invalidate(*dst);
                                    state.proto_ref.insert(*dst, pid);
                                    state.truthy.insert(*dst, true);
                                }
                                TableElem::Obj(oid) => {
                                    state.invalidate(*dst);
                                    state.obj_id.insert(*dst, oid);
                                    state.truthy.insert(*dst, true);
                                }
                            }
                            return;
                        }
                    }
                }
            }
            state.invalidate(*dst);
        }
        IrOp::GetKey { dst, key_idx } => {
            if let Some(k) = keys[*key_idx as usize] {
                state.set_const(*dst, k as i64);
            } else {
                state.invalidate(*dst);
            }
        }
        IrOp::SetKey { key_idx, val } => {
            if let Some(v) = resolve_i64(val, &state.consts, keys) {
                keys[*key_idx as usize] = Some(v as u32);
            } else {
                // Never retain a stale old key when a new key value is unknown!
                keys[*key_idx as usize] = None;
            }
        }
        IrOp::BinOp { dst, op, lhs, rhs } => {
            if let (Some(a), Some(b)) = (
                resolve_i64(lhs, &state.consts, keys),
                resolve_i64(rhs, &state.consts, keys),
            ) {
                if op.is_cmp() {
                    let cmp_res = match op {
                        IrBinOp::Eq => a == b,
                        IrBinOp::Ne => a != b,
                        IrBinOp::Lt => a < b,
                        IrBinOp::Le => a <= b,
                        IrBinOp::Gt => a > b,
                        IrBinOp::Ge => a >= b,
                        _ => unreachable!(),
                    };
                    state.set_truthy(*dst, cmp_res);
                    return;
                }
                if let Some(res) = eval_binop_i64(*op, a, b) {
                    state.set_const(*dst, res);
                    return;
                }
            }
            // Float arithmetic fallback (handles `v32 % 1`, `v32 - v4`, `v32 + ...` for Path2D:GetLength()!)
            if let (Some(fa), Some(fb)) = (
                resolve_f64(lhs, state, keys),
                resolve_f64(rhs, state, keys),
            ) {
                let fres = match op {
                    IrBinOp::Add => Some(fa + fb),
                    IrBinOp::Sub => Some(fa - fb),
                    IrBinOp::Mul => Some(fa * fb),
                    IrBinOp::Div if fb != 0.0 => Some(fa / fb),
                    IrBinOp::FloorDiv if fb != 0.0 => Some((fa / fb).floor()),
                    IrBinOp::Mod if fb != 0.0 => Some(fa - (fa / fb).floor() * fb),
                    _ => None,
                };
                if let Some(r) = fres {
                    state.set_float(*dst, r);
                    return;
                }
            }
            state.invalidate(*dst);
        }
        IrOp::UnOp { dst, op, val } => {
            if *op == IrUnOp::Not {
                let truth = eval_val_truthy(val, state, keys);
                let src_reg = match val {
                    IrVal::Reg(s) if *s != *dst => Some(*s),
                    _ => None,
                };
                state.invalidate(*dst);
                if let Some(t) = truth {
                    state.truthy.insert(*dst, !t);
                }
                if let Some(s) = src_reg {
                    state.negated.insert(*dst, s);
                }
                return;
            }
            if let Some(a) = resolve_i64(val, &state.consts, keys) {
                let res = match op {
                    IrUnOp::Neg => Some(-a),
                    IrUnOp::BitNot => Some((!(a as u32)) as i64),
                    IrUnOp::ToU32 => Some((a as u32) as i64),
                    _ => None,
                };
                if let Some(r) = res {
                    state.set_const(*dst, r);
                    return;
                }
            }
            if *op == IrUnOp::Len {
                if let Some(bs) = resolve_bytes(val, state) {
                    state.set_const(*dst, bs.len() as i64);
                    return;
                }
                if let IrVal::Reg(tr) = val {
                    if let Some(&tid) = state.table_id.get(tr) {
                        if let Some(&len) = state.table_lens.get(&tid) {
                            state.set_const(*dst, len as i64);
                            return;
                        }
                    }
                }
            }
            state.invalidate(*dst);
        }
        IrOp::BuiltinCall { dst, builtin, args } => {
            if *builtin == BuiltinId::TableCreate {
                if let Some(d) = dst {
                    // Never track Luraph's 5-slot numeric-for loop state table (`table.create(5)`)
                    // in `table_store`, or iteration-0 constant folding would fold away the loop exit!
                    let sz = args.first().and_then(|a| resolve_i64(a, &state.consts, keys));
                    if sz == Some(5) {
                        state.invalidate(*d);
                    } else {
                        state.alloc_table(*d);
                    }
                }
                return;
            }
            if *builtin == BuiltinId::TableMove && args.len() == 5 {
                if let (IrVal::Reg(sr), IrVal::Reg(dr)) = (&args[0], &args[4]) {
                    if let (Some(&stid), Some(&dtid)) =
                        (state.table_id.get(sr), state.table_id.get(dr))
                    {
                        let a = resolve_i64(&args[1], &state.consts, keys).unwrap_or(1);
                        let b = resolve_i64(&args[2], &state.consts, keys)
                            .unwrap_or_else(|| state.table_lens.get(&stid).copied().unwrap_or(0) as i64);
                        let t = resolve_i64(&args[3], &state.consts, keys).unwrap_or(1);
                        let mut copies = Vec::new();
                        if let Some(smap) = state.table_store.get(&stid) {
                            for idx in a..=b.min(a.saturating_add(4096)) {
                                if let Some(&v) = smap.get(&idx) {
                                    copies.push((t + (idx - a), v));
                                }
                            }
                        }
                        if let Some(dmap) = state.table_store.get_mut(&dtid) {
                            for (k, v) in copies {
                                if dmap.len() < 4096 {
                                    dmap.insert(k, v);
                                }
                            }
                        }
                    }
                }
                return;
            }
            if let Some(d) = dst {
                let folded = match (builtin, args.as_slice()) {
                    (BuiltinId::Bit32Byteswap, [a]) => {
                        resolve_i64(a, &state.consts, keys).map(|v| (v as u32).swap_bytes() as i64)
                    }
                    (BuiltinId::Bit32Extract, [a, f]) => {
                        match (
                            resolve_i64(a, &state.consts, keys),
                            resolve_i64(f, &state.consts, keys),
                        ) {
                            (Some(n), Some(field)) if (0..32).contains(&field) => {
                                Some((((n as u32) >> (field as u32)) & 1) as i64)
                            }
                            _ => None,
                        }
                    }
                    (BuiltinId::Bit32Extract, [a, f, w]) => {
                        match (
                            resolve_i64(a, &state.consts, keys),
                            resolve_i64(f, &state.consts, keys),
                            resolve_i64(w, &state.consts, keys),
                        ) {
                            (Some(n), Some(field), Some(width))
                                if field >= 0 && width >= 1 && field + width <= 32 =>
                            {
                                let mask = if width == 32 {
                                    u32::MAX
                                } else {
                                    (1u32 << (width as u32)) - 1
                                };
                                Some((((n as u32) >> (field as u32)) & mask) as i64)
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(v) = folded {
                    state.set_const(*d, v);
                } else {
                    state.invalidate(*d);
                }
            }
        }
        IrOp::MethodPrep {
            dst_base,
            obj,
            method,
        } => {
            let obj_bytes = resolve_bytes(obj, state);
            let obj_oid = if let IrVal::Reg(r) = obj {
                state.obj_id.get(r).copied()
            } else {
                None
            };
            let mbytes = match method {
                IrVal::Const(ConstVal::Str(m)) => Some(m.as_slice()),
                _ => None,
            };
            state.invalidate(*dst_base);
            state.invalidate(dst_base.saturating_add(1));
            if let Some(oid) = obj_oid {
                state.obj_id.insert(dst_base.saturating_add(1), oid);
                state.truthy.insert(dst_base.saturating_add(1), true);
            }
            match mbytes {
                Some(b"byte") => {
                    state.set_fn(*dst_base, KnownFn::StringByte);
                    if let Some(bs) = obj_bytes {
                        state.set_str(dst_base.saturating_add(1), bs);
                    }
                }
                Some(b"SetControlPoints") => {
                    state.set_fn(*dst_base, KnownFn::Path2DSetCP);
                }
                Some(b"GetLength") => {
                    state.set_fn(*dst_base, KnownFn::Path2DGetLen);
                }
                _ => {}
            }
        }
        IrOp::Call { func, args, rets } => {
            let kf = resolve_known_fn(func, state);
            if let Some(KnownFn::InstanceNew) = kf {
                if let Some(a0) = resolve_call_arg_val(args, 0) {
                    if let Some(cls) = resolve_bytes(&a0, state) {
                        if let CallRets::Single(d) = rets {
                            match cls.as_slice() {
                                b"Frame" => {
                                    state.alloc_obj(*d, RegObj::Frame { w: 0.0, h: 0.0 });
                                    return;
                                }
                                b"Path2D" => {
                                    state.alloc_obj(
                                        *d,
                                        RegObj::Path2D {
                                            parent_oid: None,
                                            cps: Vec::new(),
                                        },
                                    );
                                    return;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            if let Some(KnownFn::UDim2New) = kf {
                let xs = resolve_call_arg_val(args, 0)
                    .and_then(|v| resolve_f64(&v, state, keys))
                    .unwrap_or(0.0);
                let xo = resolve_call_arg_val(args, 1)
                    .and_then(|v| resolve_f64(&v, state, keys))
                    .unwrap_or(0.0);
                let ys = resolve_call_arg_val(args, 2)
                    .and_then(|v| resolve_f64(&v, state, keys))
                    .unwrap_or(0.0);
                let yo = resolve_call_arg_val(args, 3)
                    .and_then(|v| resolve_f64(&v, state, keys))
                    .unwrap_or(0.0);
                match rets {
                    CallRets::Single(d) => {
                        state.alloc_obj(*d, RegObj::UDim2(xs, xo, ys, yo));
                        return;
                    }
                    CallRets::Pack(d) => {
                        let oid = state.next_tid;
                        state.next_tid = state.next_tid.wrapping_add(1);
                        if state.obj_store.len() < 128 {
                            state.obj_store.insert(oid, RegObj::UDim2(xs, xo, ys, yo));
                        }
                        let tid = state.alloc_table(*d);
                        if let Some(map) = state.table_store.get_mut(&tid) {
                            map.insert(1, TableElem::Obj(oid));
                        }
                        state.table_lens.insert(tid, 1);
                        return;
                    }
                    _ => {}
                }
            }
            if let Some(KnownFn::Path2DCPNew) = kf {
                let get_u2 = |idx: usize| -> Option<(f64, f64, f64, f64)> {
                    let oid = resolve_call_arg_obj(args, idx, state)?;
                    match state.obj_store.get(&oid)? {
                        RegObj::UDim2(a, b, c, d) => Some((*a, *b, *c, *d)),
                        _ => None,
                    }
                };
                if let (Some(pos), Some(lt), Some(rt)) = (get_u2(0), get_u2(1), get_u2(2)) {
                    let obj = RegObj::Path2DCP { pos, lt, rt };
                    match rets {
                        CallRets::Single(d) => {
                            state.alloc_obj(*d, obj);
                            return;
                        }
                        CallRets::Pack(d) => {
                            let oid = state.next_tid;
                            state.next_tid = state.next_tid.wrapping_add(1);
                            if state.obj_store.len() < 128 {
                                state.obj_store.insert(oid, obj);
                            }
                            let tid = state.alloc_table(*d);
                            if let Some(map) = state.table_store.get_mut(&tid) {
                                map.insert(1, TableElem::Obj(oid));
                            }
                            state.table_lens.insert(tid, 1);
                            return;
                        }
                        _ => {}
                    }
                }
            }
            if let Some(KnownFn::Path2DSetCP) = kf {
                if let (Some(IrVal::Reg(self_r)), Some(IrVal::Reg(tbl_r))) =
                    (resolve_call_arg_val(args, 0), resolve_call_arg_val(args, 1))
                {
                    if let (Some(&p_oid), Some(&tid)) =
                        (state.obj_id.get(&self_r), state.table_id.get(&tbl_r))
                    {
                        let mut cps = Vec::new();
                        if let Some(tmap) = state.table_store.get(&tid) {
                            for idx in 1..=64i64 {
                                let Some(TableElem::Obj(cp_oid)) = tmap.get(&idx) else {
                                    break;
                                };
                                if let Some(RegObj::Path2DCP { pos, lt, rt }) =
                                    state.obj_store.get(cp_oid)
                                {
                                    cps.push((*pos, *lt, *rt));
                                }
                            }
                        }
                        if let Some(RegObj::Path2D { cps: dst_cps, .. }) =
                            state.obj_store.get_mut(&p_oid)
                        {
                            *dst_cps = cps;
                        }
                    }
                }
                return;
            }
            if let Some(KnownFn::Path2DGetLen) = kf {
                if let Some(IrVal::Reg(self_r)) = resolve_call_arg_val(args, 0) {
                    if let Some(&p_oid) = state.obj_id.get(&self_r) {
                        if let Some(RegObj::Path2D { parent_oid, cps }) =
                            state.obj_store.get(&p_oid)
                        {
                            let (w, h) = parent_oid
                                .and_then(|po| state.obj_store.get(&po))
                                .map(|o| match o {
                                    RegObj::Frame { w, h } => (*w, *h),
                                    _ => (0.0, 0.0),
                                })
                                .unwrap_or((0.0, 0.0));
                            let len = eval_path2d_length(w, h, cps);
                            if let CallRets::Single(d) = rets {
                                state.set_float(*d, len);
                                return;
                            }
                        }
                    }
                }
            }
            if let Some(KnownFn::TableCreate) = kf {
                if let CallRets::Single(d) = rets {
                    let sz = resolve_call_arg_val(args, 0)
                        .and_then(|a| resolve_i64(&a, &state.consts, keys));
                    if sz == Some(5) {
                        state.invalidate(*d);
                    } else {
                        state.alloc_table(*d);
                    }
                    return;
                }
            }
            if let Some(KnownFn::TableMove) = kf {
                if let (Some(IrVal::Reg(sr)), Some(IrVal::Reg(dr))) =
                    (resolve_call_arg_val(args, 0), resolve_call_arg_val(args, 4))
                {
                    if let (Some(&stid), Some(&dtid)) =
                        (state.table_id.get(&sr), state.table_id.get(&dr))
                    {
                        let a = resolve_call_arg_val(args, 1)
                            .and_then(|v| resolve_i64(&v, &state.consts, keys))
                            .unwrap_or(1);
                        let b = resolve_call_arg_val(args, 2)
                            .and_then(|v| resolve_i64(&v, &state.consts, keys))
                            .unwrap_or_else(|| {
                                state.table_lens.get(&stid).copied().unwrap_or(0) as i64
                            });
                        let t = resolve_call_arg_val(args, 3)
                            .and_then(|v| resolve_i64(&v, &state.consts, keys))
                            .unwrap_or(1);
                        let mut copies = Vec::new();
                        if let Some(smap) = state.table_store.get(&stid) {
                            for idx in a..=b.min(a.saturating_add(4096)) {
                                if let Some(&v) = smap.get(&idx) {
                                    copies.push((t + (idx - a), v));
                                }
                            }
                        }
                        if let Some(dmap) = state.table_store.get_mut(&dtid) {
                            for (k, v) in copies {
                                if dmap.len() < 4096 {
                                    dmap.insert(k, v);
                                }
                            }
                        }
                    }
                }
                if let CallRets::Single(d) = rets {
                    if let Some(IrVal::Reg(dr)) = resolve_call_arg_val(args, 4) {
                        if let Some(&dtid) = state.table_id.get(&dr) {
                            state.invalidate(*d);
                            state.table_id.insert(*d, dtid);
                            return;
                        }
                    }
                    state.invalidate(*d);
                }
                return;
            }
            if let Some(KnownFn::Utf8Nfd | KnownFn::Utf8Nfc) = kf {
                if let Some(a0) = resolve_call_arg_val(args, 0) {
                    if let Some(raw_bs) = resolve_bytes(&a0, state) {
                        let norm = if kf == Some(KnownFn::Utf8Nfd) {
                            nfd_normalize(&raw_bs)
                        } else {
                            nfc_normalize(&raw_bs)
                        };
                        if let Some(res_bs) = norm {
                            match rets {
                                CallRets::Single(d) => {
                                    state.set_str(*d, res_bs);
                                    return;
                                }
                                CallRets::Range { base, count } if *count >= 1 => {
                                    let c = (*count).min(256);
                                    for r in *base..base.saturating_add(c) {
                                        state.invalidate(r);
                                    }
                                    state.set_str(*base, res_bs);
                                    return;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            if let Some(KnownFn::StringByte) = kf {
                if let Some(a0) = resolve_call_arg_val(args, 0) {
                    if let Some(bs) = resolve_bytes(&a0, state) {
                        let i_opt = resolve_call_arg_val(args, 1)
                            .and_then(|v| resolve_i64(&v, &state.consts, keys));
                        let j_opt = resolve_call_arg_val(args, 2)
                            .and_then(|v| resolve_i64(&v, &state.consts, keys));
                        let vals = eval_lua_string_byte(&bs, i_opt, j_opt);
                        match rets {
                            CallRets::Pack(d) => {
                                let tid = state.alloc_table(*d);
                                let n = vals.len();
                                if let Some(map) = state.table_store.get_mut(&tid) {
                                    for (idx, v) in vals.into_iter().enumerate() {
                                        map.insert((idx + 1) as i64, TableElem::Int(v));
                                    }
                                }
                                state.table_lens.insert(tid, n);
                                return;
                            }
                            CallRets::Single(d) => {
                                if let Some(&v0) = vals.first() {
                                    state.set_const(*d, v0);
                                } else {
                                    state.invalidate(*d);
                                }
                                return;
                            }
                            CallRets::Multi(ds) => {
                                for (idx, &d) in ds.iter().enumerate() {
                                    if let Some(&v) = vals.get(idx) {
                                        state.set_const(d, v);
                                    } else {
                                        state.invalidate(d);
                                    }
                                }
                                return;
                            }
                            CallRets::Range { base, count } => {
                                let c = (*count).min(256);
                                for idx in 0..c {
                                    let d = base.saturating_add(idx);
                                    if let Some(&v) = vals.get(idx as usize) {
                                        state.set_const(d, v);
                                    } else {
                                        state.invalidate(d);
                                    }
                                }
                                return;
                            }
                            CallRets::None => return,
                        }
                    }
                }
            }
            // Interprocedural VM key-weaving summary evaluation (e.g. `fn_46("CoreGui", k)` -> `k ^ C`)
            let callee_pid = match func {
                IrVal::Const(ConstVal::ProtoRef(pid)) => Some(*pid),
                IrVal::Reg(r) => state.proto_ref.get(r).copied(),
                _ => None,
            };
            if let Some(cpid) = callee_pid {
                if let Some(summary) = proto_summaries.get(&cpid) {
                    let mut arg_vals: Vec<Option<i64>> = Vec::with_capacity(8);
                    for aidx in 0..8 {
                        let v = resolve_call_arg_val(args, aidx)
                            .and_then(|av| resolve_i64(&av, &state.consts, keys));
                        arg_vals.push(v);
                    }
                    let mut resolved_rets: HashMap<usize, i64> = HashMap::new();
                    for (&slot, expr) in &summary.slots {
                        if let Some(val) = expr.eval(&arg_vals) {
                            resolved_rets.insert(slot, val);
                        }
                    }
                    match rets {
                        CallRets::None => {}
                        CallRets::Single(r) => {
                            if let Some(&v) = resolved_rets.get(&0) {
                                state.set_const(*r, v);
                            } else {
                                state.invalidate(*r);
                            }
                        }
                        CallRets::Multi(rs) => {
                            for (slot, &r) in rs.iter().enumerate() {
                                if let Some(&v) = resolved_rets.get(&slot) {
                                    state.set_const(r, v);
                                } else {
                                    state.invalidate(r);
                                }
                            }
                        }
                        CallRets::Range { base, count } => {
                            let c = (*count).min(256);
                            for slot in 0..(c as usize) {
                                let r = base.saturating_add(slot as u32);
                                if let Some(&v) = resolved_rets.get(&slot) {
                                    state.set_const(r, v);
                                } else {
                                    state.invalidate(r);
                                }
                            }
                        }
                        CallRets::Pack(r) => {
                            if !resolved_rets.is_empty() {
                                let tid = state.alloc_table(*r);
                                if let Some(map) = state.table_store.get_mut(&tid) {
                                    for (&slot, &v) in &resolved_rets {
                                        map.insert((slot + 1) as i64, TableElem::Int(v));
                                    }
                                }
                                let max_slot =
                                    resolved_rets.keys().copied().max().map_or(0, |m| m + 1);
                                state.table_lens.insert(tid, max_slot);
                            } else {
                                state.invalidate(*r);
                            }
                        }
                    }
                    return;
                }
            }
            // Fallback: invalidate call return registers
            match rets {
                CallRets::None => {}
                CallRets::Single(r) | CallRets::Pack(r) => {
                    state.invalidate(*r);
                }
                CallRets::Multi(rs) => {
                    for r in rs {
                        state.invalidate(*r);
                    }
                }
                CallRets::Range { base, count } => {
                    let c = (*count).min(256);
                    for r in *base..base.saturating_add(c) {
                        state.invalidate(r);
                    }
                }
            }
        }
        IrOp::PackRange {
            dst,
            start_reg,
            end_reg,
        } => {
            let tid = state.alloc_table(*dst);
            if start_reg <= end_reg {
                let cap_end = (*end_reg).min(start_reg.saturating_add(256));
                let mut entries = Vec::new();
                for r in *start_reg..=cap_end {
                    if let Some(&v) = state.consts.get(&r) {
                        entries.push(((r - start_reg + 1) as i64, TableElem::Int(v)));
                    } else if let Some(&oid) = state.obj_id.get(&r) {
                        entries.push(((r - start_reg + 1) as i64, TableElem::Obj(oid)));
                    }
                }
                let n = (cap_end - start_reg + 1) as usize;
                if let Some(map) = state.table_store.get_mut(&tid) {
                    for (k, v) in entries {
                        map.insert(k, v);
                    }
                }
                state.table_lens.insert(tid, n);
            }
        }
        IrOp::NewClosure {
            dst,
            proto_id,
            upvals,
        } => {
            for (slot_idx, uv) in upvals.iter().enumerate() {
                let s1 = (slot_idx as u32) + 1;
                match uv {
                    UpvalCaptureSpec::CopyReg(r) => {
                        let known = state
                            .consts
                            .get(r)
                            .map(|&v| UpvalKnown::Int(v))
                            .or_else(|| state.proto_ref.get(r).map(|&p| UpvalKnown::Proto(p)));
                        observed_captures.immediate.push((*proto_id, s1, known, None));
                    }
                    UpvalCaptureSpec::OpenReg(r) => {
                        let known = state
                            .consts
                            .get(r)
                            .map(|&v| UpvalKnown::Int(v))
                            .or_else(|| state.proto_ref.get(r).map(|&p| UpvalKnown::Proto(p)));
                        let pre_w = state.write_counts.get(r).copied().unwrap_or(0);
                        observed_captures
                            .immediate
                            .push((*proto_id, s1, known, Some((*r, pre_w))));
                        let list = state.captured_open.entry(*r).or_default();
                        if !list.contains(&(*proto_id, s1)) {
                            list.push((*proto_id, s1));
                        }
                    }
                    UpvalCaptureSpec::ParentUpval(pu) => {
                        let known = cur_upvals.and_then(|m| m.get(pu).copied());
                        observed_captures.immediate.push((*proto_id, s1, known, None));
                    }
                    UpvalCaptureSpec::VarargRange { .. } => {}
                }
            }
            state.invalidate(*dst);
            state.proto_ref.insert(*dst, *proto_id);
            state.truthy.insert(*dst, true);
        }
        IrOp::CloseUpvals { regs } => {
            for r in regs {
                if let Some(targets) = state.captured_open.remove(r) {
                    let known = state
                        .consts
                        .get(r)
                        .map(|&v| UpvalKnown::Int(v))
                        .or_else(|| state.proto_ref.get(r).map(|&p| UpvalKnown::Proto(p)));
                    for (cpid, s1) in targets {
                        observed_captures.record_explicit_closed(cpid, s1, known);
                    }
                }
            }
        }
        IrOp::GetUpval { dst, idx, .. } => {
            if let Some(&known) = cur_upvals.and_then(|m| m.get(idx)) {
                match known {
                    UpvalKnown::Int(v) => state.set_const(*dst, v),
                    UpvalKnown::Proto(pid) => {
                        state.invalidate(*dst);
                        state.proto_ref.insert(*dst, pid);
                        state.truthy.insert(*dst, true);
                    }
                }
            } else {
                state.invalidate(*dst);
            }
        }
        IrOp::PackSlice { dst, .. } | IrOp::GetUpvalTable { dst, .. } => {
            state.invalidate(*dst);
        }
        IrOp::VarargLoad { base_reg, count, pack_rest } => {
            let c = (*count).min(256);
            for r in *base_reg..base_reg.saturating_add(c + u32::from(*pack_rest)) {
                state.invalidate(r);
            }
        }
        IrOp::ClearRegs { start, end } => {
            if start <= end {
                let cap_end = (*end).min(start.saturating_add(256));
                for r in *start..=cap_end {
                    state.invalidate(r);
                }
            }
        }
        _ => {}
    }
}

fn refine_branch_cond(state: &mut RegState, cond: &IrCond, taken: bool) {
    match cond {
        IrCond::Truthy(IrVal::Reg(r)) => state.refine_truthy(*r, taken),
        IrCond::Falsy(IrVal::Reg(r)) => state.refine_truthy(*r, !taken),
        IrCond::Cmp {
            op: IrBinOp::Eq,
            lhs: IrVal::Reg(r),
            rhs: IrVal::Const(c),
        } if taken => {
            if let Some(k) = c.as_i64() {
                state.set_const(*r, k);
            }
        }
        IrCond::Cmp {
            op: IrBinOp::Ne,
            lhs: IrVal::Reg(r),
            rhs: IrVal::Const(c),
        } if !taken => {
            if let Some(k) = c.as_i64() {
                state.set_const(*r, k);
            }
        }
        _ => {}
    }
}

fn eval_const_cond(
    cond: &IrCond,
    state: &RegState,
    keys: &[Option<u32>; 2],
) -> Option<bool> {
    match cond {
        IrCond::Truthy(v) => eval_val_truthy(v, state, keys),
        IrCond::Falsy(v) => eval_val_truthy(v, state, keys).map(|b| !b),
        IrCond::Cmp { op, lhs, rhs } => {
            let a = resolve_i64(lhs, &state.consts, keys)?;
            let b = resolve_i64(rhs, &state.consts, keys)?;
            Some(match op {
                IrBinOp::Eq => a == b,
                IrBinOp::Ne => a != b,
                IrBinOp::Lt => a < b,
                IrBinOp::Le => a <= b,
                IrBinOp::Gt => a > b,
                IrBinOp::Ge => a >= b,
                _ => return None,
            })
        }
    }
}

fn peek_reaches_jump_reg(
    disp: &crate::vm::lifter::LiftedDispatcher,
    cols: &[Vec<i64>; 4],
    start_pc: usize,
    target_reg: u32,
    max_hops: usize,
) -> bool {
    let op_col = disp.op_col as usize;
    let mut pc = start_pc;
    for _ in 0..max_hops {
        if pc == 0 || pc >= cols[op_col].len() {
            return false;
        }
        let op = cols[op_col][pc] as u32;
        match disp.get_handler(op) {
            Some(VmHandlerSemantics::Nop) => {
                pc += 1;
            }
            Some(VmHandlerSemantics::Generic {
                ops,
                term: TmplTerm::Jump(tgt_tv),
                ..
            }) if ops.is_empty() => {
                let Some(t) = eval_simple_tmpl_i64(tgt_tv, cols, pc) else {
                    return false;
                };
                pc = (t + 1).max(0) as usize;
            }
            Some(VmHandlerSemantics::Generic {
                ops,
                term: TmplTerm::JumpReg(r_tv),
                ..
            }) if ops.is_empty() => {
                let Some(r) = eval_simple_tmpl_i64(r_tv, cols, pc) else {
                    return false;
                };
                return r >= 0 && (r as u32) == target_reg;
            }
            _ => return false,
        }
    }
    false
}

fn eval_simple_tmpl_i64(tv: &TmplVal, cols: &[Vec<i64>; 4], pc: usize) -> Option<i64> {
    match tv {
        TmplVal::IntCol(c, off) => {
            let idx = (pc as i64 + *off as i64).max(0) as usize;
            cols[*c as usize].get(idx).copied()
        }
        TmplVal::Lit(c) => c.as_i64(),
        TmplVal::Add(a, b) => Some(eval_simple_tmpl_i64(a, cols, pc)? + eval_simple_tmpl_i64(b, cols, pc)?),
        TmplVal::Sub(a, b) => Some(eval_simple_tmpl_i64(a, cols, pc)? - eval_simple_tmpl_i64(b, cols, pc)?),
        _ => None,
    }
}

fn sync_int_cols_to_tables(
    cols: &[Vec<i64>; 4],
    int_col_tables: &[Option<Rc<RefCell<LuaTable>>>; 4],
    start: usize,
    end: usize,
) {
    for c in 0..4 {
        if let Some(ref tbl) = int_col_tables[c] {
            let mut tb = tbl.borrow_mut();
            let lim = end.min(cols[c].len());
            for p in start..lim {
                let _ = tb.raw_set(Val::Num(p as f64), Val::Num(cols[c][p] as f64));
            }
        }
    }
}

fn retarget_pred_edge(
    decoded: &mut HashMap<(u32, usize), DecodedSite>,
    pred: PredEdge,
    new_target: (u32, usize),
) {
    match pred {
        PredEdge::Fallthrough(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                site.term = RawEdgeTerm::Jump(new_target.0, new_target.1);
            }
        }
        PredEdge::Jump(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                site.term = RawEdgeTerm::Jump(new_target.0, new_target.1);
            }
        }
        PredEdge::CondThen(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                if let RawEdgeTerm::CondJump { then_target, .. } = &mut site.term {
                    *then_target = new_target;
                }
            }
        }
        PredEdge::CondElse(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                if let RawEdgeTerm::CondJump { else_target, .. } = &mut site.term {
                    *else_target = new_target;
                }
            }
        }
        PredEdge::ForBody(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                match &mut site.term {
                    RawEdgeTerm::ForNumStep { body_target, .. }
                    | RawEdgeTerm::ForGenStep { body_target, .. } => {
                        *body_target = new_target;
                    }
                    _ => {}
                }
            }
        }
        PredEdge::ForExit(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                match &mut site.term {
                    RawEdgeTerm::ForNumStep { exit_target, .. }
                    | RawEdgeTerm::ForGenStep { exit_target, .. } => {
                        *exit_target = new_target;
                    }
                    _ => {}
                }
            }
        }
    }
}

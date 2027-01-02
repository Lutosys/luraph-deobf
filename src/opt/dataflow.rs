use std::collections::{HashMap, HashSet};

use crate::deser::{BuiltinId, ProtoId};
use crate::fast_hash::FxHashSet;
use crate::ir::{
    BasicBlock, BlockId, CallArgs, CallRets, ConstVal, IrBinOp, IrCond, IrFunc, IrModule, IrOp,
    IrUnOp, IrVal, ReturnVals, Terminator, UpvalCaptureSpec,
};
use crate::opt::{
    collect_op_read_regs, collect_term_read_regs, for_each_op_written_reg, is_valid_luau_ident,
    op_written_regs, MAX_REG_RANGE,
};
use crate::roblox_api;

/// Full Stage-6 IR optimization pipeline:
/// 1. Strip VM scaffolding ops (`Nop`, `SetKey`, `CloseUpvals`, `ForPop`, `ClearRegs`).
/// 2. Normalize bounded `Range` call args/rets/returns into explicit register lists & remove self-moves.
/// 3. Fixed-point loop (up to 5 rounds):
///    - Fuse `MethodPrep` + optional `Move` copies + `Call` -> `IrOp::MethodCall`.
///    - Inter-block forward dataflow propagation (`Const`, `GlobalPath`, `ProtoRef`, `Reg` copies) + folding.
///    - IR-level CFF constant-condition jump threading through pure dispatch blocks.
///    - CFG cleanup (thread empty blocks, collapse identical-target `CondJump`, merge straight-line chains, prune unreachable).
///    - Flow-sensitive backward liveness dead-store elimination + dead call-return trimming + dead local-table elimination.
/// 4. Disjoint live-range web splitting via Reaching Definitions + Union-Find so reused VM registers split into clean distinct variables.
/// Compute the set of upvalue indices mutated (`SetUpval`) by each proto (transitively through
/// `ParentUpval` captures), normalized to 1-based slot indices (`1..=upvals.len()`, matching
/// Luraph's 1-based Lua upvalue table indexing). Any `OpenReg(r)` captured ONLY by protos that
/// never write to that slot is read-only from child closures, allowing `UDim2.new`, `task.spawn`,
/// `fn_K`, etc. to propagate cleanly across calls without falsely tainting adjacent slots.
pub fn collect_mutated_upvals(module: &IrModule) -> HashMap<ProtoId, HashSet<u32>> {
    let mut mutated: HashMap<ProtoId, HashSet<u32>> = HashMap::new();
    let mut child_links: Vec<(ProtoId, ProtoId, Vec<UpvalCaptureSpec>)> = Vec::new();
    let mut zero_based_protos: HashSet<ProtoId> = HashSet::new();

    // Detect if any synthetic IR proto uses 0-based upvalue indexing (real Luraph protos are 1-based).
    for f in &module.funcs {
        let mut uses_zero = false;
        for bb in &f.blocks {
            for (_, op) in &bb.ops {
                match op {
                    IrOp::GetUpval { idx: 0, .. }
                    | IrOp::SetUpval { idx: 0, .. }
                    | IrOp::GetUpvalTable { idx: 0, .. }
                    | IrOp::SetUpvalTable { idx: 0, .. } => {
                        uses_zero = true;
                    }
                    _ => {}
                }
            }
        }
        if uses_zero {
            zero_based_protos.insert(f.proto_id);
        }
    }

    for f in &module.funcs {
        let zbase = zero_based_protos.contains(&f.proto_id);
        let entry = mutated.entry(f.proto_id).or_default();
        for bb in &f.blocks {
            for (_, op) in &bb.ops {
                match op {
                    IrOp::SetUpval { idx, .. } => {
                        let norm_idx = if zbase { idx.saturating_add(1) } else { *idx };
                        entry.insert(norm_idx);
                    }
                    IrOp::NewClosure {
                        proto_id, upvals, ..
                    } => {
                        child_links.push((f.proto_id, *proto_id, upvals.clone()));
                    }
                    _ => {}
                }
            }
        }
    }

    // Transitively propagate mutations up through `ParentUpval` chains (strictly 1-based slots).
    for _ in 0..8 {
        let mut changed = false;
        for (parent_pid, child_pid, upvals) in &child_links {
            let child_mut: Vec<u32> = mutated
                .get(child_pid)
                .map(|s| s.iter().copied().collect())
                .unwrap_or_default();
            if child_mut.is_empty() {
                continue;
            }
            let parent_zbase = zero_based_protos.contains(parent_pid);
            let p_entry = mutated.entry(*parent_pid).or_default();
            for (slot_idx, spec) in upvals.iter().enumerate() {
                if let UpvalCaptureSpec::ParentUpval(p_idx) = spec {
                    let s1 = (slot_idx as u32) + 1;
                    if child_mut.contains(&s1) {
                        let norm_p = if parent_zbase {
                            p_idx.saturating_add(1)
                        } else {
                            *p_idx
                        };
                        if p_entry.insert(norm_p) {
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    mutated
}

pub fn optimize_func(func: &mut IrFunc) {
    optimize_func_with(func, None);
}

pub fn optimize_func_with(
    func: &mut IrFunc,
    mutated_upvals: Option<&HashMap<ProtoId, HashSet<u32>>>,
) {
    if func.blocks.is_empty() {
        return;
    }
    // Collect open-captured registers before any dead closure ops can be removed
    let (captured_open_read, _) = collect_captured_open_regs(func, mutated_upvals);

    // Pass 1: Strip pure VM scaffolding ops
    for bb in &mut func.blocks {
        bb.ops.retain(|(_, op)| {
            !matches!(
                op,
                IrOp::Nop
                    | IrOp::SetKey { .. }
                    | IrOp::CloseUpvals { .. }
                    | IrOp::ForPop
                    | IrOp::ClearRegs { .. }
            )
        });
    }

    // Pass 1b: Normalize duplicate For*Step back-edges BEFORE simplify_cfg can merge prep + header!
    crate::structurer::normalize_duplicate_for_steps_in_place(func);

    // Pass 2: Normalize range args/rets/returns/SetList and drop self-moves
    normalize_ir(func);
    simplify_cfg(func);
    // Very large lifted functions (e.g., flattened multi-thousand-block VM images) can
    // make whole-function fixed-point dataflow intractable; keep their normalized CFG
    // and leave codegen to structure them directly.
    if func.blocks.len() > 4_000 {
        return;
    }

    // Pass 3: Fixed-point dataflow + jump-threading + CFG + backward liveness DSE
    for _ in 0..5 {
        let mut changed = false;
        changed |= fuse_method_calls(func);
        changed |= forward_dataflow_prop(func, mutated_upvals);
        changed |= fuse_method_calls(func);
        changed |= thread_constant_branches(func, mutated_upvals);
        changed |= simplify_cfg(func);
        changed |= backward_liveness_dse(func, &captured_open_read);
        changed |= eliminate_dead_local_tables(func, &captured_open_read);
        changed |= simplify_cfg(func);
        if !changed {
            break;
        }
    }

    // Pass 4: Split disjoint live ranges onto fresh virtual registers
    if split_live_range_webs(func, &captured_open_read) {
        // One quick cleanup pass on the split webs
        fuse_method_calls(func);
        backward_liveness_dse(func, &captured_open_read);
        simplify_cfg(func);
    }
}

fn collect_closure_mut_open_regs(
    proto_id: ProtoId,
    upvals: &[UpvalCaptureSpec],
    mutated_upvals: Option<&HashMap<ProtoId, HashSet<u32>>>,
    out: &mut HashSet<u32>,
) {
    let child_mut = mutated_upvals.and_then(|m| m.get(&proto_id));
    for (slot_idx, uv) in upvals.iter().enumerate() {
        if let UpvalCaptureSpec::OpenReg(r) = uv {
            let is_mutated = match child_mut {
                None if mutated_upvals.is_none() => true,
                None => false,
                Some(set) => {
                    let s1 = (slot_idx as u32) + 1;
                    set.contains(&s1)
                }
            };
            if is_mutated {
                out.insert(*r);
            }
        }
    }
}

fn collect_captured_open_regs(
    func: &IrFunc,
    mutated_upvals: Option<&HashMap<ProtoId, HashSet<u32>>>,
) -> (HashSet<u32>, HashSet<u32>) {
    let mut read_regs = HashSet::new();
    let mut mut_regs = HashSet::new();
    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            if let IrOp::NewClosure {
                proto_id, upvals, ..
            } = op
            {
                for uv in upvals {
                    if let UpvalCaptureSpec::OpenReg(r) = uv {
                        read_regs.insert(*r);
                    }
                }
                collect_closure_mut_open_regs(*proto_id, upvals, mutated_upvals, &mut mut_regs);
            }
        }
    }
    (read_regs, mut_regs)
}

/// Flow-sensitive forward reachability of registers that have been captured as a mutated
/// `OpenReg(r)` by at least one `NewClosure` along some path from `func.entry` to block `b`.
/// A call executed before any such `NewClosure` can reach it cannot mutate `r` via open upvalues.
fn compute_active_open_mut(
    func: &IrFunc,
    mutated_upvals: Option<&HashMap<ProtoId, HashSet<u32>>>,
) -> Vec<HashSet<u32>> {
    let n = func.blocks.len();
    let mut block_gen: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    let mut any_gen = false;
    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            if let IrOp::NewClosure {
                proto_id, upvals, ..
            } = op
            {
                let before = block_gen[bb.id].len();
                collect_closure_mut_open_regs(
                    *proto_id,
                    upvals,
                    mutated_upvals,
                    &mut block_gen[bb.id],
                );
                if block_gen[bb.id].len() > before {
                    any_gen = true;
                }
            }
        }
    }
    let mut in_sets: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    if !any_gen {
        return in_sets;
    }
    let (rpo, preds) = compute_rpo_and_preds(func);
    let mut out_sets: Vec<HashSet<u32>> = vec![HashSet::new(); n];
    loop {
        let mut changed = false;
        for &b in &rpo {
            let prev_in_len = in_sets[b].len();
            for &p in &preds[b] {
                if !out_sets[p].is_empty() {
                    let p_regs: Vec<u32> = out_sets[p].iter().copied().collect();
                    in_sets[b].extend(p_regs);
                }
            }
            let prev_out_len = out_sets[b].len();
            if in_sets[b].len() > prev_in_len || prev_out_len < in_sets[b].len() + block_gen[b].len() {
                out_sets[b].extend(in_sets[b].iter().copied());
                out_sets[b].extend(block_gen[b].iter().copied());
                if out_sets[b].len() > prev_out_len {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    in_sets
}

fn func_has_dyn_reg(func: &IrFunc) -> bool {
    let mut dummy = HashSet::new();
    let mut has_dyn = false;
    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            collect_op_read_regs(op, &mut dummy, &mut has_dyn);
            if has_dyn {
                return true;
            }
        }
        collect_term_read_regs(&bb.term, &mut dummy, &mut has_dyn);
        if has_dyn {
            return true;
        }
    }
    false
}

/// Normalize bounded `Range` call args/rets/returns into explicit register lists so propagation,
/// backward liveness DSE, and web splitting operate on every individual register cleanly.
fn normalize_ir(func: &mut IrFunc) {
    const NORM_LIMIT: u32 = 64;
    for bb in &mut func.blocks {
        for (_, op) in &mut bb.ops {
            match op {
                IrOp::Call { args, rets, .. } | IrOp::MethodCall { args, rets, .. } => {
                    normalize_call_args(args, NORM_LIMIT);
                    normalize_call_rets(rets, NORM_LIMIT);
                }
                IrOp::SetList {
                    tbl_reg,
                    start_reg,
                    count,
                    offset,
                    vararg_reg,
                } if *count <= NORM_LIMIT => {
                    let elems = (*start_reg..start_reg.saturating_add(*count))
                        .map(IrVal::Reg)
                        .collect();
                    *op = IrOp::SetListFixed {
                        tbl: IrVal::Reg(*tbl_reg),
                        offset: *offset,
                        elems,
                        vararg_reg: *vararg_reg,
                    };
                }
                _ => {}
            }
        }
        bb.ops
            .retain(|(_, op)| !matches!(op, IrOp::Move { dst, src: IrVal::Reg(s) } if dst == s));

        match &mut bb.term {
            Terminator::TailCall { args, .. } => normalize_call_args(args, NORM_LIMIT),
            Terminator::Return(rv) => {
                if let ReturnVals::Range { base, end } = rv {
                    if base > end {
                        *rv = ReturnVals::Empty;
                    } else if end.saturating_sub(*base) < NORM_LIMIT {
                        let vs = (*base..=*end).map(IrVal::Reg).collect();
                        *rv = ReturnVals::Fixed(vs);
                    }
                }
            }
            _ => {}
        }
    }
}

fn normalize_call_args(args: &mut CallArgs, limit: u32) {
    match args {
        CallArgs::Range { base, count } if *count <= limit => {
            let vs = (*base..base.saturating_add(*count))
                .map(IrVal::Reg)
                .collect();
            *args = CallArgs::Fixed(vs);
        }
        CallArgs::RangeOpen {
            base,
            fixed_count,
            pack_reg,
        } if *fixed_count <= limit => {
            let fixed = (*base..base.saturating_add(*fixed_count))
                .map(IrVal::Reg)
                .collect();
            *args = CallArgs::RangeWithPack {
                fixed,
                pack_reg: *pack_reg,
            };
        }
        _ => {}
    }
}

fn normalize_call_rets(rets: &mut CallRets, limit: u32) {
    if let CallRets::Range { base, count } = rets {
        if *count == 0 {
            *rets = CallRets::None;
        } else if *count == 1 {
            *rets = CallRets::Single(*base);
        } else if *count <= limit {
            let rs = (*base..base.saturating_add(*count)).collect();
            *rets = CallRets::Multi(rs);
        }
    }
}

/// Thread empty blocks, collapse identical-target `CondJump`s, merge single-predecessor straight-line
/// block chains, prune unreachable blocks, and compact `BlockId`s. Returns true if CFG changed.
pub fn simplify_cfg(func: &mut IrFunc) -> bool {
    let n = func.blocks.len();
    if n == 0 {
        return false;
    }
    let orig_n = n;
    let mut changed = false;

    // 0. Collapse `CondJump { then_bb, else_bb }` when `then_bb == else_bb` -> `Jump(then_bb)`
    for bb in &mut func.blocks {
        if let Terminator::CondJump {
            then_bb, else_bb, ..
        } = bb.term
        {
            if then_bb == else_bb {
                bb.term = Terminator::Jump(then_bb);
                changed = true;
            }
        }
    }

    // 1. Thread empty forwarding blocks (`ops.is_empty()` + `Jump(t)`)
    let mut alias: Vec<BlockId> = (0..n).collect();
    for bb in &func.blocks {
        if bb.ops.is_empty() {
            if let Terminator::Jump(t) = bb.term {
                if t < n && t != bb.id {
                    alias[bb.id] = t;
                }
            }
        }
    }
    let resolve = |mut b: BlockId, alias: &[BlockId]| -> BlockId {
        let mut hops = 0;
        while b < alias.len() && alias[b] != b && hops < 64 {
            b = alias[b];
            hops += 1;
        }
        b
    };
    let new_entry = resolve(func.entry, &alias);
    if new_entry != func.entry {
        func.entry = new_entry;
        changed = true;
    }
    for bb in &mut func.blocks {
        if remap_term(&mut bb.term, |b| resolve(b, &alias)) {
            changed = true;
        }
        if let Terminator::CondJump {
            then_bb, else_bb, ..
        } = bb.term
        {
            if then_bb == else_bb {
                bb.term = Terminator::Jump(then_bb);
                changed = true;
            }
        }
    }

    // 2. Merge single-predecessor straight-line chains (`A --Jump--> B` where `preds(B) == {A}` and `B != entry`)
    loop {
        let cur_n = func.blocks.len();
        let mut pred_cnt = vec![0usize; cur_n];
        for bb in &func.blocks {
            for s in bb.term.successors() {
                if s < cur_n {
                    pred_cnt[s] += 1;
                }
            }
        }
        let mut merged_any = false;
        for i in 0..cur_n {
            if let Terminator::Jump(t) = func.blocks[i].term {
                let target_is_for_step = t < cur_n
                    && matches!(
                        func.blocks[t].term,
                        Terminator::ForNumStep { .. } | Terminator::ForGenStep { .. }
                    );
                if t < cur_n
                    && t != i
                    && t != func.entry
                    && pred_cnt[t] == 1
                    && !(target_is_for_step && !func.blocks[i].ops.is_empty())
                {
                    let t_ops = std::mem::take(&mut func.blocks[t].ops);
                    let t_term = std::mem::replace(&mut func.blocks[t].term, Terminator::Unreachable);
                    func.blocks[i].ops.extend(t_ops);
                    func.blocks[i].term = t_term;
                    pred_cnt[t] = 0;
                    merged_any = true;
                    changed = true;
                }
            }
        }
        if !merged_any {
            break;
        }
    }

    // 3. Prune unreachable blocks & compact IDs preserving entry as 0
    let cur_n = func.blocks.len();
    let mut reach = vec![false; cur_n];
    let mut order = Vec::with_capacity(cur_n);
    if func.entry < cur_n {
        let mut stack = vec![func.entry];
        reach[func.entry] = true;
        while let Some(u) = stack.pop() {
            order.push(u);
            let succs = func.blocks[u].term.successors();
            for s in succs.into_iter().rev() {
                if s < cur_n && !reach[s] {
                    reach[s] = true;
                    stack.push(s);
                }
            }
        }
    }
    if order.is_empty() {
        return changed;
    }
    let needs_compact = order.len() != cur_n
        || func.entry != 0
        || order.iter().enumerate().any(|(i, &old)| i != old);
    if !needs_compact {
        return changed;
    }
    let mut remap = vec![0usize; cur_n];
    for (new_id, &old_id) in order.iter().enumerate() {
        remap[old_id] = new_id;
    }
    let old_blocks = std::mem::take(&mut func.blocks);
    let mut old_opts: Vec<Option<BasicBlock>> = old_blocks.into_iter().map(Some).collect();
    let mut new_blocks = Vec::with_capacity(order.len());
    for (new_id, &old_id) in order.iter().enumerate() {
        let mut bb = old_opts[old_id].take().unwrap();
        bb.id = new_id;
        remap_term(&mut bb.term, |b| {
            if b < cur_n && reach[b] {
                remap[b]
            } else {
                0
            }
        });
        new_blocks.push(bb);
    }
    func.entry = 0;
    func.blocks = new_blocks;
    changed || func.blocks.len() != orig_n
}

fn remap_term<F: Fn(BlockId) -> BlockId>(term: &mut Terminator, f: F) -> bool {
    let mut changed = false;
    match term {
        Terminator::Jump(b) => {
            let nb = f(*b);
            if nb != *b {
                *b = nb;
                changed = true;
            }
        }
        Terminator::CondJump {
            then_bb, else_bb, ..
        } => {
            let nt = f(*then_bb);
            let ne = f(*else_bb);
            if nt != *then_bb {
                *then_bb = nt;
                changed = true;
            }
            if ne != *else_bb {
                *else_bb = ne;
                changed = true;
            }
        }
        Terminator::ForNumStep {
            body_bb, exit_bb, ..
        }
        | Terminator::ForGenStep {
            body_bb, exit_bb, ..
        } => {
            let nb = f(*body_bb);
            let ne = f(*exit_bb);
            if nb != *body_bb {
                *body_bb = nb;
                changed = true;
            }
            if ne != *exit_bb {
                *exit_bb = ne;
                changed = true;
            }
        }
        Terminator::IndirectJump { targets, .. } => {
            for (_, b) in targets {
                let nb = f(*b);
                if nb != *b {
                    *b = nb;
                    changed = true;
                }
            }
        }
        Terminator::Return(_) | Terminator::TailCall { .. } | Terminator::Unreachable => {}
    }
    changed
}

/// Fuse `MethodPrep { dst_base, obj, method: Str(m) }` + optional `Move` copies + `Call`
/// into `IrOp::MethodCall { obj, method, args, rets }`, deleting the consumed `MethodPrep`
/// immediately so `dst_base`/`dst_base+1` are unpinned for web splitting & never clobber `obj`!
fn fuse_method_calls(func: &mut IrFunc) -> bool {
    let mut changed = false;

    for bb in &mut func.blocks {
        // func_reg -> (pair_id, prep_op_idx, prep_dst_base, obj_val, method_name)
        let mut method_fn: HashMap<u32, (usize, usize, u32, IrVal, String)> = HashMap::new();
        // self_reg -> (pair_id, obj_val)
        let mut method_self: HashMap<u32, (usize, IrVal)> = HashMap::new();
        let mut next_pair_id = 0usize;
        let mut kill_preps: Vec<usize> = Vec::new();
        let n_ops = bb.ops.len();

        for oi in 0..n_ops {
            let op = &mut bb.ops[oi].1;
            match op {
                IrOp::MethodPrep {
                    dst_base,
                    obj,
                    method: IrVal::Const(ConstVal::Str(bs)),
                } if crate::opt::is_valid_luau_ident_bytes(bs) => {
                    let mname = String::from_utf8_lossy(bs).into_owned();
                    let pid = next_pair_id;
                    next_pair_id += 1;
                    let f_r = *dst_base;
                    let s_r = dst_base.saturating_add(1);
                    invalidate_method_maps(&mut method_fn, &mut method_self, f_r);
                    invalidate_method_maps(&mut method_fn, &mut method_self, s_r);
                    method_fn.insert(f_r, (pid, oi, f_r, obj.clone(), mname));
                    method_self.insert(s_r, (pid, obj.clone()));
                }
                IrOp::Move { dst, src } => {
                    let d = *dst;
                    let fn_copy = if let IrVal::Reg(s) = src {
                        method_fn.get(s).cloned()
                    } else {
                        None
                    };
                    let self_copy = if let IrVal::Reg(s) = src {
                        method_self.get(s).cloned()
                    } else {
                        None
                    };
                    invalidate_method_maps(&mut method_fn, &mut method_self, d);
                    if let Some(v) = fn_copy {
                        method_fn.insert(d, v);
                    }
                    if let Some(v) = self_copy {
                        method_self.insert(d, v);
                    }
                }
                IrOp::Call { func: fval, args, rets } => {
                    let mut fused: Option<(IrOp, usize, u32)> = None;
                    if let IrVal::Reg(fr) = fval {
                        if let Some((pid, prep_idx, prep_base, obj_val, mname)) =
                            method_fn.get(fr).cloned()
                        {
                            let new_args = match args {
                                CallArgs::Fixed(vs) if !vs.is_empty() => {
                                    let self_ok = matches_method_self(&vs[0], pid, &obj_val, &method_self);
                                    if self_ok {
                                        Some(CallArgs::Fixed(vs[1..].to_vec()))
                                    } else {
                                        None
                                    }
                                }
                                CallArgs::RangeWithPack { fixed, pack_reg } if !fixed.is_empty() => {
                                    let self_ok = matches_method_self(&fixed[0], pid, &obj_val, &method_self);
                                    if self_ok {
                                        Some(CallArgs::RangeWithPack {
                                            fixed: fixed[1..].to_vec(),
                                            pack_reg: *pack_reg,
                                        })
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some(margs) = new_args {
                                fused = Some((
                                    IrOp::MethodCall {
                                        obj: obj_val,
                                        method: mname,
                                        args: margs,
                                        rets: rets.clone(),
                                    },
                                    prep_idx,
                                    prep_base,
                                ));
                            }
                        }
                    }
                    if let Some((mc, prep_idx, _prep_base)) = fused {
                        *op = mc;
                        kill_preps.push(prep_idx);
                        changed = true;
                        // Fused call ran user/method code: clear conservatively
                        method_fn.clear();
                        method_self.clear();
                    } else if is_pure_ir_call_target(fval) {
                        // Pure constructor/stdlib calls (e.g. `UDim2.new`, `Path2DControlPoint.new` inside
                        // argument-building between `MethodPrep` and `Call`) cannot mutate receivers —
                        // only invalidate their written registers!
                        for w in op_written_regs(op) {
                            invalidate_method_maps(&mut method_fn, &mut method_self, w);
                        }
                    } else {
                        method_fn.clear();
                        method_self.clear();
                    }
                }
                IrOp::MethodCall { .. }
                | IrOp::SetTable { .. }
                | IrOp::SetGlobal { .. }
                | IrOp::SetUpval { .. }
                | IrOp::SetUpvalTable { .. }
                | IrOp::MoveDyn { .. } => {
                    method_fn.clear();
                    method_self.clear();
                }
                IrOp::SetListFixed { .. } => {
                    // `SetListFixed` mutates an array table (e.g. argument list for `SetControlPoints`),
                    // keep `MethodPrep` entries alive unless their `obj` is the mutated table!
                    if let IrOp::SetListFixed { tbl: IrVal::Reg(tr), .. } = op {
                        method_fn.retain(|_, (_, _, _, obj, _)| !val_refs_reg(obj, *tr));
                        method_self.retain(|_, (_, obj)| !val_refs_reg(obj, *tr));
                    }
                }
                _ => {
                    for w in op_written_regs(op) {
                        invalidate_method_maps(&mut method_fn, &mut method_self, w);
                    }
                }
            }
        }

        if !kill_preps.is_empty() {
            for pidx in kill_preps {
                bb.ops[pidx].1 = IrOp::Nop;
            }
            bb.ops.retain(|(_, op)| !matches!(op, IrOp::Nop));
        }
    }

    changed
}

fn is_pure_ir_call_target(fval: &IrVal) -> bool {
    match fval {
        IrVal::Const(ConstVal::Builtin(b)) => is_pure_builtin(*b),
        IrVal::Const(ConstVal::GlobalPath(parts)) => match parts.as_slice() {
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

fn matches_method_self(
    arg0: &IrVal,
    pid: usize,
    obj_val: &IrVal,
    method_self: &HashMap<u32, (usize, IrVal)>,
) -> bool {
    if arg0 == obj_val {
        return true;
    }
    if let IrVal::Reg(sr) = arg0 {
        if let Some((spid, _)) = method_self.get(sr) {
            return *spid == pid;
        }
    }
    false
}

fn invalidate_method_maps(
    method_fn: &mut HashMap<u32, (usize, usize, u32, IrVal, String)>,
    method_self: &mut HashMap<u32, (usize, IrVal)>,
    written: u32,
) {
    method_fn.remove(&written);
    method_self.remove(&written);
    method_fn.retain(|_, (_, _, _, obj, _)| !val_refs_reg(obj, written));
    method_self.retain(|_, (_, obj)| !val_refs_reg(obj, written));
}

fn val_refs_reg(v: &IrVal, r: u32) -> bool {
    match v {
        IrVal::Reg(x) => *x == r,
        IrVal::DynReg(a, b) => val_refs_reg(a, r) || val_refs_reg(b, r),
        _ => false,
    }
}

// ============================================================================
// Inter-Block Forward Dataflow Propagation & Folding
// ============================================================================

#[derive(Debug, Clone)]
enum KnownVal {
    Const(ConstVal),
    Copy(u32),
    Truthy,
}

fn const_val_eq(a: &ConstVal, b: &ConstVal) -> bool {
    match (a, b) {
        (ConstVal::Nil, ConstVal::Nil) => true,
        (ConstVal::Bool(x), ConstVal::Bool(y)) => x == y,
        (ConstVal::Num(x), ConstVal::Num(y)) => x.to_bits() == y.to_bits(),
        (ConstVal::Str(x), ConstVal::Str(y)) => x == y,
        (ConstVal::Roblox(x), ConstVal::Roblox(y)) => x == y,
        (ConstVal::Builtin(x), ConstVal::Builtin(y)) => x == y,
        (ConstVal::ProtoRef(x), ConstVal::ProtoRef(y)) => x == y,
        (ConstVal::GlobalPath(x), ConstVal::GlobalPath(y)) => x == y,
        (ConstVal::RawOpaque(x), ConstVal::RawOpaque(y)) => x == y,
        _ => false,
    }
}

fn known_eq(a: &KnownVal, b: &KnownVal) -> bool {
    match (a, b) {
        (KnownVal::Const(x), KnownVal::Const(y)) => const_val_eq(x, y),
        (KnownVal::Copy(x), KnownVal::Copy(y)) => x == y,
        (KnownVal::Truthy, KnownVal::Truthy) => true,
        _ => false,
    }
}

fn const_truthiness(c: &ConstVal) -> Option<bool> {
    match c {
        ConstVal::Nil | ConstVal::Bool(false) => Some(false),
        ConstVal::Bool(true)
        | ConstVal::Num(_)
        | ConstVal::Str(_)
        | ConstVal::ProtoRef(_) => Some(true),
        _ => None,
    }
}

fn resolve_truthiness(val: &IrVal, env: &HashMap<u32, KnownVal>) -> Option<bool> {
    match val {
        IrVal::Const(c) => const_truthiness(c),
        IrVal::Reg(r) => {
            let mut cur = *r;
            for _ in 0..8 {
                match env.get(&cur) {
                    Some(KnownVal::Const(c)) => return const_truthiness(c),
                    Some(KnownVal::Truthy) => return Some(true),
                    Some(KnownVal::Copy(s)) if *s != cur => cur = *s,
                    _ => return None,
                }
            }
            None
        }
        _ => None,
    }
}

fn maps_equal(a: &HashMap<u32, KnownVal>, b: &HashMap<u32, KnownVal>) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter()
        .all(|(k, v)| b.get(k).map_or(false, |bv| known_eq(v, bv)))
}

struct GlobalMutationInfo {
    mutated: HashSet<Vec<u8>>,
    has_dyn_set: bool,
}

fn collect_global_mutations(func: &IrFunc) -> GlobalMutationInfo {
    let mut info = GlobalMutationInfo {
        mutated: HashSet::new(),
        has_dyn_set: false,
    };
    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            if let IrOp::SetGlobal { key, .. } = op {
                if let IrVal::Const(ConstVal::Str(bs)) = key {
                    info.mutated.insert(bs.clone());
                } else {
                    info.has_dyn_set = true;
                }
            }
        }
    }
    info
}

fn is_always_immutable_roblox_global(s: &str) -> bool {
    matches!(
        s,
        "game"
            | "workspace"
            | "script"
            | "Enum"
            | "Instance"
            | "UDim"
            | "UDim2"
            | "Vector2"
            | "Vector3"
            | "Vector2int16"
            | "Vector3int16"
            | "CFrame"
            | "Color3"
            | "BrickColor"
            | "TweenInfo"
            | "Ray"
            | "Rect"
            | "Region3"
            | "Region3int16"
            | "NumberRange"
            | "NumberSequence"
            | "NumberSequenceKeypoint"
            | "ColorSequence"
            | "ColorSequenceKeypoint"
            | "PhysicalProperties"
            | "Path2DControlPoint"
            | "PathWaypoint"
            | "RaycastParams"
            | "OverlapParams"
            | "Font"
            | "DateTime"
            | "Random"
            | "Axes"
            | "Faces"
            | "Content"
            | "SharedTable"
            | "CatalogSearchParams"
            | "DockWidgetPluginGuiInfo"
            | "FloatCurveKey"
            | "RotationCurveKey"
    )
}

fn is_luau_stdlib(s: &str) -> bool {
    matches!(
        s,
        "task"
            | "string"
            | "table"
            | "math"
            | "bit32"
            | "buffer"
            | "utf8"
            | "coroutine"
            | "os"
            | "debug"
    )
}

fn is_immutable_global(s: &str, gmut: &GlobalMutationInfo) -> bool {
    if gmut.mutated.contains(s.as_bytes()) {
        return false;
    }
    if is_always_immutable_roblox_global(s) || is_luau_stdlib(s) {
        return true;
    }
    if gmut.has_dyn_set {
        return false;
    }
    matches!(
        s,
        "type"
            | "typeof"
            | "tonumber"
            | "tostring"
            | "pcall"
            | "xpcall"
            | "select"
            | "pairs"
            | "ipairs"
            | "next"
            | "rawget"
            | "rawset"
            | "rawequal"
            | "rawlen"
            | "getmetatable"
            | "setmetatable"
            | "assert"
            | "error"
            | "print"
            | "warn"
            | "require"
            | "unpack"
            | "getfenv"
            | "setfenv"
            | "tick"
            | "time"
            | "wait"
            | "spawn"
            | "delay"
            | "newproxy"
            | "loadstring"
    )
}

fn is_immutable_global_member(path: &[String], field: &str) -> bool {
    if !is_valid_luau_ident(field) {
        return false;
    }
    if path.len() == 1 {
        let p0 = path[0].as_str();
        if p0 == "Enum" {
            return roblox_api::is_enum(field);
        }
        if p0 == "Instance" {
            return matches!(field, "new" | "fromExisting");
        }
        if is_luau_stdlib(p0) {
            return true;
        }
        if is_always_immutable_roblox_global(p0)
            && !matches!(p0, "game" | "workspace" | "script")
        {
            return true;
        }
    } else if path.len() == 2 && path[0] == "Enum" {
        return true;
    }
    false
}

fn compute_rpo_and_preds(func: &IrFunc) -> (Vec<BlockId>, Vec<Vec<BlockId>>) {
    let n = func.blocks.len();
    let mut preds = vec![Vec::new(); n];
    for bb in &func.blocks {
        for s in bb.term.successors() {
            if s < n {
                preds[s].push(bb.id);
            }
        }
    }

    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    if func.entry < n {
        let mut stack: Vec<(BlockId, usize)> = vec![(func.entry, 0)];
        visited[func.entry] = true;
        while let Some((u, idx)) = stack.last_mut() {
            let succs = func.blocks[*u].term.successors();
            if *idx < succs.len() {
                let s = succs[*idx];
                *idx += 1;
                if s < n && !visited[s] {
                    visited[s] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(*u);
                stack.pop();
            }
        }
    }
    post.reverse();
    (post, preds)
}

fn resolve_known(r: u32, env: &HashMap<u32, KnownVal>) -> Option<IrVal> {
    let mut cur = r;
    let mut last_reg: Option<u32> = None;
    for _ in 0..8 {
        match env.get(&cur) {
            Some(KnownVal::Const(c)) => return Some(IrVal::Const(c.clone())),
            Some(KnownVal::Copy(s)) if *s != cur => {
                cur = *s;
                last_reg = Some(cur);
            }
            _ => break,
        }
    }
    last_reg.map(IrVal::Reg)
}

fn transfer_op(
    op: &IrOp,
    env: &mut HashMap<u32, KnownVal>,
    gmut: &GlobalMutationInfo,
    active_open: &mut HashSet<u32>,
    mutated_upvals: Option<&HashMap<ProtoId, HashSet<u32>>>,
) {
    match op {
        IrOp::Move { dst, src } => {
            let d = *dst;
            let rhs = match src {
                IrVal::Reg(s) => resolve_known(*s, env).unwrap_or_else(|| IrVal::Reg(*s)),
                other => other.clone(),
            };
            invalidate_reg(env, d);
            match rhs {
                IrVal::Const(c) => {
                    env.insert(d, KnownVal::Const(c));
                }
                IrVal::Reg(s) if s != d => {
                    env.insert(d, KnownVal::Copy(s));
                }
                _ => {}
            }
        }
        IrOp::LoadGlobal { dst, key } => {
            let d = *dst;
            let kval = match key {
                IrVal::Reg(r) => resolve_known(*r, env).unwrap_or_else(|| IrVal::Reg(*r)),
                other => other.clone(),
            };
            invalidate_reg(env, d);
            if let IrVal::Const(ConstVal::Str(bs)) = kval {
                if let Ok(s) = std::str::from_utf8(&bs) {
                    if is_immutable_global(s, gmut) {
                        env.insert(d, KnownVal::Const(ConstVal::GlobalPath(vec![s.to_string()])));
                    }
                }
            }
        }
        IrOp::GetTable { dst, tbl, key } => {
            let d = *dst;
            let tval = match tbl {
                IrVal::Reg(r) => resolve_known(*r, env).unwrap_or_else(|| IrVal::Reg(*r)),
                other => other.clone(),
            };
            let kval = match key {
                IrVal::Reg(r) => resolve_known(*r, env).unwrap_or_else(|| IrVal::Reg(*r)),
                other => other.clone(),
            };
            invalidate_reg(env, d);
            if let (IrVal::Const(ConstVal::GlobalPath(path)), IrVal::Const(ConstVal::Str(bs))) =
                (tval, kval)
            {
                if let Ok(field) = std::str::from_utf8(&bs) {
                    if is_immutable_global_member(&path, field) {
                        let mut next = path;
                        next.push(field.to_string());
                        env.insert(d, KnownVal::Const(ConstVal::GlobalPath(next)));
                    }
                }
            }
        }
        IrOp::BinOp { dst, op: bop, lhs, rhs } => {
            let d = *dst;
            let lv = match lhs {
                IrVal::Reg(r) => resolve_known(*r, env).unwrap_or_else(|| IrVal::Reg(*r)),
                other => other.clone(),
            };
            let rv = match rhs {
                IrVal::Reg(r) => resolve_known(*r, env).unwrap_or_else(|| IrVal::Reg(*r)),
                other => other.clone(),
            };
            invalidate_reg(env, d);
            if let (IrVal::Const(a), IrVal::Const(b)) = (&lv, &rv) {
                if let Some(c) = fold_const_binop(*bop, a, b) {
                    env.insert(d, KnownVal::Const(c));
                }
            }
        }
        IrOp::UnOp { dst, op: uop, val } => {
            let d = *dst;
            let vv = match val {
                IrVal::Reg(r) => resolve_known(*r, env).unwrap_or_else(|| IrVal::Reg(*r)),
                other => other.clone(),
            };
            let known_not = if *uop == IrUnOp::Not {
                resolve_truthiness(&vv, env).map(|t| ConstVal::Bool(!t))
            } else {
                None
            };
            invalidate_reg(env, d);
            if let Some(c) = known_not {
                env.insert(d, KnownVal::Const(c));
            } else if let IrVal::Const(a) = &vv {
                if let Some(c) = fold_const_unop(*uop, a) {
                    env.insert(d, KnownVal::Const(c));
                }
            }
        }
        IrOp::BuiltinCall { dst, builtin, args } => {
            let evaled: Vec<IrVal> = args
                .iter()
                .map(|a| match a {
                    IrVal::Reg(r) => resolve_known(*r, env).unwrap_or_else(|| IrVal::Reg(*r)),
                    other => other.clone(),
                })
                .collect();
            if let Some(d) = dst {
                invalidate_reg(env, *d);
                if let Some(c) = fold_const_builtin(*builtin, &evaled) {
                    env.insert(*d, KnownVal::Const(c));
                }
            }
            if !is_pure_builtin(*builtin) {
                invalidate_captured_open(env, active_open);
            }
        }
        IrOp::NewClosure {
            dst,
            proto_id,
            upvals,
        } => {
            let d = *dst;
            invalidate_reg(env, d);
            // Only zero-upvalue closures can safely propagate as a bare hoisted `ProtoRef`;
            // closures capturing upvalues must stay at their `NewClosure` site so codegen
            // binds their lexical captures, while still recording guaranteed Luau truthiness.
            if upvals.is_empty() {
                env.insert(d, KnownVal::Const(ConstVal::ProtoRef(*proto_id)));
            } else {
                env.insert(d, KnownVal::Truthy);
                collect_closure_mut_open_regs(*proto_id, upvals, mutated_upvals, active_open);
            }
        }
        IrOp::NewTable { dst, .. } => {
            let d = *dst;
            invalidate_reg(env, d);
            env.insert(d, KnownVal::Truthy);
        }
        IrOp::Call { .. } | IrOp::MethodCall { .. } => {
            for_each_op_written_reg(op, |w| invalidate_reg(env, w));
            invalidate_captured_open(env, active_open);
        }
        IrOp::MoveDyn { .. } => {
            env.clear();
        }
        _ => {
            for_each_op_written_reg(op, |w| invalidate_reg(env, w));
        }
    }
}

fn invalidate_reg(env: &mut HashMap<u32, KnownVal>, r: u32) {
    let was_truthy = matches!(env.get(&r), Some(KnownVal::Truthy));
    env.remove(&r);
    if was_truthy {
        for v in env.values_mut() {
            if matches!(v, KnownVal::Copy(s) if *s == r) {
                *v = KnownVal::Truthy;
            }
        }
    } else {
        env.retain(|_, v| !matches!(v, KnownVal::Copy(s) if *s == r));
    }
}

/// Loop terminators write their loop variables at the end of the block (on the back-edge).
/// Kill those registers from the forward known-value environment so the entry-nil seed does not
/// leak into loop-body reads that are only defined by the loop step (`ForNumStep`/`ForGenStep`).
fn kill_term_writes(term: &Terminator, env: &mut HashMap<u32, KnownVal>) {
    match term {
        Terminator::ForNumStep { var_reg, .. } => invalidate_reg(env, *var_reg),
        Terminator::ForGenStep {
            base_reg,
            var_regs,
            ..
        } => {
            invalidate_reg(env, *base_reg);
            invalidate_reg(env, base_reg.saturating_add(1));
            invalidate_reg(env, base_reg.saturating_add(2));
            for &r in var_regs {
                invalidate_reg(env, r);
            }
        }
        _ => {}
    }
}

fn invalidate_captured_open(env: &mut HashMap<u32, KnownVal>, captured_open: &HashSet<u32>) {
    if captured_open.is_empty() {
        return;
    }
    env.retain(|k, v| {
        if captured_open.contains(k) {
            return false;
        }
        if let KnownVal::Copy(s) = v {
            if captured_open.contains(s) {
                return false;
            }
        }
        true
    });
}

fn intersect_preds(
    preds: &[BlockId],
    out_states: &[Option<HashMap<u32, KnownVal>>],
    ever_killed: &HashSet<u32>,
) -> Option<HashMap<u32, KnownVal>> {
    let mut visited_maps = preds
        .iter()
        .filter_map(|&p| out_states.get(p).and_then(|m| m.as_ref()));
    let first = visited_maps.next()?;
    let mut acc: HashMap<u32, KnownVal> = first
        .iter()
        .filter(|(k, _)| !ever_killed.contains(k))
        .map(|(&k, v)| (k, v.clone()))
        .collect();
    for m in visited_maps {
        acc.retain(|k, v| m.get(k).map_or(false, |mv| known_eq(v, mv)));
        if acc.is_empty() {
            break;
        }
    }
    Some(acc)
}

fn compute_forward_states(
    func: &IrFunc,
    gmut: &GlobalMutationInfo,
    active_open_in: &[HashSet<u32>],
    mutated_upvals: Option<&HashMap<ProtoId, HashSet<u32>>>,
) -> (Vec<HashMap<u32, KnownVal>>, Vec<HashMap<u32, KnownVal>>) {
    let n = func.blocks.len();
    let (rpo, preds) = compute_rpo_and_preds(func);

    let mut in_states: Vec<HashMap<u32, KnownVal>> = vec![HashMap::new(); n];
    let mut out_states: Vec<Option<HashMap<u32, KnownVal>>> = vec![None; n];
    // Monotonicity guard: if a key's value at a block entry ever changes between two distinct
    // non-Bottom values, pin it to Bottom forever so fixed point is strictly guaranteed.
    let mut ever_killed: Vec<HashSet<u32>> = vec![HashSet::new(); n];

    // Seed entry state with `ConstVal::Nil` for all non-param, non-VarargLoad registers in VM protos
    // whose entry block explicitly binds parameters via `VarargLoad` (matches Luau VM fresh nil register file!).
    let entry_seed = build_entry_nil_seed(func);

    let mut converged = false;
    for _pass in 0..16 {
        let mut any_changed = false;
        for &b in &rpo {
            let new_in = if b == func.entry {
                entry_seed.clone()
            } else {
                match intersect_preds(&preds[b], &out_states, &ever_killed[b]) {
                    Some(m) => m,
                    None => continue,
                }
            };

            if out_states[b].is_some() {
                for (&k, old_v) in &in_states[b] {
                    match new_in.get(&k) {
                        None => {
                            ever_killed[b].insert(k);
                        }
                        Some(nv) if !known_eq(old_v, nv) => {
                            ever_killed[b].insert(k);
                        }
                        _ => {}
                    }
                }
            }
            let mut filtered_in = new_in;
            if !ever_killed[b].is_empty() {
                filtered_in.retain(|k, _| !ever_killed[b].contains(k));
            }
            in_states[b] = filtered_in.clone();

            let mut cur = filtered_in;
            let mut active = active_open_in[b].clone();
            for (_, op) in &func.blocks[b].ops {
                transfer_op(op, &mut cur, gmut, &mut active, mutated_upvals);
            }
            kill_term_writes(&func.blocks[b].term, &mut cur);
            let changed = match &out_states[b] {
                None => true,
                Some(prev) => !maps_equal(prev, &cur),
            };
            if changed {
                out_states[b] = Some(cur);
                any_changed = true;
            }
        }
        if !any_changed {
            converged = true;
            break;
        }
    }

    if !converged {
        // Sound fallback: empty inter-block entry states (intra-block propagation still runs cleanly!)
        let mut empty_in = vec![HashMap::new(); n];
        if func.entry < n {
            empty_in[func.entry] = entry_seed;
        }
        let mut fallback_out = vec![HashMap::new(); n];
        for &b in &rpo {
            let mut cur = empty_in[b].clone();
            let mut active = active_open_in[b].clone();
            for (_, op) in &func.blocks[b].ops {
                transfer_op(op, &mut cur, gmut, &mut active, mutated_upvals);
            }
            kill_term_writes(&func.blocks[b].term, &mut cur);
            fallback_out[b] = cur;
        }
        return (empty_in, fallback_out);
    }

    let final_out: Vec<HashMap<u32, KnownVal>> = out_states
        .into_iter()
        .map(|o| o.unwrap_or_default())
        .collect();
    (in_states, final_out)
}

fn build_entry_nil_seed(func: &IrFunc) -> HashMap<u32, KnownVal> {
    let mut seed = HashMap::new();
    if func.is_native_jit || func.entry >= func.blocks.len() {
        return seed;
    }
    let bb0 = &func.blocks[func.entry];
    let mut bound_params = HashSet::new();
    let mut has_vararg_load = false;
    for (_, op) in &bb0.ops {
        if let IrOp::VarargLoad {
            base_reg,
            count,
            pack_rest,
        } = op
        {
            has_vararg_load = true;
            let c = (*count).min(MAX_REG_RANGE);
            for r in *base_reg..base_reg.saturating_add(c + u32::from(*pack_rest)) {
                bound_params.insert(r);
            }
        }
    }
    if !has_vararg_load {
        return seed;
    }
    let param_base = crate::opt::find_param_base(func);
    for i in 0..func.num_params.min(MAX_REG_RANGE) {
        bound_params.insert(param_base.saturating_add(i));
    }
    let mut all_reads = HashSet::new();
    let mut dummy = false;
    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            collect_op_read_regs(op, &mut all_reads, &mut dummy);
        }
        collect_term_read_regs(&bb.term, &mut all_reads, &mut dummy);
    }
    for r in all_reads {
        if !bound_params.contains(&r) && r < 100_000 {
            seed.insert(r, KnownVal::Const(ConstVal::Nil));
        }
    }
    seed
}

fn forward_dataflow_prop(
    func: &mut IrFunc,
    mutated_upvals: Option<&HashMap<ProtoId, HashSet<u32>>>,
) -> bool {
    let gmut = collect_global_mutations(func);
    let has_dyn = func_has_dyn_reg(func);
    let active_open_in = compute_active_open_mut(func, mutated_upvals);
    let (in_states, _) = if has_dyn {
        (vec![HashMap::new(); func.blocks.len()], Vec::new())
    } else {
        compute_forward_states(func, &gmut, &active_open_in, mutated_upvals)
    };

    let mut changed = false;

    for b in 0..func.blocks.len() {
        let mut env = in_states[b].clone();
        let mut active = active_open_in[b].clone();
        let bb = &mut func.blocks[b];

        for (_, op) in &mut bb.ops {
            let mut op_changed = subst_op_reads(op, &env);

            // Rewrite LoadGlobal of immutable standard global -> Move(Const(GlobalPath))
            let rewritten = match op {
                IrOp::LoadGlobal {
                    dst,
                    key: IrVal::Const(ConstVal::Str(bs)),
                } => std::str::from_utf8(bs).ok().and_then(|s| {
                    if is_immutable_global(s, &gmut) {
                        Some(IrOp::Move {
                            dst: *dst,
                            src: IrVal::Const(ConstVal::GlobalPath(vec![s.to_string()])),
                        })
                    } else {
                        None
                    }
                }),
                IrOp::GetTable {
                    dst,
                    tbl: IrVal::Const(ConstVal::GlobalPath(path)),
                    key: IrVal::Const(ConstVal::Str(bs)),
                } => std::str::from_utf8(bs).ok().and_then(|field| {
                    if is_immutable_global_member(path, field) {
                        let mut next = path.clone();
                        next.push(field.to_string());
                        Some(IrOp::Move {
                            dst: *dst,
                            src: IrVal::Const(ConstVal::GlobalPath(next)),
                        })
                    } else {
                        None
                    }
                }),
                IrOp::BinOp {
                    dst,
                    op: bop,
                    lhs: IrVal::Const(a),
                    rhs: IrVal::Const(b),
                } => fold_const_binop(*bop, a, b).map(|c| IrOp::Move {
                    dst: *dst,
                    src: IrVal::Const(c),
                }),
                // Algebraic simplification for Luraph's `1 * x` LCGs and `x + 0` / `x - 0`
                IrOp::BinOp {
                    dst,
                    op: IrBinOp::Mul,
                    lhs: IrVal::Const(ConstVal::Num(n)),
                    rhs,
                } if *n == 1.0 => Some(IrOp::Move {
                    dst: *dst,
                    src: rhs.clone(),
                }),
                IrOp::BinOp {
                    dst,
                    op: IrBinOp::Mul,
                    lhs,
                    rhs: IrVal::Const(ConstVal::Num(n)),
                } if *n == 1.0 => Some(IrOp::Move {
                    dst: *dst,
                    src: lhs.clone(),
                }),
                IrOp::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    lhs,
                    rhs: IrVal::Const(ConstVal::Num(n)),
                } if *n == 0.0 => Some(IrOp::Move {
                    dst: *dst,
                    src: lhs.clone(),
                }),
                IrOp::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    lhs: IrVal::Const(ConstVal::Num(n)),
                    rhs,
                } if *n == 0.0 => Some(IrOp::Move {
                    dst: *dst,
                    src: rhs.clone(),
                }),
                IrOp::BinOp {
                    dst,
                    op: IrBinOp::Sub,
                    lhs,
                    rhs: IrVal::Const(ConstVal::Num(n)),
                } if *n == 0.0 => Some(IrOp::Move {
                    dst: *dst,
                    src: lhs.clone(),
                }),
                IrOp::BinOp {
                    dst,
                    op: IrBinOp::BitXor,
                    lhs,
                    rhs: IrVal::Const(ConstVal::Num(n)),
                } if *n == 0.0 => Some(IrOp::UnOp {
                    dst: *dst,
                    op: IrUnOp::ToU32,
                    val: lhs.clone(),
                }),
                IrOp::UnOp {
                    dst,
                    op: IrUnOp::Not,
                    val,
                } => resolve_truthiness(val, &env).map(|t| IrOp::Move {
                    dst: *dst,
                    src: IrVal::Const(ConstVal::Bool(!t)),
                }),
                IrOp::UnOp {
                    dst,
                    op: uop,
                    val: IrVal::Const(a),
                } => fold_const_unop(*uop, a).map(|c| IrOp::Move {
                    dst: *dst,
                    src: IrVal::Const(c),
                }),
                IrOp::BuiltinCall {
                    dst: Some(d),
                    builtin,
                    args,
                } => fold_const_builtin(*builtin, args).map(|c| IrOp::Move {
                    dst: *d,
                    src: IrVal::Const(c),
                }),
                _ => None,
            };
            if let Some(new_op) = rewritten {
                *op = new_op;
                op_changed = true;
            }
            // Drop redundant constant stores `Move { dst, src: Const(c) }` when `dst` ALREADY holds `c`
            // (e.g. `v13 = nil` at function entry where VM registers are already `nil`!).
            if let IrOp::Move {
                dst,
                src: IrVal::Const(c),
            } = op
            {
                if let Some(KnownVal::Const(prev)) = env.get(dst) {
                    if const_val_eq(prev, c) {
                        *op = IrOp::Nop;
                        op_changed = true;
                    }
                }
            }
            if op_changed {
                changed = true;
            }

            transfer_op(op, &mut env, &gmut, &mut active, mutated_upvals);
        }

        // Remove any newly introduced Nops or self-moves `Move { dst: r, src: Reg(r) }`
        let old_len = bb.ops.len();
        bb.ops.retain(|(_, op)| {
            !matches!(op, IrOp::Nop)
                && !matches!(op, IrOp::Move { dst, src: IrVal::Reg(s) } if dst == s)
        });
        if bb.ops.len() != old_len {
            changed = true;
        }

        kill_term_writes(&bb.term, &mut env);
        let mut term_changed = subst_term_reads(&mut bb.term, &env);
        if let Terminator::CondJump {
            cond,
            then_bb,
            else_bb,
        } = &bb.term
        {
            let folded = fold_const_cond(cond).or_else(|| match cond {
                IrCond::Truthy(v) => resolve_truthiness(v, &env),
                IrCond::Falsy(v) => resolve_truthiness(v, &env).map(|t| !t),
                _ => None,
            });
            if let Some(res) = folded {
                let tgt = if res { *then_bb } else { *else_bb };
                bb.term = Terminator::Jump(tgt);
                term_changed = true;
            }
        }
        if term_changed {
            changed = true;
        }
    }

    changed
}

/// IR-level CFF constant-condition jump threading:
/// If block `A` jumps to a pure dispatch block `H` (`H.ops.len() <= 6`, all pure ops) and
/// `A`'s known end-state statically resolves `H`'s terminator to a concrete successor `T`,
/// retarget `A`'s edge directly to `T`!
fn thread_constant_branches(
    func: &mut IrFunc,
    mutated_upvals: Option<&HashMap<ProtoId, HashSet<u32>>>,
) -> bool {
    if func_has_dyn_reg(func) || func.blocks.len() < 2 {
        return false;
    }
    // Identify pure small dispatch blocks eligible for threading BEFORE running dataflow
    let is_pure_dispatch: Vec<bool> = func
        .blocks
        .iter()
        .map(|bb| {
            bb.ops.len() <= 6
                && matches!(
                    bb.term,
                    Terminator::CondJump { .. } | Terminator::IndirectJump { .. }
                )
                && bb.ops.iter().all(|(_, op)| {
                    matches!(
                        op,
                        IrOp::Move { .. } | IrOp::BinOp { .. } | IrOp::UnOp { .. }
                    )
                })
        })
        .collect();
    if !is_pure_dispatch.iter().any(|&x| x) {
        return false;
    }
    let gmut = collect_global_mutations(func);
    let active_open_in = compute_active_open_mut(func, mutated_upvals);
    let (_, out_states) = compute_forward_states(func, &gmut, &active_open_in, mutated_upvals);

    let eval_dispatch = |start_bb: BlockId,
                         base_env: &HashMap<u32, KnownVal>|
     -> Option<BlockId> {
        let mut cur_bb = start_bb;
        let mut env = base_env.clone();
        let mut empty_active = HashSet::new();
        let mut threaded = None;
        for _hop in 0..4 {
            if cur_bb >= func.blocks.len() || !is_pure_dispatch[cur_bb] {
                break;
            }
            let h = &func.blocks[cur_bb];
            for (_, op) in &h.ops {
                transfer_op(op, &mut env, &gmut, &mut empty_active, mutated_upvals);
            }
            let next_tgt = match &h.term {
                Terminator::CondJump {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let mut c = cond.clone();
                    match &mut c {
                        IrCond::Truthy(v) | IrCond::Falsy(v) => {
                            subst_val(v, &env);
                        }
                        IrCond::Cmp { lhs, rhs, .. } => {
                            subst_val(lhs, &env);
                            subst_val(rhs, &env);
                        }
                    }
                    let res = fold_const_cond(&c).or_else(|| match &c {
                        IrCond::Truthy(v) => resolve_truthiness(v, &env),
                        IrCond::Falsy(v) => resolve_truthiness(v, &env).map(|t| !t),
                        _ => None,
                    })?;
                    if res { *then_bb } else { *else_bb }
                }
                Terminator::IndirectJump { reg, targets } => {
                    let v = resolve_known(*reg, &env)?;
                    let IrVal::Const(c) = v else {
                        return threaded;
                    };
                    let k = c.as_i64()?;
                    let (_, t) = targets.iter().find(|(tk, _)| *tk == k)?;
                    *t
                }
                _ => break,
            };
            if next_tgt == cur_bb {
                break;
            }
            threaded = Some(next_tgt);
            cur_bb = next_tgt;
        }
        threaded
    };

    let mut updates: Vec<(usize, Terminator)> = Vec::new();
    for b in 0..func.blocks.len() {
        let env = &out_states[b];
        if env.is_empty() {
            continue;
        }
        match &func.blocks[b].term {
            Terminator::Jump(tgt) if *tgt != b => {
                if let Some(new_tgt) = eval_dispatch(*tgt, env) {
                    if new_tgt != *tgt {
                        updates.push((b, Terminator::Jump(new_tgt)));
                    }
                }
            }
            Terminator::CondJump {
                cond,
                then_bb,
                else_bb,
            } => {
                let mut new_then = *then_bb;
                let mut new_else = *else_bb;

                if *then_bb != b && *then_bb < is_pure_dispatch.len() && is_pure_dispatch[*then_bb] {
                    let mut then_env = env.clone();
                    refine_env_from_cond(cond, true, &mut then_env);
                    if let Some(nt) = eval_dispatch(*then_bb, &then_env) {
                        new_then = nt;
                    }
                }
                if *else_bb != b && *else_bb < is_pure_dispatch.len() && is_pure_dispatch[*else_bb] {
                    let mut else_env = env.clone();
                    refine_env_from_cond(cond, false, &mut else_env);
                    if let Some(ne) = eval_dispatch(*else_bb, &else_env) {
                        new_else = ne;
                    }
                }
                if new_then != *then_bb || new_else != *else_bb {
                    let next_term = if new_then == new_else {
                        Terminator::Jump(new_then)
                    } else {
                        Terminator::CondJump {
                            cond: cond.clone(),
                            then_bb: new_then,
                            else_bb: new_else,
                        }
                    };
                    updates.push((b, next_term));
                }
            }
            _ => {}
        }
    }

    let changed = !updates.is_empty();
    for (b, term) in updates {
        func.blocks[b].term = term;
    }
    changed
}

fn refine_env_from_cond(cond: &IrCond, is_true: bool, env: &mut HashMap<u32, KnownVal>) {
    match cond {
        IrCond::Cmp {
            op: IrBinOp::Eq,
            lhs: IrVal::Reg(r),
            rhs: IrVal::Const(c),
        } if is_true => {
            env.insert(*r, KnownVal::Const(c.clone()));
        }
        IrCond::Cmp {
            op: IrBinOp::Ne,
            lhs: IrVal::Reg(r),
            rhs: IrVal::Const(c),
        } if !is_true => {
            env.insert(*r, KnownVal::Const(c.clone()));
        }
        IrCond::Truthy(IrVal::Reg(r)) if !is_true => {
            env.insert(*r, KnownVal::Const(ConstVal::Bool(false)));
        }
        IrCond::Falsy(IrVal::Reg(r)) if is_true => {
            env.insert(*r, KnownVal::Const(ConstVal::Bool(false)));
        }
        _ => {}
    }
}

fn subst_val(v: &mut IrVal, env: &HashMap<u32, KnownVal>) -> bool {
    match v {
        IrVal::Reg(r) => {
            if let Some(rep) = resolve_known(*r, env) {
                if rep != *v {
                    *v = rep;
                    return true;
                }
            }
            false
        }
        IrVal::DynReg(a, b) => {
            let ca = subst_val(a, env);
            let cb = subst_val(b, env);
            ca || cb
        }
        _ => false,
    }
}

fn resolve_reg_copy_only(r: u32, env: &HashMap<u32, KnownVal>) -> Option<u32> {
    let mut cur = r;
    let mut changed = false;
    for _ in 0..8 {
        match env.get(&cur) {
            Some(KnownVal::Copy(s)) if *s != cur => {
                cur = *s;
                changed = true;
            }
            _ => break,
        }
    }
    if changed { Some(cur) } else { None }
}

fn subst_call_args(args: &mut CallArgs, env: &HashMap<u32, KnownVal>) -> bool {
    let mut changed = false;
    match args {
        CallArgs::Fixed(vs) => {
            for v in vs {
                changed |= subst_val(v, env);
            }
        }
        CallArgs::RangeWithPack { fixed, pack_reg } => {
            for v in fixed {
                changed |= subst_val(v, env);
            }
            if let Some(src) = resolve_reg_copy_only(*pack_reg, env) {
                if src != *pack_reg {
                    *pack_reg = src;
                    changed = true;
                }
            }
        }
        CallArgs::Range { .. } | CallArgs::RangeOpen { .. } => {}
    }
    changed
}

fn subst_op_reads(op: &mut IrOp, env: &HashMap<u32, KnownVal>) -> bool {
    match op {
        IrOp::Move { src, .. } => subst_val(src, env),
        IrOp::MoveDyn {
            dst_base,
            dst_off,
            src,
        } => {
            let a = subst_val(dst_base, env);
            let b = subst_val(dst_off, env);
            let c = subst_val(src, env);
            a || b || c
        }
        IrOp::LoadGlobal { key, .. } => subst_val(key, env),
        IrOp::SetGlobal { key, val } => {
            let a = subst_val(key, env);
            let b = subst_val(val, env);
            a || b
        }
        IrOp::GetTable { tbl, key, .. } => {
            let a = subst_val(tbl, env);
            let b = subst_val(key, env);
            a || b
        }
        IrOp::SetTable { tbl, key, val } => {
            let a = subst_val(tbl, env);
            let b = subst_val(key, env);
            let c = subst_val(val, env);
            a || b || c
        }
        IrOp::SetListFixed {
            tbl,
            elems,
            vararg_reg,
            ..
        } => {
            let mut ch = subst_val(tbl, env);
            for e in elems {
                ch |= subst_val(e, env);
            }
            if let Some(vr) = vararg_reg {
                if let Some(src) = resolve_reg_copy_only(*vr, env) {
                    if src != *vr {
                        *vr = src;
                        ch = true;
                    }
                }
            }
            ch
        }
        IrOp::PackSlice { src_pack_reg, .. } => {
            if let Some(src) = resolve_reg_copy_only(*src_pack_reg, env) {
                if src != *src_pack_reg {
                    *src_pack_reg = src;
                    return true;
                }
            }
            false
        }
        IrOp::BinOp { lhs, rhs, .. } => {
            let a = subst_val(lhs, env);
            let b = subst_val(rhs, env);
            a || b
        }
        IrOp::UnOp { val, .. } => subst_val(val, env),
        IrOp::BuiltinCall { args, .. } => {
            let mut ch = false;
            for a in args {
                ch |= subst_val(a, env);
            }
            ch
        }
        IrOp::MethodPrep { obj, method, .. } => {
            let a = subst_val(obj, env);
            let b = subst_val(method, env);
            a || b
        }
        IrOp::Call { func, args, .. } => {
            let a = subst_val(func, env);
            let b = subst_call_args(args, env);
            a || b
        }
        IrOp::MethodCall { obj, args, .. } => {
            let a = subst_val(obj, env);
            let b = subst_call_args(args, env);
            a || b
        }
        IrOp::SetUpval { val, .. } => subst_val(val, env),
        IrOp::GetUpvalTable { key, .. } => subst_val(key, env),
        IrOp::SetUpvalTable { key, val, .. } => {
            let a = subst_val(key, env);
            let b = subst_val(val, env);
            a || b
        }
        IrOp::SetKey { val, .. } => subst_val(val, env),
        _ => false,
    }
}

fn subst_term_reads(term: &mut Terminator, env: &HashMap<u32, KnownVal>) -> bool {
    match term {
        Terminator::CondJump { cond, .. } => match cond {
            IrCond::Truthy(v) | IrCond::Falsy(v) => subst_val(v, env),
            IrCond::Cmp { lhs, rhs, .. } => {
                let a = subst_val(lhs, env);
                let b = subst_val(rhs, env);
                a || b
            }
        },
        Terminator::Return(rv) => match rv {
            ReturnVals::Fixed(vs) => {
                let mut ch = false;
                for v in vs {
                    ch |= subst_val(v, env);
                }
                ch
            }
            ReturnVals::Pack(pack_reg) => {
                if let Some(src) = resolve_reg_copy_only(*pack_reg, env) {
                    if src != *pack_reg {
                        *pack_reg = src;
                        return true;
                    }
                }
                false
            }
            ReturnVals::FixedPlusPack { fixed, pack_reg } => {
                let mut ch = false;
                for v in fixed {
                    ch |= subst_val(v, env);
                }
                if let Some(src) = resolve_reg_copy_only(*pack_reg, env) {
                    if src != *pack_reg {
                        *pack_reg = src;
                        ch = true;
                    }
                }
                ch
            }
            _ => false,
        },
        Terminator::TailCall { func, args } => {
            let a = subst_val(func, env);
            let b = subst_call_args(args, env);
            a || b
        }
        _ => false,
    }
}

pub fn fold_const_binop(op: IrBinOp, a: &ConstVal, b: &ConstVal) -> Option<ConstVal> {
    match (a, b) {
        (ConstVal::Num(x), ConstVal::Num(y)) => {
            let res = match op {
                IrBinOp::Add => ConstVal::Num(x + y),
                IrBinOp::Sub => ConstVal::Num(x - y),
                IrBinOp::Mul => ConstVal::Num(x * y),
                IrBinOp::Div if *y != 0.0 => ConstVal::Num(x / y),
                IrBinOp::FloorDiv if *y != 0.0 => ConstVal::Num((x / y).floor()),
                IrBinOp::Mod if *y != 0.0 => ConstVal::Num(x - (x / y).floor() * y),
                IrBinOp::Pow => ConstVal::Num(x.powf(*y)),
                IrBinOp::Eq => ConstVal::Bool(x == y),
                IrBinOp::Ne => ConstVal::Bool(x != y),
                IrBinOp::Lt => ConstVal::Bool(x < y),
                IrBinOp::Le => ConstVal::Bool(x <= y),
                IrBinOp::Gt => ConstVal::Bool(x > y),
                IrBinOp::Ge => ConstVal::Bool(x >= y),
                IrBinOp::BitXor => ConstVal::Num(((x.trunc() as i64 as u32) ^ (y.trunc() as i64 as u32)) as f64),
                IrBinOp::BitAnd => ConstVal::Num(((x.trunc() as i64 as u32) & (y.trunc() as i64 as u32)) as f64),
                IrBinOp::BitOr => ConstVal::Num(((x.trunc() as i64 as u32) | (y.trunc() as i64 as u32)) as f64),
                IrBinOp::Imul32 => ConstVal::Num((x.trunc() as i64 as u32).wrapping_mul(y.trunc() as i64 as u32) as f64),
                IrBinOp::BitLshift => {
                    let s = *y as i64;
                    let xu = x.trunc() as i64 as u32;
                    let v = if s < 0 {
                        let sh = (-s) as u32;
                        if sh >= 32 { 0 } else { xu >> sh }
                    } else if s >= 32 {
                        0
                    } else {
                        xu << (s as u32)
                    };
                    ConstVal::Num(v as f64)
                }
                IrBinOp::BitRshift => {
                    let s = *y as i64;
                    let xu = x.trunc() as i64 as u32;
                    let v = if s < 0 {
                        let sh = (-s) as u32;
                        if sh >= 32 { 0 } else { xu << sh }
                    } else if s >= 32 {
                        0
                    } else {
                        xu >> (s as u32)
                    };
                    ConstVal::Num(v as f64)
                }
                IrBinOp::BitArshift => {
                    let s = *y as i64;
                    let xi = x.trunc() as i64 as u32 as i32;
                    let v = if s < 0 {
                        let sh = (-s) as u32;
                        if sh >= 32 { 0 } else { (xi as u32) << sh }
                    } else if s >= 32 {
                        if xi < 0 { u32::MAX } else { 0 }
                    } else {
                        (xi >> (s as u32)) as u32
                    };
                    ConstVal::Num(v as f64)
                }
                IrBinOp::BitLrotate => {
                    let xu = x.trunc() as i64 as u32;
                    let sh = (*y as i64).rem_euclid(32) as u32;
                    ConstVal::Num(xu.rotate_left(sh) as f64)
                }
                IrBinOp::BitRrotate => {
                    let xu = x.trunc() as i64 as u32;
                    let sh = (*y as i64).rem_euclid(32) as u32;
                    ConstVal::Num(xu.rotate_right(sh) as f64)
                }
                _ => return None,
            };
            Some(res)
        }
        (ConstVal::Str(sa), ConstVal::Str(sb)) => match op {
            IrBinOp::Concat if sa.len() + sb.len() <= 4096 => {
                let mut out = Vec::with_capacity(sa.len() + sb.len());
                out.extend_from_slice(sa);
                out.extend_from_slice(sb);
                Some(ConstVal::Str(out))
            }
            IrBinOp::Eq => Some(ConstVal::Bool(sa == sb)),
            IrBinOp::Ne => Some(ConstVal::Bool(sa != sb)),
            _ => None,
        },
        (ConstVal::Bool(a), ConstVal::Bool(b)) => match op {
            IrBinOp::Eq => Some(ConstVal::Bool(a == b)),
            IrBinOp::Ne => Some(ConstVal::Bool(a != b)),
            _ => None,
        },
        (ConstVal::Nil, ConstVal::Nil) => match op {
            IrBinOp::Eq => Some(ConstVal::Bool(true)),
            IrBinOp::Ne => Some(ConstVal::Bool(false)),
            _ => None,
        },
        _ => None,
    }
}

pub fn fold_const_unop(op: IrUnOp, a: &ConstVal) -> Option<ConstVal> {
    match (op, a) {
        (IrUnOp::Neg, ConstVal::Num(x)) => Some(ConstVal::Num(-x)),
        (IrUnOp::Not, ConstVal::Nil) | (IrUnOp::Not, ConstVal::Bool(false)) => {
            Some(ConstVal::Bool(true))
        }
        (IrUnOp::Not, ConstVal::Bool(true))
        | (IrUnOp::Not, ConstVal::Num(_))
        | (IrUnOp::Not, ConstVal::Str(_))
        | (IrUnOp::Not, ConstVal::ProtoRef(_)) => Some(ConstVal::Bool(false)),
        (IrUnOp::Len, ConstVal::Str(s)) => Some(ConstVal::Num(s.len() as f64)),
        (IrUnOp::BitNot, ConstVal::Num(x)) => {
            Some(ConstVal::Num((!(x.trunc() as i64 as u32)) as f64))
        }
        (IrUnOp::ToU32, ConstVal::Num(x)) => {
            if x.is_nan() {
                Some(ConstVal::Num(0.0))
            } else {
                Some(ConstVal::Num((x.rem_euclid(4_294_967_296.0)).floor()))
            }
        }
        _ => None,
    }
}

fn fold_const_builtin(builtin: BuiltinId, args: &[IrVal]) -> Option<ConstVal> {
    match builtin {
        BuiltinId::Bit32Bxor
        | BuiltinId::Bit32Band
        | BuiltinId::Bit32Bor
        | BuiltinId::Bit32Lshift
        | BuiltinId::Bit32Rshift
        | BuiltinId::Bit32Arshift
        | BuiltinId::Bit32Lrotate
        | BuiltinId::Bit32Rrotate => {
            let bop = IrBinOp::from_bit32(builtin)?;
            if args.len() == 2 {
                if let (IrVal::Const(a), IrVal::Const(b)) = (&args[0], &args[1]) {
                    return fold_const_binop(bop, a, b);
                }
            }
            None
        }
        BuiltinId::Bit32Bnot => {
            if let Some(IrVal::Const(a)) = args.first() {
                return fold_const_unop(IrUnOp::BitNot, a);
            }
            None
        }
        BuiltinId::MathFloor => {
            if let Some(IrVal::Const(ConstVal::Num(x))) = args.first() {
                return Some(ConstVal::Num(x.floor()));
            }
            None
        }
        BuiltinId::MathCeil => {
            if let Some(IrVal::Const(ConstVal::Num(x))) = args.first() {
                return Some(ConstVal::Num(x.ceil()));
            }
            None
        }
        BuiltinId::MathAbs => {
            if let Some(IrVal::Const(ConstVal::Num(x))) = args.first() {
                return Some(ConstVal::Num(x.abs()));
            }
            None
        }
        BuiltinId::StringLen => {
            if let Some(IrVal::Const(ConstVal::Str(s))) = args.first() {
                return Some(ConstVal::Num(s.len() as f64));
            }
            None
        }
        BuiltinId::StringChar => {
            if args.len() <= 256 {
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    let IrVal::Const(ConstVal::Num(n)) = a else {
                        return None;
                    };
                    if !n.is_finite() || *n < 0.0 || *n > 255.0 {
                        return None;
                    }
                    out.push(*n as u8);
                }
                return Some(ConstVal::Str(out));
            }
            None
        }
        BuiltinId::Tonumber => {
            if args.len() == 1 {
                if let IrVal::Const(ConstVal::Num(n)) = args[0] {
                    return Some(ConstVal::Num(n));
                }
            }
            None
        }
        _ => None,
    }
}

pub fn fold_const_cond(cond: &IrCond) -> Option<bool> {
    match cond {
        IrCond::Truthy(IrVal::Const(ConstVal::Nil | ConstVal::Bool(false))) => Some(false),
        IrCond::Truthy(IrVal::Const(
            ConstVal::Bool(true) | ConstVal::Num(_) | ConstVal::Str(_) | ConstVal::ProtoRef(_),
        )) => Some(true),
        IrCond::Falsy(v) => fold_const_cond(&IrCond::Truthy(v.clone())).map(|b| !b),
        IrCond::Cmp {
            op,
            lhs: IrVal::Const(a),
            rhs: IrVal::Const(b),
        } => match fold_const_binop(*op, a, b) {
            Some(ConstVal::Bool(res)) => Some(res),
            _ => None,
        },
        _ => None,
    }
}

pub fn is_pure_builtin(b: BuiltinId) -> bool {
    matches!(
        b,
        BuiltinId::Bit32Band
            | BuiltinId::Bit32Bnot
            | BuiltinId::Bit32Bor
            | BuiltinId::Bit32Btest
            | BuiltinId::Bit32Bxor
            | BuiltinId::Bit32Countlz
            | BuiltinId::Bit32Countrz
            | BuiltinId::Bit32Extract
            | BuiltinId::Bit32Lrotate
            | BuiltinId::Bit32Lshift
            | BuiltinId::Bit32Replace
            | BuiltinId::Bit32Rrotate
            | BuiltinId::Bit32Rshift
            | BuiltinId::Bit32Byteswap
            | BuiltinId::MathAbs
            | BuiltinId::MathCeil
            | BuiltinId::MathClamp
            | BuiltinId::MathCos
            | BuiltinId::MathExp
            | BuiltinId::MathFloor
            | BuiltinId::MathFmod
            | BuiltinId::MathFrexp
            | BuiltinId::MathLdexp
            | BuiltinId::MathLog
            | BuiltinId::MathMax
            | BuiltinId::MathMin
            | BuiltinId::MathModf
            | BuiltinId::MathPow
            | BuiltinId::MathRound
            | BuiltinId::MathSign
            | BuiltinId::MathSin
            | BuiltinId::MathSqrt
            | BuiltinId::MathTan
            | BuiltinId::StringByte
            | BuiltinId::StringChar
            | BuiltinId::StringFind
            | BuiltinId::StringFormat
            | BuiltinId::StringGmatch
            | BuiltinId::StringGsub
            | BuiltinId::StringLen
            | BuiltinId::StringLower
            | BuiltinId::StringMatch
            | BuiltinId::StringPack
            | BuiltinId::StringPacksize
            | BuiltinId::StringRep
            | BuiltinId::StringReverse
            | BuiltinId::StringSplit
            | BuiltinId::StringSub
            | BuiltinId::StringUnpack
            | BuiltinId::StringUpper
            | BuiltinId::TableCreate
            | BuiltinId::TablePack
            | BuiltinId::TableConcat
            | BuiltinId::TableUnpack
            | BuiltinId::TableClone
            | BuiltinId::TableFind
            | BuiltinId::TableGetn
            | BuiltinId::TableMaxn
            | BuiltinId::BufferCreate
            | BuiltinId::BufferFromstring
            | BuiltinId::BufferLen
            | BuiltinId::BufferTostring
            | BuiltinId::BufferReadu8
            | BuiltinId::BufferReadi8
            | BuiltinId::BufferReadu16
            | BuiltinId::BufferReadi16
            | BuiltinId::BufferReadu32
            | BuiltinId::BufferReadi32
            | BuiltinId::BufferReadf32
            | BuiltinId::BufferReadf64
            | BuiltinId::BufferReadstring
            | BuiltinId::BufferReadbits
            | BuiltinId::Vector2New
            | BuiltinId::Vector3New
            | BuiltinId::VectorCreate
            | BuiltinId::Color3New
            | BuiltinId::Color3FromRgb
            | BuiltinId::Color3FromHsv
            | BuiltinId::UDimNew
            | BuiltinId::UDim2New
            | BuiltinId::RectNew
            | BuiltinId::CFrameNew
            | BuiltinId::Type
            | BuiltinId::Typeof
            | BuiltinId::Tonumber
            | BuiltinId::Tostring
            | BuiltinId::Select
            | BuiltinId::Rawequal
            | BuiltinId::Rawget
            | BuiltinId::Rawlen
            | BuiltinId::Getmetatable
    )
}

// ============================================================================
// Flow-Sensitive Backward Liveness Dead-Store Elimination
// ============================================================================

fn op_is_dead_eliminable(op: &IrOp) -> bool {
    match op {
        IrOp::Move { .. }
        | IrOp::BinOp { .. }
        | IrOp::UnOp { .. }
        | IrOp::GetKey { .. }
        | IrOp::GetUpval { .. }
        | IrOp::NewTable { .. }
        | IrOp::PackRange { .. }
        | IrOp::PackSlice { .. }
        | IrOp::LoadGlobal { .. }
        | IrOp::GetTable { .. }
        | IrOp::GetUpvalTable { .. }
        | IrOp::MethodPrep { .. }
        | IrOp::NewClosure { .. } => true,
        IrOp::BuiltinCall {
            dst: Some(_),
            builtin,
            ..
        } => is_pure_builtin(*builtin),
        _ => false,
    }
}

fn backward_liveness_dse(func: &mut IrFunc, captured_open: &HashSet<u32>) -> bool {
    if func_has_dyn_reg(func) {
        return false;
    }
    let n = func.blocks.len();
    if n == 0 {
        return false;
    }

    // 1. Compute per-block `use` (upward-exposed reads) and `def` (unconditional writes)
    let mut b_use: Vec<FxHashSet<u32>> = vec![FxHashSet::default(); n];
    let mut b_def: Vec<FxHashSet<u32>> = vec![FxHashSet::default(); n];
    let mut dummy_dyn = false;
    let mut reads_buf: HashSet<u32> = HashSet::new();
    let mut defined: FxHashSet<u32> = FxHashSet::default();

    for bb in &func.blocks {
        defined.clear();
        for (_, op) in &bb.ops {
            reads_buf.clear();
            collect_op_read_regs(op, &mut reads_buf, &mut dummy_dyn);
            if matches!(op, IrOp::Call { .. } | IrOp::MethodCall { .. }) {
                reads_buf.extend(captured_open.iter().copied());
            }
            for &r in &reads_buf {
                if !defined.contains(&r) {
                    b_use[bb.id].insert(r);
                }
            }
            for_each_op_written_reg(op, |w| {
                defined.insert(w);
                b_def[bb.id].insert(w);
            });
        }
        reads_buf.clear();
        collect_term_read_regs(&bb.term, &mut reads_buf, &mut dummy_dyn);
        if matches!(bb.term, Terminator::TailCall { .. } | Terminator::Return(_)) {
            reads_buf.extend(captured_open.iter().copied());
        }
        for &r in &reads_buf {
            if !defined.contains(&r) {
                b_use[bb.id].insert(r);
            }
        }
    }

    // 2. Fixed-point backward liveness over reverse RPO (post-order)
    let (mut order, _) = compute_rpo_and_preds(func);
    order.reverse();

    let mut live_in: Vec<FxHashSet<u32>> = vec![FxHashSet::default(); n];
    let mut live_out: Vec<FxHashSet<u32>> = vec![FxHashSet::default(); n];

    for _ in 0..64 {
        let mut any = false;
        for &b in &order {
            let mut lo = FxHashSet::default();
            for s in func.blocks[b].term.successors() {
                if s < n {
                    lo.extend(live_in[s].iter().copied());
                }
            }
            let mut li = b_use[b].clone();
            for &r in &lo {
                if !b_def[b].contains(&r) {
                    li.insert(r);
                }
            }
            if li.len() != live_in[b].len() || lo.len() != live_out[b].len() {
                live_in[b] = li;
                live_out[b] = lo;
                any = true;
            }
        }
        if !any {
            break;
        }
    }

    // 3. Reverse walk each block, removing dead pure ops & trimming dead call returns
    let mut changed = false;
    for b in 0..n {
        let mut live = live_out[b].clone();
        reads_buf.clear();
        collect_term_read_regs(&func.blocks[b].term, &mut reads_buf, &mut dummy_dyn);
        if matches!(
            func.blocks[b].term,
            Terminator::TailCall { .. } | Terminator::Return(_)
        ) {
            reads_buf.extend(captured_open.iter().copied());
        }
        live.extend(reads_buf.iter().copied());

        let ops_len = func.blocks[b].ops.len();
        let mut keep = vec![true; ops_len];

        for i in (0..ops_len).rev() {
            let op = &mut func.blocks[b].ops[i].1;

            // Dead pure op whose outputs are all dead -> delete!
            if op_is_dead_eliminable(op) {
                let mut any_written = false;
                let mut any_live = false;
                for_each_op_written_reg(op, |w| {
                    any_written = true;
                    if live.contains(&w) {
                        any_live = true;
                    }
                });
                if any_written && !any_live {
                    keep[i] = false;
                    changed = true;
                    continue;
                }
            }

            // Trim unused return registers on Call / MethodCall so `v4 = foo()` becomes `foo()`
            match op {
                IrOp::Call { rets, .. } | IrOp::MethodCall { rets, .. } => {
                    let old_rets = rets.clone();
                    match rets {
                        CallRets::Single(d) | CallRets::Pack(d) if !live.contains(d) => {
                            *rets = CallRets::None;
                        }
                        CallRets::Multi(ds) => {
                            while ds.last().map_or(false, |d| !live.contains(d)) {
                                ds.pop();
                            }
                            if ds.is_empty() {
                                *rets = CallRets::None;
                            } else if ds.len() == 1 {
                                *rets = CallRets::Single(ds[0]);
                            }
                        }
                        _ => {}
                    }
                    if *rets != old_rets {
                        changed = true;
                    }
                }
                _ => {}
            }

            // Update `live` backwards: remove written regs, add read regs
            for_each_op_written_reg(op, |w| {
                live.remove(&w);
            });
            reads_buf.clear();
            collect_op_read_regs(op, &mut reads_buf, &mut dummy_dyn);
            if matches!(op, IrOp::Call { .. } | IrOp::MethodCall { .. }) {
                reads_buf.extend(captured_open.iter().copied());
            }
            live.extend(reads_buf.iter().copied());
        }

        if keep.iter().any(|&k| !k) {
            let mut idx = 0;
            func.blocks[b].ops.retain(|_| {
                let k = keep[idx];
                idx += 1;
                k
            });
        }
    }

    changed
}

/// Eliminate non-escaping local tables (`NewTable` / `table.create`) that are ONLY ever written
/// via `SetTable { tbl: Reg(t), .. }` and NEVER read, indexed, passed, returned, or stored anywhere!
fn eliminate_dead_local_tables(func: &mut IrFunc, captured_open: &HashSet<u32>) -> bool {
    if func_has_dyn_reg(func) {
        return false;
    }
    let mut table_defs: HashSet<u32> = HashSet::new();
    let mut non_table_defs: HashSet<u32> = HashSet::new();
    let mut escaped_or_read: HashSet<u32> = captured_open.clone();
    let mut dummy_dyn = false;

    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            match op {
                IrOp::NewTable { dst } => {
                    table_defs.insert(*dst);
                }
                IrOp::BuiltinCall {
                    dst: Some(d),
                    builtin: BuiltinId::TableCreate,
                    args,
                } => {
                    table_defs.insert(*d);
                    for a in args {
                        collect_val_regs_simple(a, &mut escaped_or_read);
                    }
                }
                IrOp::SetTable {
                    tbl: IrVal::Reg(tr),
                    key,
                    val,
                } => {
                    // Only `key` and `val` count as reads/escapes; `tbl` being written is NOT an escape!
                    collect_val_regs_simple(key, &mut escaped_or_read);
                    collect_val_regs_simple(val, &mut escaped_or_read);
                    let _ = tr;
                }
                IrOp::SetListFixed {
                    tbl: IrVal::Reg(_),
                    elems,
                    vararg_reg,
                    ..
                } => {
                    for e in elems {
                        collect_val_regs_simple(e, &mut escaped_or_read);
                    }
                    if let Some(vr) = vararg_reg {
                        escaped_or_read.insert(*vr);
                    }
                }
                _ => {
                    for w in op_written_regs(op) {
                        non_table_defs.insert(w);
                    }
                    collect_op_read_regs(op, &mut escaped_or_read, &mut dummy_dyn);
                }
            }
        }
        collect_term_read_regs(&bb.term, &mut escaped_or_read, &mut dummy_dyn);
    }

    let dead_tables: HashSet<u32> = table_defs
        .into_iter()
        .filter(|r| !non_table_defs.contains(r) && !escaped_or_read.contains(r))
        .collect();
    if dead_tables.is_empty() {
        return false;
    }

    let mut changed = false;
    for bb in &mut func.blocks {
        let before = bb.ops.len();
        bb.ops.retain(|(_, op)| match op {
            IrOp::NewTable { dst } => !dead_tables.contains(dst),
            IrOp::BuiltinCall {
                dst: Some(d),
                builtin: BuiltinId::TableCreate,
                ..
            } => !dead_tables.contains(d),
            IrOp::SetTable {
                tbl: IrVal::Reg(tr),
                ..
            } => !dead_tables.contains(tr),
            IrOp::SetListFixed {
                tbl: IrVal::Reg(tr),
                ..
            } => !dead_tables.contains(tr),
            _ => true,
        });
        if bb.ops.len() != before {
            changed = true;
        }
    }
    changed
}

fn collect_val_regs_simple(v: &IrVal, out: &mut HashSet<u32>) {
    match v {
        IrVal::Reg(r) => {
            out.insert(*r);
        }
        IrVal::DynReg(a, b) => {
            collect_val_regs_simple(a, out);
            collect_val_regs_simple(b, out);
        }
        _ => {}
    }
}

// ============================================================================
// Disjoint Live-Range Web Splitting (Reaching Definitions + Union-Find)
// ============================================================================

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Split multi-definition VM registers into independent virtual registers whenever their live ranges
/// (webs of reaching definitions connected through shared use sites) are disjoint.
fn split_live_range_webs(func: &mut IrFunc, captured_open: &HashSet<u32>) -> bool {
    if func_has_dyn_reg(func) || func.blocks.is_empty() {
        return false;
    }

    // 1. Collect pinned registers (contiguous range operands, loops, open captures, vararg loads, unfused MethodPrep)
    let mut pinned: HashSet<u32> = captured_open.clone();
    let mut max_reg: u32 = 0;

    let bump_max = |r: u32, max_r: &mut u32| {
        if r < 100_000 && r > *max_r {
            *max_r = r;
        }
    };

    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            for w in op_written_regs(op) {
                bump_max(w, &mut max_reg);
            }
            let mut reads = HashSet::new();
            let mut d = false;
            collect_op_read_regs(op, &mut reads, &mut d);
            for r in reads {
                bump_max(r, &mut max_reg);
            }
            match op {
                IrOp::SetList {
                    tbl_reg,
                    start_reg,
                    count,
                    vararg_reg,
                    ..
                } => {
                    pinned.insert(*tbl_reg);
                    let c = (*count).min(MAX_REG_RANGE);
                    for r in *start_reg..start_reg.saturating_add(c) {
                        pinned.insert(r);
                    }
                    if let Some(vr) = vararg_reg {
                        pinned.insert(*vr);
                    }
                }
                IrOp::PackRange {
                    start_reg, end_reg, ..
                } => {
                    if start_reg <= end_reg {
                        let cap = (*end_reg).min(start_reg.saturating_add(MAX_REG_RANGE));
                        for r in *start_reg..=cap {
                            pinned.insert(r);
                        }
                    }
                }
                IrOp::VarargLoad {
                    base_reg,
                    count,
                    pack_rest,
                } => {
                    let c = (*count).min(MAX_REG_RANGE);
                    for r in *base_reg..base_reg.saturating_add(c + u32::from(*pack_rest)) {
                        pinned.insert(r);
                    }
                }
                IrOp::MethodPrep { dst_base, .. } => {
                    pinned.insert(*dst_base);
                    pinned.insert(dst_base.saturating_add(1));
                }
                IrOp::ForNumPrep { base_reg } | IrOp::ForGenPrep { base_reg, .. } => {
                    pinned.insert(*base_reg);
                    pinned.insert(base_reg.saturating_add(1));
                    pinned.insert(base_reg.saturating_add(2));
                }
                IrOp::Call { args, rets, .. } | IrOp::MethodCall { args, rets, .. } => {
                    pin_range_call_args(args, &mut pinned);
                    if let CallRets::Range { base, count } = rets {
                        let c = (*count).min(MAX_REG_RANGE);
                        for r in *base..base.saturating_add(c) {
                            pinned.insert(r);
                        }
                    }
                }
                IrOp::NewClosure { upvals, .. } => {
                    for uv in upvals {
                        if let UpvalCaptureSpec::VarargRange { reg, len } = uv {
                            let c = (*len).min(MAX_REG_RANGE);
                            for r in *reg..reg.saturating_add(c) {
                                pinned.insert(r);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        match &bb.term {
            Terminator::ForNumStep { var_reg, .. } => {
                pinned.insert(*var_reg);
            }
            Terminator::ForGenStep {
                base_reg, var_regs, ..
            } => {
                pinned.insert(*base_reg);
                pinned.insert(base_reg.saturating_add(1));
                pinned.insert(base_reg.saturating_add(2));
                for &vr in var_regs {
                    pinned.insert(vr);
                }
            }
            Terminator::TailCall { args, .. } => pin_range_call_args(args, &mut pinned),
            Terminator::Return(ReturnVals::Range { base, end }) if base <= end => {
                let cap = (*end).min(base.saturating_add(MAX_REG_RANGE));
                for r in *base..=cap {
                    pinned.insert(r);
                }
            }
            _ => {}
        }
    }

    // 2. Count definitions per register; include implicit entry def for parameter registers
    //    so a parameter overwritten later in a disjoint live range splits cleanly into its own variable.
    let mut def_counts: HashMap<u32, usize> = HashMap::new();
    let param_base = crate::opt::find_param_base(func);
    for i in 0..func.num_params.min(MAX_REG_RANGE) {
        let pr = param_base.saturating_add(i);
        if !pinned.contains(&pr) {
            *def_counts.entry(pr).or_insert(0) += 1;
        }
    }
    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            for w in op_written_regs(op) {
                if !pinned.contains(&w) {
                    *def_counts.entry(w).or_insert(0) += 1;
                }
            }
        }
    }
    let candidates: HashSet<u32> = def_counts
        .into_iter()
        .filter(|&(_, cnt)| cnt >= 2)
        .map(|(r, _)| r)
        .collect();
    if candidates.is_empty() {
        return false;
    }

    // 3. Assign per-register local DefIds:
    //    `0` is always the implicit entry/param def for every candidate reg `r`.
    //    Explicit defs `(bb, op_idx)` get IDs `1..=k`.
    let mut reg_def_ids: HashMap<u32, HashMap<(BlockId, usize), usize>> = HashMap::new();
    let mut reg_num_defs: HashMap<u32, usize> = HashMap::new();
    for &r in &candidates {
        reg_def_ids.insert(r, HashMap::new());
        reg_num_defs.insert(r, 1); // 0 reserved for entry def
    }
    for bb in &func.blocks {
        for (oi, (_, op)) in bb.ops.iter().enumerate() {
            for w in op_written_regs(op) {
                if candidates.contains(&w) {
                    let next_id = reg_num_defs.get_mut(&w).unwrap();
                    let id = *next_id;
                    *next_id += 1;
                    reg_def_ids.get_mut(&w).unwrap().insert((bb.id, oi), id);
                }
            }
        }
    }

    // 4. Compute per-block `last_def[b][r]` and reaching definitions (`reach_in[b][r]`, `reach_out[b][r]`)
    let n = func.blocks.len();
    let mut last_def: Vec<HashMap<u32, usize>> = vec![HashMap::new(); n];
    for bb in &func.blocks {
        for (oi, (_, op)) in bb.ops.iter().enumerate() {
            for w in op_written_regs(op) {
                if let Some(m) = reg_def_ids.get(&w) {
                    if let Some(&did) = m.get(&(bb.id, oi)) {
                        last_def[bb.id].insert(w, did);
                    }
                }
            }
        }
    }

    let (rpo, preds) = compute_rpo_and_preds(func);
    let mut reach_in: Vec<HashMap<u32, Vec<usize>>> = vec![HashMap::new(); n];
    let mut reach_out: Vec<HashMap<u32, Vec<usize>>> = vec![HashMap::new(); n];

    // Seed entry block with implicit def `0` for all candidate registers
    if func.entry < n {
        for &r in &candidates {
            reach_in[func.entry].insert(r, vec![0]);
        }
    }

    for _ in 0..64 {
        let mut any = false;
        for &b in &rpo {
            let mut rin = if b == func.entry {
                reach_in[b].clone()
            } else {
                HashMap::new()
            };
            for &p in &preds[b] {
                for (&r, defs) in &reach_out[p] {
                    let entry = rin.entry(r).or_default();
                    for &d in defs {
                        if let Err(pos) = entry.binary_search(&d) {
                            entry.insert(pos, d);
                        }
                    }
                }
            }
            let mut rout = rin.clone();
            for (&r, &ld) in &last_def[b] {
                rout.insert(r, vec![ld]);
            }
            if rin != reach_in[b] || rout != reach_out[b] {
                reach_in[b] = rin;
                reach_out[b] = rout;
                any = true;
            }
        }
        if !any {
            break;
        }
    }

    // 5. Build Union-Find webs per candidate register by unioning all reaching defs at every use site
    let mut ufs: HashMap<u32, UnionFind> = candidates
        .iter()
        .map(|&r| (r, UnionFind::new(reg_num_defs[&r])))
        .collect();
    let mut dummy_dyn = false;

    for bb in &func.blocks {
        let mut cur_def: HashMap<u32, Vec<usize>> = reach_in[bb.id].clone();
        for (oi, (_, op)) in bb.ops.iter().enumerate() {
            let mut reads = HashSet::new();
            collect_op_read_regs(op, &mut reads, &mut dummy_dyn);
            for r in reads {
                if let Some(uf) = ufs.get_mut(&r) {
                    if let Some(defs) = cur_def.get(&r) {
                        if defs.len() >= 2 {
                            let d0 = defs[0];
                            for &dk in &defs[1..] {
                                uf.union(d0, dk);
                            }
                        }
                    }
                }
            }
            for w in op_written_regs(op) {
                if let Some(m) = reg_def_ids.get(&w) {
                    if let Some(&did) = m.get(&(bb.id, oi)) {
                        cur_def.insert(w, vec![did]);
                    }
                }
            }
        }
        let mut tread = HashSet::new();
        collect_term_read_regs(&bb.term, &mut tread, &mut dummy_dyn);
        for r in tread {
            if let Some(uf) = ufs.get_mut(&r) {
                if let Some(defs) = cur_def.get(&r) {
                    if defs.len() >= 2 {
                        let d0 = defs[0];
                        for &dk in &defs[1..] {
                            uf.union(d0, dk);
                        }
                    }
                }
            }
        }
    }

    // 6. Allocate fresh virtual register IDs for every distinct web (>1 web per candidate reg)
    //    Keep the entry web (root of DefId 0) on the original register `r` so parameters never move!
    let mut next_vreg = max_reg.saturating_add(1).max(1);
    let mut def_to_vreg: HashMap<(u32, usize), u32> = HashMap::new();
    let mut split_regs: HashSet<u32> = HashSet::new();

    let mut sorted_cands: Vec<u32> = candidates.into_iter().collect();
    sorted_cands.sort_unstable();

    for r in sorted_cands {
        let num_defs = reg_num_defs[&r];
        let uf = ufs.get_mut(&r).unwrap();
        let entry_root = uf.find(0);
        let mut root_to_vreg: HashMap<usize, u32> = HashMap::new();
        root_to_vreg.insert(entry_root, r);

        let mut distinct_roots = HashSet::new();
        for did in 1..num_defs {
            distinct_roots.insert(uf.find(did));
        }
        // Only rewrite `r` if there is at least one web distinct from entry_root (or >= 2 webs)
        if distinct_roots.len() <= 1 && distinct_roots.contains(&entry_root) {
            continue;
        }
        split_regs.insert(r);
        for did in 0..num_defs {
            let root = uf.find(did);
            let vr = *root_to_vreg.entry(root).or_insert_with(|| {
                // Skip the 100_000 temp range so split webs get normal clean names!
                if next_vreg >= 99_000 && next_vreg < 200_000 {
                    next_vreg = 200_000;
                }
                let v = next_vreg;
                next_vreg += 1;
                v
            });
            def_to_vreg.insert((r, did), vr);
        }
    }

    if split_regs.is_empty() {
        return false;
    }

    // 7. Rewrite every read and write of every split register using its reaching web's vreg!
    for b in 0..n {
        let mut cur_def: HashMap<u32, Vec<usize>> = reach_in[b].clone();
        let bb = &mut func.blocks[b];

        for (oi, (_, op)) in bb.ops.iter_mut().enumerate() {
            // Rewrite reads first using `cur_def`
            let map_read = |r: u32| -> u32 {
                if !split_regs.contains(&r) {
                    return r;
                }
                if let Some(defs) = cur_def.get(&r) {
                    if let Some(&d0) = defs.first() {
                        if let Some(&vr) = def_to_vreg.get(&(r, d0)) {
                            return vr;
                        }
                    }
                }
                r
            };
            rewrite_op_reads(op, &map_read);

            // Rewrite writes and advance `cur_def`
            let orig_written = op_written_regs(op);
            let mut write_map: HashMap<u32, u32> = HashMap::new();
            for w in orig_written {
                if split_regs.contains(&w) {
                    if let Some(&did) = reg_def_ids.get(&w).and_then(|m| m.get(&(b, oi))) {
                        if let Some(&vr) = def_to_vreg.get(&(w, did)) {
                            write_map.insert(w, vr);
                        }
                        cur_def.insert(w, vec![did]);
                    }
                }
            }
            if !write_map.is_empty() {
                rewrite_op_writes(op, &write_map);
            }
        }

        let map_read = |r: u32| -> u32 {
            if !split_regs.contains(&r) {
                return r;
            }
            if let Some(defs) = cur_def.get(&r) {
                if let Some(&d0) = defs.first() {
                    if let Some(&vr) = def_to_vreg.get(&(r, d0)) {
                        return vr;
                    }
                }
            }
            r
        };
        rewrite_term_reads(&mut bb.term, &map_read);
    }

    true
}

fn pin_range_call_args(args: &CallArgs, pinned: &mut HashSet<u32>) {
    match args {
        CallArgs::Range { base, count } => {
            let c = (*count).min(MAX_REG_RANGE);
            for r in *base..base.saturating_add(c) {
                pinned.insert(r);
            }
        }
        CallArgs::RangeOpen {
            base,
            fixed_count,
            pack_reg,
        } => {
            let c = (*fixed_count).min(MAX_REG_RANGE);
            for r in *base..base.saturating_add(c) {
                pinned.insert(r);
            }
            pinned.insert(*pack_reg);
        }
        CallArgs::Fixed(_) | CallArgs::RangeWithPack { .. } => {}
    }
}

fn rewrite_val<F: Fn(u32) -> u32>(v: &mut IrVal, f: &F) {
    match v {
        IrVal::Reg(r) => *r = f(*r),
        IrVal::DynReg(a, b) => {
            rewrite_val(a, f);
            rewrite_val(b, f);
        }
        _ => {}
    }
}

fn rewrite_call_args<F: Fn(u32) -> u32>(args: &mut CallArgs, f: &F) {
    match args {
        CallArgs::Fixed(vs) => {
            for v in vs {
                rewrite_val(v, f);
            }
        }
        CallArgs::RangeWithPack { fixed, pack_reg } => {
            for v in fixed {
                rewrite_val(v, f);
            }
            *pack_reg = f(*pack_reg);
        }
        CallArgs::Range { .. } | CallArgs::RangeOpen { .. } => {}
    }
}

fn rewrite_op_reads<F: Fn(u32) -> u32>(op: &mut IrOp, f: &F) {
    match op {
        IrOp::Move { src, .. } => rewrite_val(src, f),
        IrOp::MoveDyn {
            dst_base,
            dst_off,
            src,
        } => {
            rewrite_val(dst_base, f);
            rewrite_val(dst_off, f);
            rewrite_val(src, f);
        }
        IrOp::LoadGlobal { key, .. } => rewrite_val(key, f),
        IrOp::SetGlobal { key, val } => {
            rewrite_val(key, f);
            rewrite_val(val, f);
        }
        IrOp::GetTable { tbl, key, .. } => {
            rewrite_val(tbl, f);
            rewrite_val(key, f);
        }
        IrOp::SetTable { tbl, key, val } => {
            rewrite_val(tbl, f);
            rewrite_val(key, f);
            rewrite_val(val, f);
        }
        IrOp::SetListFixed {
            tbl,
            elems,
            vararg_reg,
            ..
        } => {
            rewrite_val(tbl, f);
            for e in elems {
                rewrite_val(e, f);
            }
            if let Some(vr) = vararg_reg {
                *vr = f(*vr);
            }
        }
        IrOp::BinOp { lhs, rhs, .. } => {
            rewrite_val(lhs, f);
            rewrite_val(rhs, f);
        }
        IrOp::UnOp { val, .. } => rewrite_val(val, f),
        IrOp::BuiltinCall { args, .. } => {
            for a in args {
                rewrite_val(a, f);
            }
        }
        IrOp::MethodPrep { obj, method, .. } => {
            rewrite_val(obj, f);
            rewrite_val(method, f);
        }
        IrOp::Call { func, args, .. } => {
            rewrite_val(func, f);
            rewrite_call_args(args, f);
        }
        IrOp::MethodCall { obj, args, .. } => {
            rewrite_val(obj, f);
            rewrite_call_args(args, f);
        }
        IrOp::PackSlice { src_pack_reg, .. } => *src_pack_reg = f(*src_pack_reg),
        IrOp::SetUpval { val, .. } => rewrite_val(val, f),
        IrOp::GetUpvalTable { key, .. } => rewrite_val(key, f),
        IrOp::SetUpvalTable { key, val, .. } => {
            rewrite_val(key, f);
            rewrite_val(val, f);
        }
        IrOp::NewClosure { upvals, .. } => {
            for uv in upvals {
                if let UpvalCaptureSpec::CopyReg(r) = uv {
                    *r = f(*r);
                }
            }
        }
        IrOp::SetKey { val, .. } => rewrite_val(val, f),
        _ => {}
    }
}

fn rewrite_op_writes(op: &mut IrOp, map: &HashMap<u32, u32>) {
    let m = |r: &mut u32| {
        if let Some(&nr) = map.get(r) {
            *r = nr;
        }
    };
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
        | IrOp::GetKey { dst, .. } => m(dst),
        IrOp::BuiltinCall { dst: Some(d), .. } => m(d),
        IrOp::Call { rets, .. } | IrOp::MethodCall { rets, .. } => match rets {
            CallRets::Single(d) | CallRets::Pack(d) => m(d),
            CallRets::Multi(ds) => {
                for d in ds {
                    m(d);
                }
            }
            CallRets::None | CallRets::Range { .. } => {}
        },
        _ => {}
    }
}

fn rewrite_term_reads<F: Fn(u32) -> u32>(term: &mut Terminator, f: &F) {
    match term {
        Terminator::CondJump { cond, .. } => match cond {
            IrCond::Truthy(v) | IrCond::Falsy(v) => rewrite_val(v, f),
            IrCond::Cmp { lhs, rhs, .. } => {
                rewrite_val(lhs, f);
                rewrite_val(rhs, f);
            }
        },
        Terminator::Return(rv) => match rv {
            ReturnVals::Fixed(vs) => {
                for v in vs {
                    rewrite_val(v, f);
                }
            }
            ReturnVals::Pack(r) => *r = f(*r),
            ReturnVals::FixedPlusPack { fixed, pack_reg } => {
                for v in fixed {
                    rewrite_val(v, f);
                }
                *pack_reg = f(*pack_reg);
            }
            ReturnVals::Empty | ReturnVals::Range { .. } => {}
        },
        Terminator::TailCall { func, args } => {
            rewrite_val(func, f);
            rewrite_call_args(args, f);
        }
        Terminator::IndirectJump { reg, .. } => *reg = f(*reg),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, IrFunc};

    #[test]
    fn flow_sensitive_open_upval_folds_truthy_closure_double_not() {
        // bb0: r13 = NewClosure(proto=10, upvals=[CopyReg(1)]); Call(r13); CondJump(r11 -> bb1, bb2)
        // bb1: r10 = not r13; r10 = not r10; CondJump(r10 -> bb3, bb4)
        // bb2: r14 = NewClosure(proto=20, upvals=[OpenReg(13)]); Return(Empty)
        // bb3: Return(Fixed([Const(1)]))
        // bb4: Return(Fixed([Const(2)]))
        // Even though bb2 captures OpenReg(13) as a mutated upvalue, bb2 cannot reach bb0/bb1,
        // so r13 stays KnownVal::Truthy at bb1 and `not (not r13)` folds bb1 -> Jump(bb3).
        let mut func = IrFunc {
            proto_id: 1,
            name: "test".into(),
            num_params: 0,
            is_vararg: false,
            num_upvals: 0,
            is_bootstrap: false,
            is_native_jit: false,
            entry: 0,
            total_instrs_lifted: 0,
            unlifted_instrs: 0,
            blocks: vec![
                BasicBlock {
                    id: 0,
                    start_pc: 0,
                    disp_id: 0,
                    ops: vec![
                        (
                            0,
                            IrOp::NewClosure {
                                dst: 13,
                                proto_id: 10,
                                upvals: vec![UpvalCaptureSpec::CopyReg(1)],
                            },
                        ),
                        (
                            1,
                            IrOp::Call {
                                func: IrVal::Reg(13),
                                args: CallArgs::Fixed(vec![]),
                                rets: CallRets::Single(11),
                            },
                        ),
                    ],
                    term: Terminator::CondJump {
                        cond: IrCond::Truthy(IrVal::Reg(11)),
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    start_pc: 10,
                    disp_id: 0,
                    ops: vec![
                        (
                            10,
                            IrOp::UnOp {
                                dst: 10,
                                op: IrUnOp::Not,
                                val: IrVal::Reg(13),
                            },
                        ),
                        (
                            11,
                            IrOp::UnOp {
                                dst: 10,
                                op: IrUnOp::Not,
                                val: IrVal::Reg(10),
                            },
                        ),
                    ],
                    term: Terminator::CondJump {
                        cond: IrCond::Truthy(IrVal::Reg(10)),
                        then_bb: 3,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 2,
                    start_pc: 20,
                    disp_id: 0,
                    ops: vec![(
                        20,
                        IrOp::NewClosure {
                            dst: 14,
                            proto_id: 20,
                            upvals: vec![UpvalCaptureSpec::OpenReg(13)],
                        },
                    )],
                    term: Terminator::Return(ReturnVals::Empty),
                },
                BasicBlock {
                    id: 3,
                    start_pc: 30,
                    disp_id: 0,
                    ops: vec![],
                    term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Const(ConstVal::Num(
                        1.0,
                    ))])),
                },
                BasicBlock {
                    id: 4,
                    start_pc: 40,
                    disp_id: 0,
                    ops: vec![],
                    term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Const(ConstVal::Num(
                        2.0,
                    ))])),
                },
            ],
        };
        let mut mutated: HashMap<ProtoId, HashSet<u32>> = HashMap::new();
        let mut s20 = HashSet::new();
        s20.insert(1);
        mutated.insert(20, s20);

        optimize_func_with(&mut func, Some(&mutated));

        // bb4 (`return 2`) must be unreachable and pruned; only `return 1` survives on the true path.
        let has_ret2 = func.blocks.iter().any(|bb| {
            matches!(
                &bb.term,
                Terminator::Return(ReturnVals::Fixed(vs))
                    if matches!(vs.first(), Some(IrVal::Const(ConstVal::Num(n))) if *n == 2.0)
            )
        });
        assert!(!has_ret2, "opaque-false dead edge to return 2 should be pruned");
        let has_ret1 = func.blocks.iter().any(|bb| {
            matches!(
                &bb.term,
                Terminator::Return(ReturnVals::Fixed(vs))
                    if matches!(vs.first(), Some(IrVal::Const(ConstVal::Num(n))) if *n == 1.0)
            )
        });
        assert!(has_ret1, "taken true edge to return 1 must remain");
    }
}

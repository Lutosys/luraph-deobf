pub mod cleanup;
pub mod dom;

use std::collections::{HashMap, HashSet};

use crate::deser::ProtoId;
use crate::ir::{BlockId, IrFunc, IrVal, Terminator};
use crate::opt::{
    count_global_reg_uses, FuncLowerState, FuncSemInfo, LoweredBlock, OutCapture, OutExpr, OutLhs,
    OutStmt,
};

pub use dom::{CfgAnalysis, IrreducibleScc, NaturalLoop};

#[derive(Clone, Copy)]
struct LoopCtx {
    loop_header: BlockId,
    continue_bb: BlockId,
    break_bb: Option<BlockId>,
    for_body_bb: Option<BlockId>,
}

#[derive(Clone)]
pub struct StructuredFunc {
    pub proto_id: ProtoId,
    pub name: String,
    pub params: Vec<String>,
    pub is_vararg: bool,
    pub is_bootstrap: bool,
    pub is_native_jit: bool,
    pub locals: Vec<String>,
    pub upvals_used: Vec<u32>,
    pub uses_rt: bool,
    pub uses_chunk: bool,
    pub uses_regs_table: bool,
    pub body: Vec<OutStmt>,
}

/// Rewrite Luraph's duplicate bottom-of-loop `ForNumStep` / `ForGenStep` back-edge blocks
/// (sharing `(is_gen, body_bb, exit_bb)` with the loop's canonical entry header) into plain
/// `Terminator::Jump(hdr)`.
///
/// Handles:
/// - Direct `For*Prep -> Jump(hdr)` headers
/// - Intermediate forwarding/scaffolding blocks separating `For*Prep` from `For*Step`
/// - Merged `For*Prep + For*Step` blocks (split into a clean pre-header + empty header so back-edges
///   never re-run prep ops and `for_gen_info`/`for_num_info` can fuse `pairs()`/`ipairs()`)
/// - Loops with no `For*Prep` op (identifies the entry header as the `For*Step` reachable from
///   `func.entry` without passing through `body_bb`)
pub fn normalize_duplicate_for_steps_in_place(func: &mut IrFunc) -> bool {
    use crate::ir::BasicBlock;

    let n = func.blocks.len();
    if n == 0 {
        return false;
    }

    let is_scaffolding_only = |bb: &BasicBlock| -> bool {
        bb.ops.iter().all(|(_, op)| {
            matches!(
                op,
                crate::ir::IrOp::Nop
                    | crate::ir::IrOp::SetKey { .. }
                    | crate::ir::IrOp::CloseUpvals { .. }
                    | crate::ir::IrOp::ForPop
                    | crate::ir::IrOp::ClearRegs { .. }
            )
        })
    };

    // 1. Group every ForNumStep / ForGenStep block by `(is_gen, body_bb, exit_bb)`.
    let mut groups: HashMap<(bool, BlockId, BlockId), Vec<BlockId>> = HashMap::new();
    for bb in &func.blocks {
        match bb.term {
            Terminator::ForNumStep {
                body_bb, exit_bb, ..
            } => {
                groups.entry((false, body_bb, exit_bb)).or_default().push(bb.id);
            }
            Terminator::ForGenStep {
                body_bb, exit_bb, ..
            } => {
                groups.entry((true, body_bb, exit_bb)).or_default().push(bb.id);
            }
            _ => {}
        }
    }
    if groups.is_empty() {
        return false;
    }

    // 2. Map `(is_gen, body_bb, exit_bb)` -> canonical header reachable from a `For*Prep` block
    //    (either in the same block or through <= 8 forwarding/scaffolding Jump hops).
    let mut prep_headers: HashMap<(bool, BlockId, BlockId), BlockId> = HashMap::new();
    for bb in &func.blocks {
        let mut has_num_prep = false;
        let mut has_gen_prep = false;
        for (_, op) in &bb.ops {
            match op {
                crate::ir::IrOp::ForNumPrep { .. } => has_num_prep = true,
                crate::ir::IrOp::ForGenPrep { .. } => has_gen_prep = true,
                _ => {}
            }
        }
        if !has_num_prep && !has_gen_prep {
            continue;
        }
        let mut cur = bb.id;
        for hop in 0..=8 {
            let Some(cbb) = func.blocks.get(cur) else {
                break;
            };
            match cbb.term {
                Terminator::ForNumStep {
                    body_bb, exit_bb, ..
                } if has_num_prep => {
                    prep_headers.entry((false, body_bb, exit_bb)).or_insert(cur);
                    break;
                }
                Terminator::ForGenStep {
                    body_bb, exit_bb, ..
                } if has_gen_prep => {
                    prep_headers.entry((true, body_bb, exit_bb)).or_insert(cur);
                    break;
                }
                Terminator::Jump(next) if hop == 0 || is_scaffolding_only(cbb) => {
                    if next == cur || next >= n {
                        break;
                    }
                    cur = next;
                }
                _ => break,
            }
        }
    }

    // 3. Sort keys deterministically and normalize each loop group.
    let mut keys: Vec<(bool, BlockId, BlockId)> = groups.keys().copied().collect();
    keys.sort_unstable();

    let mut changed = false;
    for key in keys {
        let (is_gen, body_bb, _exit_bb) = key;
        let step_blocks = &groups[&key];
        let mut hdr_opt = prep_headers.get(&key).copied();

        // Fallback when no `For*Prep` linked this group: if multiple `For*Step` blocks exist,
        // find one reachable from `func.entry` without entering `body_bb`.
        if hdr_opt.is_none() && step_blocks.len() >= 2 && func.entry < func.blocks.len() {
            let cur_len = func.blocks.len();
            let mut visited = vec![false; cur_len];
            let mut stack = Vec::new();
            if func.entry != body_bb {
                visited[func.entry] = true;
                stack.push(func.entry);
            }
            while let Some(u) = stack.pop() {
                for s in func.blocks[u].term.successors() {
                    if s < cur_len && s != body_bb && !visited[s] {
                        visited[s] = true;
                        stack.push(s);
                    }
                }
            }
            let outside: Vec<BlockId> = step_blocks
                .iter()
                .copied()
                .filter(|&b| b < visited.len() && visited[b])
                .collect();
            if !outside.is_empty() {
                hdr_opt = outside
                    .iter()
                    .copied()
                    .find(|&b| func.blocks[b].ops.is_empty())
                    .or_else(|| outside.first().copied());
            }
        }

        let Some(orig_hdr) = hdr_opt else {
            continue;
        };

        let needs_dedup = step_blocks.len() >= 2;
        let hdr_has_prep_or_ops = !func.blocks[orig_hdr].ops.is_empty();
        let hdr_has_prep = func.blocks[orig_hdr].ops.iter().any(|(_, op)| {
            if is_gen {
                matches!(op, crate::ir::IrOp::ForGenPrep { .. })
            } else {
                matches!(op, crate::ir::IrOp::ForNumPrep { .. })
            }
        });

        // Nothing to do if single empty header block
        if !needs_dedup && !hdr_has_prep {
            continue;
        }

        // If the canonical header has ops (e.g., merged `pairs(t) + ForGenPrep + ForGenStep`),
        // split off a clean empty header block so back-edges never re-run setup ops and
        // `for_gen_info`/`for_num_info` sees `prep_bb -> Jump(canon_hdr)`.
        let canon_hdr = if hdr_has_prep_or_ops {
            let new_id = func.blocks.len();
            let start_pc = func.blocks[orig_hdr].start_pc;
            let disp_id = func.blocks[orig_hdr].disp_id;
            let step_term =
                std::mem::replace(&mut func.blocks[orig_hdr].term, Terminator::Jump(new_id));
            func.blocks.push(BasicBlock {
                id: new_id,
                start_pc,
                disp_id,
                ops: Vec::new(),
                term: step_term,
            });
            changed = true;
            new_id
        } else {
            orig_hdr
        };

        for &b in step_blocks {
            if b != orig_hdr && b != canon_hdr {
                func.blocks[b].term = Terminator::Jump(canon_hdr);
                changed = true;
            }
        }
    }

    changed
}

fn normalize_duplicate_for_steps(func: &IrFunc) -> Option<IrFunc> {
    let has_for_step = func.blocks.iter().any(|bb| {
        matches!(
            bb.term,
            Terminator::ForNumStep { .. } | Terminator::ForGenStep { .. }
        )
    });
    if !has_for_step {
        return None;
    }
    let mut cloned = func.clone();
    if normalize_duplicate_for_steps_in_place(&mut cloned) {
        Some(cloned)
    } else {
        None
    }
}

/// Structure an optimized `IrFunc` into goto-free Luau `StructuredFunc` using dominator trees,
/// post-dominator merge points, natural loops, localized state-machine fallback ONLY for
/// genuinely irreducible multi-entry SCCs, and AST readability/scoping cleanup passes.
pub fn structure_func(
    orig_func: &IrFunc,
    proto_names: HashMap<ProtoId, String>,
    sem_info: Option<&FuncSemInfo>,
) -> StructuredFunc {
    let reserved: crate::fast_hash::FxHashSet<&str> =
        proto_names.values().map(|s| s.as_str()).collect();
    structure_func_with_reserved(orig_func, &proto_names, &reserved, sem_info)
}

pub fn structure_func_with_reserved(
    orig_func: &IrFunc,
    proto_names: &HashMap<ProtoId, String>,
    reserved_names: &crate::fast_hash::FxHashSet<&str>,
    sem_info: Option<&FuncSemInfo>,
) -> StructuredFunc {
    let normalized = normalize_duplicate_for_steps(orig_func);
    let func = normalized.as_ref().unwrap_or(orig_func);
    let dom = CfgAnalysis::compute(func);
    let global_uses = count_global_reg_uses(func);
    let mut lower = FuncLowerState::build(func, proto_names, reserved_names, sem_info);

    // Lower every reachable block's straight-line ops AND terminator expressions once
    let mut lowered_blocks: Vec<LoweredBlock> = Vec::with_capacity(func.blocks.len());
    for bb in &func.blocks {
        if dom.reachable[bb.id] {
            lowered_blocks.push(lower.lower_block_ops(bb, &global_uses));
        } else {
            lowered_blocks.push(LoweredBlock {
                stmts: Vec::new(),
                for_num_prep: None,
                for_gen_prep: None,
                term_cond: None,
                term_return: None,
                term_tailcall: None,
            });
        }
    }

    // Build map from `ForNumStep` / `ForGenStep` header block -> prep info from its entry predecessor
    // (following up to 4 empty forwarding Jump blocks), and fuse `v1, v2, v3 = pairs(t)` immediately
    // preceding `ForGenPrep` straight into `for ... in pairs(t)`!
    let resolve_for_hdr =
        |start_bb: BlockId, expect_gen: bool, lowered: &[LoweredBlock]| -> Option<BlockId> {
            let Terminator::Jump(mut cur) = func.blocks.get(start_bb)?.term else {
                return None;
            };
            for _ in 0..5 {
                let b = func.blocks.get(cur)?;
                match b.term {
                    Terminator::ForGenStep { .. } if expect_gen => return Some(cur),
                    Terminator::ForNumStep { .. } if !expect_gen => return Some(cur),
                    Terminator::Jump(next) if lowered[cur].stmts.is_empty() && next != cur => {
                        cur = next;
                    }
                    _ => return None,
                }
            }
            None
        };

    let mut for_num_info: HashMap<BlockId, (OutExpr, OutExpr, OutExpr)> = HashMap::new();
    let mut for_gen_info: HashMap<BlockId, Vec<OutExpr>> = HashMap::new();
    for bb in &func.blocks {
        if let Some((_, ref s, ref l, ref st)) = lowered_blocks[bb.id].for_num_prep {
            if let Some(tgt) = resolve_for_hdr(bb.id, false, &lowered_blocks) {
                for_num_info.insert(tgt, (s.clone(), l.clone(), st.clone()));
            }
        }
        if let Some((base_reg, ref iters)) = lowered_blocks[bb.id].for_gen_prep.clone() {
            if let Some(tgt) = resolve_for_hdr(bb.id, true, &lowered_blocks) {
                let n0 = lower.name_for_reg(base_reg);
                let n1 = lower.name_for_reg(base_reg + 1);
                let n2 = lower.name_for_reg(base_reg + 2);
                // Check if this block (or its sole immediate jump predecessor when this block is empty)
                // ends with `n0, n1, n2 = iter_call(...)`!
                let mut fused: Option<Vec<OutExpr>> = None;
                let try_pop_iter = |blk: &mut LoweredBlock| -> Option<Vec<OutExpr>> {
                    let is_match = matches!(
                        blk.stmts.last(),
                        Some(OutStmt::Assign { targets, values })
                        if targets.len() == 3
                            && values.len() == 1
                            && matches!(&targets[0], OutLhs::Var(a) if a == &n0)
                            && matches!(&targets[1], OutLhs::Var(b) if b == &n1)
                            && matches!(&targets[2], OutLhs::Var(c) if c == &n2)
                    );
                    if is_match {
                        if let Some(OutStmt::Assign { values, .. }) = blk.stmts.pop() {
                            return Some(values);
                        }
                    }
                    None
                };
                if let Some(v) = try_pop_iter(&mut lowered_blocks[bb.id]) {
                    fused = Some(v);
                } else if lowered_blocks[bb.id].stmts.is_empty() && dom.preds[bb.id].len() == 1 {
                    let pred_id = dom.preds[bb.id][0];
                    if matches!(func.blocks[pred_id].term, Terminator::Jump(t) if t == bb.id) {
                        if let Some(v) = try_pop_iter(&mut lowered_blocks[pred_id]) {
                            fused = Some(v);
                        }
                    }
                }
                for_gen_info.insert(tgt, fused.unwrap_or_else(|| iters.clone()));
            }
        }
    }

    let n_blocks = func.blocks.len();
    let mut structurer = RegionStructurer {
        func,
        dom: &dom,
        lowered: &lowered_blocks,
        lower: &mut lower,
        for_num_info: &for_num_info,
        for_gen_info: &for_gen_info,
        structured_irred: HashSet::new(),
        active_loops: HashSet::new(),
        visit_counts: vec![0usize; n_blocks],
        total_visits: 0,
        max_total_visits: (n_blocks.saturating_mul(16)).clamp(512, 500_000),
    };

    let mut body = Vec::new();
    if func.entry < func.blocks.len() {
        let mut emitted = HashSet::new();
        structurer.emit_region(func.entry, None, None, &mut emitted, 0, &mut body);
    }

    // Build parameter list (preserving resolved Roblox event parameter names)
    let params = lower.param_names.clone();
    let param_set: HashSet<&str> = params.iter().map(|s| s.as_str()).collect();

    // Run AST readability passes: guard-clause flattening, Luraph numeric-for recovery,
    // table literal fusion, trailing bare return cleanup, and scoped `local x = expr` placement!
    let locals = cleanup::cleanup_and_scope_body(&mut body, &param_set);

    let mut unused_locals_set: HashSet<String> = HashSet::new();
    let mut upvals_set: HashSet<u32> = HashSet::new();
    let mut uses_rt = false;
    let mut uses_chunk = false;
    let mut uses_regs_table = false;
    collect_stmt_locals(
        &body,
        &param_set,
        &mut unused_locals_set,
        &mut upvals_set,
        &mut uses_rt,
        &mut uses_chunk,
        &mut uses_regs_table,
    );
    let mut upvals_used: Vec<u32> = upvals_set.into_iter().collect();
    upvals_used.sort_unstable();

    StructuredFunc {
        proto_id: func.proto_id,
        name: func.name.clone(),
        params,
        is_vararg: func.is_vararg,
        is_bootstrap: func.is_bootstrap,
        is_native_jit: func.is_native_jit,
        locals,
        upvals_used,
        uses_rt,
        uses_chunk,
        uses_regs_table,
        body,
    }
}

struct RegionStructurer<'a, 'p> {
    func: &'a IrFunc,
    dom: &'a CfgAnalysis,
    lowered: &'a [LoweredBlock],
    lower: &'a mut FuncLowerState<'p>,
    for_num_info: &'a HashMap<BlockId, (OutExpr, OutExpr, OutExpr)>,
    for_gen_info: &'a HashMap<BlockId, Vec<OutExpr>>,
    structured_irred: HashSet<usize>,
    active_loops: HashSet<BlockId>,
    visit_counts: Vec<usize>,
    total_visits: usize,
    max_total_visits: usize,
}

const MAX_STRUCT_DEPTH: usize = 192;

impl<'a, 'p> RegionStructurer<'a, 'p> {
    fn is_in_loop(&self, b: BlockId, loop_ctx: Option<LoopCtx>) -> bool {
        match loop_ctx {
            Some(lctx) => self
                .dom
                .loops
                .get(&lctx.loop_header)
                .map_or(true, |lp| lp.body.contains(&b)),
            None => true,
        }
    }

    fn is_trivial_tail(&self, b: BlockId) -> bool {
        if b >= self.func.blocks.len() {
            return false;
        }
        let n_stmts = self.lowered[b].stmts.len();
        match self.func.blocks[b].term {
            Terminator::Return(_) | Terminator::TailCall { .. } | Terminator::Unreachable => {
                n_stmts <= 4
            }
            Terminator::Jump(t) if t == b => n_stmts <= 3,
            Terminator::Jump(t) if t < self.func.blocks.len() && n_stmts <= 14 => {
                matches!(self.func.blocks[t].term, Terminator::Jump(t2) if t2 == t)
                    && self.lowered[t].stmts.len() <= 3
            }
            _ => false,
        }
    }

    fn is_trivial_trampoline(&self, b: BlockId, stop_bb: Option<BlockId>) -> bool {
        if b >= self.func.blocks.len() || self.lowered[b].stmts.len() > 2 {
            return false;
        }
        matches!(self.func.blocks[b].term, Terminator::Jump(t) if Some(t) == stop_bb)
    }

    /// Returns `Some(block_count)` if every path starting at `start_bb` (within a bounded
    /// 48-block subgraph) exits the current sequential flow via `Return`/`TailCall`/`Unreachable`,
    /// an infinite loop, or an enclosing `break`/`continue` without reaching `other_bb`,
    /// `stop_bb`, or an already-emitted non-trivial block (which would stop early and fall through).
    fn branch_diverges_without_reaching(
        &self,
        start_bb: BlockId,
        other_bb: BlockId,
        stop_bb: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
        emitted: &HashSet<BlockId>,
    ) -> Option<usize> {
        if start_bb == other_bb || Some(start_bb) == stop_bb || start_bb >= self.func.blocks.len() {
            return None;
        }
        if let Some(lctx) = loop_ctx {
            if start_bb == lctx.continue_bb || lctx.break_bb == Some(start_bb) {
                return Some(1);
            }
        }
        let mut seen: HashSet<BlockId> = HashSet::new();
        let mut stack: Vec<BlockId> = vec![start_bb];
        while let Some(b) = stack.pop() {
            if b == other_bb || Some(b) == stop_bb || b >= self.func.blocks.len() {
                return None;
            }
            if let Some(lctx) = loop_ctx {
                if b == lctx.continue_bb
                    || lctx.break_bb == Some(b)
                    || !self.is_in_loop(b, Some(lctx))
                {
                    continue;
                }
            }
            if !seen.insert(b) {
                continue;
            }
            if seen.len() > 48 {
                return None;
            }
            if emitted.contains(&b) {
                return None;
            }
            if self.visit_counts[b] >= 1 && !self.is_trivial_tail(b) {
                return None;
            }
            if let Some(lp) = self.dom.loops.get(&b) {
                let is_reemittable_self_loop = lp.body.len() == 1
                    && matches!(self.func.blocks[b].term, Terminator::Jump(t) if t == b)
                    && self.visit_counts[b] < 512;
                if self.active_loops.contains(&b)
                    || (self.visit_counts[b] >= 1 && !is_reemittable_self_loop)
                {
                    return None;
                }
            }
            match &self.func.blocks[b].term {
                Terminator::Return(_) | Terminator::TailCall { .. } | Terminator::Unreachable => {}
                Terminator::Jump(t) => stack.push(*t),
                Terminator::CondJump {
                    then_bb, else_bb, ..
                } => {
                    stack.push(*then_bb);
                    stack.push(*else_bb);
                }
                Terminator::ForNumStep {
                    body_bb, exit_bb, ..
                }
                | Terminator::ForGenStep {
                    body_bb, exit_bb, ..
                } => {
                    stack.push(*body_bb);
                    stack.push(*exit_bb);
                }
                Terminator::IndirectJump { .. } => return None,
            }
        }
        Some(seen.len())
    }

    fn emit_region(
        &mut self,
        start_bb: BlockId,
        stop_bb: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
        emitted: &mut HashSet<BlockId>,
        depth: usize,
        out: &mut Vec<OutStmt>,
    ) {
        let mut cur = start_bb;

        loop {
            if Some(cur) == stop_bb
                || cur >= self.func.blocks.len()
                || depth >= MAX_STRUCT_DEPTH
                || self.total_visits >= self.max_total_visits
            {
                return;
            }

            // Loop back-edge / break / secondary-exit check
            if let Some(lctx) = loop_ctx {
                if cur == lctx.continue_bb {
                    out.push(OutStmt::Continue);
                    return;
                }
                if lctx.break_bb == Some(cur) {
                    out.push(OutStmt::Break);
                    return;
                }
                // Secondary exit outside the active loop body: allow inline emit ONLY for
                // immediate Return/TailCall blocks so post-loop code is never duplicated inside a loop!
                if !self.is_in_loop(cur, Some(lctx)) {
                    if self.is_trivial_tail(cur) && self.visit_counts[cur] < 8 {
                        self.visit_counts[cur] += 1;
                        self.total_visits += 1;
                        out.extend(self.lowered[cur].stmts.iter().cloned());
                        match self.func.blocks[cur].term.clone() {
                            Terminator::Return(rv) => {
                                let vals = self.lowered[cur]
                                    .term_return
                                    .clone()
                                    .unwrap_or_else(|| self.lower.lower_return_exprs(&rv));
                                out.push(OutStmt::Return(vals));
                            }
                            Terminator::TailCall { func, args } => {
                                let call = self.lowered[cur]
                                    .term_tailcall
                                    .clone()
                                    .unwrap_or_else(|| self.lower.lower_tailcall_expr(&func, &args));
                                out.push(OutStmt::Return(vec![call]));
                            }
                            _ => {}
                        }
                    } else {
                        out.push(OutStmt::Break);
                    }
                    return;
                }
            }

            // Check if entering an irreducible multi-entry SCC!
            if let Some(&scc_idx) = self.dom.node_to_irred.get(&cur) {
                if !self.structured_irred.contains(&scc_idx) {
                    self.structured_irred.insert(scc_idx);
                    let exit = self.emit_irreducible_scc(scc_idx, cur, stop_bb, loop_ctx, out);
                    match exit {
                        Some(next_bb) if Some(next_bb) != stop_bb => {
                            cur = next_bb;
                            continue;
                        }
                        _ => return,
                    }
                }
            }

            // Check if `cur` is the header of a Natural Loop not currently active!
            if let Some(lp) = self.dom.loops.get(&cur) {
                let allow_reemit_self_loop = lp.body.len() == 1
                    && matches!(self.func.blocks[cur].term, Terminator::Jump(t) if t == cur)
                    && self.visit_counts[cur] < 512;
                if !self.active_loops.contains(&cur)
                    && (self.visit_counts[cur] == 0 || allow_reemit_self_loop)
                {
                    self.active_loops.insert(cur);
                    let next_after_loop = self.emit_natural_loop(lp.clone(), stop_bb, depth + 1, out);
                    self.active_loops.remove(&cur);
                    match next_after_loop {
                        Some(ex) if Some(ex) != stop_bb => {
                            cur = ex;
                            continue;
                        }
                        _ => return,
                    }
                }
            }

            // Prevent both intra-region cycles AND exponential cross-branch duplication!
            let visit_cap = if self.is_trivial_tail(cur) {
                512
            } else if self.is_trivial_trampoline(cur, stop_bb) {
                4
            } else {
                1
            };
            if !emitted.insert(cur) || self.visit_counts[cur] >= visit_cap {
                return;
            }
            self.visit_counts[cur] += 1;
            self.total_visits += 1;

            // Emit this block's lowered statements
            out.extend(self.lowered[cur].stmts.iter().cloned());

            // Emit terminator control flow
            let term = self.func.blocks[cur].term.clone();
            match term {
                Terminator::Jump(tgt) => {
                    if Some(tgt) == stop_bb {
                        return;
                    }
                    if let Some(lctx) = loop_ctx {
                        if tgt == lctx.continue_bb {
                            // Omit redundant trailing `continue` at the very end of a loop body
                            return;
                        }
                        if lctx.break_bb == Some(tgt) {
                            out.push(OutStmt::Break);
                            return;
                        }
                    }
                    cur = tgt;
                }
                Terminator::CondJump {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let cond_expr = self.lowered[cur]
                        .term_cond
                        .clone()
                        .unwrap_or_else(|| self.lower.lower_cond_expr(&cond));
                    let merge = self.choose_merge(cur, then_bb, else_bb, stop_bb, loop_ctx);

                    // Tail-flatten diverging guard clauses (`if bad then ... return/loop end; <rest>`)
                    // when `merge` is None, or when `merge` itself is one of the branch targets AND
                    // is a trivial tail (e.g. shared `warn("IA-E04"); return` or trap self-loop) while
                    // the other branch is a non-trivial continuation (never hijacking `a or false` merges).
                    let tail_guard = if merge.is_none() {
                        let then_div = self.branch_diverges_without_reaching(
                            then_bb, else_bb, stop_bb, loop_ctx, emitted,
                        );
                        let else_div = self.branch_diverges_without_reaching(
                            else_bb, then_bb, stop_bb, loop_ctx, emitted,
                        );
                        match (then_div, else_div) {
                            (Some(_), None) => Some((then_bb, else_bb, false)),
                            (None, Some(_)) => Some((else_bb, then_bb, true)),
                            (Some(tn), Some(en)) if tn <= 4 && en <= 4 => None,
                            (Some(tn), Some(en)) => {
                                if en < tn {
                                    Some((else_bb, then_bb, true))
                                } else {
                                    Some((then_bb, else_bb, false))
                                }
                            }
                            (None, None) => None,
                        }
                    } else if let Some(m) = merge {
                        if then_bb == m
                            && else_bb != m
                            && !emitted.contains(&else_bb)
                            && self.visit_counts[else_bb] == 0
                            && self.is_trivial_tail(m)
                            && !self.is_trivial_trampoline(else_bb, Some(m))
                        {
                            Some((m, else_bb, false))
                        } else if else_bb == m
                            && then_bb != m
                            && !emitted.contains(&then_bb)
                            && self.visit_counts[then_bb] == 0
                            && self.is_trivial_tail(m)
                            && !self.is_trivial_trampoline(then_bb, Some(m))
                        {
                            Some((m, then_bb, true))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Some((guard_bb, cont_bb, invert_cond)) = tail_guard {
                        let mut guard_stmts = Vec::new();
                        let mut guard_emitted = emitted.clone();
                        self.emit_branch_edge(
                            guard_bb,
                            stop_bb,
                            loop_ctx,
                            &mut guard_emitted,
                            depth + 1,
                            &mut guard_stmts,
                        );
                        if !guard_stmts.is_empty() {
                            let gcond = if invert_cond {
                                invert_out_expr(cond_expr)
                            } else {
                                cond_expr
                            };
                            push_clean_if(gcond, guard_stmts, Vec::new(), out);
                            cur = cont_bb;
                            continue;
                        }
                        let mut cont_stmts = Vec::new();
                        let mut cont_emitted = emitted.clone();
                        self.emit_branch_edge(
                            cont_bb,
                            merge.or(stop_bb),
                            loop_ctx,
                            &mut cont_emitted,
                            depth + 1,
                            &mut cont_stmts,
                        );
                        if invert_cond {
                            push_clean_if(cond_expr, cont_stmts, guard_stmts, out);
                        } else {
                            push_clean_if(cond_expr, guard_stmts, cont_stmts, out);
                        }
                        match merge {
                            Some(m) if Some(m) != stop_bb => {
                                cur = m;
                                continue;
                            }
                            _ => return,
                        }
                    }

                    let mut then_stmts = Vec::new();
                    let mut else_stmts = Vec::new();

                    let mut then_emitted = emitted.clone();
                    self.emit_branch_edge(
                        then_bb,
                        merge.or(stop_bb),
                        loop_ctx,
                        &mut then_emitted,
                        depth + 1,
                        &mut then_stmts,
                    );

                    let mut else_emitted = emitted.clone();
                    self.emit_branch_edge(
                        else_bb,
                        merge.or(stop_bb),
                        loop_ctx,
                        &mut else_emitted,
                        depth + 1,
                        &mut else_stmts,
                    );

                    push_clean_if(cond_expr, then_stmts, else_stmts, out);

                    match merge {
                        Some(m) if Some(m) != stop_bb => {
                            cur = m;
                        }
                        _ => return,
                    }
                }
                Terminator::ForNumStep {
                    var_reg,
                    body_bb,
                    exit_bb,
                } => {
                    // Duplicate bottom-of-loop ForNumStep back-edge inside the same enclosing `for` loop!
                    if let Some(lctx) = loop_ctx {
                        if lctx.for_body_bb == Some(body_bb) && lctx.break_bb == Some(exit_bb) {
                            return;
                        }
                    }
                    // Standalone ForNumStep not caught as a loop header (rare single-shot)
                    let vname = self.lower.name_for_reg(var_reg);
                    let (start, limit, step) = self
                        .for_num_info
                        .get(&cur)
                        .cloned()
                        .unwrap_or((OutExpr::Num(1.0), OutExpr::Num(1.0), OutExpr::Num(1.0)));
                    let mut body_stmts = Vec::new();
                    let mut sub_emitted = HashSet::new();
                    let inner_ctx = LoopCtx {
                        loop_header: cur,
                        continue_bb: cur,
                        break_bb: Some(exit_bb),
                        for_body_bb: Some(body_bb),
                    };
                    self.emit_region(
                        body_bb,
                        Some(cur),
                        Some(inner_ctx),
                        &mut sub_emitted,
                        depth + 1,
                        &mut body_stmts,
                    );
                    out.push(OutStmt::ForNum {
                        var: vname,
                        start,
                        limit,
                        step,
                        body: body_stmts,
                    });
                    cur = exit_bb;
                }
                Terminator::ForGenStep {
                    base_reg,
                    var_regs,
                    body_bb,
                    exit_bb,
                } => {
                    // Duplicate bottom-of-loop ForGenStep back-edge inside the same enclosing `for` loop!
                    if let Some(lctx) = loop_ctx {
                        if lctx.for_body_bb == Some(body_bb) && lctx.break_bb == Some(exit_bb) {
                            return;
                        }
                    }
                    let vars: Vec<String> = var_regs
                        .iter()
                        .map(|&r| self.lower.name_for_reg(r))
                        .collect();
                    let iters = self.for_gen_info.get(&cur).cloned().unwrap_or_else(|| {
                        vec![
                            OutExpr::Var(self.lower.name_for_reg(base_reg)),
                            OutExpr::Var(self.lower.name_for_reg(base_reg + 1)),
                            OutExpr::Var(self.lower.name_for_reg(base_reg + 2)),
                        ]
                    });
                    let mut body_stmts = Vec::new();
                    let mut sub_emitted = HashSet::new();
                    let inner_ctx = LoopCtx {
                        loop_header: cur,
                        continue_bb: cur,
                        break_bb: Some(exit_bb),
                        for_body_bb: Some(body_bb),
                    };
                    self.emit_region(
                        body_bb,
                        Some(cur),
                        Some(inner_ctx),
                        &mut sub_emitted,
                        depth + 1,
                        &mut body_stmts,
                    );
                    out.push(OutStmt::ForGen {
                        vars,
                        iters,
                        body: body_stmts,
                    });
                    cur = exit_bb;
                }
                Terminator::Return(rv) => {
                    let vals = self.lowered[cur]
                        .term_return
                        .clone()
                        .unwrap_or_else(|| self.lower.lower_return_exprs(&rv));
                    out.push(OutStmt::Return(vals));
                    return;
                }
                Terminator::TailCall { func, args } => {
                    let call = self.lowered[cur]
                        .term_tailcall
                        .clone()
                        .unwrap_or_else(|| self.lower.lower_tailcall_expr(&func, &args));
                    out.push(OutStmt::Return(vec![call]));
                    return;
                }
                Terminator::IndirectJump { reg, targets } => {
                    if targets.is_empty() {
                        let rname = self.lower.name_for_reg(reg);
                        out.push(OutStmt::Comment(format!(
                            "unresolved indirect jump via {}",
                            rname
                        )));
                        return;
                    }
                    let rname = self.lower.name_for_reg(reg);
                    let mut cases_iter = targets.into_iter();
                    if let Some((first_k, first_bb)) = cases_iter.next() {
                        let first_cond = OutExpr::BinOp {
                            op: crate::ir::IrBinOp::Eq,
                            lhs: Box::new(OutExpr::Var(rname.clone())),
                            rhs: Box::new(OutExpr::Num(first_k as f64)),
                        };
                        let mut then_body = Vec::new();
                        let mut se = emitted.clone();
                        self.emit_region(first_bb, stop_bb, loop_ctx, &mut se, depth + 1, &mut then_body);
                        let mut elseifs = Vec::new();
                        for (k, tbb) in cases_iter {
                            let c = OutExpr::BinOp {
                                op: crate::ir::IrBinOp::Eq,
                                lhs: Box::new(OutExpr::Var(rname.clone())),
                                rhs: Box::new(OutExpr::Num(k as f64)),
                            };
                            let mut eb = Vec::new();
                            let mut se2 = emitted.clone();
                            self.emit_region(tbb, stop_bb, loop_ctx, &mut se2, depth + 1, &mut eb);
                            elseifs.push((c, eb));
                        }
                        out.push(OutStmt::If {
                            cond: first_cond,
                            then_body,
                            elseifs,
                            else_body: Vec::new(),
                        });
                    }
                    return;
                }
                Terminator::Unreachable => return,
            }
        }
    }

    fn emit_branch_edge(
        &mut self,
        target: BlockId,
        stop_bb: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
        emitted: &mut HashSet<BlockId>,
        depth: usize,
        out: &mut Vec<OutStmt>,
    ) {
        if Some(target) == stop_bb {
            return;
        }
        if let Some(lctx) = loop_ctx {
            if target == lctx.continue_bb {
                out.push(OutStmt::Continue);
                return;
            }
            if lctx.break_bb == Some(target) {
                out.push(OutStmt::Break);
                return;
            }
        }
        self.emit_region(target, stop_bb, loop_ctx, emitted, depth, out);
    }

    fn is_valid_merge_cand(
        &self,
        cur: BlockId,
        cand: BlockId,
        stop_bb: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
    ) -> bool {
        if cand == cur || cand >= self.func.blocks.len() || Some(cand) == stop_bb {
            return false;
        }
        if self.visit_counts[cand] > 0 {
            return false;
        }
        if self.dom.rpo_index[cand] <= self.dom.rpo_index[cur] {
            return false;
        }
        if let Some(lctx) = loop_ctx {
            if cand == lctx.continue_bb || lctx.break_bb == Some(cand) {
                return false;
            }
            if !self.is_in_loop(cand, Some(lctx)) {
                return false;
            }
        }
        true
    }

    fn forward_reachable(
        &self,
        start: BlockId,
        cur_rpo: usize,
        stop_bb: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
    ) -> HashSet<BlockId> {
        let mut seen = HashSet::new();
        if Some(start) == stop_bb || start >= self.func.blocks.len() {
            return seen;
        }
        if let Some(lctx) = loop_ctx {
            if start == lctx.continue_bb || lctx.break_bb == Some(start) || !self.is_in_loop(start, Some(lctx)) {
                return seen;
            }
        }
        let mut stack = vec![start];
        seen.insert(start);
        // Bounded BFS/DFS within the current forward region
        while let Some(u) = stack.pop() {
            if seen.len() >= 1024 {
                break;
            }
            for &s in &self.dom.succs[u] {
                if Some(s) == stop_bb || s >= self.func.blocks.len() {
                    continue;
                }
                if self.dom.rpo_index[s] <= cur_rpo {
                    continue;
                }
                if let Some(lctx) = loop_ctx {
                    if s == lctx.continue_bb || lctx.break_bb == Some(s) || !self.is_in_loop(s, Some(lctx)) {
                        continue;
                    }
                }
                if seen.insert(s) {
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn choose_merge(
        &self,
        bb: BlockId,
        then_bb: BlockId,
        else_bb: BlockId,
        stop_bb: Option<BlockId>,
        loop_ctx: Option<LoopCtx>,
    ) -> Option<BlockId> {
        // 1. Immediate post-dominator (exact when neither arm has an early return/break)
        if let Some(cand) = self.dom.ipdom.get(bb).copied().flatten() {
            if self.is_valid_merge_cand(bb, cand, stop_bb, loop_ctx) {
                return Some(cand);
            }
        }

        // 2. Forward-reachability reconvergence fallback (handles early returns/breaks cleanly
        //    so sequential guard `if` blocks merge linearly instead of duplicating 2^N times!)
        let cur_rpo = self.dom.rpo_index[bb];
        let r_then = self.forward_reachable(then_bb, cur_rpo, stop_bb, loop_ctx);
        let r_else = self.forward_reachable(else_bb, cur_rpo, stop_bb, loop_ctx);

        // Direct one-arm fallthrough: `if cond then ... end; <else_bb>`
        if r_then.contains(&else_bb)
            && !r_else.contains(&then_bb)
            && self.is_valid_merge_cand(bb, else_bb, stop_bb, loop_ctx)
        {
            return Some(else_bb);
        }
        // Symmetric one-arm fallthrough: `if not cond then ... end; <then_bb>`
        if r_else.contains(&then_bb)
            && !r_then.contains(&else_bb)
            && self.is_valid_merge_cand(bb, then_bb, stop_bb, loop_ctx)
        {
            return Some(then_bb);
        }

        // General reconvergence: pick earliest valid RPO block in `r_then ∩ r_else`,
        // preferring non-leaf continuation blocks over shared immediate-return blocks.
        let mut best_cont: Option<BlockId> = None;
        let mut best_any: Option<BlockId> = None;
        for &m in &r_then {
            if !r_else.contains(&m) || !self.is_valid_merge_cand(bb, m, stop_bb, loop_ctx) {
                continue;
            }
            if best_any.map_or(true, |b| self.dom.rpo_index[m] < self.dom.rpo_index[b]) {
                best_any = Some(m);
            }
            if !self.is_trivial_tail(m)
                && best_cont.map_or(true, |b| self.dom.rpo_index[m] < self.dom.rpo_index[b])
            {
                best_cont = Some(m);
            }
        }
        best_cont.or(best_any)
    }

    fn emit_natural_loop(
        &mut self,
        lp: NaturalLoop,
        outer_stop: Option<BlockId>,
        depth: usize,
        out: &mut Vec<OutStmt>,
    ) -> Option<BlockId> {
        let header = lp.header;
        self.visit_counts[header] += 1;
        self.total_visits += 1;
        let primary_exit = lp
            .exits
            .iter()
            .copied()
            .find(|&e| Some(e) != outer_stop)
            .or_else(|| lp.exits.first().copied());

        let hdr_term = self.func.blocks[header].term.clone();
        let hdr_stmts = &self.lowered[header].stmts;

        // 1) Numeric `for` loop (`ForNumStep` at header)
        if let Terminator::ForNumStep {
            var_reg,
            body_bb,
            exit_bb,
        } = hdr_term
        {
            let vname = self.lower.name_for_reg(var_reg);
            let (start, limit, step) = self
                .for_num_info
                .get(&header)
                .cloned()
                .unwrap_or((OutExpr::Num(1.0), OutExpr::Num(1.0), OutExpr::Num(1.0)));
            let mut body_stmts = Vec::new();
            let mut sub_emitted = HashSet::new();
            let inner_ctx = LoopCtx {
                loop_header: header,
                continue_bb: header,
                break_bb: Some(exit_bb),
                for_body_bb: Some(body_bb),
            };
            self.emit_region(
                body_bb,
                Some(header),
                Some(inner_ctx),
                &mut sub_emitted,
                depth + 1,
                &mut body_stmts,
            );
            out.push(OutStmt::ForNum {
                var: vname,
                start,
                limit,
                step,
                body: body_stmts,
            });
            return Some(exit_bb);
        }

        // 2) Generic `for` loop (`ForGenStep` at header)
        if let Terminator::ForGenStep {
            base_reg,
            var_regs,
            body_bb,
            exit_bb,
        } = hdr_term
        {
            let vars: Vec<String> = var_regs
                .iter()
                .map(|&r| self.lower.name_for_reg(r))
                .collect();
            let iters = self.for_gen_info.get(&header).cloned().unwrap_or_else(|| {
                vec![
                    OutExpr::Var(self.lower.name_for_reg(base_reg)),
                    OutExpr::Var(self.lower.name_for_reg(base_reg + 1)),
                    OutExpr::Var(self.lower.name_for_reg(base_reg + 2)),
                ]
            });
            let mut body_stmts = Vec::new();
            let mut sub_emitted = HashSet::new();
            let inner_ctx = LoopCtx {
                loop_header: header,
                continue_bb: header,
                break_bb: Some(exit_bb),
                for_body_bb: Some(body_bb),
            };
            self.emit_region(
                body_bb,
                Some(header),
                Some(inner_ctx),
                &mut sub_emitted,
                depth + 1,
                &mut body_stmts,
            );
            out.push(OutStmt::ForGen {
                vars,
                iters,
                body: body_stmts,
            });
            return Some(exit_bb);
        }

        // 3) Clean `while cond do ... end` (header has no side-effecting ops and exits via CondJump!)
        if hdr_stmts.is_empty() {
            if let Terminator::CondJump {
                cond,
                then_bb,
                else_bb,
            } = hdr_term.clone()
            {
                let then_in = lp.body.contains(&then_bb);
                let else_in = lp.body.contains(&else_bb);
                if then_in && !else_in {
                    let cond_e = self.lowered[header]
                        .term_cond
                        .clone()
                        .unwrap_or_else(|| self.lower.lower_cond_expr(&cond));
                    let mut body_stmts = Vec::new();
                    let mut sub_emitted = HashSet::new();
                    let inner_ctx = LoopCtx {
                        loop_header: header,
                        continue_bb: header,
                        break_bb: Some(else_bb),
                        for_body_bb: None,
                    };
                    self.emit_region(
                        then_bb,
                        Some(header),
                        Some(inner_ctx),
                        &mut sub_emitted,
                        depth + 1,
                        &mut body_stmts,
                    );
                    out.push(OutStmt::While {
                        cond: cond_e,
                        body: body_stmts,
                    });
                    return Some(else_bb);
                } else if else_in && !then_in {
                    let cond_e = self.lowered[header]
                        .term_cond
                        .clone()
                        .map(invert_out_expr)
                        .unwrap_or_else(|| self.lower.lower_cond_expr(&cond.invert()));
                    let mut body_stmts = Vec::new();
                    let mut sub_emitted = HashSet::new();
                    let inner_ctx = LoopCtx {
                        loop_header: header,
                        continue_bb: header,
                        break_bb: Some(then_bb),
                        for_body_bb: None,
                    };
                    self.emit_region(
                        else_bb,
                        Some(header),
                        Some(inner_ctx),
                        &mut sub_emitted,
                        depth + 1,
                        &mut body_stmts,
                    );
                    out.push(OutStmt::While {
                        cond: cond_e,
                        body: body_stmts,
                    });
                    return Some(then_bb);
                }
            }
        }

        // 4) Single-block `repeat ... until cond` loop (`header` jumps back to `header` on one arm!)
        if lp.body.len() == 1 {
            if let Terminator::CondJump {
                cond,
                then_bb,
                else_bb,
            } = hdr_term.clone()
            {
                if then_bb == header && else_bb != header {
                    let until_e = self.lowered[header]
                        .term_cond
                        .clone()
                        .map(invert_out_expr)
                        .unwrap_or_else(|| self.lower.lower_cond_expr(&cond.invert()));
                    out.push(OutStmt::Repeat {
                        body: hdr_stmts.clone(),
                        cond: until_e,
                    });
                    return Some(else_bb);
                } else if else_bb == header && then_bb != header {
                    let until_e = self.lowered[header]
                        .term_cond
                        .clone()
                        .unwrap_or_else(|| self.lower.lower_cond_expr(&cond));
                    out.push(OutStmt::Repeat {
                        body: hdr_stmts.clone(),
                        cond: until_e,
                    });
                    return Some(then_bb);
                }
            }
        }

        // 5) General loop: `while true do <header + body> end` with explicit `break` / `continue`!
        let mut body_stmts = Vec::new();
        let mut sub_emitted = HashSet::new();
        let inner_ctx = LoopCtx {
            loop_header: header,
            continue_bb: header,
            break_bb: primary_exit,
            for_body_bb: None,
        };
        // Emit header body + branch inside `while true`
        sub_emitted.insert(header);
        body_stmts.extend(hdr_stmts.iter().cloned());
        match hdr_term {
            Terminator::Jump(tgt) => {
                if tgt != header {
                    self.emit_region(
                        tgt,
                        Some(header),
                        Some(inner_ctx),
                        &mut sub_emitted,
                        depth + 1,
                        &mut body_stmts,
                    );
                }
            }
            Terminator::CondJump {
                cond,
                then_bb,
                else_bb,
            } => {
                let cond_e = self.lowered[header]
                    .term_cond
                    .clone()
                    .unwrap_or_else(|| self.lower.lower_cond_expr(&cond));
                let then_in = lp.body.contains(&then_bb);
                let else_in = lp.body.contains(&else_bb);
                if then_in && !else_in {
                    // `if not cond then break end; <then_body>`
                    let inv = invert_out_expr(cond_e);
                    body_stmts.push(OutStmt::If {
                        cond: inv,
                        then_body: vec![OutStmt::Break],
                        elseifs: Vec::new(),
                        else_body: Vec::new(),
                    });
                    if then_bb != header {
                        self.emit_region(
                            then_bb,
                            Some(header),
                            Some(inner_ctx),
                            &mut sub_emitted,
                            depth + 1,
                            &mut body_stmts,
                        );
                    }
                    out.push(OutStmt::While {
                        cond: OutExpr::Bool(true),
                        body: body_stmts,
                    });
                    return Some(else_bb);
                } else if else_in && !then_in {
                    body_stmts.push(OutStmt::If {
                        cond: cond_e,
                        then_body: vec![OutStmt::Break],
                        elseifs: Vec::new(),
                        else_body: Vec::new(),
                    });
                    if else_bb != header {
                        self.emit_region(
                            else_bb,
                            Some(header),
                            Some(inner_ctx),
                            &mut sub_emitted,
                            depth + 1,
                            &mut body_stmts,
                        );
                    }
                    out.push(OutStmt::While {
                        cond: OutExpr::Bool(true),
                        body: body_stmts,
                    });
                    return Some(then_bb);
                } else {
                    // Both arms stay in loop: emit regular `if/else` inside `while true`
                    let merge = self.choose_merge(header, then_bb, else_bb, Some(header), Some(inner_ctx));
                    let mut ts = Vec::new();
                    let mut es = Vec::new();
                    let mut te = sub_emitted.clone();
                    self.emit_branch_edge(then_bb, merge.or(Some(header)), Some(inner_ctx), &mut te, depth + 1, &mut ts);
                    let mut ee = sub_emitted.clone();
                    self.emit_branch_edge(else_bb, merge.or(Some(header)), Some(inner_ctx), &mut ee, depth + 1, &mut es);
                    push_clean_if(cond_e, ts, es, &mut body_stmts);
                    if let Some(m) = merge {
                        if lp.body.contains(&m) {
                            self.emit_region(m, Some(header), Some(inner_ctx), &mut sub_emitted, depth + 1, &mut body_stmts);
                        }
                    }
                }
            }
            Terminator::Return(rv) => {
                let vals = self.lowered[header]
                    .term_return
                    .clone()
                    .unwrap_or_else(|| self.lower.lower_return_exprs(&rv));
                body_stmts.push(OutStmt::Return(vals));
            }
            Terminator::TailCall { func, args } => {
                let call = self.lowered[header]
                    .term_tailcall
                    .clone()
                    .unwrap_or_else(|| self.lower.lower_tailcall_expr(&func, &args));
                body_stmts.push(OutStmt::Return(vec![call]));
            }
            _ => {
                body_stmts.push(OutStmt::Break);
            }
        }

        out.push(OutStmt::While {
            cond: OutExpr::Bool(true),
            body: body_stmts,
        });
        primary_exit
    }

    /// Localized state-machine dispatch ONLY for genuinely irreducible multi-entry SCCs.
    fn emit_irreducible_scc(
        &mut self,
        scc_idx: usize,
        entry_bb: BlockId,
        outer_stop: Option<BlockId>,
        _loop_ctx: Option<LoopCtx>,
        out: &mut Vec<OutStmt>,
    ) -> Option<BlockId> {
        let scc = self.dom.irreducible_sccs[scc_idx].clone();
        let state_var = format!("_state_{}", scc_idx);
        let primary_exit = scc
            .exits
            .iter()
            .copied()
            .find(|&e| Some(e) != outer_stop)
            .or_else(|| scc.exits.first().copied());

        let mut sorted_nodes: Vec<BlockId> = scc.nodes.iter().copied().collect();
        sorted_nodes.sort_unstable();

        let mut cases: Vec<(usize, Vec<OutStmt>)> = Vec::with_capacity(sorted_nodes.len());
        for b in sorted_nodes {
            let mut stmts = self.lowered[b].stmts.clone();
            let term = self.func.blocks[b].term.clone();
            let emit_transition = |tgt: BlockId, s_var: &str, nodes: &HashSet<BlockId>| -> OutStmt {
                if nodes.contains(&tgt) {
                    OutStmt::Assign {
                        targets: vec![OutLhs::Var(s_var.to_string())],
                        values: vec![OutExpr::Num(tgt as f64)],
                    }
                } else {
                    OutStmt::Break
                }
            };
            match term {
                Terminator::Jump(t) => {
                    stmts.push(emit_transition(t, &state_var, &scc.nodes));
                }
                Terminator::CondJump {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let ce = self.lowered[b]
                        .term_cond
                        .clone()
                        .unwrap_or_else(|| self.lower.lower_cond_expr(&cond));
                    let ts = vec![emit_transition(then_bb, &state_var, &scc.nodes)];
                    let es = vec![emit_transition(else_bb, &state_var, &scc.nodes)];
                    push_clean_if(ce, ts, es, &mut stmts);
                }
                Terminator::ForNumStep { body_bb, exit_bb, .. }
                | Terminator::ForGenStep { body_bb, exit_bb, .. } => {
                    stmts.push(emit_transition(body_bb, &state_var, &scc.nodes));
                    let _ = exit_bb;
                }
                Terminator::Return(rv) => {
                    let vals = self.lowered[b]
                        .term_return
                        .clone()
                        .unwrap_or_else(|| self.lower.lower_return_exprs(&rv));
                    stmts.push(OutStmt::Return(vals));
                }
                Terminator::TailCall { func, args } => {
                    let call = self.lowered[b]
                        .term_tailcall
                        .clone()
                        .unwrap_or_else(|| self.lower.lower_tailcall_expr(&func, &args));
                    stmts.push(OutStmt::Return(vec![call]));
                }
                Terminator::IndirectJump { reg, targets } => {
                    if targets.is_empty() {
                        stmts.push(OutStmt::Break);
                    } else {
                        let rname = self.lower.name_for_reg(reg);
                        let mut it = targets.into_iter();
                        if let Some((k0, t0)) = it.next() {
                            let c0 = OutExpr::BinOp {
                                op: crate::ir::IrBinOp::Eq,
                                lhs: Box::new(OutExpr::Var(rname.clone())),
                                rhs: Box::new(OutExpr::Num(k0 as f64)),
                            };
                            let tb = vec![emit_transition(t0, &state_var, &scc.nodes)];
                            let elseifs: Vec<_> = it
                                .map(|(k, t)| {
                                    (
                                        OutExpr::BinOp {
                                            op: crate::ir::IrBinOp::Eq,
                                            lhs: Box::new(OutExpr::Var(rname.clone())),
                                            rhs: Box::new(OutExpr::Num(k as f64)),
                                        },
                                        vec![emit_transition(t, &state_var, &scc.nodes)],
                                    )
                                })
                                .collect();
                            stmts.push(OutStmt::If {
                                cond: c0,
                                then_body: tb,
                                elseifs,
                                else_body: vec![OutStmt::Break],
                            });
                        }
                    }
                }
                Terminator::Unreachable => {
                    stmts.push(OutStmt::Break);
                }
            }
            cases.push((b, stmts));
        }

        out.push(OutStmt::Irreducible {
            state_var,
            init_state: entry_bb,
            cases,
        });
        primary_exit
    }
}

fn push_clean_if(
    cond: OutExpr,
    then_body: Vec<OutStmt>,
    else_body: Vec<OutStmt>,
    out: &mut Vec<OutStmt>,
) {
    if then_body.is_empty() && else_body.is_empty() {
        return;
    }
    // Invert if `then` is empty and `else` is non-empty
    if then_body.is_empty() && !else_body.is_empty() {
        let inv = invert_out_expr(cond);
        out.push(OutStmt::If {
            cond: inv,
            then_body: else_body,
            elseifs: Vec::new(),
            else_body: Vec::new(),
        });
        return;
    }
    // Flatten `else { if ... end }` into clean `elseif` chain!
    if else_body.len() == 1 && matches!(else_body[0], OutStmt::If { .. }) {
        let OutStmt::If {
            cond: ec,
            then_body: et,
            elseifs: mut ee,
            else_body: eb,
        } = else_body.into_iter().next().unwrap()
        else {
            unreachable!();
        };
        let mut chain = Vec::with_capacity(1 + ee.len());
        chain.push((ec, et));
        chain.append(&mut ee);
        out.push(OutStmt::If {
            cond,
            then_body,
            elseifs: chain,
            else_body: eb,
        });
        return;
    }
    out.push(OutStmt::If {
        cond,
        then_body,
        elseifs: Vec::new(),
        else_body,
    });
}

fn invert_out_expr(e: OutExpr) -> OutExpr {
    cleanup::invert_cond_expr(e)
}

fn collect_stmt_locals(
    stmts: &[OutStmt],
    params: &HashSet<&str>,
    locals: &mut HashSet<String>,
    upvals: &mut HashSet<u32>,
    uses_rt: &mut bool,
    uses_chunk: &mut bool,
    uses_regs: &mut bool,
) {
    for s in stmts {
        match s {
            OutStmt::Assign { targets, values } => {
                for t in targets {
                    match t {
                        OutLhs::Var(n) => {
                            if !params.contains(n.as_str()) {
                                locals.insert(n.clone());
                            }
                        }
                        OutLhs::Upval(u) => {
                            upvals.insert(*u);
                        }
                        OutLhs::Index(b, k) => {
                            collect_expr_locals(b, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                            collect_expr_locals(k, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                        }
                        OutLhs::Global(_) => {}
                    }
                }
                for v in values {
                    collect_expr_locals(v, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                }
            }
            OutStmt::ExprCall(e) => {
                collect_expr_locals(e, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            }
            OutStmt::Return(vs) => {
                for v in vs {
                    collect_expr_locals(v, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                }
            }
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                collect_expr_locals(cond, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                collect_stmt_locals(then_body, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                for (ec, eb) in elseifs {
                    collect_expr_locals(ec, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                    collect_stmt_locals(eb, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                }
                collect_stmt_locals(else_body, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            }
            OutStmt::While { cond, body } | OutStmt::Repeat { body, cond } => {
                collect_expr_locals(cond, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                collect_stmt_locals(body, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            }
            OutStmt::ForNum {
                start,
                limit,
                step,
                body,
                ..
            } => {
                collect_expr_locals(start, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                collect_expr_locals(limit, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                collect_expr_locals(step, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                collect_stmt_locals(body, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            }
            OutStmt::ForGen { iters, body, .. } => {
                for i in iters {
                    collect_expr_locals(i, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                }
                collect_stmt_locals(body, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            }
            OutStmt::Irreducible { cases, .. } => {
                for (_, cbody) in cases {
                    collect_stmt_locals(cbody, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                }
            }
            OutStmt::LocalAssign { values, .. } => {
                for v in values {
                    collect_expr_locals(v, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                }
            }
            OutStmt::LocalDecl(_) | OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
        }
    }
}

fn collect_expr_locals(
    e: &OutExpr,
    params: &HashSet<&str>,
    locals: &mut HashSet<String>,
    upvals: &mut HashSet<u32>,
    uses_rt: &mut bool,
    uses_chunk: &mut bool,
    uses_regs: &mut bool,
) {
    match e {
        OutExpr::Var(n) => {
            if n == "_LPH_RT" {
                *uses_rt = true;
            } else if n == "_LPH_CHUNK" {
                *uses_chunk = true;
            } else if n == "_regs" {
                *uses_regs = true;
            } else if !params.contains(n.as_str()) {
                locals.insert(n.clone());
            }
        }
        OutExpr::Upval(u) => {
            upvals.insert(*u);
        }
        OutExpr::BinOp { lhs, rhs, .. } => {
            collect_expr_locals(lhs, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            collect_expr_locals(rhs, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => {
            collect_expr_locals(val, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
        }
        OutExpr::Index { base, key } => {
            collect_expr_locals(base, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            collect_expr_locals(key, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
        }
        OutExpr::Call { func, args } => {
            collect_expr_locals(func, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            for a in args {
                collect_expr_locals(a, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            }
        }
        OutExpr::MethodCall { obj, args, .. } => {
            collect_expr_locals(obj, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            for a in args {
                collect_expr_locals(a, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            }
        }
        OutExpr::Table(fs) => {
            for (k, v) in fs {
                if let Some(ke) = k {
                    collect_expr_locals(ke, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
                }
                collect_expr_locals(v, params, locals, upvals, uses_rt, uses_chunk, uses_regs);
            }
        }
        OutExpr::Closure { captures, .. } => {
            for cap in captures {
                match cap {
                    OutCapture::Var(n) => {
                        if n == "_LPH_RT" {
                            *uses_rt = true;
                        } else if n == "_LPH_CHUNK" {
                            *uses_chunk = true;
                        } else if n == "_regs" {
                            *uses_regs = true;
                        } else if !params.contains(n.as_str()) {
                            locals.insert(n.clone());
                        }
                    }
                    OutCapture::ParentUpval(u) => {
                        upvals.insert(*u);
                    }
                    OutCapture::VarargRegs(ns) => {
                        for n in ns {
                            if !params.contains(n.as_str()) {
                                locals.insert(n.clone());
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Tag non-root VM prototypes that directly introspect VM internals (`Chunk` / `VmInternal`)
/// as internal Stage-2.5 bootstrap helpers.
pub fn is_vm_bootstrap_func(func: &IrFunc, root_proto_id: ProtoId) -> bool {
    if func.proto_id == root_proto_id {
        return false;
    }
    if func.is_bootstrap {
        return true;
    }
    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            if let crate::ir::IrOp::Move { src, .. } = op {
                if matches!(src, IrVal::Chunk | IrVal::VmInternal(_)) {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, ConstVal, IrCond, IrFunc, IrOp, ReturnVals};

    #[test]
    fn tail_guard_preserves_or_false_merge() {
        // Represents `v = t.Toggle; if not v then v = false end; out.Value = v; return 1`
        // where `merge` (bb2) has > 4 stmts or continues into a return block (not a trivial tail).
        // `tail_guard` must NOT invert this into `if v then out.Value = v; return 1 end; v = false`.
        let func = IrFunc {
            proto_id: 1,
            name: "test_or_false".into(),
            num_params: 2,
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
                    ops: vec![(
                        0,
                        IrOp::GetTable {
                            dst: 3,
                            tbl: IrVal::Reg(1),
                            key: IrVal::Const(ConstVal::Str(b"Toggle".to_vec())),
                        },
                    )],
                    term: Terminator::CondJump {
                        cond: IrCond::Truthy(IrVal::Reg(3)),
                        then_bb: 2,
                        else_bb: 1,
                    },
                },
                BasicBlock {
                    id: 1,
                    start_pc: 1,
                    disp_id: 0,
                    ops: vec![(
                        1,
                        IrOp::Move {
                            dst: 3,
                            src: IrVal::Const(ConstVal::Bool(false)),
                        },
                    )],
                    term: Terminator::Jump(2),
                },
                BasicBlock {
                    id: 2,
                    start_pc: 2,
                    disp_id: 0,
                    ops: vec![
                        (
                            2,
                            IrOp::SetTable {
                                tbl: IrVal::Reg(2),
                                key: IrVal::Const(ConstVal::Str(b"Value".to_vec())),
                                val: IrVal::Reg(3),
                            },
                        ),
                        (
                            3,
                            IrOp::SetTable {
                                tbl: IrVal::Reg(2),
                                key: IrVal::Const(ConstVal::Str(b"A".to_vec())),
                                val: IrVal::Const(ConstVal::Num(1.0)),
                            },
                        ),
                        (
                            4,
                            IrOp::SetTable {
                                tbl: IrVal::Reg(2),
                                key: IrVal::Const(ConstVal::Str(b"B".to_vec())),
                                val: IrVal::Const(ConstVal::Num(2.0)),
                            },
                        ),
                        (
                            5,
                            IrOp::SetTable {
                                tbl: IrVal::Reg(2),
                                key: IrVal::Const(ConstVal::Str(b"C".to_vec())),
                                val: IrVal::Const(ConstVal::Num(3.0)),
                            },
                        ),
                        (
                            6,
                            IrOp::SetTable {
                                tbl: IrVal::Reg(2),
                                key: IrVal::Const(ConstVal::Str(b"D".to_vec())),
                                val: IrVal::Const(ConstVal::Num(4.0)),
                            },
                        ),
                    ],
                    term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Const(ConstVal::Num(
                        1.0,
                    ))])),
                },
            ],
        };

        let sf = structure_func(&func, HashMap::new(), None);
        // The last statement at top level must be `return 1`, NOT `v = false` after an early return!
        assert!(
            matches!(sf.body.last(), Some(OutStmt::Return(_))),
            "expected top-level body to end with Return, got: {:?}",
            sf.body.last()
        );
        // Must contain an `if` (or `v or false` fallback) BEFORE `return 1`, not a return inside the `if`.
        let has_return_inside_if = sf.body.iter().any(|s| match s {
            OutStmt::If {
                then_body,
                else_body,
                ..
            } => {
                then_body.iter().any(|x| matches!(x, OutStmt::Return(_)))
                    || else_body.iter().any(|x| matches!(x, OutStmt::Return(_)))
            }
            _ => false,
        });
        assert!(
            !has_return_inside_if,
            "or-false merge must not hijack continuation into an early-return if branch"
        );
    }
}

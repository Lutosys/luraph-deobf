use std::collections::{HashMap, HashSet, VecDeque};

use crate::deser::{BuiltinId, OuterEntryRole, ProtoId, RawProtoCapture, Stage2Session};
use crate::ir::{
    BasicBlock, BlockId, CallArgs, CallRets, ConstVal, IrBinOp, IrCond, IrFunc, IrOp, IrUnOp,
    IrVal, ReturnVals, Terminator,
};
use crate::luau::ast::*;

/// Lift all discovered native/JIT prototypes (`native_pids`) into `IrFunc`s by unwrapping
/// their 3-level curried wrappers, resolving upvalue cells & runtime builtins, and unflattening
/// `while true do if state <= K ...` CFF state machines into explicit CFG basic blocks.
pub fn lift_native_protos(
    session: &Stage2Session,
    native_pids: &[ProtoId],
) -> Vec<IrFunc> {
    let mut out = Vec::new();
    for &pid in native_pids {
        let Some(cap) = session.evaluator.captured_protos.get(pid) else {
            continue;
        };
        let Some(fb) = session.native_factories.get(&cap.factory_key) else {
            continue;
        };
        let role = session
            .outer_roles
            .get(&cap.factory_key)
            .cloned()
            .unwrap_or(OuterEntryRole::UserJitFactory);
        let is_bootstrap = matches!(
            role,
            OuterEntryRole::InternalCffHelper | OuterEntryRole::ChunkDecryptor
        );
        if let Some(mut func) = lift_single_native_proto(pid, cap, fb, &session.outer_roles) {
            func.is_bootstrap = is_bootstrap;
            out.push(func);
        }
    }
    out
}

fn unwrap_curried_3<'a>(fb: &'a FuncBody) -> Option<(&'a FuncBody, &'a FuncBody, &'a FuncBody)> {
    let Stmt::Return(v1) = fb.body.last()? else {
        return None;
    };
    let Expr::Func(l2) = v1.first()?.strip_parens() else {
        return None;
    };
    let Stmt::Return(v2) = l2.body.last()? else {
        return None;
    };
    let Expr::Func(l3) = v2.first()?.strip_parens() else {
        return None;
    };
    Some((fb, l2, l3))
}

fn lift_single_native_proto(
    proto_id: ProtoId,
    _cap: &RawProtoCapture,
    fb: &FuncBody,
    outer_roles: &HashMap<String, OuterEntryRole>,
) -> Option<IrFunc> {
    let (l1, l2, l3) = unwrap_curried_3(fb)?;

    // Level 1: first param is the runtime table `M` (note duplicate shadowing: check if first param is not shadowed)
    let rt_name = l1.params.first().cloned().unwrap_or_default();

    // Level 2: extract upvalue bindings `local X = uv[idx]`
    let mut upval_vars: HashMap<String, u32> = HashMap::new();
    let uv_param = l2.params.first().cloned().unwrap_or_default();
    for s in &l2.body {
        if let Stmt::Local { names, values } = s {
            for (n, v) in names.iter().zip(values.iter()) {
                if let Expr::Index { base, key } = v.strip_parens() {
                    if base.as_ident() == Some(uv_param.as_str()) {
                        if let Some(idx) = key.as_i64() {
                            if idx >= 1 {
                                upval_vars.insert(n.clone(), idx as u32);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut ctx = NativeLiftCtx::new(rt_name, upval_vars, outer_roles);

    // Bind Level-3 parameters to registers `1..=num_params`
    let num_params = l3.params.len() as u32;
    for (i, pname) in l3.params.iter().enumerate() {
        ctx.bind_var(pname.clone(), (i + 1) as u32);
    }
    ctx.next_reg = num_params + 1;

    // Detect CFF pattern in Level-3 body:
    //   `local state, ... = INIT; ...; while true do ... end`
    if let Some((cff_idx, state_var, init_state, while_body)) = find_cff_loop(&l3.body) {
        // Lower pre-loop header statements into entry block (bb 0)
        let entry_bb = ctx.new_block();
        ctx.cur_bb = entry_bb;
        for s in &l3.body[..cff_idx] {
            ctx.lower_header_stmt(s, &state_var);
        }

        // Extract state_id -> Vec<Stmt> map from the `while true` body
        let states = extract_cff_states(while_body, &state_var);

        if !states.is_empty() && states.contains_key(&init_state) {
            // Post-loop exit block (for `break`)
            let post_bb = ctx.new_block();
            ctx.cur_bb = post_bb;
            for s in &l3.body[cff_idx + 1..] {
                ctx.lower_stmt(s, None, None);
            }
            if matches!(ctx.blocks[ctx.cur_bb].term, Terminator::Unreachable) {
                ctx.blocks[ctx.cur_bb].term = Terminator::Return(ReturnVals::Empty);
            }

            // BFS over reachable CFF states starting from `init_state`
            let mut state_to_bb: HashMap<i64, BlockId> = HashMap::new();
            let mut queue: VecDeque<i64> = VecDeque::new();
            let init_bb = ctx.new_block();
            state_to_bb.insert(init_state, init_bb);
            queue.push_back(init_state);

            ctx.blocks[entry_bb].term = Terminator::Jump(init_bb);

            let mut visited: HashSet<i64> = HashSet::new();
            while let Some(st_id) = queue.pop_front() {
                if !visited.insert(st_id) {
                    continue;
                }
                let bb_id = state_to_bb[&st_id];
                let Some(stmts) = states.get(&st_id) else {
                    ctx.blocks[bb_id].term = Terminator::Unreachable;
                    continue;
                };
                ctx.cur_bb = bb_id;
                let mut next_targets = Vec::new();
                ctx.lower_cff_state_stmts(
                    stmts,
                    &state_var,
                    post_bb,
                    &mut state_to_bb,
                    &mut next_targets,
                );
                for ns in next_targets {
                    if !visited.contains(&ns) {
                        queue.push_back(ns);
                    }
                }
            }

            let total_ops: usize = ctx.blocks.iter().map(|b| b.ops.len()).sum();
            return Some(IrFunc {
                proto_id,
                name: format!("jit_{}", proto_id),
                num_params,
                is_vararg: l3.is_vararg,
                num_upvals: ctx.upval_vars.len() as u32,
                is_bootstrap: false,
                is_native_jit: true,
                entry: entry_bb,
                blocks: ctx.blocks,
                total_instrs_lifted: total_ops,
                unlifted_instrs: 0,
            });
        }
    }

    // Fallback: non-CFF direct native AST -> IR lowering
    let entry_bb = ctx.new_block();
    ctx.cur_bb = entry_bb;
    for s in &l3.body {
        ctx.lower_stmt(s, None, None);
    }
    if matches!(ctx.blocks[ctx.cur_bb].term, Terminator::Unreachable) {
        ctx.blocks[ctx.cur_bb].term = Terminator::Return(ReturnVals::Empty);
    }
    let total_ops: usize = ctx.blocks.iter().map(|b| b.ops.len()).sum();
    Some(IrFunc {
        proto_id,
        name: format!("jit_{}", proto_id),
        num_params,
        is_vararg: l3.is_vararg,
        num_upvals: ctx.upval_vars.len() as u32,
        is_bootstrap: false,
        is_native_jit: true,
        entry: entry_bb,
        blocks: ctx.blocks,
        total_instrs_lifted: total_ops,
        unlifted_instrs: 0,
    })
}

fn find_cff_loop<'a>(stmts: &'a [Stmt]) -> Option<(usize, String, i64, &'a [Stmt])> {
    let mut init_ints: HashMap<String, i64> = HashMap::new();
    for (idx, s) in stmts.iter().enumerate() {
        match s {
            Stmt::Local { names, values } => {
                for (n, v) in names.iter().zip(values.iter()) {
                    if let Some(k) = v.as_i64() {
                        init_ints.insert(n.clone(), k);
                    }
                }
            }
            Stmt::Assign { targets, values } => {
                for (t, v) in targets.iter().zip(values.iter()) {
                    if let (Some(n), Some(k)) = (t.as_ident(), v.as_i64()) {
                        init_ints.insert(n.to_string(), k);
                    }
                }
            }
            Stmt::While { cond, body } if matches!(cond.strip_parens(), Expr::Bool(true)) => {
                // Find the dispatched `if` statement inside `while true`
                for ws in body {
                    if let Stmt::If { cond: ic, .. } = ws {
                        if let Some((sv, _, _)) = parse_state_cmp_any(ic) {
                            if let Some(&init_val) = init_ints.get(&sv) {
                                return Some((idx, sv, init_val, body.as_slice()));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

#[derive(Debug, Clone, Copy)]
enum CmpKind {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

fn parse_state_cmp_any(expr: &Expr) -> Option<(String, CmpKind, i64)> {
    let Expr::BinOp { op, left, right } = expr.strip_parens() else {
        return None;
    };
    if let (Some(l), Some(k)) = (left.as_ident(), right.as_i64()) {
        let c = match op {
            BinOp::Lt => CmpKind::Lt,
            BinOp::Le => CmpKind::Le,
            BinOp::Gt => CmpKind::Gt,
            BinOp::Ge => CmpKind::Ge,
            BinOp::Eq => CmpKind::Eq,
            BinOp::Ne => CmpKind::Ne,
            _ => return None,
        };
        return Some((l.to_string(), c, k));
    }
    if let (Some(k), Some(r)) = (left.as_i64(), right.as_ident()) {
        let c = match op {
            BinOp::Lt => CmpKind::Gt,
            BinOp::Le => CmpKind::Ge,
            BinOp::Gt => CmpKind::Lt,
            BinOp::Ge => CmpKind::Le,
            BinOp::Eq => CmpKind::Eq,
            BinOp::Ne => CmpKind::Ne,
            _ => return None,
        };
        return Some((r.to_string(), c, k));
    }
    None
}

fn parse_state_cmp(expr: &Expr, state_var: &str) -> Option<(CmpKind, i64)> {
    let (v, c, k) = parse_state_cmp_any(expr)?;
    if v == state_var {
        Some((c, k))
    } else {
        None
    }
}

#[derive(Clone)]
struct StateRange {
    lo: i64,
    hi: i64,
    excl: Vec<i64>,
}

impl StateRange {
    fn new(lo: i64, hi: i64) -> Self {
        Self {
            lo,
            hi,
            excl: Vec::new(),
        }
    }

    fn single(k: i64) -> Self {
        Self {
            lo: k,
            hi: k,
            excl: Vec::new(),
        }
    }

    fn empty() -> Self {
        Self {
            lo: 1,
            hi: 0,
            excl: Vec::new(),
        }
    }

    fn contains(&self, k: i64) -> bool {
        k >= self.lo && k <= self.hi && !self.excl.contains(&k)
    }

    fn is_empty(&self) -> bool {
        if self.lo > self.hi {
            return true;
        }
        for v in self.lo..=self.hi {
            if !self.excl.contains(&v) {
                return false;
            }
        }
        true
    }

    fn without(&self, k: i64) -> Self {
        let mut r = self.clone();
        if k == r.lo {
            r.lo += 1;
            while r.lo <= r.hi && r.excl.contains(&r.lo) {
                r.lo += 1;
            }
        } else if k == r.hi {
            r.hi -= 1;
            while r.lo <= r.hi && r.excl.contains(&r.hi) {
                r.hi -= 1;
            }
        } else if k > r.lo && k < r.hi && !r.excl.contains(&k) {
            r.excl.push(k);
        }
        r
    }

    fn clamp(&self, new_lo: i64, new_hi: i64) -> Self {
        let mut lo = self.lo.max(new_lo);
        let mut hi = self.hi.min(new_hi);
        let excl: Vec<i64> = self
            .excl
            .iter()
            .copied()
            .filter(|&x| x >= lo && x <= hi)
            .collect();
        while lo <= hi && excl.contains(&lo) {
            lo += 1;
        }
        while lo <= hi && excl.contains(&hi) {
            hi -= 1;
        }
        Self { lo, hi, excl }
    }
}

fn split_state_range(rng: &StateRange, cmp: CmpKind, k: i64) -> (StateRange, StateRange) {
    match cmp {
        CmpKind::Lt => (rng.clamp(rng.lo, k - 1), rng.clamp(k, rng.hi)),
        CmpKind::Le => (rng.clamp(rng.lo, k), rng.clamp(k + 1, rng.hi)),
        CmpKind::Gt => (rng.clamp(k + 1, rng.hi), rng.clamp(rng.lo, k)),
        CmpKind::Ge => (rng.clamp(k, rng.hi), rng.clamp(rng.lo, k - 1)),
        CmpKind::Eq => (
            if rng.contains(k) {
                StateRange::single(k)
            } else {
                StateRange::empty()
            },
            rng.without(k),
        ),
        CmpKind::Ne => (
            rng.without(k),
            if rng.contains(k) {
                StateRange::single(k)
            } else {
                StateRange::empty()
            },
        ),
    }
}

fn find_max_state(stmts: &[Stmt], state_var: &str, max_s: &mut i64) {
    for s in stmts {
        if let Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        } = s
        {
            if let Some((_, k)) = parse_state_cmp(cond, state_var) {
                *max_s = (*max_s).max(k);
            }
            find_max_state(then_body, state_var, max_s);
            for (ec, eb) in elseifs {
                if let Some((_, k)) = parse_state_cmp(ec, state_var) {
                    *max_s = (*max_s).max(k);
                }
                find_max_state(eb, state_var, max_s);
            }
            if let Some(eb) = else_body {
                find_max_state(eb, state_var, max_s);
            }
        }
    }
}

fn extract_cff_states(while_body: &[Stmt], state_var: &str) -> HashMap<i64, Vec<Stmt>> {
    let mut max_s = 0i64;
    find_max_state(while_body, state_var, &mut max_s);
    let hi = (max_s + 2).min(2048);

    // Find prefix statements before the state dispatch `if` (e.g. `local a, k; Q = nil;`)
    let mut prefix: Vec<Stmt> = Vec::new();
    let mut dispatch_if: Option<&Stmt> = None;
    for s in while_body {
        if matches!(s, Stmt::If { cond, .. } if parse_state_cmp(cond, state_var).is_some()) {
            dispatch_if = Some(s);
            break;
        }
        prefix.push(s.clone());
    }
    let Some(dif) = dispatch_if else {
        return HashMap::new();
    };

    let mut out = HashMap::new();
    let root = StateRange::new(0, hi);
    walk_cff_tree(std::slice::from_ref(dif), state_var, &root, &prefix, &mut out);
    out
}

fn walk_cff_tree(
    stmts: &[Stmt],
    state_var: &str,
    rng: &StateRange,
    prefix: &[Stmt],
    out: &mut HashMap<i64, Vec<Stmt>>,
) {
    if rng.is_empty() {
        return;
    }
    if stmts.len() == 1 {
        if let Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        } = &stmts[0]
        {
            if let Some((cmp, k)) = parse_state_cmp(cond, state_var) {
                let (t_rng, mut cur_f) = split_state_range(rng, cmp, k);
                walk_cff_tree(then_body, state_var, &t_rng, prefix, out);
                for (idx, (ec, eb)) in elseifs.iter().enumerate() {
                    if let Some((ecmp, ek)) = parse_state_cmp(ec, state_var) {
                        let (et, ef) = split_state_range(&cur_f, ecmp, ek);
                        walk_cff_tree(eb, state_var, &et, prefix, out);
                        cur_f = ef;
                    } else {
                        let leaf = Stmt::If {
                            cond: ec.clone(),
                            then_body: eb.clone(),
                            elseifs: elseifs[idx + 1..].to_vec(),
                            else_body: else_body.clone(),
                        };
                        emit_cff_leaf(&cur_f, &[leaf], prefix, out);
                        return;
                    }
                }
                if let Some(eb) = else_body {
                    walk_cff_tree(eb, state_var, &cur_f, prefix, out);
                }
                return;
            }
        }
    }
    emit_cff_leaf(rng, stmts, prefix, out);
}

fn emit_cff_leaf(
    rng: &StateRange,
    stmts: &[Stmt],
    prefix: &[Stmt],
    out: &mut HashMap<i64, Vec<Stmt>>,
) {
    if rng.is_empty() {
        return;
    }
    let cap_hi = if rng.lo == rng.hi {
        rng.hi
    } else {
        rng.hi.min(rng.lo + 4)
    };
    for st in rng.lo..=cap_hi {
        if !rng.excl.contains(&st) {
            let mut full = Vec::with_capacity(prefix.len() + stmts.len());
            full.extend_from_slice(prefix);
            full.extend_from_slice(stmts);
            out.entry(st).or_insert(full);
        }
    }
}

// ============================================================================
// AST -> IR Lowerer for Native CFF States
// ============================================================================

struct NativeLiftCtx<'a> {
    rt_name: String,
    upval_vars: HashMap<String, u32>,
    outer_roles: &'a HashMap<String, OuterEntryRole>,
    scopes: Vec<HashMap<String, u32>>,
    next_reg: u32,
    blocks: Vec<BasicBlock>,
    cur_bb: BlockId,
    pseudo_pc: usize,
}

impl<'a> NativeLiftCtx<'a> {
    fn new(
        rt_name: String,
        upval_vars: HashMap<String, u32>,
        outer_roles: &'a HashMap<String, OuterEntryRole>,
    ) -> Self {
        Self {
            rt_name,
            upval_vars,
            outer_roles,
            scopes: vec![HashMap::new()],
            next_reg: 1,
            blocks: Vec::new(),
            cur_bb: 0,
            pseudo_pc: 1,
        }
    }

    fn new_block(&mut self) -> BlockId {
        let id = self.blocks.len();
        self.blocks.push(BasicBlock {
            id,
            start_pc: id,
            disp_id: 0,
            ops: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    fn alloc_reg(&mut self) -> u32 {
        let r = self.next_reg;
        self.next_reg += 1;
        r
    }

    fn bind_var(&mut self, name: String, reg: u32) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, reg);
        }
    }

    fn lookup_var(&self, name: &str) -> Option<u32> {
        for sc in self.scopes.iter().rev() {
            if let Some(&r) = sc.get(name) {
                return Some(r);
            }
        }
        None
    }

    fn emit(&mut self, op: IrOp) {
        let pc = self.pseudo_pc;
        self.pseudo_pc += 1;
        self.blocks[self.cur_bb].ops.push((pc, op));
    }

    fn lower_header_stmt(&mut self, stmt: &Stmt, state_var: &str) {
        if let Stmt::Local { names, values } = stmt {
            let mut evaled = Vec::with_capacity(values.len());
            for v in values {
                evaled.push(self.lower_expr(v));
            }
            for (i, n) in names.iter().enumerate() {
                if n == state_var {
                    continue;
                }
                let r = self.alloc_reg();
                self.bind_var(n.clone(), r);
                if let Some(val) = evaled.get(i) {
                    if *val != IrVal::Reg(r) {
                        self.emit(IrOp::Move {
                            dst: r,
                            src: val.clone(),
                        });
                    }
                }
            }
            return;
        }
        self.lower_stmt(stmt, None, None);
    }

    fn lower_cff_state_stmts(
        &mut self,
        stmts: &[Stmt],
        state_var: &str,
        post_bb: BlockId,
        state_to_bb: &mut HashMap<i64, BlockId>,
        next_targets: &mut Vec<i64>,
    ) {
        self.scopes.push(HashMap::new());
        for s in stmts {
            if !matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                break;
            }
            // Check if this statement assigns `state_var`!
            if let Stmt::Assign { targets, values } = s {
                if let Some(sv_pos) = targets.iter().position(|t| t.as_ident() == Some(state_var)) {
                    // Snapshot all RHS first (excluding state_var expression for special edge handling!)
                    let mut rhs_vals: Vec<Option<IrVal>> = vec![None; targets.len()];
                    let mut state_expr: Option<&Expr> = None;
                    for (i, v) in values.iter().enumerate() {
                        if i == sv_pos {
                            state_expr = Some(v);
                        } else if i < targets.len() {
                            rhs_vals[i] = Some(self.lower_expr(v));
                        }
                    }
                    // Emit all non-state assignments
                    for (i, t) in targets.iter().enumerate() {
                        if i == sv_pos {
                            continue;
                        }
                        let val = rhs_vals[i]
                            .clone()
                            .unwrap_or(IrVal::Const(ConstVal::Nil));
                        self.lower_assign_target(t, val);
                    }
                    // Convert `state_expr` into a CFG Terminator!
                    if let Some(se) = state_expr {
                        self.emit_state_transition(se, state_to_bb, next_targets);
                    }
                    continue;
                }
            }
            match s {
                Stmt::Return(vals) => {
                    let rv = self.lower_return_vals(vals);
                    self.blocks[self.cur_bb].term = Terminator::Return(rv);
                }
                Stmt::Break => {
                    self.blocks[self.cur_bb].term = Terminator::Jump(post_bb);
                }
                Stmt::If {
                    cond,
                    then_body,
                    elseifs,
                    else_body,
                } => {
                    self.lower_cff_if(
                        cond,
                        then_body,
                        elseifs,
                        else_body.as_deref(),
                        state_var,
                        post_bb,
                        state_to_bb,
                        next_targets,
                    );
                }
                other => {
                    self.lower_stmt(other, Some(post_bb), None);
                }
            }
        }
        self.scopes.pop();
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_cff_if(
        &mut self,
        cond: &Expr,
        then_body: &[Stmt],
        elseifs: &[(Expr, Vec<Stmt>)],
        else_body: Option<&[Stmt]>,
        state_var: &str,
        post_bb: BlockId,
        state_to_bb: &mut HashMap<i64, BlockId>,
        next_targets: &mut Vec<i64>,
    ) {
        let ic = self.lower_cond(cond);
        let then_bb = self.new_block();
        let else_bb = self.new_block();
        let merge_bb = self.new_block();

        self.blocks[self.cur_bb].term = Terminator::CondJump {
            cond: ic,
            then_bb,
            else_bb,
        };

        self.cur_bb = then_bb;
        self.lower_cff_state_stmts(then_body, state_var, post_bb, state_to_bb, next_targets);
        if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
            self.blocks[self.cur_bb].term = Terminator::Jump(merge_bb);
        }

        self.cur_bb = else_bb;
        if !elseifs.is_empty() {
            let (ec, eb) = &elseifs[0];
            self.lower_cff_if(
                ec,
                eb,
                &elseifs[1..],
                else_body,
                state_var,
                post_bb,
                state_to_bb,
                next_targets,
            );
        } else if let Some(eb) = else_body {
            self.lower_cff_state_stmts(eb, state_var, post_bb, state_to_bb, next_targets);
        }
        if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
            self.blocks[self.cur_bb].term = Terminator::Jump(merge_bb);
        }

        self.cur_bb = merge_bb;
    }

    fn emit_state_transition(
        &mut self,
        expr: &Expr,
        state_to_bb: &mut HashMap<i64, BlockId>,
        next_targets: &mut Vec<i64>,
    ) {
        // 1) Direct integer target `state = K`
        if let Some(k) = expr.as_i64() {
            let bb = self.get_or_create_state_bb(k, state_to_bb, next_targets);
            self.blocks[self.cur_bb].term = Terminator::Jump(bb);
            return;
        }
        // 2) Conditional ternary `cond and A or B`
        if let Expr::BinOp {
            op: BinOp::Or,
            left,
            right,
        } = expr.strip_parens()
        {
            if let Expr::BinOp {
                op: BinOp::And,
                left: cond_e,
                right: a_e,
            } = left.strip_parens()
            {
                if let (Some(a), Some(b)) = (a_e.as_i64(), right.as_i64()) {
                    let ic = self.lower_cond(cond_e);
                    let tb = self.get_or_create_state_bb(a, state_to_bb, next_targets);
                    let eb = self.get_or_create_state_bb(b, state_to_bb, next_targets);
                    self.blocks[self.cur_bb].term = Terminator::CondJump {
                        cond: ic,
                        then_bb: tb,
                        else_bb: eb,
                    };
                    return;
                }
            }
        }
        // 3) Luau `if cond then A else B`
        if let Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        } = expr.strip_parens()
        {
            if elseifs.is_empty() {
                if let (Some(a), Some(b)) = (then_expr.as_i64(), else_expr.as_i64()) {
                    let ic = self.lower_cond(cond);
                    let tb = self.get_or_create_state_bb(a, state_to_bb, next_targets);
                    let eb = self.get_or_create_state_bb(b, state_to_bb, next_targets);
                    self.blocks[self.cur_bb].term = Terminator::CondJump {
                        cond: ic,
                        then_bb: tb,
                        else_bb: eb,
                    };
                    return;
                }
            }
        }
        // Fallback: evaluate dynamically
        let v = self.lower_expr(expr);
        if let IrVal::Reg(r) = v {
            self.blocks[self.cur_bb].term = Terminator::IndirectJump {
                reg: r,
                targets: Vec::new(),
            };
        }
    }

    fn get_or_create_state_bb(
        &mut self,
        st: i64,
        state_to_bb: &mut HashMap<i64, BlockId>,
        next_targets: &mut Vec<i64>,
    ) -> BlockId {
        if let Some(&bb) = state_to_bb.get(&st) {
            bb
        } else {
            let bb = self.new_block();
            state_to_bb.insert(st, bb);
            next_targets.push(st);
            bb
        }
    }

    fn lower_stmt(
        &mut self,
        stmt: &Stmt,
        break_bb: Option<BlockId>,
        cont_bb: Option<BlockId>,
    ) {
        if !matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
            return;
        }
        match stmt {
            Stmt::Local { names, values } => {
                // Multi-return single call: `local a, b = f(...)`
                if names.len() >= 2 && values.len() == 1 {
                    if let Some((f, args)) = self.try_extract_call(&values[0]) {
                        let mut regs = Vec::with_capacity(names.len());
                        for n in names {
                            let r = self.alloc_reg();
                            self.bind_var(n.clone(), r);
                            regs.push(r);
                        }
                        self.emit(IrOp::Call {
                            func: f,
                            args,
                            rets: CallRets::Multi(regs),
                        });
                        return;
                    }
                }
                let mut evaled = Vec::with_capacity(values.len());
                for v in values {
                    evaled.push(self.lower_expr(v));
                }
                for (i, n) in names.iter().enumerate() {
                    let r = self.alloc_reg();
                    self.bind_var(n.clone(), r);
                    let src = evaled.get(i).cloned().unwrap_or(IrVal::Const(ConstVal::Nil));
                    self.emit(IrOp::Move { dst: r, src });
                }
            }
            Stmt::Assign { targets, values } => {
                if targets.len() >= 2 && values.len() == 1 {
                    if let Some((f, args)) = self.try_extract_call(&values[0]) {
                        let mut regs = Vec::with_capacity(targets.len());
                        for _ in targets {
                            regs.push(self.alloc_reg());
                        }
                        self.emit(IrOp::Call {
                            func: f,
                            args,
                            rets: CallRets::Multi(regs.clone()),
                        });
                        for (t, r) in targets.iter().zip(regs) {
                            self.lower_assign_target(t, IrVal::Reg(r));
                        }
                        return;
                    }
                }
                let mut evaled = Vec::with_capacity(values.len());
                for v in values {
                    evaled.push(self.lower_expr(v));
                }
                // Snapshot into temps if multi-assign (handles swaps `r[a], r[b] = r[b], r[a]`!)
                let vals: Vec<IrVal> = if targets.len() > 1 {
                    evaled
                        .into_iter()
                        .map(|v| {
                            let tmp = self.alloc_reg();
                            self.emit(IrOp::Move { dst: tmp, src: v });
                            IrVal::Reg(tmp)
                        })
                        .collect()
                } else {
                    evaled
                };
                for (i, t) in targets.iter().enumerate() {
                    let val = vals.get(i).cloned().unwrap_or(IrVal::Const(ConstVal::Nil));
                    self.lower_assign_target(t, val);
                }
            }
            Stmt::CompoundAssign { target, op, value } => {
                let lhs = self.lower_expr(target);
                let rhs = self.lower_expr(value);
                let bop = match op {
                    CompoundOp::Add => IrBinOp::Add,
                    CompoundOp::Sub => IrBinOp::Sub,
                    CompoundOp::Mul => IrBinOp::Mul,
                    CompoundOp::Div => IrBinOp::Div,
                    CompoundOp::FloorDiv => IrBinOp::FloorDiv,
                    CompoundOp::Mod => IrBinOp::Mod,
                    CompoundOp::Pow => IrBinOp::Pow,
                    CompoundOp::Concat => IrBinOp::Concat,
                };
                let tmp = self.alloc_reg();
                self.emit(IrOp::BinOp {
                    dst: tmp,
                    op: bop,
                    lhs,
                    rhs,
                });
                self.lower_assign_target(target, IrVal::Reg(tmp));
            }
            Stmt::Call(expr) => {
                if let Some((f, args)) = self.try_extract_call(expr) {
                    self.emit(IrOp::Call {
                        func: f,
                        args,
                        rets: CallRets::None,
                    });
                } else {
                    let _ = self.lower_expr(expr);
                }
            }
            Stmt::Return(vals) => {
                let rv = self.lower_return_vals(vals);
                self.blocks[self.cur_bb].term = Terminator::Return(rv);
            }
            Stmt::Break => {
                if let Some(bb) = break_bb {
                    self.blocks[self.cur_bb].term = Terminator::Jump(bb);
                }
            }
            Stmt::Continue => {
                if let Some(cb) = cont_bb {
                    self.blocks[self.cur_bb].term = Terminator::Jump(cb);
                }
            }
            Stmt::Do(body) => {
                self.scopes.push(HashMap::new());
                for s in body {
                    self.lower_stmt(s, break_bb, cont_bb);
                }
                self.scopes.pop();
            }
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                let ic = self.lower_cond(cond);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let merge_bb = self.new_block();
                self.blocks[self.cur_bb].term = Terminator::CondJump {
                    cond: ic,
                    then_bb,
                    else_bb,
                };

                self.cur_bb = then_bb;
                self.scopes.push(HashMap::new());
                for s in then_body {
                    self.lower_stmt(s, break_bb, cont_bb);
                }
                self.scopes.pop();
                if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                    self.blocks[self.cur_bb].term = Terminator::Jump(merge_bb);
                }

                self.cur_bb = else_bb;
                if !elseifs.is_empty() {
                    let next_if = Stmt::If {
                        cond: elseifs[0].0.clone(),
                        then_body: elseifs[0].1.clone(),
                        elseifs: elseifs[1..].to_vec(),
                        else_body: else_body.clone(),
                    };
                    self.lower_stmt(&next_if, break_bb, cont_bb);
                } else if let Some(eb) = else_body {
                    self.scopes.push(HashMap::new());
                    for s in eb {
                        self.lower_stmt(s, break_bb, cont_bb);
                    }
                    self.scopes.pop();
                }
                if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                    self.blocks[self.cur_bb].term = Terminator::Jump(merge_bb);
                }

                self.cur_bb = merge_bb;
            }
            Stmt::While { cond, body } => {
                let hdr_bb = self.new_block();
                let body_bb = self.new_block();
                let exit_bb = self.new_block();
                self.blocks[self.cur_bb].term = Terminator::Jump(hdr_bb);
                self.cur_bb = hdr_bb;
                let ic = self.lower_cond(cond);
                self.blocks[self.cur_bb].term = Terminator::CondJump {
                    cond: ic,
                    then_bb: body_bb,
                    else_bb: exit_bb,
                };
                self.cur_bb = body_bb;
                self.scopes.push(HashMap::new());
                for s in body {
                    self.lower_stmt(s, Some(exit_bb), Some(hdr_bb));
                }
                self.scopes.pop();
                if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                    self.blocks[self.cur_bb].term = Terminator::Jump(hdr_bb);
                }
                self.cur_bb = exit_bb;
            }
            Stmt::Repeat { body, cond } => {
                let body_bb = self.new_block();
                let exit_bb = self.new_block();
                self.blocks[self.cur_bb].term = Terminator::Jump(body_bb);
                self.cur_bb = body_bb;
                self.scopes.push(HashMap::new());
                for s in body {
                    self.lower_stmt(s, Some(exit_bb), Some(body_bb));
                }
                let ic = self.lower_cond(cond);
                self.scopes.pop();
                if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                    self.blocks[self.cur_bb].term = Terminator::CondJump {
                        cond: ic,
                        then_bb: exit_bb,
                        else_bb: body_bb,
                    };
                }
                self.cur_bb = exit_bb;
            }
            Stmt::ForNum {
                var,
                start,
                end,
                step,
                body,
            } => {
                let base = self.alloc_reg();
                let _lim = self.alloc_reg();
                let _stp = self.alloc_reg();
                let var_r = self.alloc_reg();
                let sv = self.lower_expr(start);
                let ev = self.lower_expr(end);
                let stpv = step
                    .as_ref()
                    .map(|e| self.lower_expr(e))
                    .unwrap_or(IrVal::Const(ConstVal::Num(1.0)));
                self.emit(IrOp::Move { dst: base, src: sv });
                self.emit(IrOp::Move { dst: base + 1, src: ev });
                self.emit(IrOp::Move { dst: base + 2, src: stpv });
                self.emit(IrOp::ForNumPrep { base_reg: base });
                let step_bb = self.new_block();
                let body_bb = self.new_block();
                let exit_bb = self.new_block();
                self.blocks[self.cur_bb].term = Terminator::Jump(step_bb);
                self.blocks[step_bb].term = Terminator::ForNumStep {
                    var_reg: var_r,
                    body_bb,
                    exit_bb,
                };
                self.cur_bb = body_bb;
                self.scopes.push(HashMap::new());
                self.bind_var(var.clone(), var_r);
                for s in body {
                    self.lower_stmt(s, Some(exit_bb), Some(step_bb));
                }
                self.scopes.pop();
                if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                    self.blocks[self.cur_bb].term = Terminator::Jump(step_bb);
                }
                self.cur_bb = exit_bb;
            }
            Stmt::ForGen { vars, iters, body } => {
                let base = self.alloc_reg();
                let _s = self.alloc_reg();
                let _c = self.alloc_reg();
                for (i, ie) in iters.iter().take(3).enumerate() {
                    let v = self.lower_expr(ie);
                    self.emit(IrOp::Move {
                        dst: base + i as u32,
                        src: v,
                    });
                }
                self.emit(IrOp::ForGenPrep {
                    base_reg: base,
                    var_count: vars.len() as u32,
                });
                let mut vregs = Vec::with_capacity(vars.len());
                for _ in vars {
                    vregs.push(self.alloc_reg());
                }
                let step_bb = self.new_block();
                let body_bb = self.new_block();
                let exit_bb = self.new_block();
                self.blocks[self.cur_bb].term = Terminator::Jump(step_bb);
                self.blocks[step_bb].term = Terminator::ForGenStep {
                    base_reg: base,
                    var_regs: vregs.clone(),
                    body_bb,
                    exit_bb,
                };
                self.cur_bb = body_bb;
                self.scopes.push(HashMap::new());
                for (vn, vr) in vars.iter().zip(vregs) {
                    self.bind_var(vn.clone(), vr);
                }
                for s in body {
                    self.lower_stmt(s, Some(exit_bb), Some(step_bb));
                }
                self.scopes.pop();
                if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                    self.blocks[self.cur_bb].term = Terminator::Jump(step_bb);
                }
                self.cur_bb = exit_bb;
            }
            Stmt::LocalFunc { name, .. } => {
                let r = self.alloc_reg();
                self.bind_var(name.clone(), r);
                self.emit(IrOp::Move {
                    dst: r,
                    src: IrVal::Const(ConstVal::RawOpaque(format!("local_fn_{}", name))),
                });
            }
            Stmt::FuncDecl { .. } => {}
        }
    }

    fn lower_assign_target(&mut self, target: &Expr, val: IrVal) {
        // Check upval cell store: `uv[s1][uv[s2]] = val`
        if let Some(uv_idx) = self.match_upval_cell(target) {
            self.emit(IrOp::SetUpval {
                idx: uv_idx,
                is_cell: true,
                val,
            });
            return;
        }
        // Check upval table store: `uv[s1][uv[s2]][k] = val`
        if let Expr::Index { base, key } = target.strip_parens() {
            if let Some(uv_idx) = self.match_upval_cell(base) {
                let k = self.lower_expr(key);
                self.emit(IrOp::SetUpvalTable {
                    idx: uv_idx,
                    is_cell: true,
                    key: k,
                    val,
                });
                return;
            }
            let tbl = self.lower_expr(base);
            let k = self.lower_expr(key);
            if matches!(tbl, IrVal::Env) {
                self.emit(IrOp::SetGlobal { key: k, val });
            } else {
                self.emit(IrOp::SetTable { tbl, key: k, val });
            }
            return;
        }
        if let Expr::Field { base, field } = target.strip_parens() {
            let tbl = self.lower_expr(base);
            let k = IrVal::Const(ConstVal::Str(field.as_bytes().to_vec()));
            if matches!(tbl, IrVal::Env) {
                self.emit(IrOp::SetGlobal { key: k, val });
            } else {
                self.emit(IrOp::SetTable { tbl, key: k, val });
            }
            return;
        }
        if let Some(name) = target.as_ident() {
            if let Some(r) = self.lookup_var(name) {
                self.emit(IrOp::Move { dst: r, src: val });
            } else {
                self.emit(IrOp::SetGlobal {
                    key: IrVal::Const(ConstVal::Str(name.as_bytes().to_vec())),
                    val,
                });
            }
        }
    }

    /// Matches Luraph's upvalue cell access `X[s1][X[s2]]` where `X` is a Level-2 upval binding.
    fn match_upval_cell(&self, expr: &Expr) -> Option<u32> {
        let Expr::Index { base, key } = expr.strip_parens() else {
            return None;
        };
        let Expr::Index { base: b1, key: k1 } = base.strip_parens() else {
            return None;
        };
        let Expr::Index { base: b2, key: k2 } = key.strip_parens() else {
            return None;
        };
        let name = b1.as_ident()?;
        if b2.as_ident() != Some(name) {
            return None;
        }
        if k1.as_i64().is_none() || k2.as_i64().is_none() {
            return None;
        }
        if self.lookup_var(name).is_some() {
            return None;
        }
        self.upval_vars.get(name).copied()
    }

    fn try_extract_call(&mut self, expr: &Expr) -> Option<(IrVal, CallArgs)> {
        match expr.strip_parens() {
            Expr::Call { func, args } => {
                let fv = self.lower_expr(func);
                let av: Vec<IrVal> = args.iter().map(|a| self.lower_expr(a)).collect();
                Some((fv, CallArgs::Fixed(av)))
            }
            Expr::MethodCall { base, method, args } => {
                let obj = self.lower_expr(base);
                let m = IrVal::Const(ConstVal::Str(method.as_bytes().to_vec()));
                let tmp_f = self.alloc_reg();
                self.emit(IrOp::GetTable {
                    dst: tmp_f,
                    tbl: obj.clone(),
                    key: m,
                });
                let mut av = Vec::with_capacity(args.len() + 1);
                av.push(obj);
                for a in args {
                    av.push(self.lower_expr(a));
                }
                Some((IrVal::Reg(tmp_f), CallArgs::Fixed(av)))
            }
            _ => None,
        }
    }

    fn lower_return_vals(&mut self, vals: &[Expr]) -> ReturnVals {
        if vals.is_empty() {
            ReturnVals::Empty
        } else {
            ReturnVals::Fixed(vals.iter().map(|v| self.lower_expr(v)).collect())
        }
    }

    fn lower_cond(&mut self, expr: &Expr) -> IrCond {
        match expr.strip_parens() {
            Expr::UnOp {
                op: UnOp::Not,
                expr: inner,
            } => self.lower_cond(inner).invert(),
            Expr::BinOp { op, left, right } => {
                if let Some(ir_op) = IrBinOp::from_ast(*op) {
                    if ir_op.is_cmp() {
                        let l = self.lower_expr(left);
                        let r = self.lower_expr(right);
                        return IrCond::Cmp {
                            op: ir_op,
                            lhs: l,
                            rhs: r,
                        };
                    }
                }
                let v = self.lower_expr(expr);
                IrCond::Truthy(v)
            }
            _ => {
                let v = self.lower_expr(expr);
                IrCond::Truthy(v)
            }
        }
    }

    fn lower_expr(&mut self, expr: &Expr) -> IrVal {
        // Check upvalue cell dereference first: `X[6][X[5]]`
        if let Some(uv_idx) = self.match_upval_cell(expr) {
            return IrVal::Upval {
                idx: uv_idx,
                is_cell: true,
            };
        }
        match expr.strip_parens() {
            Expr::Nil => IrVal::Const(ConstVal::Nil),
            Expr::Bool(b) => IrVal::Const(ConstVal::Bool(*b)),
            Expr::Num(n) => IrVal::Const(ConstVal::Num(*n)),
            Expr::Str(s) => IrVal::Const(ConstVal::Str(s.clone())),
            Expr::Vararg => IrVal::Vararg,
            Expr::Ident(name) => {
                // Lua lexical shadowing: Level-3 params/locals shadow Level-2 upvalue locals,
                // which in turn shadow the Level-1 runtime-table parameter (all levels often
                // reuse the same short names like `v`).
                if let Some(r) = self.lookup_var(name) {
                    return IrVal::Reg(r);
                }
                if let Some(&uv_idx) = self.upval_vars.get(name) {
                    return IrVal::Upval {
                        idx: uv_idx,
                        is_cell: false,
                    };
                }
                if name == &self.rt_name {
                    return IrVal::RuntimeTable;
                }
                if let Some(bid) = BuiltinId::from_name(name) {
                    return IrVal::Const(ConstVal::Builtin(bid));
                }
                let dst = self.alloc_reg();
                self.emit(IrOp::LoadGlobal {
                    dst,
                    key: IrVal::Const(ConstVal::Str(name.as_bytes().to_vec())),
                });
                IrVal::Reg(dst)
            }
            Expr::Index { base, key } => {
                // Runtime table builtin resolution: `M[39]` -> `bit32.band`
                // (only when `base` actually resolves to the unshadowed runtime table).
                let tbl = self.lower_expr(base);
                if matches!(tbl, IrVal::RuntimeTable) {
                    let kstr = if let Some(k) = key.as_i64() {
                        Some(format!("{}", k))
                    } else if let Expr::Str(s) = key.strip_parens() {
                        Some(String::from_utf8_lossy(s).into_owned())
                    } else {
                        None
                    };
                    if let Some(ks) = kstr {
                        return match self.outer_roles.get(&ks) {
                            Some(OuterEntryRole::Builtin(BuiltinId::Getfenv)) => IrVal::Env,
                            Some(OuterEntryRole::Builtin(bid)) => {
                                IrVal::Const(ConstVal::Builtin(*bid))
                            }
                            _ => IrVal::RuntimeField(ks),
                        };
                    }
                }
                let k = self.lower_expr(key);
                let dst = self.alloc_reg();
                if matches!(tbl, IrVal::Env) {
                    self.emit(IrOp::LoadGlobal { dst, key: k });
                } else {
                    self.emit(IrOp::GetTable { dst, tbl, key: k });
                }
                IrVal::Reg(dst)
            }
            Expr::Field { base, field } => {
                let tbl = self.lower_expr(base);
                if matches!(tbl, IrVal::RuntimeTable) {
                    return match self.outer_roles.get(field) {
                        Some(OuterEntryRole::Builtin(BuiltinId::Getfenv)) => IrVal::Env,
                        Some(OuterEntryRole::Builtin(bid)) => {
                            IrVal::Const(ConstVal::Builtin(*bid))
                        }
                        _ => IrVal::RuntimeField(field.clone()),
                    };
                }
                let k = IrVal::Const(ConstVal::Str(field.as_bytes().to_vec()));
                let dst = self.alloc_reg();
                if matches!(tbl, IrVal::Env) {
                    self.emit(IrOp::LoadGlobal { dst, key: k });
                } else {
                    self.emit(IrOp::GetTable { dst, tbl, key: k });
                }
                IrVal::Reg(dst)
            }
            Expr::UnOp { op, expr: inner } => {
                let v = self.lower_expr(inner);
                let dst = self.alloc_reg();
                self.emit(IrOp::UnOp {
                    dst,
                    op: IrUnOp::from_ast(*op),
                    val: v,
                });
                IrVal::Reg(dst)
            }
            Expr::BinOp {
                op: BinOp::And,
                left,
                right,
            } => {
                // Short-circuit `a and b`
                let dst = self.alloc_reg();
                let lv = self.lower_expr(left);
                self.emit(IrOp::Move {
                    dst,
                    src: lv.clone(),
                });
                let rhs_bb = self.new_block();
                let merge_bb = self.new_block();
                self.blocks[self.cur_bb].term = Terminator::CondJump {
                    cond: IrCond::Truthy(IrVal::Reg(dst)),
                    then_bb: rhs_bb,
                    else_bb: merge_bb,
                };
                self.cur_bb = rhs_bb;
                let rv = self.lower_expr(right);
                self.emit(IrOp::Move { dst, src: rv });
                if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                    self.blocks[self.cur_bb].term = Terminator::Jump(merge_bb);
                }
                self.cur_bb = merge_bb;
                IrVal::Reg(dst)
            }
            Expr::BinOp {
                op: BinOp::Or,
                left,
                right,
            } => {
                // Short-circuit `a or b`
                let dst = self.alloc_reg();
                let lv = self.lower_expr(left);
                self.emit(IrOp::Move {
                    dst,
                    src: lv.clone(),
                });
                let rhs_bb = self.new_block();
                let merge_bb = self.new_block();
                self.blocks[self.cur_bb].term = Terminator::CondJump {
                    cond: IrCond::Truthy(IrVal::Reg(dst)),
                    then_bb: merge_bb,
                    else_bb: rhs_bb,
                };
                self.cur_bb = rhs_bb;
                let rv = self.lower_expr(right);
                self.emit(IrOp::Move { dst, src: rv });
                if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                    self.blocks[self.cur_bb].term = Terminator::Jump(merge_bb);
                }
                self.cur_bb = merge_bb;
                IrVal::Reg(dst)
            }
            Expr::BinOp { op, left, right } => {
                let lhs = self.lower_expr(left);
                let rhs = self.lower_expr(right);
                let dst = self.alloc_reg();
                let ir_op = IrBinOp::from_ast(*op).unwrap_or(IrBinOp::Add);
                self.emit(IrOp::BinOp {
                    dst,
                    op: ir_op,
                    lhs,
                    rhs,
                });
                IrVal::Reg(dst)
            }
            Expr::Call { func, args } => {
                let fv = self.lower_expr(func);
                let av: Vec<IrVal> = args.iter().map(|a| self.lower_expr(a)).collect();
                let dst = self.alloc_reg();
                // Direct bit32 binary builtin -> IrBinOp!
                if let IrVal::Const(ConstVal::Builtin(bid)) = fv {
                    if let Some(bop) = IrBinOp::from_bit32(bid) {
                        if av.len() == 2 {
                            self.emit(IrOp::BinOp {
                                dst,
                                op: bop,
                                lhs: av[0].clone(),
                                rhs: av[1].clone(),
                            });
                            return IrVal::Reg(dst);
                        }
                    }
                    if bid == BuiltinId::Bit32Bnot && av.len() == 1 {
                        self.emit(IrOp::UnOp {
                            dst,
                            op: IrUnOp::BitNot,
                            val: av[0].clone(),
                        });
                        return IrVal::Reg(dst);
                    }
                }
                self.emit(IrOp::Call {
                    func: fv,
                    args: CallArgs::Fixed(av),
                    rets: CallRets::Single(dst),
                });
                IrVal::Reg(dst)
            }
            Expr::MethodCall { base, method, args } => {
                let obj = self.lower_expr(base);
                let m = IrVal::Const(ConstVal::Str(method.as_bytes().to_vec()));
                let tmp_f = self.alloc_reg();
                self.emit(IrOp::GetTable {
                    dst: tmp_f,
                    tbl: obj.clone(),
                    key: m,
                });
                let mut av = Vec::with_capacity(args.len() + 1);
                av.push(obj);
                for a in args {
                    av.push(self.lower_expr(a));
                }
                let dst = self.alloc_reg();
                self.emit(IrOp::Call {
                    func: IrVal::Reg(tmp_f),
                    args: CallArgs::Fixed(av),
                    rets: CallRets::Single(dst),
                });
                IrVal::Reg(dst)
            }
            Expr::Table(fields) => {
                let dst = self.alloc_reg();
                self.emit(IrOp::NewTable { dst });
                let mut arr_i = 1i64;
                for f in fields {
                    match f {
                        TableField::ArrayVal(v) => {
                            let vv = self.lower_expr(v);
                            self.emit(IrOp::SetTable {
                                tbl: IrVal::Reg(dst),
                                key: IrVal::Const(ConstVal::Num(arr_i as f64)),
                                val: vv,
                            });
                            arr_i += 1;
                        }
                        TableField::NameVal(n, v) => {
                            let vv = self.lower_expr(v);
                            self.emit(IrOp::SetTable {
                                tbl: IrVal::Reg(dst),
                                key: IrVal::Const(ConstVal::Str(n.as_bytes().to_vec())),
                                val: vv,
                            });
                        }
                        TableField::KeyVal(k, v) => {
                            let kv = self.lower_expr(k);
                            let vv = self.lower_expr(v);
                            self.emit(IrOp::SetTable {
                                tbl: IrVal::Reg(dst),
                                key: kv,
                                val: vv,
                            });
                        }
                    }
                }
                IrVal::Reg(dst)
            }
            Expr::IfExpr {
                cond,
                then_expr,
                elseifs,
                else_expr,
            } => {
                let dst = self.alloc_reg();
                let ic = self.lower_cond(cond);
                let tb = self.new_block();
                let eb = self.new_block();
                let mb = self.new_block();
                self.blocks[self.cur_bb].term = Terminator::CondJump {
                    cond: ic,
                    then_bb: tb,
                    else_bb: eb,
                };
                self.cur_bb = tb;
                let tv = self.lower_expr(then_expr);
                self.emit(IrOp::Move { dst, src: tv });
                if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                    self.blocks[self.cur_bb].term = Terminator::Jump(mb);
                }
                self.cur_bb = eb;
                let ev = if !elseifs.is_empty() {
                    let sub = Expr::IfExpr {
                        cond: Box::new(elseifs[0].0.clone()),
                        then_expr: Box::new(elseifs[0].1.clone()),
                        elseifs: elseifs[1..].to_vec(),
                        else_expr: else_expr.clone(),
                    };
                    self.lower_expr(&sub)
                } else {
                    self.lower_expr(else_expr)
                };
                self.emit(IrOp::Move { dst, src: ev });
                if matches!(self.blocks[self.cur_bb].term, Terminator::Unreachable) {
                    self.blocks[self.cur_bb].term = Terminator::Jump(mb);
                }
                self.cur_bb = mb;
                IrVal::Reg(dst)
            }
            Expr::Func(_) => IrVal::Const(ConstVal::RawOpaque("nested_fn".into())),
            Expr::Paren(inner) => self.lower_expr(inner),
        }
    }
}



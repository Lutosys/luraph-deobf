use std::collections::HashMap;

use crate::luau::ast::*;

use super::roles::{unwrap_vm_factory, VmFactoryRoles, VmRole};

/// Sentinel dispatcher ID assigned when a VM dispatcher selector uses an unresolved hoisted constant
/// (e.g. `if disp == consts[201] then while true do ... end`). Resolved dynamically once any
/// `SwitchDisp` or `init_disp` targets the unmatched runtime dispatcher ID.
pub const UNRESOLVED_DISP_ID: u32 = u32::MAX;

#[derive(Debug, Clone)]
pub struct HandlerAst {
    pub disp_id: u32,
    pub opcode: u32,
    pub stmts: Vec<Stmt>,
}

#[derive(Debug, Clone)]
pub struct DispatcherInfo {
    pub disp_id: u32,
    pub op_col: u8,
    pub op_var: String,
    pub handlers: HashMap<u32, HandlerAst>,
    pub default_handler: Option<HandlerAst>,
}

/// Extract every dispatcher loop and recursively partition its binary-search tree over `op`
/// into an exact `HashMap<u32, HandlerAst>` covering every reachable opcode leaf.
pub fn extract_dispatchers(
    fb: &FuncBody,
    roles: &VmFactoryRoles,
) -> HashMap<u32, DispatcherInfo> {
    let mut dispatchers = HashMap::new();
    let Some(unwrapped) = unwrap_vm_factory(fb) else {
        return dispatchers;
    };

    // Detect `local u = (init_disp == FIRST_ID)` pattern in Level 3 header (used by direct VMs like `[117]`)
    let mut init_cond_map: HashMap<String, u32> = HashMap::new();
    for s in &unwrapped.level3.body {
        if let Stmt::Local { names, values } = s {
            for (i, n) in names.iter().enumerate() {
                if let Some(Expr::BinOp {
                    op: BinOp::Eq,
                    left,
                    right,
                }) = values.get(i).map(|e| e.strip_parens())
                {
                    if let (Some(l), Some(id)) = (left.as_ident(), right.as_i64()) {
                        if roles.var_roles.get(l) == Some(&VmRole::InitDisp) {
                            init_cond_map.insert(n.clone(), id as u32);
                        }
                    } else if let (Some(id), Some(r)) = (left.as_i64(), right.as_ident()) {
                        if roles.var_roles.get(r) == Some(&VmRole::InitDisp) {
                            init_cond_map.insert(n.clone(), id as u32);
                        }
                    }
                }
            }
        }
    }

    collect_dispatcher_loops(
        unwrapped.disp_stmts,
        roles,
        &init_cond_map,
        &mut dispatchers,
    );
    dispatchers
}

fn collect_dispatcher_loops(
    stmts: &[Stmt],
    roles: &VmFactoryRoles,
    init_cond_map: &HashMap<String, u32>,
    out: &mut HashMap<u32, DispatcherInfo>,
) {
    for stmt in stmts {
        if crate::stage1::infinite_vm_loop_body(stmt).is_some() {
            // Single-dispatcher VM (no outer `if disp == ID` wrapper!)
            if let Some(info) = extract_single_dispatcher(0, std::slice::from_ref(stmt), roles) {
                out.insert(0, info);
            }
            continue;
        }
        match stmt {
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                if let Some(disp_id) = extract_disp_id(cond, roles, init_cond_map) {
                    if let Some(info) = extract_single_dispatcher(disp_id, then_body, roles) {
                        out.insert(disp_id, info);
                    }
                } else {
                    collect_dispatcher_loops(then_body, roles, init_cond_map, out);
                }
                for (ec, eb) in elseifs {
                    if let Some(disp_id) = extract_disp_id(ec, roles, init_cond_map) {
                        if let Some(info) = extract_single_dispatcher(disp_id, eb, roles) {
                            out.insert(disp_id, info);
                        }
                    } else {
                        collect_dispatcher_loops(eb, roles, init_cond_map, out);
                    }
                }
                if let Some(eb) = else_body {
                    collect_dispatcher_loops(eb, roles, init_cond_map, out);
                }
            }
            _ => {}
        }
    }
}

fn extract_disp_id(
    cond: &Expr,
    roles: &VmFactoryRoles,
    init_cond_map: &HashMap<String, u32>,
) -> Option<u32> {
    let is_const_ref = |e: &Expr| -> bool {
        matches!(
            e.strip_parens(),
            Expr::Index { base, key } if base.as_ident().is_some() && key.as_i64().is_some()
        )
    };
    match cond.strip_parens() {
        Expr::Ident(id) => init_cond_map.get(id).copied(),
        Expr::BinOp {
            op: BinOp::Eq,
            left,
            right,
        } => {
            if let Some(l) = left.as_ident() {
                if matches!(
                    roles.var_roles.get(l),
                    Some(VmRole::DispId | VmRole::InitDisp)
                ) {
                    if let Some(n) = right.as_i64() {
                        return Some(n as u32);
                    }
                    if is_const_ref(right) {
                        return Some(UNRESOLVED_DISP_ID);
                    }
                }
            }
            if let Some(r) = right.as_ident() {
                if matches!(
                    roles.var_roles.get(r),
                    Some(VmRole::DispId | VmRole::InitDisp)
                ) {
                    if let Some(n) = left.as_i64() {
                        return Some(n as u32);
                    }
                    if is_const_ref(left) {
                        return Some(UNRESOLVED_DISP_ID);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn extract_single_dispatcher(
    disp_id: u32,
    stmts: &[Stmt],
    roles: &VmFactoryRoles,
) -> Option<DispatcherInfo> {
    let while_body = stmts
        .iter()
        .find_map(crate::stage1::infinite_vm_loop_body)?;

    // Optional leading per-iteration PC alias: `local izJ = C; local op = col[izJ]; ...`
    let mut initial_rewrites: HashMap<String, String> = HashMap::new();
    let mut op_stmt_idx = 0usize;
    if while_body.len() >= 2 {
        if let Stmt::Local { names, values } = &while_body[0] {
            if names.len() == 1 && values.len() == 1 {
                if let Some(src_pc) = values[0].as_ident() {
                    if roles.var_roles.get(src_pc) == Some(&VmRole::Pc) {
                        initial_rewrites.insert(names[0].clone(), src_pc.to_string());
                        op_stmt_idx = 1;
                    }
                }
            }
        }
    }

    // Opcode fetch stmt: `local op = col[pc]` OR `op = col[pc]` (reusing an outer scratch variable!)
    let (op_var, op_col) = match while_body.get(op_stmt_idx)? {
        Stmt::Local { names, values } => {
            let op_var = names.first()?.clone();
            let col_name = match values.first()?.strip_parens() {
                Expr::Index { base, .. } => base.as_ident()?,
                _ => return None,
            };
            let op_col = match roles.var_roles.get(col_name) {
                Some(VmRole::IntCol(c)) => *c,
                _ => return None,
            };
            (op_var, op_col)
        }
        Stmt::Assign { targets, values } => {
            let op_var = targets.first()?.as_ident()?.to_string();
            let col_name = match values.first()?.strip_parens() {
                Expr::Index { base, .. } => base.as_ident()?,
                _ => return None,
            };
            let op_col = match roles.var_roles.get(col_name) {
                Some(VmRole::IntCol(c)) => *c,
                _ => return None,
            };
            (op_var, op_col)
        }
        _ => return None,
    };

    let body_start = op_stmt_idx + 1;
    if std::env::var("LURAPH_DBG_DISP151").is_ok() && disp_id == 151 {
        eprintln!("[DBG DISP151] op_var={} op_col={} first4={:#?}", op_var, op_col, &while_body[..while_body.len().min(4)]);
    }
    // Determine max opcode bound from all numeric comparisons on `op_var`
    let mut max_op: i64 = -1;
    if body_start < while_body.len() {
        find_max_op_const(&while_body[body_start..], &op_var, &mut max_op);
    }

    // Strip the final `pc += 1` / `pc = pc + 1` statement ONLY if it actually updates `Pc`
    // (never strip a trailing `return` in a zero-switch direct-exit dispatcher!)
    let has_trailing_pc_inc = while_body.last().map_or(false, |s| match s {
        Stmt::CompoundAssign { target, .. } => target
            .as_ident()
            .and_then(|n| roles.var_roles.get(n))
            == Some(&VmRole::Pc),
        Stmt::Assign { targets, .. } => targets.iter().any(|t| {
            t.as_ident().and_then(|n| roles.var_roles.get(n)) == Some(&VmRole::Pc)
        }),
        _ => false,
    });
    let body_end = if has_trailing_pc_inc {
        while_body.len() - 1
    } else {
        while_body.len()
    };

    let mut handlers = HashMap::new();
    let mut default_handler = None;
    if max_op < 0 {
        // Zero-switch single-action dispatcher (e.g. direct `CloseUpvals + Return` loop):
        // keep trailing aliases from `while_body[op_stmt_idx]` (like `local z, z, _ = I[x], Q, V`) if any!
        let mut direct_stmts: Vec<Stmt> = Vec::new();
        if let Some(Stmt::Local { names, values }) = while_body.get(op_stmt_idx) {
            if names.len() > 1 {
                direct_stmts.push(Stmt::Local {
                    names: names[1..].to_vec(),
                    values: values.get(1..).unwrap_or(&[]).to_vec(),
                });
            }
        }
        if body_end > body_start {
            direct_stmts.extend_from_slice(&while_body[body_start..body_end]);
        }
        if !initial_rewrites.is_empty() {
            direct_stmts = rewrite_stmts(&direct_stmts, &initial_rewrites);
        }
        default_handler = Some(HandlerAst {
            disp_id,
            opcode: 0,
            stmts: direct_stmts,
        });
    } else {
        let hi_bound = (max_op + 2).min(4096);
        let body_slice = if body_end > body_start {
            &while_body[body_start..body_end]
        } else {
            &[]
        };
        let root_rng = OpRange::new(0, hi_bound);
        walk_op_tree(
            disp_id,
            &op_var,
            body_slice,
            &root_rng,
            &initial_rewrites,
            &mut handlers,
        );
    }

    Some(DispatcherInfo {
        disp_id,
        op_col,
        op_var,
        handlers,
        default_handler,
    })
}

fn find_max_op_const(stmts: &[Stmt], op_var: &str, max_op: &mut i64) {
    for s in stmts {
        match s {
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                if is_nan_op_guard(cond, op_var) && elseifs.is_empty() {
                    if let Some(eb) = else_body {
                        find_max_op_const(eb, op_var, max_op);
                    }
                    continue;
                }
                if let Some((_, k)) = parse_op_cmp(cond, op_var) {
                    if k > *max_op {
                        *max_op = k;
                    }
                }
                find_max_op_const(then_body, op_var, max_op);
                for (c, b) in elseifs {
                    if let Some((_, k)) = parse_op_cmp(c, op_var) {
                        if k > *max_op {
                            *max_op = k;
                        }
                    }
                    find_max_op_const(b, op_var, max_op);
                }
                if let Some(eb) = else_body {
                    find_max_op_const(eb, op_var, max_op);
                }
            }
            Stmt::Do(b) => find_max_op_const(b, op_var, max_op),
            Stmt::Assign { values, .. } => {
                for v in values {
                    find_max_op_const_expr(v, op_var, max_op);
                }
            }
            _ => {}
        }
    }
}

fn find_max_op_const_expr(expr: &Expr, op_var: &str, max_op: &mut i64) {
    if let Expr::IfExpr {
        cond,
        then_expr,
        elseifs,
        else_expr,
    } = expr.strip_parens()
    {
        if let Some((_, k)) = parse_op_cmp(cond, op_var) {
            if k > *max_op {
                *max_op = k;
            }
        }
        find_max_op_const_expr(then_expr, op_var, max_op);
        for (c, t) in elseifs {
            if let Some((_, k)) = parse_op_cmp(c, op_var) {
                if k > *max_op {
                    *max_op = k;
                }
            }
            find_max_op_const_expr(t, op_var, max_op);
        }
        find_max_op_const_expr(else_expr, op_var, max_op);
    }
}

#[derive(Debug, Clone, Copy)]
enum OpCmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

pub fn is_nan_op_guard(expr: &Expr, op_var: &str) -> bool {
    matches!(
        expr.strip_parens(),
        Expr::BinOp {
            op: BinOp::Ne,
            left,
            right,
        } if left.as_ident() == Some(op_var) && right.as_ident() == Some(op_var)
    )
}

fn parse_op_cmp(expr: &Expr, op_var: &str) -> Option<(OpCmp, i64)> {
    match expr.strip_parens() {
        Expr::UnOp {
            op: UnOp::Not,
            expr: inner,
        } => {
            let (cmp, k) = parse_op_cmp(inner, op_var)?;
            let inv = match cmp {
                OpCmp::Lt => OpCmp::Ge,
                OpCmp::Le => OpCmp::Gt,
                OpCmp::Gt => OpCmp::Le,
                OpCmp::Ge => OpCmp::Lt,
                OpCmp::Eq => OpCmp::Ne,
                OpCmp::Ne => OpCmp::Eq,
            };
            Some((inv, k))
        }
        Expr::BinOp { op, left, right } => {
            if let (Some(l), Some(k)) = (left.as_ident(), right.as_i64()) {
                if l == op_var {
                    let c = match op {
                        BinOp::Lt => OpCmp::Lt,
                        BinOp::Le => OpCmp::Le,
                        BinOp::Gt => OpCmp::Gt,
                        BinOp::Ge => OpCmp::Ge,
                        BinOp::Eq => OpCmp::Eq,
                        BinOp::Ne => OpCmp::Ne,
                        _ => return None,
                    };
                    return Some((c, k));
                }
            }
            if let (Some(k), Some(r)) = (left.as_i64(), right.as_ident()) {
                if r == op_var {
                    let c = match op {
                        BinOp::Lt => OpCmp::Gt,
                        BinOp::Le => OpCmp::Ge,
                        BinOp::Gt => OpCmp::Lt,
                        BinOp::Ge => OpCmp::Le,
                        BinOp::Eq => OpCmp::Eq,
                        BinOp::Ne => OpCmp::Ne,
                        _ => return None,
                    };
                    return Some((c, k));
                }
            }
            None
        }
        _ => None,
    }
}

#[derive(Debug, Clone)]
struct OpRange {
    lo: i64,
    hi: i64,
    excl: Vec<i64>,
}

impl OpRange {
    fn new(lo: i64, hi: i64) -> Self {
        Self {
            lo,
            hi,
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

    fn single(k: i64) -> Self {
        Self {
            lo: k,
            hi: k,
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
        if self.excl.is_empty() {
            return false;
        }
        // Check if at least one integer in lo..=hi is not excluded
        for v in self.lo..=self.hi {
            if !self.excl.contains(&v) {
                return false;
            }
        }
        true
    }

    fn single_elem(&self) -> Option<i64> {
        let mut found = None;
        for v in self.lo..=self.hi {
            if !self.excl.contains(&v) {
                if found.is_some() {
                    return None;
                }
                found = Some(v);
            }
        }
        found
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

fn split_range(rng: &OpRange, cmp: OpCmp, k: i64) -> (OpRange, OpRange) {
    match cmp {
        OpCmp::Lt => (rng.clamp(rng.lo, k - 1), rng.clamp(k, rng.hi)),
        OpCmp::Le => (rng.clamp(rng.lo, k), rng.clamp(k + 1, rng.hi)),
        OpCmp::Gt => (rng.clamp(k + 1, rng.hi), rng.clamp(rng.lo, k)),
        OpCmp::Ge => (rng.clamp(k, rng.hi), rng.clamp(rng.lo, k - 1)),
        OpCmp::Eq => {
            let t = if rng.contains(k) {
                OpRange::single(k)
            } else {
                OpRange::empty()
            };
            let f = rng.without(k);
            (t, f)
        }
        OpCmp::Ne => {
            let f = if rng.contains(k) {
                OpRange::single(k)
            } else {
                OpRange::empty()
            };
            let t = rng.without(k);
            (t, f)
        }
    }
}

/// Walk the binary-search dispatch tree, unwrapping Luraph's register-save wrappers
/// (`local oU, ZU = s, h; if XU ... end; s, h = oU, ZU` and `local oU = i; if XU ... end; i = oU`)!
fn walk_op_tree(
    disp_id: u32,
    op_var: &str,
    stmts: &[Stmt],
    rng: &OpRange,
    alias_rewrites: &HashMap<String, String>,
    out: &mut HashMap<u32, HandlerAst>,
) {
    if rng.is_empty() {
        return;
    }

    // Handle Luraph's arbitrary leading/trailing register-save/restore wrappers around a dispatch `if`:
    //   `local oU = i; if XU ... end; i = oU;`
    //   `dy = h; local iy = R; if ry < 19 ... end; h, R = dy, iy;`
    //   `T = g; if A < 120 ... end; g = T;`
    //   `if ry < 53 ... end; h, R = dy, iy;`
    let mut inner_stmts = stmts;
    while inner_stmts.len() == 1 {
        if let Stmt::Do(b) = &inner_stmts[0] {
            inner_stmts = b.as_slice();
        } else {
            break;
        }
    }
    let mut rewrites = alias_rewrites.clone();

    let mut tail_stmts: &[Stmt] = &[];

    if inner_stmts.len() >= 2 {
        let if_positions: Vec<usize> = inner_stmts
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| match s {
                Stmt::If { cond, .. }
                    if parse_op_cmp(cond, op_var).is_some() || is_nan_op_guard(cond, op_var) =>
                {
                    Some(idx)
                }
                _ => None,
            })
            .collect();
        if if_positions.len() == 1 {
            let if_idx = if_positions[0];
            let mut local_aliases: Vec<(String, String)> = Vec::new();
            let mut prefix_ok = true;

            // All statements BEFORE `if_idx` must be pure local decls or ident-to-ident saves
            for s in &inner_stmts[..if_idx] {
                match s {
                    Stmt::Local { names, values } => {
                        for (idx, n) in names.iter().enumerate() {
                            if let Some(v) = values.get(idx) {
                                if let Some(src) = v.as_ident() {
                                    local_aliases.push((n.clone(), src.to_string()));
                                } else if matches!(v.strip_parens(), Expr::Nil) {
                                    // Harmless scratch local init (`local o = nil`) before dispatch if
                                } else {
                                    prefix_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    Stmt::Assign { targets, values } if targets.len() == values.len() => {
                        for (t, v) in targets.iter().zip(values.iter()) {
                            if let (Some(tn), Some(vn)) = (t.as_ident(), v.as_ident()) {
                                local_aliases.push((tn.to_string(), vn.to_string()));
                            } else if t.as_ident().is_some()
                                && matches!(v.strip_parens(), Expr::Nil)
                            {
                                // Harmless scratch clear (`o = nil`) before dispatch if
                            } else {
                                prefix_ok = false;
                                break;
                            }
                        }
                    }
                    _ => prefix_ok = false,
                }
                if !prefix_ok {
                    break;
                }
            }

            if prefix_ok {
                let mut cand_rewrites = rewrites.clone();
                for (alias, src) in &local_aliases {
                    // Resolve transitive alias chains (e.g. `f = U` when `U` is itself aliased)
                    let resolved = cand_rewrites
                        .get(src)
                        .cloned()
                        .unwrap_or_else(|| src.clone());
                    cand_rewrites.insert(alias.clone(), resolved);
                }

                // Peel only genuine register-restore assignments from the end of
                // `inner_stmts[if_idx + 1..]`: each `t = v` must restore a variable `t` from a
                // previously saved alias `v` (in `local_aliases` or an enclosing `alias_rewrites`).
                // Any remaining statements (e.g. `E = n;` after `if a ~= 87 then ... break else n = j[V]; V -= 1 end`)
                // are real shared handler epilogues and must be propagated into non-exiting branches.
                let mut tail_end = inner_stmts.len();
                while tail_end > if_idx + 1 {
                    let is_restore = match &inner_stmts[tail_end - 1] {
                        Stmt::Assign { targets, values }
                            if !targets.is_empty() && targets.len() == values.len() =>
                        {
                            targets.iter().zip(values.iter()).all(|(t, v)| {
                                match (t.as_ident(), v.as_ident()) {
                                    (Some(tn), Some(vn)) => {
                                        let Some(v_orig) = cand_rewrites.get(vn) else {
                                            return false;
                                        };
                                        let t_orig = cand_rewrites
                                            .get(tn)
                                            .map(|s| s.as_str())
                                            .unwrap_or(tn);
                                        v_orig.as_str() == t_orig
                                    }
                                    _ => false,
                                }
                            })
                        }
                        _ => false,
                    };
                    if is_restore {
                        tail_end -= 1;
                    } else {
                        break;
                    }
                }

                rewrites = cand_rewrites;
                tail_stmts = &inner_stmts[if_idx + 1..tail_end];
                inner_stmts = &inner_stmts[if_idx..if_idx + 1];
            }
        }
    }

    // Case 1: Single `If` statement dispatching on `op_var`
    if inner_stmts.len() == 1 {
        if let Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        } = &inner_stmts[0]
        {
            if is_nan_op_guard(cond, op_var) && elseifs.is_empty() {
                if let Some(eb) = else_body {
                    let eb_full = append_branch_tail(eb, tail_stmts);
                    walk_op_tree(disp_id, op_var, &eb_full, rng, &rewrites, out);
                    return;
                }
            }
            if let Some((cmp, k)) = parse_op_cmp(cond, op_var) {
                let (t_rng, mut cur_f) = split_range(rng, cmp, k);
                let tb_full = append_branch_tail(then_body, tail_stmts);
                walk_op_tree(disp_id, op_var, &tb_full, &t_rng, &rewrites, out);

                for (idx, (ec, eb)) in elseifs.iter().enumerate() {
                    if let Some((ecmp, ek)) = parse_op_cmp(ec, op_var) {
                        let (et_rng, ef_rng) = split_range(&cur_f, ecmp, ek);
                        let eb_full = append_branch_tail(eb, tail_stmts);
                        walk_op_tree(disp_id, op_var, &eb_full, &et_rng, &rewrites, out);
                        cur_f = ef_rng;
                    } else {
                        let leaf_if = Stmt::If {
                            cond: ec.clone(),
                            then_body: eb.clone(),
                            elseifs: elseifs[idx + 1..].to_vec(),
                            else_body: else_body.clone(),
                        };
                        let mut leaf_stmts = Vec::with_capacity(1 + tail_stmts.len());
                        leaf_stmts.push(leaf_if);
                        leaf_stmts.extend_from_slice(tail_stmts);
                        emit_leaf_range(disp_id, &cur_f, &leaf_stmts, &rewrites, out);
                        return;
                    }
                }

                if let Some(eb) = else_body {
                    let eb_full = append_branch_tail(eb, tail_stmts);
                    walk_op_tree(disp_id, op_var, &eb_full, &cur_f, &rewrites, out);
                } else if let Some(only) = cur_f.single_elem() {
                    emit_leaf_range(disp_id, &OpRange::single(only), tail_stmts, &rewrites, out);
                }
                return;
            }
        }

        // Case 2: Single statement using Luau `if`-expression on `op_var`!
        if tail_stmts.is_empty() {
        if let Stmt::Assign { targets, values } = &inner_stmts[0] {
            if targets.len() == 1 && values.len() == 1 {
                if let Expr::IfExpr {
                    cond,
                    then_expr,
                    elseifs,
                    else_expr,
                } = values[0].strip_parens()
                {
                    if let Some((cmp, k)) = parse_op_cmp(cond, op_var) {
                        let (t_rng, mut cur_f) = split_range(rng, cmp, k);
                        let t_stmt = Stmt::Assign {
                            targets: targets.clone(),
                            values: vec![(**then_expr).clone()],
                        };
                        walk_op_tree(disp_id, op_var, &[t_stmt], &t_rng, &rewrites, out);
                        for (ec, ee) in elseifs {
                            if let Some((ecmp, ek)) = parse_op_cmp(ec, op_var) {
                                let (et, ef) = split_range(&cur_f, ecmp, ek);
                                let es = Stmt::Assign {
                                    targets: targets.clone(),
                                    values: vec![ee.clone()],
                                };
                                walk_op_tree(disp_id, op_var, &[es], &et, &rewrites, out);
                                cur_f = ef;
                            }
                        }
                        let e_stmt = Stmt::Assign {
                            targets: targets.clone(),
                            values: vec![(**else_expr).clone()],
                        };
                        walk_op_tree(disp_id, op_var, &[e_stmt], &cur_f, &rewrites, out);
                        return;
                    }
                }
            }
        }
        }
    }

    // Leaf handler!
    if tail_stmts.is_empty() {
        emit_leaf_range(disp_id, rng, inner_stmts, &rewrites, out);
    } else {
        let mut combined = Vec::with_capacity(inner_stmts.len() + tail_stmts.len());
        combined.extend_from_slice(inner_stmts);
        combined.extend_from_slice(tail_stmts);
        emit_leaf_range(disp_id, rng, &combined, &rewrites, out);
    }
}

fn stmts_end_with_exit(stmts: &[Stmt]) -> bool {
    match stmts.last() {
        Some(Stmt::Break | Stmt::Return(_)) => true,
        Some(Stmt::Do(b)) => stmts_end_with_exit(b),
        _ => false,
    }
}

fn append_branch_tail(branch: &[Stmt], tail: &[Stmt]) -> Vec<Stmt> {
    if tail.is_empty() || stmts_end_with_exit(branch) {
        return branch.to_vec();
    }
    let mut out = Vec::with_capacity(branch.len() + tail.len());
    out.extend_from_slice(branch);
    out.extend_from_slice(tail);
    out
}

fn emit_leaf_range(
    disp_id: u32,
    rng: &OpRange,
    stmts: &[Stmt],
    rewrites: &HashMap<String, String>,
    out: &mut HashMap<u32, HandlerAst>,
) {
    if rng.is_empty() {
        return;
    }
    let clean_stmts: Vec<Stmt> = if rewrites.is_empty() {
        stmts.to_vec()
    } else {
        rewrite_stmts(stmts, rewrites)
    };
    let cap_hi = if rng.lo == rng.hi {
        rng.hi
    } else {
        if rng.hi > rng.lo + 8 {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static __LC: AtomicUsize = AtomicUsize::new(0);
            if __LC.fetch_add(1, Ordering::Relaxed) < 60 {
            }
        }
        rng.hi.min(rng.lo + 8)
    };
    for op in rng.lo..=cap_hi {
        if op >= 0 && !rng.excl.contains(&op) {
            out.entry(op as u32).or_insert_with(|| HandlerAst {
                disp_id,
                opcode: op as u32,
                stmts: clean_stmts.clone(),
            });
        }
    }
}

fn rewrite_stmts(stmts: &[Stmt], map: &HashMap<String, String>) -> Vec<Stmt> {
    if map.is_empty() {
        return stmts.to_vec();
    }
    let mut cur_map = map.clone();
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        out.push(rewrite_stmt_idents(s, &cur_map));
        if let Stmt::Local { names, .. } = s {
            for n in names {
                cur_map.remove(n);
            }
        } else if let Stmt::LocalFunc { name, .. } = s {
            cur_map.remove(name);
        }
    }
    out
}

fn rewrite_stmt_idents(s: &Stmt, map: &HashMap<String, String>) -> Stmt {
    match s {
        Stmt::Local { names, values } => {
            // Respect shadowing: RHS sees `map`, subsequent stmts in `rewrite_stmts` drop `names`.
            Stmt::Local {
                names: names.clone(),
                values: values.iter().map(|e| rewrite_expr_idents(e, map)).collect(),
            }
        }
        Stmt::Assign { targets, values } => Stmt::Assign {
            targets: targets.iter().map(|e| rewrite_expr_idents(e, map)).collect(),
            values: values.iter().map(|e| rewrite_expr_idents(e, map)).collect(),
        },
        Stmt::CompoundAssign { target, op, value } => Stmt::CompoundAssign {
            target: rewrite_expr_idents(target, map),
            op: *op,
            value: rewrite_expr_idents(value, map),
        },
        Stmt::Call(e) => Stmt::Call(rewrite_expr_idents(e, map)),
        Stmt::Do(b) => Stmt::Do(rewrite_stmts(b, map)),
        Stmt::While { cond, body } => Stmt::While {
            cond: rewrite_expr_idents(cond, map),
            body: rewrite_stmts(body, map),
        },
        Stmt::Repeat { body, cond } => Stmt::Repeat {
            body: rewrite_stmts(body, map),
            cond: rewrite_expr_idents(cond, map),
        },
        Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        } => Stmt::If {
            cond: rewrite_expr_idents(cond, map),
            then_body: rewrite_stmts(then_body, map),
            elseifs: elseifs
                .iter()
                .map(|(c, b)| (rewrite_expr_idents(c, map), rewrite_stmts(b, map)))
                .collect(),
            else_body: else_body.as_ref().map(|b| rewrite_stmts(b, map)),
        },
        Stmt::ForNum {
            var,
            start,
            end,
            step,
            body,
        } => {
            let mut m2 = map.clone();
            m2.remove(var);
            Stmt::ForNum {
                var: var.clone(),
                start: rewrite_expr_idents(start, map),
                end: rewrite_expr_idents(end, map),
                step: step.as_ref().map(|e| rewrite_expr_idents(e, map)),
                body: rewrite_stmts(body, &m2),
            }
        }
        Stmt::ForGen { vars, iters, body } => {
            let mut m2 = map.clone();
            for v in vars {
                m2.remove(v);
            }
            Stmt::ForGen {
                vars: vars.clone(),
                iters: iters.iter().map(|e| rewrite_expr_idents(e, map)).collect(),
                body: rewrite_stmts(body, &m2),
            }
        }
        Stmt::Return(vals) => {
            Stmt::Return(vals.iter().map(|e| rewrite_expr_idents(e, map)).collect())
        }
        other => other.clone(),
    }
}

fn rewrite_expr_idents(e: &Expr, map: &HashMap<String, String>) -> Expr {
    match e {
        Expr::Ident(id) => {
            if let Some(rep) = map.get(id) {
                Expr::Ident(rep.clone())
            } else {
                Expr::Ident(id.clone())
            }
        }
        Expr::BinOp { op, left, right } => Expr::BinOp {
            op: *op,
            left: Box::new(rewrite_expr_idents(left, map)),
            right: Box::new(rewrite_expr_idents(right, map)),
        },
        Expr::UnOp { op, expr } => Expr::UnOp {
            op: *op,
            expr: Box::new(rewrite_expr_idents(expr, map)),
        },
        Expr::Index { base, key } => Expr::Index {
            base: Box::new(rewrite_expr_idents(base, map)),
            key: Box::new(rewrite_expr_idents(key, map)),
        },
        Expr::Field { base, field } => Expr::Field {
            base: Box::new(rewrite_expr_idents(base, map)),
            field: field.clone(),
        },
        Expr::Call { func, args } => Expr::Call {
            func: Box::new(rewrite_expr_idents(func, map)),
            args: args.iter().map(|a| rewrite_expr_idents(a, map)).collect(),
        },
        Expr::MethodCall { base, method, args } => Expr::MethodCall {
            base: Box::new(rewrite_expr_idents(base, map)),
            method: method.clone(),
            args: args.iter().map(|a| rewrite_expr_idents(a, map)).collect(),
        },
        Expr::Paren(inner) => Expr::Paren(Box::new(rewrite_expr_idents(inner, map))),
        Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        } => Expr::IfExpr {
            cond: Box::new(rewrite_expr_idents(cond, map)),
            then_expr: Box::new(rewrite_expr_idents(then_expr, map)),
            elseifs: elseifs
                .iter()
                .map(|(c, t)| (rewrite_expr_idents(c, map), rewrite_expr_idents(t, map)))
                .collect(),
            else_expr: Box::new(rewrite_expr_idents(else_expr, map)),
        },
        Expr::Table(fields) => Expr::Table(
            fields
                .iter()
                .map(|f| match f {
                    TableField::KeyVal(k, v) => {
                        TableField::KeyVal(rewrite_expr_idents(k, map), rewrite_expr_idents(v, map))
                    }
                    TableField::NameVal(n, v) => {
                        TableField::NameVal(n.clone(), rewrite_expr_idents(v, map))
                    }
                    TableField::ArrayVal(v) => TableField::ArrayVal(rewrite_expr_idents(v, map)),
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Doc-hidden test helper: parse a `while true do ... end` dispatcher snippet using a minimal
/// synthetic role map (`g` = IntCol(0), `pc` = Pc) and run `extract_single_dispatcher` on it.
#[doc(hidden)]
pub fn test_extract_dispatcher_from_src(src: &str) -> Option<DispatcherInfo> {
    let chunk = crate::luau::parse(src.as_bytes()).expect("test dispatcher source must parse");
    let mut roles = crate::vm::roles::test_minimal_roles();
    roles.var_roles.insert("g".to_string(), VmRole::IntCol(0));
    roles.var_roles.insert("pc".to_string(), VmRole::Pc);
    extract_single_dispatcher(0, &chunk.stmts, &roles)
}

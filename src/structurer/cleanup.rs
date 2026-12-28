use std::collections::{HashMap, HashSet};

use crate::deser::BuiltinId;
use crate::ir::{IrBinOp, IrUnOp};
use crate::opt::{OutCapture, OutExpr, OutLhs, OutStmt};

/// Run all post-structuring readability & cleanup passes on a structured function body:
/// 1. Boolean condition simplification + guard-clause hoisting (flattens deeply nested if/else staircases).
/// 2. Luraph `table.create(5)` numeric-for loop state recovery -> idiomatic `for i = start, limit, step do`.
/// 3. Table-literal assembly fusion (`t = {}; t[1] = ...; t[2] = ...` -> `t = { ... }` + single-use inline).
/// 4. Trailing redundant bare `return` removal at function end.
/// 5. Lexical-scope `local` declaration placement (converts dominating first writes into `local x = expr`
///    and returns only the remaining root-hoisted locals for the function header).
pub fn cleanup_and_scope_body(
    body: &mut Vec<OutStmt>,
    params: &HashSet<&str>,
) -> Vec<String> {
    // 1. Simplify conditions & hoist guard clauses
    flatten_stmt_list(body);

    // 2. Recover Luraph 5-slot `table.create(5)` numeric-for loops
    recover_luraph_for_loops(body);

    // 3. Fuse sequential table-literal constructions & inline single-use table literals
    fuse_tables_in_list(body);

    // Re-run guard flattening once in case loop recovery exposed simpler tails
    flatten_stmt_list(body);

    // 4. Drop redundant trailing bare `return` at function end
    while matches!(body.last(), Some(OutStmt::Return(vs)) if vs.is_empty()) {
        body.pop();
    }

    // 5. Place scoped `local x = expr` declarations and return any root-hoisted locals
    place_scoped_locals(body, params)
}

// ============================================================================
// Pass 1: Boolean Condition Simplification & Guard-Clause Flattening
// ============================================================================

pub fn simplify_cond_expr(e: OutExpr) -> OutExpr {
    match e {
        OutExpr::UnOp {
            op: IrUnOp::Not,
            val,
        } => {
            let inner = simplify_cond_expr(*val);
            match inner {
                OutExpr::Bool(b) => OutExpr::Bool(!b),
                OutExpr::Nil => OutExpr::Bool(true),
                // Inside condition position (if/while/until), `not (not x)` has identical truthiness to `x`!
                OutExpr::UnOp {
                    op: IrUnOp::Not,
                    val: inner2,
                } => *inner2,
                OutExpr::BinOp { op, lhs, rhs } => match op {
                    IrBinOp::Eq => OutExpr::BinOp {
                        op: IrBinOp::Ne,
                        lhs,
                        rhs,
                    },
                    IrBinOp::Ne => OutExpr::BinOp {
                        op: IrBinOp::Eq,
                        lhs,
                        rhs,
                    },
                    IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
                        if is_guaranteed_non_nan_num(&lhs) && is_guaranteed_non_nan_num(&rhs) =>
                    {
                        OutExpr::BinOp {
                            op: op.invert_cmp().unwrap(),
                            lhs,
                            rhs,
                        }
                    }
                    _ => OutExpr::UnOp {
                        op: IrUnOp::Not,
                        val: Box::new(OutExpr::BinOp { op, lhs, rhs }),
                    },
                },
                other => OutExpr::UnOp {
                    op: IrUnOp::Not,
                    val: Box::new(other),
                },
            }
        }
        other => other,
    }
}

/// Returns `true` only when `e` is provably a non-NaN numeric value in Luau,
/// so IEEE-754 trichotomy holds and `not (a < b)` is strictly equivalent to `a >= b`.
fn is_guaranteed_non_nan_num(e: &OutExpr) -> bool {
    match e {
        OutExpr::Num(n) => !n.is_nan(),
        OutExpr::UnOp { op: IrUnOp::Len, .. }
        | OutExpr::UnOp {
            op: IrUnOp::BitNot | IrUnOp::ToU32,
            ..
        } => true,
        OutExpr::UnOp {
            op: IrUnOp::Neg,
            val,
        } => is_guaranteed_non_nan_num(val),
        OutExpr::BinOp {
            op:
                IrBinOp::BitXor
                | IrBinOp::BitAnd
                | IrBinOp::BitOr
                | IrBinOp::BitLshift
                | IrBinOp::BitRshift
                | IrBinOp::BitArshift
                | IrBinOp::BitLrotate
                | IrBinOp::BitRrotate
                | IrBinOp::Imul32,
            ..
        } => true,
        OutExpr::Call { func, .. } => matches!(
            func.as_ref(),
            OutExpr::Builtin(
                BuiltinId::Bit32Bxor
                    | BuiltinId::Bit32Band
                    | BuiltinId::Bit32Bor
                    | BuiltinId::Bit32Bnot
                    | BuiltinId::Bit32Lshift
                    | BuiltinId::Bit32Rshift
                    | BuiltinId::Bit32Arshift
                    | BuiltinId::Bit32Lrotate
                    | BuiltinId::Bit32Rrotate
                    | BuiltinId::Bit32Extract
                    | BuiltinId::Bit32Replace
                    | BuiltinId::Bit32Countlz
                    | BuiltinId::Bit32Countrz
                    | BuiltinId::Bit32Byteswap
                    | BuiltinId::StringLen
                    | BuiltinId::BufferLen
            )
        ),
        _ => false,
    }
}

pub fn invert_cond_expr(e: OutExpr) -> OutExpr {
    simplify_cond_expr(OutExpr::UnOp {
        op: IrUnOp::Not,
        val: Box::new(e),
    })
}

fn is_pure_cond(e: &OutExpr) -> bool {
    match e {
        OutExpr::Call { .. } | OutExpr::MethodCall { .. } => false,
        OutExpr::BinOp { lhs, rhs, .. } => is_pure_cond(lhs) && is_pure_cond(rhs),
        OutExpr::UnOp { val, .. } => is_pure_cond(val),
        OutExpr::Index { base, key } => is_pure_cond(base) && is_pure_cond(key),
        _ => true,
    }
}

fn ends_unconditionally(stmts: &[OutStmt]) -> bool {
    let Some(last) = stmts.last() else {
        return false;
    };
    match last {
        OutStmt::Return(_) | OutStmt::Break | OutStmt::Continue => true,
        OutStmt::If {
            then_body,
            elseifs,
            else_body,
            ..
        } => {
            !else_body.is_empty()
                && ends_unconditionally(then_body)
                && elseifs.iter().all(|(_, eb)| ends_unconditionally(eb))
                && ends_unconditionally(else_body)
        }
        _ => false,
    }
}

fn count_stmts(stmts: &[OutStmt]) -> usize {
    let mut n = 0usize;
    for s in stmts {
        n += 1;
        match s {
            OutStmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                n += count_stmts(then_body);
                for (_, eb) in elseifs {
                    n += count_stmts(eb);
                }
                n += count_stmts(else_body);
            }
            OutStmt::While { body, .. }
            | OutStmt::Repeat { body, .. }
            | OutStmt::ForNum { body, .. }
            | OutStmt::ForGen { body, .. } => {
                n += count_stmts(body);
            }
            OutStmt::Irreducible { cases, .. } => {
                for (_, cb) in cases {
                    n += count_stmts(cb);
                }
            }
            _ => {}
        }
    }
    n
}

fn flatten_stmt_list(stmts: &mut Vec<OutStmt>) {
    let input = std::mem::take(stmts);
    let mut work: Vec<OutStmt> = input.into_iter().rev().collect();
    let mut out: Vec<OutStmt> = Vec::new();

    while let Some(stmt) = work.pop() {
        match stmt {
            OutStmt::If {
                cond,
                mut then_body,
                mut elseifs,
                mut else_body,
            } => {
                let cond = simplify_cond_expr(cond);
                flatten_stmt_list(&mut then_body);
                for (ec, eb) in &mut elseifs {
                    *ec = simplify_cond_expr(std::mem::replace(ec, OutExpr::Nil));
                    flatten_stmt_list(eb);
                }
                flatten_stmt_list(&mut else_body);

                // Drop empty pure `if cond then end`
                if then_body.is_empty()
                    && elseifs.is_empty()
                    && else_body.is_empty()
                    && is_pure_cond(&cond)
                {
                    continue;
                }

                // Invert if `then` is empty and only `else` exists
                if then_body.is_empty() && elseifs.is_empty() && !else_body.is_empty() {
                    out.push(OutStmt::If {
                        cond: invert_cond_expr(cond),
                        then_body: else_body,
                        elseifs: Vec::new(),
                        else_body: Vec::new(),
                    });
                    continue;
                }

                // Guard-clause hoisting for simple 2-way `if ... then ... else ... end`
                if elseifs.is_empty() && !else_body.is_empty() {
                    let t_exit = ends_unconditionally(&then_body);
                    let e_exit = ends_unconditionally(&else_body);

                    if t_exit && !e_exit {
                        out.push(OutStmt::If {
                            cond,
                            then_body,
                            elseifs: Vec::new(),
                            else_body: Vec::new(),
                        });
                        for s in else_body.into_iter().rev() {
                            work.push(s);
                        }
                        continue;
                    }
                    if !t_exit && e_exit {
                        out.push(OutStmt::If {
                            cond: invert_cond_expr(cond),
                            then_body: else_body,
                            elseifs: Vec::new(),
                            else_body: Vec::new(),
                        });
                        for s in then_body.into_iter().rev() {
                            work.push(s);
                        }
                        continue;
                    }
                    if t_exit && e_exit {
                        let tc = count_stmts(&then_body);
                        let ec = count_stmts(&else_body);
                        if ec < tc {
                            out.push(OutStmt::If {
                                cond: invert_cond_expr(cond),
                                then_body: else_body,
                                elseifs: Vec::new(),
                                else_body: Vec::new(),
                            });
                            for s in then_body.into_iter().rev() {
                                work.push(s);
                            }
                        } else {
                            out.push(OutStmt::If {
                                cond,
                                then_body,
                                elseifs: Vec::new(),
                                else_body: Vec::new(),
                            });
                            for s in else_body.into_iter().rev() {
                                work.push(s);
                            }
                        }
                        continue;
                    }
                }

                // Hoist trailing `else` after `if/elseif` when EVERY preceding arm terminates!
                if !elseifs.is_empty()
                    && !else_body.is_empty()
                    && ends_unconditionally(&then_body)
                    && elseifs.iter().all(|(_, eb)| ends_unconditionally(eb))
                {
                    out.push(OutStmt::If {
                        cond,
                        then_body,
                        elseifs,
                        else_body: Vec::new(),
                    });
                    for s in else_body.into_iter().rev() {
                        work.push(s);
                    }
                    continue;
                }

                // Flatten single `else { if ... }` into `elseif` chain
                if else_body.len() == 1 && matches!(else_body[0], OutStmt::If { .. }) {
                    let OutStmt::If {
                        cond: ec,
                        then_body: et,
                        elseifs: mut ee,
                        else_body: eb,
                    } = else_body.into_iter().next().unwrap()
                    else {
                        unreachable!()
                    };
                    elseifs.push((ec, et));
                    elseifs.append(&mut ee);
                    else_body = eb;
                }

                out.push(OutStmt::If {
                    cond,
                    then_body,
                    elseifs,
                    else_body,
                });
            }
            OutStmt::While { cond, mut body } => {
                let cond = simplify_cond_expr(cond);
                flatten_stmt_list(&mut body);
                out.push(OutStmt::While { cond, body });
            }
            OutStmt::Repeat { mut body, cond } => {
                let cond = simplify_cond_expr(cond);
                flatten_stmt_list(&mut body);
                out.push(OutStmt::Repeat { body, cond });
            }
            OutStmt::ForNum {
                var,
                start,
                limit,
                step,
                mut body,
            } => {
                flatten_stmt_list(&mut body);
                out.push(OutStmt::ForNum {
                    var,
                    start,
                    limit,
                    step,
                    body,
                });
            }
            OutStmt::ForGen {
                vars,
                iters,
                mut body,
            } => {
                flatten_stmt_list(&mut body);
                out.push(OutStmt::ForGen { vars, iters, body });
            }
            OutStmt::Irreducible {
                state_var,
                init_state,
                mut cases,
            } => {
                for (_, cb) in &mut cases {
                    flatten_stmt_list(cb);
                }
                out.push(OutStmt::Irreducible {
                    state_var,
                    init_state,
                    cases,
                });
            }
            other => {
                let is_term = matches!(
                    other,
                    OutStmt::Return(_) | OutStmt::Break | OutStmt::Continue
                );
                out.push(other);
                if is_term {
                    // Dead unreachable statements after terminal stmt in the same block
                    break;
                }
            }
        }
    }

    *stmts = out;
}

// ============================================================================
// Pass 2: Luraph `table.create(5)` Numeric-For Loop Recovery
// ============================================================================

fn recover_luraph_for_loops(stmts: &mut Vec<OutStmt>) {
    // Recurse into child blocks first
    for s in stmts.iter_mut() {
        match s {
            OutStmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                recover_luraph_for_loops(then_body);
                for (_, eb) in elseifs {
                    recover_luraph_for_loops(eb);
                }
                recover_luraph_for_loops(else_body);
            }
            OutStmt::While { body, .. }
            | OutStmt::Repeat { body, .. }
            | OutStmt::ForNum { body, .. }
            | OutStmt::ForGen { body, .. } => recover_luraph_for_loops(body),
            OutStmt::Irreducible { cases, .. } => {
                for (_, cb) in cases {
                    recover_luraph_for_loops(cb);
                }
            }
            _ => {}
        }
    }

    let mut i = 0usize;
    while i < stmts.len() {
        if let OutStmt::While {
            cond: OutExpr::Bool(true),
            ..
        } = &stmts[i]
        {
            if let Some((setup_start, restore_end, preserved_prefix, for_stmt, post_restore)) =
                try_match_luraph_for(stmts, i)
            {
                let pref_len = preserved_prefix.len();
                let mut repl = preserved_prefix;
                repl.push(for_stmt);
                if let Some(pr) = post_restore {
                    repl.push(pr);
                }
                stmts.splice(setup_start..restore_end, repl);
                i = setup_start + pref_len + 1;
                continue;
            }
        }
        i += 1;
    }
}

fn try_match_luraph_for(
    stmts: &[OutStmt],
    while_idx: usize,
) -> Option<(usize, usize, Vec<OutStmt>, OutStmt, Option<OutStmt>)> {
    let OutStmt::While {
        cond: OutExpr::Bool(true),
        body,
    } = &stmts[while_idx]
    else {
        return None;
    };
    if body.len() < 3 {
        return None;
    }

    let (loop_var, cur_var, idx_cur, idx_step, idx_lim, body_start_idx) =
        match_luraph_for_header(body)?;

    // Ensure `loop_var` is NOT referenced anywhere in the real loop body!
    let rest_body = &body[body_start_idx..];
    if stmts_mention_var(rest_body, &loop_var) {
        return None;
    }

    // Scan backwards from `while_idx` (up to 16 stmts) for `t = table.create(5)` + slot writes
    // (or `t = { e1, e2, e3, e4, e5 }`) and optional `loop_var = t`, allowing unrelated non-interfering
    // statements in between (e.g. `arg2 = 2166136261` in `fn_8`)!
    let scan_lo = while_idx.saturating_sub(16);
    let mut tbl_var = loop_var.clone();
    let mut setup_set: HashSet<usize> = HashSet::new();
    let mut slots: HashMap<i64, OutExpr> = HashMap::new();
    let mut found_create: Option<usize> = None;

    for j in (scan_lo..while_idx).rev() {
        match &stmts[j] {
            // `loop_var = t`
            OutStmt::Assign { targets, values }
                if targets.len() == 1
                    && values.len() == 1
                    && matches!(&targets[0], OutLhs::Var(v) if v == &tbl_var)
                    && matches!(&values[0], OutExpr::Var(_))
                    && slots.is_empty() =>
            {
                if let OutExpr::Var(src_v) = &values[0] {
                    tbl_var = src_v.clone();
                    setup_set.insert(j);
                }
            }
            // `t[k] = expr`
            OutStmt::Assign { targets, values }
                if targets.len() == 1
                    && values.len() == 1
                    && matches!(
                        &targets[0],
                        OutLhs::Index(OutExpr::Var(v), OutExpr::Num(_)) if v == &tbl_var
                    ) =>
            {
                if let OutLhs::Index(_, OutExpr::Num(k)) = &targets[0] {
                    let ki = *k as i64;
                    if (1..=5).contains(&ki) && (*k - ki as f64).abs() < 1e-9 {
                        slots.entry(ki).or_insert_with(|| values[0].clone());
                        setup_set.insert(j);
                    } else {
                        break;
                    }
                }
            }
            // `t = table.create(5)`
            OutStmt::Assign { targets, values }
                if targets.len() == 1
                    && values.len() == 1
                    && matches!(&targets[0], OutLhs::Var(v) if v == &tbl_var)
                    && is_table_create_5(&values[0]) =>
            {
                setup_set.insert(j);
                found_create = Some(j);
                break;
            }
            // `t = { e1, e2, e3, e4, e5 }`
            OutStmt::Assign { targets, values }
                if targets.len() == 1
                    && values.len() == 1
                    && matches!(&targets[0], OutLhs::Var(v) if v == &tbl_var)
                    && matches!(&values[0], OutExpr::Table(fs) if fs.len() == 5 && fs.iter().all(|(k, _)| k.is_none())) =>
            {
                if let OutExpr::Table(fs) = &values[0] {
                    for (idx_0, (_, ve)) in fs.iter().enumerate() {
                        slots.entry((idx_0 + 1) as i64).or_insert_with(|| ve.clone());
                    }
                    setup_set.insert(j);
                    found_create = Some(j);
                    break;
                }
            }
            other => {
                // Allow a few non-interfering statements (not touching `tbl_var`/`loop_var` and not control flow)
                if matches!(other, OutStmt::Assign { .. })
                    && !stmts_mention_var(std::slice::from_ref(other), &tbl_var)
                    && !stmts_mention_var(std::slice::from_ref(other), &loop_var)
                {
                    continue;
                }
                break;
            }
        }
    }

    let setup_start = found_create?;
    let init_expr = slots.get(&idx_cur)?.clone();
    let step_expr = slots.get(&idx_step)?.clone();
    let lim_expr = slots.get(&idx_lim)?.clone();

    // Verify any preserved non-setup statements in `setup_start..while_idx` don't modify vars used by init/step/lim!
    let mut preserved_prefix = Vec::new();
    for j in setup_start..while_idx {
        if !setup_set.contains(&j) {
            if let OutStmt::Assign { targets, .. } = &stmts[j] {
                for t in targets {
                    if let OutLhs::Var(vn) = t {
                        if expr_mentions_var(&init_expr, vn)
                            || expr_mentions_var(&step_expr, vn)
                            || expr_mentions_var(&lim_expr, vn)
                        {
                            return None;
                        }
                    }
                }
            }
            preserved_prefix.push(stmts[j].clone());
        }
    }

    // Check optional post-loop frame restore `loop_var = loop_var[idx_prev]` OR `other_var = loop_var[idx_prev]`
    let mut restore_end = while_idx + 1;
    let mut post_restore: Option<OutStmt> = None;
    if let Some(OutStmt::Assign { targets, values }) = stmts.get(while_idx + 1) {
        if targets.len() == 1 && values.len() == 1 {
            if let (OutLhs::Var(dst), OutExpr::Index { base, key }) = (&targets[0], &values[0]) {
                if matches!(base.as_ref(), OutExpr::Var(b) if b == &loop_var)
                    && matches!(key.as_ref(), OutExpr::Num(k) if (1..=5).contains(&(*k as i64)))
                {
                    let ki = if let OutExpr::Num(k) = key.as_ref() {
                        *k as i64
                    } else {
                        0
                    };
                    if dst == &loop_var {
                        restore_end = while_idx + 2;
                    } else if let Some(prev_val) = slots.get(&ki) {
                        if stmts_mention_var(&stmts[while_idx + 2..], dst) {
                            post_restore = Some(OutStmt::Assign {
                                targets: vec![OutLhs::Var(dst.clone())],
                                values: vec![prev_val.clone()],
                            });
                        }
                        restore_end = while_idx + 2;
                    }
                }
            }
        }
    }

    // Ensure neither `tbl_var` nor `loop_var` (unless restored via prev slot!) is read after the loop
    let after = &stmts[restore_end..];
    if tbl_var != loop_var && stmts_mention_var(after, &tbl_var) {
        return None;
    }
    if (restore_end == while_idx + 1 || post_restore.is_some())
        && stmts_mention_var(after, &loop_var)
    {
        return None;
    }

    // Compute `start = init + step` (constant-folding when both are numeric literals)
    let start_expr = match (&init_expr, &step_expr) {
        (OutExpr::Num(a), OutExpr::Num(b)) => OutExpr::Num(a + b),
        _ => OutExpr::BinOp {
            op: IrBinOp::Add,
            lhs: Box::new(init_expr),
            rhs: Box::new(step_expr.clone()),
        },
    };

    // Strip redundant `+ 0` on `limit` (Luraph's numeric coercion `arg2 + 0`)
    let clean_limit = match lim_expr {
        OutExpr::BinOp {
            op: IrBinOp::Add,
            lhs,
            rhs,
        } if matches!(rhs.as_ref(), OutExpr::Num(n) if *n == 0.0) => *lhs,
        other => other,
    };

    // If first statement of loop body simply copies `alias = cur_var` and `cur_var` isn't used elsewhere,
    // use `alias` directly as the `for` induction variable!
    let mut final_var = cur_var;
    let mut final_body = rest_body.to_vec();
    if let Some(OutStmt::Assign { targets, values }) = final_body.first() {
        if targets.len() == 1 && values.len() == 1 {
            if let (OutLhs::Var(alias), OutExpr::Var(src)) = (&targets[0], &values[0]) {
                if src == &final_var && !stmts_mention_var(&final_body[1..], &final_var) {
                    final_var = alias.clone();
                    final_body.remove(0);
                }
            }
        }
    }

    Some((
        setup_start,
        restore_end,
        preserved_prefix,
        OutStmt::ForNum {
            var: final_var,
            start: start_expr,
            limit: clean_limit,
            step: step_expr,
            body: final_body,
        },
        post_restore,
    ))
}

fn is_table_create_5(e: &OutExpr) -> bool {
    let OutExpr::Call { func, args } = e else {
        return false;
    };
    if args.len() != 1 || !matches!(args[0], OutExpr::Num(n) if n == 5.0) {
        return false;
    }
    match func.as_ref() {
        OutExpr::Builtin(BuiltinId::TableCreate) => true,
        OutExpr::GlobalPath(p) if p.len() == 2 && p[0] == "table" && p[1] == "create" => true,
        _ => false,
    }
}

fn extract_var_idx_num(e: &OutExpr) -> Option<(&str, i64)> {
    if let OutExpr::Index { base, key } = e {
        if let (OutExpr::Var(v), OutExpr::Num(n)) = (base.as_ref(), key.as_ref()) {
            let ki = *n as i64;
            if (1..=5).contains(&ki) && (*n - ki as f64).abs() < 1e-9 {
                return Some((v.as_str(), ki));
            }
        }
    }
    None
}

fn match_luraph_for_header(body: &[OutStmt]) -> Option<(String, String, i64, i64, i64, usize)> {
    // Handles both:
    //   1) Direct comparison: `cur = lv[ic] + lv[is]; [cond = cur <= lv[il]]; lv[ic] = cur; if not cond then break end`
    //   2) Full Luraph sign-of-step idiom:
    //        `step = lv[is]; lim = lv[il]; cur = lv[ic] + step;`
    //        `le0 = step <= 0; gt0 = not le0; ge_lim = cur >= lim; le_lim = cur <= lim;`
    //        `if le0 then ... [else ge_lim = le_lim] end;`
    //        `lv[ic] = cur; if not ge_lim then break end`
    let mut alias_slot: HashMap<String, (String, i64)> = HashMap::new();
    let mut cond_alias: HashMap<String, (i64, bool)> = HashMap::new(); // cond_var -> (lim_slot, true_means_continue)
    let mut cur_var: Option<String> = None;
    let mut loop_var: Option<String> = None;
    let mut idx_cur: Option<i64> = None;
    let mut idx_step: Option<i64> = None;
    let mut idx_lim_hint: Option<i64> = None;
    let mut step_le0_vars: HashSet<String> = HashSet::new();
    let mut wrote_back = false;

    for (idx, stmt) in body.iter().take(12).enumerate() {
        match stmt {
            OutStmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
                match (&targets[0], &values[0]) {
                    // `tmp = lv[k]`
                    (OutLhs::Var(dst), rhs) if extract_var_idx_num(rhs).is_some() => {
                        let (lv, k) = extract_var_idx_num(rhs).unwrap();
                        alias_slot.insert(dst.clone(), (lv.to_string(), k));
                    }
                    // `cur = <slot_cur> + <slot_step>`
                    (
                        OutLhs::Var(dst),
                        OutExpr::BinOp {
                            op: IrBinOp::Add,
                            lhs,
                            rhs,
                        },
                    ) if cur_var.is_none() => {
                        let lslot = resolve_slot_ref(lhs, &alias_slot)?;
                        let rslot = resolve_slot_ref(rhs, &alias_slot)?;
                        if lslot.0 != rslot.0 || lslot.1 == rslot.1 {
                            return None;
                        }
                        loop_var = Some(lslot.0);
                        idx_cur = Some(lslot.1);
                        idx_step = Some(rslot.1);
                        cur_var = Some(dst.clone());
                    }
                    // `le0 = step <= 0`
                    (
                        OutLhs::Var(dst),
                        OutExpr::BinOp {
                            op: IrBinOp::Le,
                            lhs,
                            rhs,
                        },
                    ) if cur_var.is_some()
                        && matches!(rhs.as_ref(), OutExpr::Num(n) if *n == 0.0) =>
                    {
                        let lv = loop_var.as_ref().unwrap();
                        let is = idx_step.unwrap();
                        if let Some((slv, sk)) = resolve_slot_ref(lhs, &alias_slot) {
                            if slv == *lv && sk == is {
                                step_le0_vars.insert(dst.clone());
                                continue;
                            }
                        }
                        return None;
                    }
                    // `gt0 = not le0`
                    (
                        OutLhs::Var(dst),
                        OutExpr::UnOp {
                            op: IrUnOp::Not,
                            val,
                        },
                    ) if cur_var.is_some()
                        && matches!(val.as_ref(), OutExpr::Var(v) if step_le0_vars.contains(v)) =>
                    {
                        step_le0_vars.insert(dst.clone());
                    }
                    // `cond_var = cur <= lv[il]` (or `>=`, `>`, `<`) BEFORE `lv[ic] = cur`!
                    (
                        OutLhs::Var(dst),
                        OutExpr::BinOp {
                            op: op @ (IrBinOp::Le | IrBinOp::Ge | IrBinOp::Gt | IrBinOp::Lt),
                            lhs,
                            rhs,
                        },
                    ) if cur_var.is_some() => {
                        let cv = cur_var.as_ref().unwrap();
                        let lv = loop_var.as_ref().unwrap();
                        if matches!(lhs.as_ref(), OutExpr::Var(v) if v == cv) {
                            if let Some((rlv, rk)) = resolve_slot_ref(rhs, &alias_slot) {
                                if rlv == *lv {
                                    let true_continues = matches!(op, IrBinOp::Le | IrBinOp::Ge);
                                    cond_alias.insert(dst.clone(), (rk, true_continues));
                                    idx_lim_hint = Some(rk);
                                    continue;
                                }
                            }
                        }
                        return None;
                    }
                    // `lv[ic] = cur`
                    (OutLhs::Index(base, key), OutExpr::Var(val_v))
                        if cur_var.as_deref() == Some(val_v.as_str()) =>
                    {
                        if let (OutExpr::Var(lv), OutExpr::Num(k)) = (base, key) {
                            if loop_var.as_deref() == Some(lv.as_str())
                                && idx_cur == Some(*k as i64)
                            {
                                wrote_back = true;
                            }
                        }
                    }
                    _ => return None,
                }
            }
            // Luraph's branchless sign-of-step combiner `if le0 then ... [else cond = le_lim] end`
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } if !wrote_back
                && cur_var.is_some()
                && idx_lim_hint.is_some()
                && elseifs.is_empty()
                && is_step_sign_guard(cond, &step_le0_vars)
                && is_pure_local_assign_tree(then_body)
                && is_pure_local_assign_tree(else_body) =>
            {
                let il = idx_lim_hint.unwrap();
                // Any variable assigned inside this sign-combiner holds the combined continue condition!
                for v in collect_assigned_vars_in_tree(then_body)
                    .into_iter()
                    .chain(collect_assigned_vars_in_tree(else_body))
                {
                    cond_alias.insert(v, (il, true));
                }
            }
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } if wrote_back
                && elseifs.is_empty()
                && else_body.is_empty()
                && then_body.len() == 1
                && matches!(then_body[0], OutStmt::Break) =>
            {
                let cv = cur_var.as_ref()?;
                let lv = loop_var.as_ref()?;
                let ic = idx_cur?;
                let is = idx_step?;
                let il = match_exit_limit_slot(cond, cv, lv, &alias_slot, &cond_alias)?;
                if il == ic || il == is {
                    return None;
                }
                return Some((lv.clone(), cv.clone(), ic, is, il, idx + 1));
            }
            _ => return None,
        }
    }
    None
}

fn is_step_sign_guard(cond: &OutExpr, step_le0_vars: &HashSet<String>) -> bool {
    match cond {
        OutExpr::Var(v) => step_le0_vars.contains(v),
        OutExpr::UnOp {
            op: IrUnOp::Not,
            val,
        } => matches!(val.as_ref(), OutExpr::Var(v) if step_le0_vars.contains(v)),
        _ => false,
    }
}

fn is_pure_local_assign_tree(stmts: &[OutStmt]) -> bool {
    stmts.iter().all(|s| match s {
        OutStmt::Assign { targets, values } => {
            targets.len() == 1
                && values.len() == 1
                && matches!(targets[0], OutLhs::Var(_))
                && matches!(values[0], OutExpr::Var(_) | OutExpr::Bool(_))
        }
        OutStmt::If {
            then_body,
            elseifs,
            else_body,
            ..
        } => {
            elseifs.is_empty()
                && is_pure_local_assign_tree(then_body)
                && is_pure_local_assign_tree(else_body)
        }
        _ => false,
    })
}

fn collect_assigned_vars_in_tree(stmts: &[OutStmt]) -> Vec<String> {
    let mut out = Vec::new();
    for s in stmts {
        match s {
            OutStmt::Assign { targets, .. } => {
                for t in targets {
                    if let OutLhs::Var(n) = t {
                        out.push(n.clone());
                    }
                }
            }
            OutStmt::If {
                then_body,
                else_body,
                ..
            } => {
                out.extend(collect_assigned_vars_in_tree(then_body));
                out.extend(collect_assigned_vars_in_tree(else_body));
            }
            _ => {}
        }
    }
    out
}

fn resolve_slot_ref(
    e: &OutExpr,
    aliases: &HashMap<String, (String, i64)>,
) -> Option<(String, i64)> {
    if let Some((lv, k)) = extract_var_idx_num(e) {
        return Some((lv.to_string(), k));
    }
    if let OutExpr::Var(v) = e {
        return aliases.get(v).cloned();
    }
    None
}

fn match_exit_limit_slot(
    cond: &OutExpr,
    cur_var: &str,
    loop_var: &str,
    aliases: &HashMap<String, (String, i64)>,
    cond_alias: &HashMap<String, (i64, bool)>,
) -> Option<i64> {
    match cond {
        // `if cond_var then break end` (where `cond_var = cur > lv[il]`, i.e. `!true_continues`)
        OutExpr::Var(v) => {
            if let Some(&(k, false)) = cond_alias.get(v) {
                return Some(k);
            }
            None
        }
        // `cur > lv[il]` or `cur < lv[il]`
        OutExpr::BinOp {
            op: IrBinOp::Gt | IrBinOp::Lt,
            lhs,
            rhs,
        } => {
            if matches!(lhs.as_ref(), OutExpr::Var(v) if v == cur_var) {
                let (lv, k) = resolve_slot_ref(rhs, aliases)?;
                if lv == loop_var {
                    return Some(k);
                }
            }
            None
        }
        // `not cond_var` OR `not (cur <= lv[il])` OR `not (cur >= lv[il])`
        OutExpr::UnOp {
            op: IrUnOp::Not,
            val,
        } => {
            if let OutExpr::Var(v) = val.as_ref() {
                if let Some(&(k, true)) = cond_alias.get(v) {
                    return Some(k);
                }
            }
            if let OutExpr::BinOp {
                op: IrBinOp::Le | IrBinOp::Ge,
                lhs,
                rhs,
            } = val.as_ref()
            {
                if matches!(lhs.as_ref(), OutExpr::Var(v) if v == cur_var) {
                    let (lv, k) = resolve_slot_ref(rhs, aliases)?;
                    if lv == loop_var {
                        return Some(k);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

// ============================================================================
// Pass 3: Table Literal Assembly Fusion & Single-Use Inline
// ============================================================================

fn fuse_tables_in_list(stmts: &mut Vec<OutStmt>) {
    for s in stmts.iter_mut() {
        match s {
            OutStmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                fuse_tables_in_list(then_body);
                for (_, eb) in elseifs {
                    fuse_tables_in_list(eb);
                }
                fuse_tables_in_list(else_body);
            }
            OutStmt::While { body, .. }
            | OutStmt::Repeat { body, .. }
            | OutStmt::ForNum { body, .. }
            | OutStmt::ForGen { body, .. } => fuse_tables_in_list(body),
            OutStmt::Irreducible { cases, .. } => {
                for (_, cb) in cases {
                    fuse_tables_in_list(cb);
                }
            }
            _ => {}
        }
    }

    // Fuse `t = {}; t[1] = e1; t[2] = e2; ...` (when immediately adjacent) into `t = { e1, e2, ... }`
    let mut i = 0usize;
    while i < stmts.len() {
        let tbl_name_opt = match &stmts[i] {
            OutStmt::Assign { targets, values }
                if targets.len() == 1
                    && values.len() == 1
                    && matches!(&values[0], OutExpr::Table(fs) if fs.is_empty()) =>
            {
                if let OutLhs::Var(n) = &targets[0] {
                    Some(n.clone())
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(tname) = tbl_name_opt {
            let mut fields: Vec<(Option<OutExpr>, OutExpr)> = Vec::new();
            let mut next_arr = 1i64;
            let mut j = i + 1;
            while j < stmts.len() {
                let matched = match &stmts[j] {
                    OutStmt::Assign { targets, values }
                        if targets.len() == 1 && values.len() == 1 =>
                    {
                        if let OutLhs::Index(OutExpr::Var(v), k) = &targets[0] {
                            if v == &tname
                                && !expr_mentions_var(k, &tname)
                                && !expr_mentions_var(&values[0], &tname)
                                && !expr_contains_closure(&values[0])
                            {
                                Some((k.clone(), values[0].clone()))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((ke, ve)) = matched {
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
                } else {
                    break;
                }
            }
            if j > i + 1 {
                if let OutStmt::Assign { values, .. } = &mut stmts[i] {
                    values[0] = OutExpr::Table(fields);
                }
                stmts.drain((i + 1)..j);
            }
        }
        i += 1;
    }

    // Inline a table literal `t = { ... }` directly into the immediately following call statement
    // (e.g. `path2D:SetControlPoints({ Path2DControlPoint.new(...), ... })`) when `t` is unused afterwards!
    let mut k = 0usize;
    while k + 1 < stmts.len() {
        let cand = match &stmts[k] {
            OutStmt::Assign { targets, values }
                if targets.len() == 1
                    && values.len() == 1
                    && matches!(&values[0], OutExpr::Table(fs) if !fs.is_empty() && fs.len() <= 16) =>
            {
                if let OutLhs::Var(n) = &targets[0] {
                    Some((n.clone(), values[0].clone()))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((tname, tbl_expr)) = cand {
            let used_later = stmts_mention_var(&stmts[k + 2..], &tname);
            let used_before = stmts_mention_var(&stmts[..k], &tname);
            if !used_later && !used_before {
                if let OutStmt::ExprCall(OutExpr::MethodCall { obj, args, .. }) = &mut stmts[k + 1] {
                    if !expr_mentions_var(obj, &tname)
                        && args.iter().filter(|a| expr_mentions_var(a, &tname)).count() == 1
                    {
                        if let Some(arg_slot) =
                            args.iter_mut().find(|a| matches!(a, OutExpr::Var(vn) if vn == &tname))
                        {
                            *arg_slot = tbl_expr;
                            stmts.remove(k);
                            continue;
                        }
                    }
                }
            }
        }
        k += 1;
    }
}

// ============================================================================
// Pass 4: Lexical Scope Placement for Scoped `local x = expr` Declarations
// ============================================================================

struct ScopeNode {
    parent: Option<usize>,
    depth: usize,
}

fn lca_scope(scopes: &[ScopeNode], mut a: usize, mut b: usize) -> usize {
    while scopes[a].depth > scopes[b].depth {
        a = scopes[a].parent.unwrap_or(0);
    }
    while scopes[b].depth > scopes[a].depth {
        b = scopes[b].parent.unwrap_or(0);
    }
    while a != b {
        a = scopes[a].parent.unwrap_or(0);
        b = scopes[b].parent.unwrap_or(0);
    }
    a
}

fn is_special_var(n: &str) -> bool {
    matches!(n, "_LPH_RT" | "_LPH_CHUNK" | "_regs")
}

fn place_scoped_locals(body: &mut Vec<OutStmt>, params: &HashSet<&str>) -> Vec<String> {
    let mut scopes: Vec<ScopeNode> = vec![ScopeNode {
        parent: None,
        depth: 0,
    }];
    let mut var_lca: HashMap<String, usize> = HashMap::new();
    let mut bound_for_vars: HashSet<String> = HashSet::new();

    // 1. Walk AST to build exact scope tree & compute LCA scope of every local variable
    record_stmt_scopes(body, 0, params, &mut bound_for_vars, &mut scopes, &mut var_lca);

    // Group locals by their owning LCA scope
    let mut scope_vars: HashMap<usize, HashSet<String>> = HashMap::new();
    for (v, sid) in var_lca {
        scope_vars.entry(sid).or_default().insert(v);
    }

    // 2. Walk AST again in the exact same order, converting first dominating top-level assigns
    //    into `local x = expr` and hoisting any remaining vars in each scope!
    let mut cursor = 1usize; // next child scope ID matching step 1's traversal
    let root_hoisted = apply_scoped_decls(body, 0, &scope_vars, &mut cursor);
    root_hoisted
}

fn note_var(
    name: &str,
    scope: usize,
    params: &HashSet<&str>,
    bound: &HashSet<String>,
    scopes: &[ScopeNode],
    var_lca: &mut HashMap<String, usize>,
) {
    if params.contains(name) || is_special_var(name) || bound.contains(name) {
        return;
    }
    var_lca
        .entry(name.to_string())
        .and_modify(|cur| *cur = lca_scope(scopes, *cur, scope))
        .or_insert(scope);
}

fn record_expr_scopes(
    e: &OutExpr,
    scope: usize,
    params: &HashSet<&str>,
    bound: &HashSet<String>,
    scopes: &[ScopeNode],
    var_lca: &mut HashMap<String, usize>,
) {
    match e {
        OutExpr::Var(n) => note_var(n, scope, params, bound, scopes, var_lca),
        OutExpr::BinOp { lhs, rhs, .. } => {
            record_expr_scopes(lhs, scope, params, bound, scopes, var_lca);
            record_expr_scopes(rhs, scope, params, bound, scopes, var_lca);
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => {
            record_expr_scopes(val, scope, params, bound, scopes, var_lca);
        }
        OutExpr::Index { base, key } => {
            record_expr_scopes(base, scope, params, bound, scopes, var_lca);
            record_expr_scopes(key, scope, params, bound, scopes, var_lca);
        }
        OutExpr::Call { func, args } => {
            record_expr_scopes(func, scope, params, bound, scopes, var_lca);
            for a in args {
                record_expr_scopes(a, scope, params, bound, scopes, var_lca);
            }
        }
        OutExpr::MethodCall { obj, args, .. } => {
            record_expr_scopes(obj, scope, params, bound, scopes, var_lca);
            for a in args {
                record_expr_scopes(a, scope, params, bound, scopes, var_lca);
            }
        }
        OutExpr::Table(fs) => {
            for (k, v) in fs {
                if let Some(ke) = k {
                    record_expr_scopes(ke, scope, params, bound, scopes, var_lca);
                }
                record_expr_scopes(v, scope, params, bound, scopes, var_lca);
            }
        }
        OutExpr::Closure { captures, .. } => {
            for cap in captures {
                match cap {
                    OutCapture::Var(n) => note_var(n, scope, params, bound, scopes, var_lca),
                    OutCapture::VarargRegs(ns) => {
                        for n in ns {
                            note_var(n, scope, params, bound, scopes, var_lca);
                        }
                    }
                    OutCapture::ParentUpval(_) => {}
                }
            }
        }
        _ => {}
    }
}

fn new_child_scope(parent: usize, scopes: &mut Vec<ScopeNode>) -> usize {
    let id = scopes.len();
    let depth = scopes[parent].depth + 1;
    scopes.push(ScopeNode {
        parent: Some(parent),
        depth,
    });
    id
}

fn record_stmt_scopes(
    stmts: &[OutStmt],
    scope: usize,
    params: &HashSet<&str>,
    bound: &mut HashSet<String>,
    scopes: &mut Vec<ScopeNode>,
    var_lca: &mut HashMap<String, usize>,
) {
    for s in stmts {
        match s {
            OutStmt::Assign { targets, values } => {
                for t in targets {
                    match t {
                        OutLhs::Var(n) => note_var(n, scope, params, bound, scopes, var_lca),
                        OutLhs::Index(b, k) => {
                            record_expr_scopes(b, scope, params, bound, scopes, var_lca);
                            record_expr_scopes(k, scope, params, bound, scopes, var_lca);
                        }
                        OutLhs::Global(_) | OutLhs::Upval(_) => {}
                    }
                }
                for v in values {
                    record_expr_scopes(v, scope, params, bound, scopes, var_lca);
                }
            }
            OutStmt::LocalAssign { values, .. } => {
                for v in values {
                    record_expr_scopes(v, scope, params, bound, scopes, var_lca);
                }
            }
            OutStmt::ExprCall(e) => record_expr_scopes(e, scope, params, bound, scopes, var_lca),
            OutStmt::Return(vs) => {
                for v in vs {
                    record_expr_scopes(v, scope, params, bound, scopes, var_lca);
                }
            }
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                record_expr_scopes(cond, scope, params, bound, scopes, var_lca);
                let ts = new_child_scope(scope, scopes);
                record_stmt_scopes(then_body, ts, params, bound, scopes, var_lca);
                for (ec, eb) in elseifs {
                    record_expr_scopes(ec, scope, params, bound, scopes, var_lca);
                    let es = new_child_scope(scope, scopes);
                    record_stmt_scopes(eb, es, params, bound, scopes, var_lca);
                }
                if !else_body.is_empty() {
                    let es = new_child_scope(scope, scopes);
                    record_stmt_scopes(else_body, es, params, bound, scopes, var_lca);
                }
            }
            OutStmt::While { cond, body } => {
                record_expr_scopes(cond, scope, params, bound, scopes, var_lca);
                let ws = new_child_scope(scope, scopes);
                record_stmt_scopes(body, ws, params, bound, scopes, var_lca);
            }
            OutStmt::Repeat { body, cond } => {
                let rs = new_child_scope(scope, scopes);
                record_stmt_scopes(body, rs, params, bound, scopes, var_lca);
                record_expr_scopes(cond, rs, params, bound, scopes, var_lca);
            }
            OutStmt::ForNum {
                var,
                start,
                limit,
                step,
                body,
            } => {
                record_expr_scopes(start, scope, params, bound, scopes, var_lca);
                record_expr_scopes(limit, scope, params, bound, scopes, var_lca);
                record_expr_scopes(step, scope, params, bound, scopes, var_lca);
                let fs = new_child_scope(scope, scopes);
                let inserted = bound.insert(var.clone());
                record_stmt_scopes(body, fs, params, bound, scopes, var_lca);
                if inserted {
                    bound.remove(var);
                }
            }
            OutStmt::ForGen { vars, iters, body } => {
                for it in iters {
                    record_expr_scopes(it, scope, params, bound, scopes, var_lca);
                }
                let fs = new_child_scope(scope, scopes);
                let mut added = Vec::new();
                for v in vars {
                    if bound.insert(v.clone()) {
                        added.push(v.clone());
                    }
                }
                record_stmt_scopes(body, fs, params, bound, scopes, var_lca);
                for v in added {
                    bound.remove(&v);
                }
            }
            OutStmt::Irreducible {
                state_var, cases, ..
            } => {
                let inserted = bound.insert(state_var.clone());
                for (_, cb) in cases {
                    let cs = new_child_scope(scope, scopes);
                    record_stmt_scopes(cb, cs, params, bound, scopes, var_lca);
                }
                if inserted {
                    bound.remove(state_var);
                }
            }
            OutStmt::LocalDecl(_) | OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
        }
    }
}

fn apply_scoped_decls(
    stmts: &mut Vec<OutStmt>,
    scope: usize,
    scope_vars: &HashMap<usize, HashSet<String>>,
    cursor: &mut usize,
) -> Vec<String> {
    let owned: HashSet<String> = scope_vars.get(&scope).cloned().unwrap_or_default();
    let mut seen: HashSet<String> = HashSet::new();
    let mut declared_inline: HashSet<String> = HashSet::new();

    for s in stmts.iter_mut() {
        match s {
            OutStmt::Assign { targets, values } => {
                // Check if this top-level assignment can become `local a, b = ...`
                let mut names = Vec::with_capacity(targets.len());
                let mut unique_names = HashSet::new();
                let mut all_ok = !targets.is_empty();
                for t in targets.iter() {
                    if let OutLhs::Var(n) = t {
                        if !owned.contains(n)
                            || seen.contains(n)
                            || declared_inline.contains(n)
                            || !unique_names.insert(n.clone())
                            || values.iter().any(|v| expr_mentions_var(v, n))
                        {
                            all_ok = false;
                            break;
                        }
                        names.push(n.clone());
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    for n in &names {
                        declared_inline.insert(n.clone());
                        seen.insert(n.clone());
                    }
                    for v in values.iter() {
                        collect_expr_vars(v, &mut seen);
                    }
                    let vals = std::mem::take(values);
                    *s = OutStmt::LocalAssign {
                        names,
                        values: vals,
                    };
                } else {
                    collect_stmt_vars(s, &mut seen);
                }
            }
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                collect_expr_vars(cond, &mut seen);
                collect_stmt_list_vars(then_body, &mut seen);
                let ts = *cursor;
                *cursor += 1;
                let h = apply_scoped_decls(then_body, ts, scope_vars, cursor);
                prepend_decls(then_body, h);
                for (ec, eb) in elseifs {
                    collect_expr_vars(ec, &mut seen);
                    collect_stmt_list_vars(eb, &mut seen);
                    let es = *cursor;
                    *cursor += 1;
                    let h = apply_scoped_decls(eb, es, scope_vars, cursor);
                    prepend_decls(eb, h);
                }
                if !else_body.is_empty() {
                    collect_stmt_list_vars(else_body, &mut seen);
                    let es = *cursor;
                    *cursor += 1;
                    let h = apply_scoped_decls(else_body, es, scope_vars, cursor);
                    prepend_decls(else_body, h);
                }
            }
            OutStmt::While { cond, body } => {
                collect_expr_vars(cond, &mut seen);
                collect_stmt_list_vars(body, &mut seen);
                let ws = *cursor;
                *cursor += 1;
                let h = apply_scoped_decls(body, ws, scope_vars, cursor);
                prepend_decls(body, h);
            }
            OutStmt::Repeat { body, cond } => {
                collect_stmt_list_vars(body, &mut seen);
                collect_expr_vars(cond, &mut seen);
                let rs = *cursor;
                *cursor += 1;
                let h = apply_scoped_decls(body, rs, scope_vars, cursor);
                prepend_decls(body, h);
            }
            OutStmt::ForNum {
                start,
                limit,
                step,
                body,
                ..
            } => {
                collect_expr_vars(start, &mut seen);
                collect_expr_vars(limit, &mut seen);
                collect_expr_vars(step, &mut seen);
                collect_stmt_list_vars(body, &mut seen);
                let fs = *cursor;
                *cursor += 1;
                let h = apply_scoped_decls(body, fs, scope_vars, cursor);
                prepend_decls(body, h);
            }
            OutStmt::ForGen { iters, body, .. } => {
                for it in iters {
                    collect_expr_vars(it, &mut seen);
                }
                collect_stmt_list_vars(body, &mut seen);
                let fs = *cursor;
                *cursor += 1;
                let h = apply_scoped_decls(body, fs, scope_vars, cursor);
                prepend_decls(body, h);
            }
            OutStmt::Irreducible { cases, .. } => {
                for (_, cb) in cases {
                    collect_stmt_list_vars(cb, &mut seen);
                    let cs = *cursor;
                    *cursor += 1;
                    let h = apply_scoped_decls(cb, cs, scope_vars, cursor);
                    prepend_decls(cb, h);
                }
            }
            other => collect_stmt_vars(other, &mut seen),
        }
    }

    let mut hoisted: Vec<String> = owned
        .into_iter()
        .filter(|v| !declared_inline.contains(v))
        .collect();
    hoisted.sort();
    hoisted
}

fn prepend_decls(stmts: &mut Vec<OutStmt>, hoisted: Vec<String>) {
    if !hoisted.is_empty() {
        stmts.insert(0, OutStmt::LocalDecl(hoisted));
    }
}

fn stmts_mention_var(stmts: &[OutStmt], var: &str) -> bool {
    let mut set = HashSet::new();
    collect_stmt_list_vars(stmts, &mut set);
    set.contains(var)
}

fn expr_contains_closure(e: &OutExpr) -> bool {
    match e {
        OutExpr::Closure { .. } => true,
        OutExpr::BinOp { lhs, rhs, .. } => {
            expr_contains_closure(lhs) || expr_contains_closure(rhs)
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => expr_contains_closure(val),
        OutExpr::Index { base, key } => {
            expr_contains_closure(base) || expr_contains_closure(key)
        }
        OutExpr::Call { func, args } => {
            expr_contains_closure(func) || args.iter().any(expr_contains_closure)
        }
        OutExpr::MethodCall { obj, args, .. } => {
            expr_contains_closure(obj) || args.iter().any(expr_contains_closure)
        }
        OutExpr::Table(fs) => fs.iter().any(|(k, v)| {
            k.as_ref().map_or(false, expr_contains_closure) || expr_contains_closure(v)
        }),
        _ => false,
    }
}

fn expr_mentions_var(e: &OutExpr, var: &str) -> bool {
    match e {
        OutExpr::Var(n) => n == var,
        OutExpr::Closure { captures, .. } => captures.iter().any(|c| match c {
            OutCapture::Var(n) => n == var,
            OutCapture::VarargRegs(ns) => ns.iter().any(|n| n == var),
            OutCapture::ParentUpval(_) => false,
        }),
        OutExpr::BinOp { lhs, rhs, .. } => {
            expr_mentions_var(lhs, var) || expr_mentions_var(rhs, var)
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => expr_mentions_var(val, var),
        OutExpr::Index { base, key } => expr_mentions_var(base, var) || expr_mentions_var(key, var),
        OutExpr::Call { func, args } => {
            expr_mentions_var(func, var) || args.iter().any(|a| expr_mentions_var(a, var))
        }
        OutExpr::MethodCall { obj, args, .. } => {
            expr_mentions_var(obj, var) || args.iter().any(|a| expr_mentions_var(a, var))
        }
        OutExpr::Table(fs) => fs.iter().any(|(k, v)| {
            k.as_ref().map_or(false, |ke| expr_mentions_var(ke, var)) || expr_mentions_var(v, var)
        }),
        _ => false,
    }
}

fn collect_expr_vars(e: &OutExpr, out: &mut HashSet<String>) {
    match e {
        OutExpr::Var(n) => {
            out.insert(n.clone());
        }
        OutExpr::Closure { captures, .. } => {
            for cap in captures {
                match cap {
                    OutCapture::Var(n) => {
                        out.insert(n.clone());
                    }
                    OutCapture::VarargRegs(ns) => {
                        for n in ns {
                            out.insert(n.clone());
                        }
                    }
                    OutCapture::ParentUpval(_) => {}
                }
            }
        }
        OutExpr::BinOp { lhs, rhs, .. } => {
            collect_expr_vars(lhs, out);
            collect_expr_vars(rhs, out);
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => collect_expr_vars(val, out),
        OutExpr::Index { base, key } => {
            collect_expr_vars(base, out);
            collect_expr_vars(key, out);
        }
        OutExpr::Call { func, args } => {
            collect_expr_vars(func, out);
            for a in args {
                collect_expr_vars(a, out);
            }
        }
        OutExpr::MethodCall { obj, args, .. } => {
            collect_expr_vars(obj, out);
            for a in args {
                collect_expr_vars(a, out);
            }
        }
        OutExpr::Table(fs) => {
            for (k, v) in fs {
                if let Some(ke) = k {
                    collect_expr_vars(ke, out);
                }
                collect_expr_vars(v, out);
            }
        }
        _ => {}
    }
}

fn collect_stmt_list_vars(stmts: &[OutStmt], out: &mut HashSet<String>) {
    for s in stmts {
        collect_stmt_vars(s, out);
    }
}

fn collect_stmt_vars(s: &OutStmt, out: &mut HashSet<String>) {
    match s {
        OutStmt::Assign { targets, values } => {
            for t in targets {
                match t {
                    OutLhs::Var(n) => {
                        out.insert(n.clone());
                    }
                    OutLhs::Index(b, k) => {
                        collect_expr_vars(b, out);
                        collect_expr_vars(k, out);
                    }
                    _ => {}
                }
            }
            for v in values {
                collect_expr_vars(v, out);
            }
        }
        OutStmt::LocalAssign { names, values } => {
            for n in names {
                out.insert(n.clone());
            }
            for v in values {
                collect_expr_vars(v, out);
            }
        }
        OutStmt::LocalDecl(names) => {
            for n in names {
                out.insert(n.clone());
            }
        }
        OutStmt::ExprCall(e) => collect_expr_vars(e, out),
        OutStmt::Return(vs) => {
            for v in vs {
                collect_expr_vars(v, out);
            }
        }
        OutStmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        } => {
            collect_expr_vars(cond, out);
            collect_stmt_list_vars(then_body, out);
            for (ec, eb) in elseifs {
                collect_expr_vars(ec, out);
                collect_stmt_list_vars(eb, out);
            }
            collect_stmt_list_vars(else_body, out);
        }
        OutStmt::While { cond, body } | OutStmt::Repeat { body, cond } => {
            collect_expr_vars(cond, out);
            collect_stmt_list_vars(body, out);
        }
        OutStmt::ForNum {
            start,
            limit,
            step,
            body,
            ..
        } => {
            collect_expr_vars(start, out);
            collect_expr_vars(limit, out);
            collect_expr_vars(step, out);
            collect_stmt_list_vars(body, out);
        }
        OutStmt::ForGen { iters, body, .. } => {
            for it in iters {
                collect_expr_vars(it, out);
            }
            collect_stmt_list_vars(body, out);
        }
        OutStmt::Irreducible { cases, .. } => {
            for (_, cb) in cases {
                collect_stmt_list_vars(cb, out);
            }
        }
        OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
    }
}

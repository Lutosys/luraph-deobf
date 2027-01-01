//! Static recovery of hoisted `consts[k]` integer literals in Luraph v15.2 Stage-2 chunks.
//!
//! Some obfuscated/preprocessed Luraph v15.2 dumps hoist selected integer literals into an
//! external `consts[1..N]` global table that is missing from the file. Without those literals,
//! Stage-2 outer-table construction halts immediately on `read of non-sandbox global 'consts'`.
//!
//! This module recovers ONLY 100% structurally constrained Stage-2 / VM-factory constants via
//! algebraic, Luraph-protocol, binary-search-partition, and CFF state-graph invariants:
//!   1. Outer-table `[consts[k]] = val` builtin/key matching (+ deterministic synthetic keys for
//!      unreferenced UserJitFactory entries so `build_outer_table` never halts on `consts`).
//!   2. Local algebraic & protocol rules (varint weights/offsets/128-checks, `% 256`, `ForStep`
//!      direction `<= 0` & self-written index slot, `Xorshift29` shifts/masks, `Imul32`,
//!      `LazyBufferXor`, upval-cell `{4,5,6}`, for-frame `{5..9}`, stack-VM `+/-1`, and
//!      sequential `UserJitFactory` upvalue-unpack `m[1], m[2], ...`).
//!   3. Exact leaf-counting binary-search partition solver for CFF helper/dispatcher `state <= K`
//!      and VM dispatcher `op < / <= / > / >= K` thresholds.
//!   4. CFF state-transition graph solver (`uG` / `SG` / `vG`) matching missing `return consts[k]`
//!      targets via varint sibling-finish, `ForPrep -> ForStep`, `ForBody -> ForStep`, loop-break
//!      `-> ForStep.exit`, and cache-hit merge invariants.
//!
//! Any truly external / unconstrained user-code `consts[k]` inside Native JIT bodies is left
//! completely untouched (never guessed or fabricated).

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::deser::extract::expr_to_builtin;
use crate::deser::BuiltinId;
use crate::luau::ast::*;
use crate::stage1::infinite_vm_loop_body;

#[derive(Debug, Default, Clone)]
pub struct ConstsSolveReport {
    pub table_name: Option<String>,
    pub total_refs: usize,
    pub solved_count: usize,
    pub synthetic_outer_keys: usize,
}

/// Detect and statically resolve hoisted `consts[N]` integer literals inside a Stage-2 Luraph
/// chunk in-place. Returns immediately with `solved_count == 0` on normal Luraph scripts.
pub fn resolve_hoisted_consts(chunk: &mut Chunk) -> ConstsSolveReport {
    let mut report = ConstsSolveReport::default();

    // Fast detection: check if the chunk has an outer `return setmetatable({...}, {}):<entry>()`
    // and references an undefined global table indexed by positive integers `tbl[1..N]` >= 4 times.
    let Some((consts_name, total_refs)) = detect_hoisted_consts_table(chunk) else {
        return report;
    };
    report.table_name = Some(consts_name.clone());
    report.total_refs = total_refs;

    let Some((fields, entry_method)) = extract_outer_setmetatable_mut(chunk) else {
        return report;
    };

    let mut solved: HashMap<i64, f64> = HashMap::new();

    // Collect read-only inventory of outer table entries.
    let mut known_builtins: HashMap<BuiltinId, Vec<i64>> = HashMap::new();
    let mut known_int_keys: HashSet<i64> = HashSet::new();
    let mut known_large_num_keys: HashSet<i64> = HashSet::new();
    let mut str_func_indices: HashMap<String, usize> = HashMap::new();
    let mut vm_factory_indices: Vec<usize> = Vec::new();
    let mut jit_factory_indices: Vec<usize> = Vec::new();
    let mut lph_field_names: HashSet<String> = HashSet::new();

    for (idx, field) in fields.iter().enumerate() {
        match field {
            TableField::NameVal(name, val) => {
                match val.strip_parens() {
                    Expr::Func(_) => {
                        str_func_indices.insert(name.clone(), idx);
                    }
                    Expr::Str(b) if b.starts_with(b"LPH") && b.len() > 32 => {
                        lph_field_names.insert(name.clone());
                    }
                    _ => {}
                }
            }
            TableField::KeyVal(k, val) => {
                if let Some(n) = k.as_i64() {
                    known_int_keys.insert(n);
                    if let Some(bid) = expr_to_builtin(val) {
                        known_builtins.entry(bid).or_default().push(n);
                    } else if let Some(num) = val.as_num() {
                        if num.abs() > 1_000_000.0 {
                            known_large_num_keys.insert(n);
                        }
                    } else if let Expr::Func(fb) = val.strip_parens() {
                        if is_vm_factory_ast(fb) {
                            vm_factory_indices.push(idx);
                        } else if is_curried_jit_ast(fb) {
                            jit_factory_indices.push(idx);
                        }
                    }
                } else if let Expr::Str(s) = k.strip_parens() {
                    let name = String::from_utf8_lossy(s).into_owned();
                    match val.strip_parens() {
                        Expr::Func(_) => {
                            str_func_indices.insert(name, idx);
                        }
                        Expr::Str(b) if b.starts_with(b"LPH") && b.len() > 32 => {
                            lph_field_names.insert(name);
                        }
                        _ => {}
                    }
                }
            }
            TableField::ArrayVal(_) => {}
        }
    }

    // ------------------------------------------------------------------
    // Pass 1: Resolve outer-table `[consts[k]] = val` keys!
    // ------------------------------------------------------------------
    // Find all transitive string-keyed deserializer methods reachable from `entry_method`
    // (plus any method referenced via `m:XX(` / `m.XX` inside them).
    let deser_method_names = collect_deserializer_closure(fields, &str_func_indices, &entry_method);
    let deser_field_indices: Vec<usize> = deser_method_names
        .iter()
        .filter_map(|n| str_func_indices.get(n).copied())
        .collect();

    // Scan missing small `m[N]` slots referenced inside deserializer methods & VM factories.
    let mut missing_gsub_slot: Option<i64> = None;
    let mut missing_large_num_slot: Option<i64> = None;
    let mut missing_slot_uses: HashMap<i64, usize> = HashMap::new();
    let sub_slots: HashSet<i64> = known_builtins
        .get(&BuiltinId::StringSub)
        .map(|v| v.iter().copied().collect())
        .unwrap_or_default();

    for &fidx in deser_field_indices.iter().chain(vm_factory_indices.iter()) {
        if let Some(fb) = field_func_body(&fields[fidx]) {
            let rt_param = fb.params.first().map(|s| s.as_str()).unwrap_or("");
            if rt_param.is_empty() {
                continue;
            }
            scan_missing_rt_slots(
                &fb.body,
                rt_param,
                &known_int_keys,
                &known_large_num_keys,
                &sub_slots,
                &lph_field_names,
                &mut missing_gsub_slot,
                &mut missing_large_num_slot,
                &mut missing_slot_uses,
            );
        }
    }

    // Assign outer-table `[consts[k]] = val` keys!
    let mut synth_counter: i64 = -1000;
    for field in fields.iter_mut() {
        let TableField::KeyVal(k, val) = field else {
            continue;
        };
        let Some(cid) = match_const_ref(k, &consts_name) else {
            continue;
        };
        let resolved_key: i64 = if let Some(bid) = expr_to_builtin(val) {
            if bid == BuiltinId::StringGsub {
                if let Some(slot) = missing_gsub_slot {
                    known_builtins.entry(bid).or_default().push(slot);
                    known_int_keys.insert(slot);
                    slot
                } else {
                    synth_counter -= 1;
                    known_builtins.entry(bid).or_default().push(synth_counter);
                    report.synthetic_outer_keys += 1;
                    synth_counter
                }
            } else {
                // Other outer builtins not referenced as missing m[N] inside deser/VM:
                // give a unique negative slot so `build_outer_table` succeeds cleanly.
                synth_counter -= 1;
                known_builtins.entry(bid).or_default().push(synth_counter);
                report.synthetic_outer_keys += 1;
                synth_counter
            }
        } else if let Some(num) = val.as_num() {
            if num.abs() > 1_000_000.0 {
                if let Some(slot) = missing_large_num_slot {
                    known_large_num_keys.insert(slot);
                    known_int_keys.insert(slot);
                    slot
                } else {
                    synth_counter -= 1;
                    report.synthetic_outer_keys += 1;
                    synth_counter
                }
            } else {
                synth_counter -= 1;
                report.synthetic_outer_keys += 1;
                synth_counter
            }
        } else {
            // Outer-table `[consts[k]] = function(...)` (UserJitFactory)
            synth_counter -= 1;
            report.synthetic_outer_keys += 1;
            synth_counter
        };

        solved.insert(cid, resolved_key as f64);
        *k = Expr::Num(resolved_key as f64);
        if let Expr::Func(fb) = val.strip_parens() {
            if is_curried_jit_ast(fb) {
                // Track newly keyed JIT factories too (no-op index push if not already tracked)
            }
        }
    }

    // Re-collect all JIT factory indices (including those whose outer key was `[consts[k]]`).
    jit_factory_indices.clear();
    for (idx, field) in fields.iter().enumerate() {
        if let TableField::KeyVal(k, val) = field {
            if k.as_i64().is_some() {
                if let Expr::Func(fb) = val.strip_parens() {
                    if !is_vm_factory_ast(fb) && is_curried_jit_ast(fb) {
                        jit_factory_indices.push(idx);
                    }
                }
            }
        }
    }

    // Build reverse builtin lookup: BuiltinId -> unique outer-table int key
    let builtin_slot = |bid: BuiltinId| -> Option<i64> {
        known_builtins
            .get(&bid)
            .and_then(|v| if v.len() == 1 { Some(v[0]) } else { v.first().copied() })
    };

    // ------------------------------------------------------------------
    // Pass 2: Sequential upvalue-unpacker indices inside UserJitFactory Level-2 headers
    //   `local g = m[1]; local y = m[consts[k]]; local _ = m[3];` -> `2`
    // ------------------------------------------------------------------
    for &fidx in &jit_factory_indices {
        if let Some(fb) = field_func_body_mut(&mut fields[fidx]) {
            solve_jit_upval_unpack(fb, &consts_name, &mut solved);
            // Also check `ChunkDecryptor` / `InternalCffHelper` bodies (curried natives with `m[10]`, `128`, etc.)
            if is_internal_or_decryptor_native(fb) {
                let rt_param = fb.params.first().cloned().unwrap_or_default();
                let mut local_bi: HashMap<String, BuiltinId> = HashMap::new();
                solve_local_rules_in_stmts(
                    &mut fb.body,
                    &consts_name,
                    &rt_param,
                    &known_builtins,
                    &mut local_bi,
                    &mut solved,
                );
            }
        }
    }

    // ------------------------------------------------------------------
    // Pass 3: Iterative fixed-point over Deserializer methods & VM factories
    //   (Local algebraic rules + Binary-search partition solver + CFF graph solver!)
    // ------------------------------------------------------------------
    // Collect all `ChunkDecryptor` / non-VM internal function indices too.
    let mut deser_and_internal_indices: Vec<usize> = deser_field_indices.clone();
    for &fidx in &jit_factory_indices {
        if let Some(fb) = field_func_body(&fields[fidx]) {
            if is_internal_or_decryptor_native(fb) {
                deser_and_internal_indices.push(fidx);
            }
        }
    }

    for _round in 0..8 {
        let before_solved = solved.len();

        // 3a. Local algebraic & protocol rules across deserializer methods
        for &fidx in &deser_and_internal_indices {
            if let Some(fb) = field_func_body_mut(&mut fields[fidx]) {
                let rt_param = fb.params.first().cloned().unwrap_or_default();
                let mut local_bi: HashMap<String, BuiltinId> = HashMap::new();
                solve_local_rules_in_stmts(
                    &mut fb.body,
                    &consts_name,
                    &rt_param,
                    &known_builtins,
                    &mut local_bi,
                    &mut solved,
                );
                // Binary-search state thresholds inside CFF helpers (single state param)
                solve_cff_helper_thresholds(fb, &consts_name, &mut solved);
                // Inline-CFF while-true dispatchers (ChunkDecryptor `[8038]`, `KS`, etc.)
                solve_inline_cff_while_consts(fb, &consts_name, &known_builtins, &mut solved);
            }
        }
        // 3b. Outer CFF dispatcher thresholds (`if k <= consts[c] then m:HELPER(...)`)
        //     and CFF state-transition graph solver (`uG`, `SG`, `vG`, etc.)!
        solve_cff_dispatchers_and_graphs(
            fields,
            &str_func_indices,
            &deser_method_names,
            &consts_name,
            &known_builtins,
            &mut solved,
        );

        // 3c. VM factories: local rules + header builtins + binary-search op thresholds + NOP opcodes
        for &fidx in &vm_factory_indices {
            if let Some(fb) = field_func_body_mut(&mut fields[fidx]) {
                solve_vm_factory_consts(fb, &consts_name, &known_builtins, &builtin_slot, &mut solved);
            }
        }

        // 3d. Substitute all newly solved `consts[cid]` across deserializer, internal, and VM factories
        //     (plus Level-2 upval headers of JIT factories — NEVER substituting unconstrained JIT code!)
        for &fidx in deser_and_internal_indices
            .iter()
            .chain(vm_factory_indices.iter())
        {
            if let Some(fb) = field_func_body_mut(&mut fields[fidx]) {
                substitute_consts_in_stmts(&mut fb.body, &consts_name, &solved);
            }
        }
        for &fidx in &jit_factory_indices {
            if let Some(fb) = field_func_body_mut(&mut fields[fidx]) {
                substitute_consts_in_jit_l2_header(fb, &consts_name, &solved);
            }
        }

        if solved.len() == before_solved {
            break;
        }
    }

    report.solved_count = solved.len();
    report
}

// ============================================================================
// Detection & AST Helpers
// ============================================================================

fn detect_hoisted_consts_table(chunk: &Chunk) -> Option<(String, usize)> {
    let (fields, _) = crate::stage1::extract_outer_setmetatable(chunk)?;
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut has_outer_key_ref: HashSet<String> = HashSet::new();

    for f in fields {
        if let TableField::KeyVal(k, v) = f {
            if let Expr::Index { base, key } = k.strip_parens() {
                if let (Some(b), Some(n)) = (base.as_ident(), key.as_i64()) {
                    if n >= 1 {
                        *counts.entry(b.to_string()).or_insert(0) += 1;
                        has_outer_key_ref.insert(b.to_string());
                    }
                }
            }
            count_indexed_globals_expr(v, &mut counts);
        } else if let TableField::NameVal(_, v) | TableField::ArrayVal(v) = f {
            count_indexed_globals_expr(v, &mut counts);
        }
    }

    // Standard Lua/Roblox globals are never the hoisted consts table.
    let mut best: Option<(String, usize)> = None;
    for (name, cnt) in counts {
        if cnt < 4 {
            continue;
        }
        if name.len() <= 2 && !has_outer_key_ref.contains(&name) {
            continue;
        }
        if matches!(
            name.as_str(),
            "_G" | "shared" | "game" | "workspace" | "script" | "Enum" | "math" | "string"
                | "table" | "bit32" | "buffer" | "coroutine" | "os" | "debug" | "utf8" | "task"
        ) {
            continue;
        }
        // Must either appear as an outer-table `[name[k]]` key OR be literally named `consts`/etc.
        if has_outer_key_ref.contains(&name) || name == "consts" {
            if best.as_ref().map_or(true, |(_, bc)| cnt > *bc) {
                best = Some((name, cnt));
            }
        }
    }
    best
}

fn count_indexed_globals_expr(e: &Expr, counts: &mut HashMap<String, usize>) {
    match e {
        Expr::Index { base, key } => {
            if let (Some(b), Some(n)) = (base.as_ident(), key.as_i64()) {
                if n >= 1 && b.len() >= 4 {
                    *counts.entry(b.to_string()).or_insert(0) += 1;
                }
            }
            count_indexed_globals_expr(base, counts);
            count_indexed_globals_expr(key, counts);
        }
        Expr::BinOp { left, right, .. } => {
            count_indexed_globals_expr(left, counts);
            count_indexed_globals_expr(right, counts);
        }
        Expr::UnOp { expr, .. } | Expr::Paren(expr) | Expr::Field { base: expr, .. } => {
            count_indexed_globals_expr(expr, counts);
        }
        Expr::Call { func, args } => {
            count_indexed_globals_expr(func, counts);
            for a in args {
                count_indexed_globals_expr(a, counts);
            }
        }
        Expr::MethodCall { base, args, .. } => {
            count_indexed_globals_expr(base, counts);
            for a in args {
                count_indexed_globals_expr(a, counts);
            }
        }
        Expr::Table(fs) => {
            for f in fs {
                match f {
                    TableField::KeyVal(k, v) => {
                        count_indexed_globals_expr(k, counts);
                        count_indexed_globals_expr(v, counts);
                    }
                    TableField::NameVal(_, v) | TableField::ArrayVal(v) => {
                        count_indexed_globals_expr(v, counts);
                    }
                }
            }
        }
        Expr::Func(fb) => count_indexed_globals_stmts(&fb.body, counts),
        Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        } => {
            count_indexed_globals_expr(cond, counts);
            count_indexed_globals_expr(then_expr, counts);
            for (c, t) in elseifs {
                count_indexed_globals_expr(c, counts);
                count_indexed_globals_expr(t, counts);
            }
            count_indexed_globals_expr(else_expr, counts);
        }
        _ => {}
    }
}

fn count_indexed_globals_stmts(stmts: &[Stmt], counts: &mut HashMap<String, usize>) {
    for s in stmts {
        match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                for v in values {
                    count_indexed_globals_expr(v, counts);
                }
            }
            Stmt::CompoundAssign { target, value, .. } => {
                count_indexed_globals_expr(target, counts);
                count_indexed_globals_expr(value, counts);
            }
            Stmt::Call(e) => count_indexed_globals_expr(e, counts),
            Stmt::Do(b) => count_indexed_globals_stmts(b, counts),
            Stmt::While { cond, body } | Stmt::Repeat { body, cond } => {
                count_indexed_globals_expr(cond, counts);
                count_indexed_globals_stmts(body, counts);
            }
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                count_indexed_globals_expr(cond, counts);
                count_indexed_globals_stmts(then_body, counts);
                for (c, b) in elseifs {
                    count_indexed_globals_expr(c, counts);
                    count_indexed_globals_stmts(b, counts);
                }
                if let Some(eb) = else_body {
                    count_indexed_globals_stmts(eb, counts);
                }
            }
            Stmt::ForNum {
                start,
                end,
                step,
                body,
                ..
            } => {
                count_indexed_globals_expr(start, counts);
                count_indexed_globals_expr(end, counts);
                if let Some(st) = step {
                    count_indexed_globals_expr(st, counts);
                }
                count_indexed_globals_stmts(body, counts);
            }
            Stmt::ForGen { iters, body, .. } => {
                for it in iters {
                    count_indexed_globals_expr(it, counts);
                }
                count_indexed_globals_stmts(body, counts);
            }
            Stmt::LocalFunc { body, .. } | Stmt::FuncDecl { body, .. } => {
                count_indexed_globals_stmts(&body.body, counts);
            }
            Stmt::Break | Stmt::Continue => {}
        }
        if let Stmt::Assign { targets, .. } = s {
            for t in targets {
                count_indexed_globals_expr(t, counts);
            }
        }
    }
}

fn extract_outer_setmetatable_mut(chunk: &mut Chunk) -> Option<(&mut Vec<TableField>, String)> {
    let Stmt::Return(exprs) = chunk.stmts.last_mut()? else {
        return None;
    };
    if exprs.len() != 1 {
        return None;
    }
    let mcall_base = match &mut exprs[0] {
        Expr::Call { func, .. } => strip_parens_mut(func),
        other => strip_parens_mut(other),
    };
    let Expr::MethodCall { base, method, .. } = mcall_base else {
        return None;
    };
    let entry_method = method.clone();
    if let Expr::Call { func, args } = strip_parens_mut(base) {
        if func.as_ident() == Some("setmetatable") && !args.is_empty() {
            if let Expr::Table(fields) = strip_parens_mut(&mut args[0]) {
                return Some((fields, entry_method));
            }
        }
    }
    None
}

fn strip_parens_mut(mut e: &mut Expr) -> &mut Expr {
    while let Expr::Paren(_) = e {
        if let Expr::Paren(inner) = e {
            e = inner.as_mut();
        }
    }
    e
}

fn match_const_ref(e: &Expr, consts_name: &str) -> Option<i64> {
    if let Expr::Index { base, key } = e.strip_parens() {
        if base.as_ident() == Some(consts_name) {
            return key.as_i64();
        }
    }
    None
}

fn field_func_body(f: &TableField) -> Option<&FuncBody> {
    let val = match f {
        TableField::KeyVal(_, v) | TableField::NameVal(_, v) | TableField::ArrayVal(v) => v,
    };
    if let Expr::Func(fb) = val.strip_parens() {
        Some(fb)
    } else {
        None
    }
}

fn field_func_body_mut(f: &mut TableField) -> Option<&mut FuncBody> {
    let val = match f {
        TableField::KeyVal(_, v) | TableField::NameVal(_, v) | TableField::ArrayVal(v) => v,
    };
    if let Expr::Func(fb) = strip_parens_mut(val) {
        Some(Rc::make_mut(fb))
    } else {
        None
    }
}

fn is_vm_factory_ast(fb: &FuncBody) -> bool {
    if fb.params.len() < 10 {
        return false;
    }
    let mut found = false;
    scan_vm_loop_ast(&fb.body, &mut found);
    found
}

fn scan_vm_loop_ast(stmts: &[Stmt], found: &mut bool) {
    if *found {
        return;
    }
    for s in stmts {
        if infinite_vm_loop_body(s).is_some() {
            *found = true;
            return;
        }
        match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                for v in values {
                    if let Expr::Func(inner) = v.strip_parens() {
                        scan_vm_loop_ast(&inner.body, found);
                    } else if let Expr::Call { args, .. } = v.strip_parens() {
                        for a in args {
                            if let Expr::Func(inner) = a.strip_parens() {
                                scan_vm_loop_ast(&inner.body, found);
                            }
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
                scan_vm_loop_ast(then_body, found);
                for (_, b) in elseifs {
                    scan_vm_loop_ast(b, found);
                }
                if let Some(eb) = else_body {
                    scan_vm_loop_ast(eb, found);
                }
            }
            Stmt::Do(b) | Stmt::Repeat { body: b, .. } => scan_vm_loop_ast(b, found),
            _ => {}
        }
    }
}

fn is_curried_jit_ast(fb: &FuncBody) -> bool {
    let Some(Stmt::Return(vals)) = fb.body.last() else {
        return false;
    };
    if vals.len() != 1 {
        return false;
    }
    let Expr::Func(inner1) = vals[0].strip_parens() else {
        return false;
    };
    let Some(Stmt::Return(vals2)) = inner1.body.last() else {
        return false;
    };
    vals2.len() == 1 && matches!(vals2[0].strip_parens(), Expr::Func(_))
}

fn is_internal_or_decryptor_native(fb: &FuncBody) -> bool {
    let mut has_marker = false;
    scan_exprs_in_stmts(&fb.body, &mut |e| {
        if let Expr::Num(n) = e {
            if *n == 16843009.0 || *n == 268435456.0 || *n == 2097152.0 || *n == 16384.0 {
                has_marker = true;
            }
        }
    });
    has_marker
}

fn collect_deserializer_closure(
    fields: &[TableField],
    str_func_indices: &HashMap<String, usize>,
    entry_method: &str,
) -> HashSet<String> {
    let mut vis: HashSet<String> = HashSet::new();
    let mut queue: Vec<String> = Vec::new();
    if str_func_indices.contains_key(entry_method) {
        queue.push(entry_method.to_string());
    }
    // Also seed any string-keyed method called by an internal/decryptor native (`m:vG`, etc.)
    for f in fields {
        if let Some(fb) = field_func_body(f) {
            if is_internal_or_decryptor_native(fb) || is_vm_factory_ast(fb) {
                let rt = fb.params.first().map(|s| s.as_str()).unwrap_or("");
                if !rt.is_empty() {
                    scan_exprs_in_stmts(&fb.body, &mut |e| {
                        if let Expr::MethodCall { base, method, .. } = e {
                            if base.as_ident() == Some(rt) && str_func_indices.contains_key(method) {
                                queue.push(method.clone());
                            }
                        } else if let Expr::Field { base, field } = e {
                            if base.as_ident() == Some(rt) && str_func_indices.contains_key(field) {
                                queue.push(field.clone());
                            }
                        }
                    });
                }
            }
        }
    }

    while let Some(name) = queue.pop() {
        if !vis.insert(name.clone()) {
            continue;
        }
        let Some(&idx) = str_func_indices.get(&name) else {
            continue;
        };
        let Some(fb) = field_func_body(&fields[idx]) else {
            continue;
        };
        let rt = fb.params.first().map(|s| s.as_str()).unwrap_or("");
        if rt.is_empty() {
            continue;
        }
        scan_exprs_in_stmts(&fb.body, &mut |e| match e {
            Expr::MethodCall { base, method, .. } if base.as_ident() == Some(rt) => {
                if str_func_indices.contains_key(method) && !vis.contains(method) {
                    queue.push(method.clone());
                }
            }
            Expr::Field { base, field } if base.as_ident() == Some(rt) => {
                if str_func_indices.contains_key(field) && !vis.contains(field) {
                    queue.push(field.clone());
                }
            }
            _ => {}
        });
    }
    vis
}

#[allow(clippy::too_many_arguments)]
fn scan_missing_rt_slots(
    stmts: &[Stmt],
    rt: &str,
    known_int_keys: &HashSet<i64>,
    known_large_num_keys: &HashSet<i64>,
    sub_slots: &HashSet<i64>,
    lph_fields: &HashSet<String>,
    missing_gsub: &mut Option<i64>,
    missing_large_num: &mut Option<i64>,
    missing_uses: &mut HashMap<i64, usize>,
) {
    // Detect `r[...] = m[K1]; r[...] = m[K2]; ...` alongside known large-number `m[K]` slots!
    let mut has_large_num_in_block = false;
    let mut candidate_missing_assign: Vec<i64> = Vec::new();

    for s in stmts {
        if let Stmt::Assign { values, .. } = s {
            for v in values {
                if let Expr::Index { base, key } = v.strip_parens() {
                    if base.as_ident() == Some(rt) {
                        if let Some(n) = key.as_i64() {
                            if known_large_num_keys.contains(&n) {
                                has_large_num_in_block = true;
                            } else if (1..=200).contains(&n) && !known_int_keys.contains(&n) {
                                candidate_missing_assign.push(n);
                            }
                        }
                    }
                }
            }
        }
        match s {
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                scan_missing_rt_slots(
                    then_body,
                    rt,
                    known_int_keys,
                    known_large_num_keys,
                    sub_slots,
                    lph_fields,
                    missing_gsub,
                    missing_large_num,
                    missing_uses,
                );
                for (_, b) in elseifs {
                    scan_missing_rt_slots(
                        b,
                        rt,
                        known_int_keys,
                        known_large_num_keys,
                        sub_slots,
                        lph_fields,
                        missing_gsub,
                        missing_large_num,
                        missing_uses,
                    );
                }
                if let Some(eb) = else_body {
                    scan_missing_rt_slots(
                        eb,
                        rt,
                        known_int_keys,
                        known_large_num_keys,
                        sub_slots,
                        lph_fields,
                        missing_gsub,
                        missing_large_num,
                        missing_uses,
                    );
                }
            }
            Stmt::While { body, .. }
            | Stmt::Repeat { body, .. }
            | Stmt::Do(body)
            | Stmt::ForNum { body, .. }
            | Stmt::ForGen { body, .. } => {
                scan_missing_rt_slots(
                    body,
                    rt,
                    known_int_keys,
                    known_large_num_keys,
                    sub_slots,
                    lph_fields,
                    missing_gsub,
                    missing_large_num,
                    missing_uses,
                );
            }
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                for v in values {
                    if let Expr::Func(fb) = v.strip_parens() {
                        scan_missing_rt_slots(
                            &fb.body,
                            rt,
                            known_int_keys,
                            known_large_num_keys,
                            sub_slots,
                            lph_fields,
                            missing_gsub,
                            missing_large_num,
                            missing_uses,
                        );
                    }
                }
            }
            _ => {}
        }
    }
    if has_large_num_in_block && candidate_missing_assign.len() == 1 && missing_large_num.is_none() {
        *missing_large_num = Some(candidate_missing_assign[0]);
    }

    scan_exprs_in_stmts(stmts, &mut |e| {
        if let Expr::Call { func, args } = e {
            if let Expr::Index { base, key } = func.strip_parens() {
                if base.as_ident() == Some(rt) {
                    if let Some(n) = key.as_i64() {
                        if (1..=200).contains(&n) && !known_int_keys.contains(&n) {
                            *missing_uses.entry(n).or_insert(0) += 1;
                            // Detect `m[gsub](m[sub](m.CG, 5), m.AG, m.mG)`
                            if args.len() == 3 {
                                if let Expr::Call {
                                    func: sf,
                                    args: sargs,
                                } = args[0].strip_parens()
                                {
                                    let is_sub = matches!(sf.strip_parens(), Expr::Index { base: sb, key: sk }
                                        if sb.as_ident() == Some(rt)
                                            && sk.as_i64().is_some_and(|sn| sub_slots.contains(&sn)));
                                    let is_lph = sargs.first().is_some_and(|a0| {
                                        matches!(a0.strip_parens(), Expr::Field { base: lb, field }
                                            if lb.as_ident() == Some(rt) && lph_fields.contains(field))
                                    });
                                    if is_sub && is_lph {
                                        *missing_gsub = Some(n);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

// ============================================================================
// Pass 2: Sequential Upvalue Unpacker inside UserJitFactory Level-2
// ============================================================================

fn solve_jit_upval_unpack(fb: &mut FuncBody, consts_name: &str, solved: &mut HashMap<i64, f64>) {
    let Some(Stmt::Return(vals)) = fb.body.last_mut() else {
        return;
    };
    if vals.len() != 1 {
        return;
    }
    let Expr::Func(l2) = strip_parens_mut(&mut vals[0]) else {
        return;
    };
    let Some(uv_param) = l2.params.first().cloned() else {
        return;
    };
    // Level-2 body typically consists of:
    //   local a = uv[1]; local b = uv[2]; ...; return function(...) ... end
    let mut seq: Vec<(usize, Option<i64>, Option<i64>)> = Vec::new();
    for (i, s) in l2.body.iter().enumerate() {
        let Stmt::Local { names, values } = s else {
            break;
        };
        if names.len() != 1 || values.len() != 1 {
            break;
        }
        let Expr::Index { base, key } = values[0].strip_parens() else {
            break;
        };
        if base.as_ident() != Some(uv_param.as_str()) {
            break;
        }
        if let Some(n) = key.as_i64() {
            seq.push((i, Some(n), None));
        } else if let Some(cid) = match_const_ref(key, consts_name) {
            seq.push((i, None, Some(cid)));
        } else {
            break;
        }
    }
    if seq.len() < 2 {
        return;
    }
    // Verify all known indices are positive and strictly increasing (`k_a < k_b` for `a < b`).
    let mut prev_known: Option<i64> = None;
    for &(_, known, _) in &seq {
        if let Some(n) = known {
            if n < 1 || prev_known.is_some_and(|p| n <= p) {
                return;
            }
            prev_known = Some(n);
        }
    }
    // Fast exact case: every known index obeys `known == pos + 1` (contiguous 1..=N).
    let all_contiguous = seq
        .iter()
        .enumerate()
        .all(|(pos, (_, known, _))| known.map_or(true, |n| n == (pos as i64) + 1));
    if all_contiguous {
        for (pos, (_, _, cid_opt)) in seq.iter().enumerate() {
            if let Some(cid) = cid_opt {
                solved.insert(*cid, ((pos as i64) + 1) as f64);
            }
        }
        return;
    }
    // General case with unused/skipped upvalues (e.g. `1, 2, consts[75], 4, 5, 6, 8`):
    // solve any unknown sandwiched tightly between known neighbors (`next - prev == gap + 1`)
    // or leading unknown right before `2` (`consts[k], 2, ...` -> `1`).
    let mut pos = 0usize;
    while pos < seq.len() {
        if seq[pos].2.is_none() {
            pos += 1;
            continue;
        }
        let start = pos;
        while pos < seq.len() && seq[pos].2.is_some() {
            pos += 1;
        }
        let run_len = (pos - start) as i64;
        let left_val = if start > 0 { seq[start - 1].1 } else { Some(0) };
        let right_val = if pos < seq.len() { seq[pos].1 } else { None };
        if let (Some(lv), Some(rv)) = (left_val, right_val) {
            if rv - lv == run_len + 1 {
                for offset in 0..run_len {
                    if let Some(cid) = seq[start + offset as usize].2 {
                        solved.insert(cid, (lv + 1 + offset) as f64);
                    }
                }
            }
        }
    }
}

fn substitute_consts_in_jit_l2_header(
    fb: &mut FuncBody,
    consts_name: &str,
    solved: &HashMap<i64, f64>,
) {
    let Some(Stmt::Return(vals)) = fb.body.last_mut() else {
        return;
    };
    if vals.len() != 1 {
        return;
    }
    let Expr::Func(l2) = strip_parens_mut(&mut vals[0]) else {
        return;
    };
    let l2 = Rc::make_mut(l2);
    // Only substitute in the non-return Level-2 upvalue-unpacker statements (NOT inner user code!).
    let n = l2.body.len();
    if n > 1 {
        substitute_consts_in_stmts(&mut l2.body[..n - 1], consts_name, solved);
    }
}

// ============================================================================
// Pass 3a: Local Algebraic & Protocol Rules
// ============================================================================

fn solve_local_rules_in_stmts(
    stmts: &mut [Stmt],
    consts_name: &str,
    rt_var: &str,
    known_builtins: &HashMap<BuiltinId, Vec<i64>>,
    local_bi: &mut HashMap<String, BuiltinId>,
    solved: &mut HashMap<i64, f64>,
) {
    let builtin_slot = |bid: BuiltinId| -> Option<i64> {
        known_builtins.get(&bid).and_then(|v| v.first().copied())
    };
    let is_rt_builtin = |e: &Expr, bid: BuiltinId, lbi: &HashMap<String, BuiltinId>| -> bool {
        if let Some(id) = e.as_ident() {
            if lbi.get(id) == Some(&bid) {
                return true;
            }
        }
        if let Expr::Index { base, key } = e.strip_parens() {
            if base.as_ident() == Some(rt_var) {
                if let Some(n) = key.as_i64() {
                    if known_builtins
                        .get(&bid)
                        .is_some_and(|vs| vs.contains(&n))
                    {
                        return true;
                    }
                }
            }
        }
        false
    };

    // Track `readu8` result variable names within the same block for `< 128` detection.
    let mut readu8_vars: HashSet<String> = HashSet::new();
    // Track `c = x % 128` vars for `2097152 * (x - c)`.
    let mut mod128_vars: HashSet<String> = HashSet::new();

    // First, detect multi-statement patterns in `stmts`!
    for i in 0..stmts.len() {
        // Record local aliases to builtins (`local C, Y = m[32], m[10]`, or `local R = W`)
        if let Stmt::Local { names, values } = &stmts[i] {
            for (idx, n) in names.iter().enumerate() {
                if let Some(v) = values.get(idx) {
                    if let Some(id) = v.as_ident() {
                        if let Some(&bid) = local_bi.get(id) {
                            local_bi.insert(n.clone(), bid);
                        }
                    } else if let Expr::Index { base, key } = v.strip_parens() {
                        if base.as_ident() == Some(rt_var) {
                            if let Some(slot) = key.as_i64() {
                                for (&bid, slots) in known_builtins {
                                    if slots.contains(&slot) {
                                        local_bi.insert(n.clone(), bid);
                                        break;
                                    }
                                }
                            }
                        }
                    } else if let Expr::Call { func, .. } = v.strip_parens() {
                        if is_rt_builtin(func, BuiltinId::BufferReadu8, local_bi) {
                            readu8_vars.insert(n.clone());
                        }
                    }
                    if is_mod_128(v) {
                        mod128_vars.insert(n.clone());
                    }
                }
            }
        }
        if let Stmt::Assign { targets, values } = &stmts[i] {
            for (t, v) in targets.iter().zip(values.iter()) {
                if let Some(tn) = t.as_ident() {
                    if let Expr::Call { func, .. } = v.strip_parens() {
                        if is_rt_builtin(func, BuiltinId::BufferReadu8, local_bi) {
                            readu8_vars.insert(tn.to_string());
                        }
                    }
                }
            }
        }

        // Pattern A: Sequential `p[pos+3] = T; p[2+pos] = G; p[consts[k]+pos] = v;` -> missing {1,2,3}
        if i + 2 < stmts.len() {
            let mut offsets: Vec<Option<i64>> = Vec::new();
            let mut cids: Vec<Option<i64>> = Vec::new();
            let mut base_tbl: Option<&str> = None;
            let mut base_idx: Option<&str> = None;
            let mut ok = true;
            for off in 0..3 {
                if let Stmt::Assign { targets, values } = &stmts[i + off] {
                    if targets.len() == 1 && values.len() == 1 {
                        if let Expr::Index { base, key } = targets[0].strip_parens() {
                            if let (Some(bn), Some((iv, k_opt, cid_opt))) =
                                (base.as_ident(), extract_var_plus_const_or_ref(key, consts_name))
                            {
                                if base_tbl.map_or(true, |b| b == bn)
                                    && base_idx.map_or(true, |x| x == iv)
                                {
                                    base_tbl = Some(bn);
                                    base_idx = Some(iv);
                                    offsets.push(k_opt);
                                    cids.push(cid_opt);
                                    continue;
                                }
                            }
                        }
                    }
                }
                ok = false;
                break;
            }
            if ok && offsets.len() == 3 {
                let known_set: HashSet<i64> = offsets.iter().flatten().copied().collect();
                let missing_cids: Vec<i64> = cids.iter().flatten().copied().collect();
                if known_set.len() == 2 && missing_cids.len() == 1 {
                    let expected_sum: i64 = 1 + 2 + 3;
                    let rem = expected_sum - known_set.iter().sum::<i64>();
                    if (1..=3).contains(&rem) {
                        solved.insert(missing_cids[0], rem as f64);
                    }
                }
            }
        }

        // Pattern B: Canonical Luraph CFF ForStep:
        //   `local a, b, c = T[i], T[j], T[k];`
        //   `local sum, neg = a + b, b <= consts[c0];`
        //   `...; T[write_idx] = sum;`
        //   => `consts[c0] = 0`, AND if `i` is `consts[c1]` then `c1 = write_idx`!
        if let Stmt::Local { names, values } = &stmts[i] {
            if names.len() == 3 && values.len() == 3 {
                let mut tbase: Option<&str> = None;
                let mut slots: [(Option<i64>, Option<i64>); 3] = [(None, None); 3];
                let mut all_idx = true;
                for j in 0..3 {
                    if let Expr::Index { base, key } = values[j].strip_parens() {
                        if let Some(bn) = base.as_ident() {
                            if tbase.map_or(true, |b| b == bn) {
                                tbase = Some(bn);
                                slots[j] = (key.as_i64(), match_const_ref(key, consts_name));
                                continue;
                            }
                        }
                    }
                    all_idx = false;
                    break;
                }
                if all_idx {
                    if let Some(tb) = tbase {
                        let a_var = &names[0];
                        let b_var = &names[1];
                        if let Some(Stmt::Local {
                            names: n2,
                            values: v2,
                        }) = stmts.get(i + 1)
                        {
                            if n2.len() == 2 && v2.len() == 2 {
                                // `b <= 0` or `b <= consts[c]`
                                if let Expr::BinOp {
                                    op: BinOp::Le,
                                    left,
                                    right,
                                } = v2[1].strip_parens()
                                {
                                    if left.as_ident() == Some(b_var.as_str()) {
                                        if let Some(cid) = match_const_ref(right, consts_name) {
                                            solved.insert(cid, 0.0);
                                        }
                                    }
                                }
                                // Find `tb[write_idx] = sum_var` in next 1..5 stmts
                                let sum_var = &n2[0];
                                for s_after in stmts.iter().skip(i + 2).take(5) {
                                    if let Stmt::Assign { targets, values } = s_after {
                                        if targets.len() == 1
                                            && values.len() == 1
                                            && values[0].as_ident() == Some(sum_var.as_str())
                                        {
                                            if let Expr::Index { base, key } =
                                                targets[0].strip_parens()
                                            {
                                                if base.as_ident() == Some(tb) {
                                                    if let Some(wi) = key.as_i64() {
                                                        if let Some(cid) = slots[0].1 {
                                                            // `a_var = tb[consts[cid]]` is the counter written back to `tb[wi]`!
                                                            let _ = a_var;
                                                            solved.insert(cid, wi as f64);
                                                        }
                                                    } else if let Some(cid) =
                                                        match_const_ref(key, consts_name)
                                                    {
                                                        if let Some(ri) = slots[0].0 {
                                                            solved.insert(cid, ri as f64);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pattern C: `local _ = m[consts[k]](y); m[copy](_, 0, O, M, y)` -> `buffer.create`!
        if i + 1 < stmts.len() {
            if let (
                Stmt::Local { names, values },
                Stmt::Call(Expr::Call { func: f2, args: a2 }),
            ) = (&stmts[i], &stmts[i + 1])
            {
                if names.len() == 1
                    && values.len() == 1
                    && a2.len() == 5
                    && is_rt_builtin(f2, BuiltinId::BufferCopy, local_bi)
                    && a2[0].as_ident() == Some(names[0].as_str())
                {
                    if let Expr::Call { func: f1, args: a1 } = values[0].strip_parens() {
                        if a1.len() == 1 {
                            if let Expr::Index { base, key } = f1.strip_parens() {
                                if base.as_ident() == Some(rt_var) {
                                    if let Some(cid) = match_const_ref(key, consts_name) {
                                        if let Some(slot) = builtin_slot(BuiltinId::BufferCreate) {
                                            solved.insert(cid, slot as f64);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pattern D: `m[consts[k]](G, pos, val); return ..., pos + 4, ...` -> `buffer.writeu32`!
        if i + 1 < stmts.len() {
            if let (
                Stmt::Call(Expr::Call { func, args }),
                Stmt::Return(rvals),
            ) = (&stmts[i], &stmts[i + 1])
            {
                if args.len() == 3 {
                    if let Expr::Index { base, key } = func.strip_parens() {
                        if base.as_ident() == Some(rt_var) {
                            if let Some(cid) = match_const_ref(key, consts_name) {
                                if let Some(pvar) = args[1].as_ident() {
                                    let advances_by_4 = rvals.iter().any(|rv| {
                                        extract_var_plus_const_or_ref(rv, consts_name)
                                            == Some((pvar, Some(4), None))
                                    });
                                    if advances_by_4 {
                                        if let Some(slot) = builtin_slot(BuiltinId::BufferWriteu32)
                                        {
                                            solved.insert(cid, slot as f64);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pattern E: `local v, G = m[readu32](g, y), 4 + y; local y, T, h, O = m[consts[k]](g, G), G + 4, ...` -> `buffer.readu32`!
        if let Stmt::Local { values, .. } = &stmts[i] {
            for (vidx, v) in values.iter().enumerate() {
                if let Expr::Call { func, args } = v.strip_parens() {
                    if args.len() == 2 {
                        if let Expr::Index { base, key } = func.strip_parens() {
                            if base.as_ident() == Some(rt_var) {
                                if let Some(cid) = match_const_ref(key, consts_name) {
                                    let next_is_plus_4 = values.get(vidx + 1).is_some_and(|nv| {
                                        args[1].as_ident().is_some_and(|pv| {
                                            extract_var_plus_const_or_ref(nv, consts_name)
                                                == Some((pv, Some(4), None))
                                        })
                                    });
                                    if next_is_plus_4 {
                                        if let Some(slot) = builtin_slot(BuiltinId::BufferReadu32) {
                                            solved.insert(cid, slot as f64);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pattern F: `v[y], h = m[readu32](p, g), consts[k] + g` -> `4`!
        if let Stmt::Assign { values, .. } = &stmts[i] {
            if values.len() == 2 {
                if let Expr::Call { func, args } = values[0].strip_parens() {
                    if args.len() == 2 && is_rt_builtin(func, BuiltinId::BufferReadu32, local_bi) {
                        if let Some(pv) = args[1].as_ident() {
                            if let Some((v2, None, Some(cid))) =
                                extract_var_plus_const_or_ref(&values[1], consts_name)
                            {
                                if v2 == pv {
                                    solved.insert(cid, 4.0);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pattern G: `local x, M = m[readu32](O, h), m[readu32](O, consts[k])` -> `4` (paired f64 lo/hi u32 read!)
        if let Stmt::Local { values, .. } = &stmts[i] {
            if values.len() == 2 {
                if let (
                    Expr::Call { func: f0, args: a0 },
                    Expr::Call { func: f1, args: a1 },
                ) = (values[0].strip_parens(), values[1].strip_parens())
                {
                    if a0.len() == 2
                        && a1.len() == 2
                        && is_rt_builtin(f0, BuiltinId::BufferReadu32, local_bi)
                        && is_rt_builtin(f1, BuiltinId::BufferReadu32, local_bi)
                        && a0[0].as_ident() == a1[0].as_ident()
                    {
                        if let Some(cid) = match_const_ref(&a1[1], consts_name) {
                            solved.insert(cid, 4.0);
                        }
                    }
                }
            }
        }

        // Pattern H: `YG` / `KS` chunk-table indexing:
        //   `m:SG(g[2][_], g[consts[3]], _, v[-1])` -> `1`
        //   `y, _, B = g[1][6] and 1 or 2, g[consts[135]], g[2]` -> `1`
        if let Stmt::Assign { values, .. } = &stmts[i] {
            // Look for `g[1][6] and 1 or 2, g[consts[k]], g[2]`
            if values.len() >= 3 {
                if let (
                    Expr::Index { base: b1, key: k1 },
                    Expr::Index { base: b2, key: k2 },
                ) = (values[1].strip_parens(), values[2].strip_parens())
                {
                    if b1.as_ident().is_some()
                        && b1.as_ident() == b2.as_ident()
                        && k2.as_i64() == Some(2)
                    {
                        if let Some(cid) = match_const_ref(k1, consts_name) {
                            solved.insert(cid, 1.0);
                        }
                    }
                }
            }
            for v in values {
                if let Expr::MethodCall { args, .. } = v.strip_parens() {
                    if args.len() == 4 {
                        if let (
                            Expr::Index { base: b0, .. },
                            Expr::Index { base: b1, key: k1 },
                        ) = (args[0].strip_parens(), args[1].strip_parens())
                        {
                            if let Expr::Index { base: g0, key: gk0 } = b0.strip_parens() {
                                if g0.as_ident().is_some()
                                    && g0.as_ident() == b1.as_ident()
                                    && gk0.as_i64() == Some(2)
                                {
                                    if let Some(cid) = match_const_ref(k1, consts_name) {
                                        solved.insert(cid, 1.0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pattern I: `local g = m.<field>; if consts[k] < G then return 1, ..., G else return ..., g` -> `0`!
        if i + 1 < stmts.len() {
            if let (
                Stmt::Local { names, values },
                Stmt::If {
                    cond,
                    then_body,
                    elseifs,
                    else_body: Some(eb),
                },
            ) = (&stmts[i], &stmts[i + 1])
            {
                if names.len() == 1
                    && values.len() == 1
                    && elseifs.is_empty()
                    && matches!(values[0].strip_parens(), Expr::Field { base, .. } if base.as_ident() == Some(rt_var))
                    && then_body.len() == 1
                    && eb.len() == 1
                    && matches!(then_body[0], Stmt::Return(_))
                    && matches!(eb[0], Stmt::Return(_))
                {
                    if let Expr::BinOp {
                        op: BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge,
                        left,
                        right,
                    } = cond.strip_parens()
                    {
                        if let Some(cid) = match_const_ref(left, consts_name)
                            .or_else(|| match_const_ref(right, consts_name))
                        {
                            solved.insert(cid, 0.0);
                        }
                    }
                }
            }
        }
    }

    // Check block-level varint byte-advance & varint readu8-offset rules!
    solve_varint_block_rules(stmts, consts_name, rt_var, known_builtins, local_bi, &readu8_vars, &mod128_vars, solved);

    // Check individual expressions and recurse into nested blocks!
    for stmt in stmts.iter_mut() {
        solve_expr_rules_in_stmt(
            stmt,
            consts_name,
            rt_var,
            known_builtins,
            local_bi,
            &readu8_vars,
            &mod128_vars,
            solved,
        );
        match stmt {
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                let mut l1 = local_bi.clone();
                solve_local_rules_in_stmts(then_body, consts_name, rt_var, known_builtins, &mut l1, solved);
                for (_, b) in elseifs {
                    let mut l2 = local_bi.clone();
                    solve_local_rules_in_stmts(b, consts_name, rt_var, known_builtins, &mut l2, solved);
                }
                if let Some(eb) = else_body {
                    let mut l3 = local_bi.clone();
                    solve_local_rules_in_stmts(eb, consts_name, rt_var, known_builtins, &mut l3, solved);
                }
            }
            Stmt::While { body, .. }
            | Stmt::Repeat { body, .. }
            | Stmt::Do(body)
            | Stmt::ForNum { body, .. }
            | Stmt::ForGen { body, .. } => {
                let mut l2 = local_bi.clone();
                solve_local_rules_in_stmts(body, consts_name, rt_var, known_builtins, &mut l2, solved);
            }
            Stmt::LocalFunc { body, .. } | Stmt::FuncDecl { body, .. } => {
                let mut l2 = local_bi.clone();
                solve_local_rules_in_stmts(&mut Rc::make_mut(body).body, consts_name, rt_var, known_builtins, &mut l2, solved);
            }
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                for v in values {
                    if let Expr::Func(fb) = strip_parens_mut(v) {
                        let mut l2 = local_bi.clone();
                        solve_local_rules_in_stmts(
                            &mut Rc::make_mut(fb).body,
                            consts_name,
                            rt_var,
                            known_builtins,
                            &mut l2,
                            solved,
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_varint_block_rules(
    stmts: &[Stmt],
    consts_name: &str,
    rt_var: &str,
    known_builtins: &HashMap<BuiltinId, Vec<i64>>,
    local_bi: &HashMap<String, BuiltinId>,
    readu8_vars: &HashSet<String>,
    _mod128_vars: &HashSet<String>,
    solved: &mut HashMap<i64, f64>,
) {
    let builtin_slot = |bid: BuiltinId| -> Option<i64> {
        known_builtins.get(&bid).and_then(|v| v.first().copied())
    };
    let is_readu8 = |e: &Expr| -> bool {
        if let Some(id) = e.as_ident() {
            if local_bi.get(id) == Some(&BuiltinId::BufferReadu8) {
                return true;
            }
        }
        if let Expr::Index { base, key } = e.strip_parens() {
            if base.as_ident() == Some(rt_var) {
                if let Some(n) = key.as_i64() {
                    if known_builtins
                        .get(&BuiltinId::BufferReadu8)
                        .is_some_and(|vs| vs.contains(&n))
                    {
                        return true;
                    }
                }
            }
        }
        false
    };

    // Inspect block-level varint markers (`* 128`, `* 16384`, `* 2097152`, `% 128`)
    let mut has_128_mul = false;
    let mut has_16384 = false;
    let mut has_2097152 = false;
    let mut has_mod128 = false;
    let mut has_readu8_plus3 = false;
    let mut has_sub_128 = false;

    for s in stmts {
        // Don't cross into nested `if`/`while` blocks when characterizing THIS straight-line leaf!
        if matches!(s, Stmt::If { .. } | Stmt::While { .. } | Stmt::Repeat { .. }) {
            continue;
        }
        scan_exprs_in_stmt_shallow(s, &mut |e| match e {
            Expr::Num(n) => {
                if *n == 16384.0 {
                    has_16384 = true;
                } else if *n == 2097152.0 {
                    has_2097152 = true;
                }
            }
            Expr::BinOp {
                op: BinOp::Mul,
                left,
                right,
            } => {
                if left.as_i64() == Some(128) || right.as_i64() == Some(128) {
                    has_128_mul = true;
                }
            }
            Expr::BinOp {
                op: BinOp::Sub,
                right,
                ..
            } => {
                if right.as_i64() == Some(128) {
                    has_sub_128 = true;
                }
            }
            Expr::BinOp {
                op: BinOp::Mod,
                right,
                ..
            } => {
                if right.as_i64() == Some(128) {
                    has_mod128 = true;
                }
            }
            Expr::Call { func, args } if args.len() == 2 && is_readu8(func) => {
                if let Some((_, Some(3), _)) = extract_var_plus_const_or_ref(&args[1], consts_name)
                {
                    has_readu8_plus3 = true;
                }
            }
            _ => {}
        });
    }

    let is_4byte_varint = has_2097152 || has_mod128 || has_readu8_plus3;
    let is_3byte_varint = !is_4byte_varint && has_16384;
    let is_2byte_varint = !is_4byte_varint && !is_3byte_varint && has_128_mul && has_sub_128;

    // Inline 4-level varint `if b < 128 then x, p = b, v + consts[222]` -> `1`
    // and `else local x = G(B, v + consts[303]); if x < 128 then ..., v + K` -> `K - 1`!
    for s in stmts {
        if let Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body: Some(eb),
        } = s
        {
            if elseifs.is_empty()
                && matches!(cond.strip_parens(), Expr::BinOp { op: BinOp::Lt, right, .. } if right.as_i64() == Some(128))
            {
                if then_body.len() == 1 {
                    if let Stmt::Assign { values, .. } = &then_body[0] {
                        if values.len() == 2 && values[0].as_ident().is_some() {
                            if let Some((_, None, Some(cid))) =
                                extract_var_plus_const_or_ref(&values[1], consts_name)
                            {
                                solved.insert(cid, 1.0);
                            }
                        }
                    }
                }
                if eb.len() >= 2 {
                    if let (
                        Stmt::Local { values: lv, .. },
                        Stmt::If { then_body: tb2, .. },
                    ) = (&eb[0], &eb[1])
                    {
                        if lv.len() == 1 {
                            if let Expr::Call { args, .. } = lv[0].strip_parens() {
                                if args.len() == 2 {
                                    if let Some((pv, None, Some(cid))) =
                                        extract_var_plus_const_or_ref(&args[1], consts_name)
                                    {
                                        if let Some(Stmt::Assign { values: tv2, .. }) = tb2.first()
                                        {
                                            for v in tv2 {
                                                if let Some((pv2, Some(k), None)) =
                                                    extract_var_plus_const_or_ref(v, consts_name)
                                                {
                                                    if pv2 == pv && (2..=4).contains(&k) {
                                                        solved.insert(cid, (k - 1) as f64);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for s in stmts {
        if matches!(s, Stmt::If { .. } | Stmt::While { .. } | Stmt::Repeat { .. }) {
            continue;
        }
        scan_exprs_in_stmt_shallow(s, &mut |e| {
            // 1. `m[consts[k]](buf, pos + 1/2/3)` or `m[consts[k]](buf, pos)` where result is compared with 128 or used in 4-byte varint or bxor byte decrypt!
            if let Expr::Call { func, args } = e {
                if args.len() == 2 {
                    if let Expr::Index { base, key } = func.strip_parens() {
                        if base.as_ident() == Some(rt_var) {
                            if let Some(cid) = match_const_ref(key, consts_name) {
                                // Check if this is `buffer.readu8(buf, pos + 3)` in 4-byte varint,
                                // OR `buffer.readu8(buf, pos + 1)` followed by `< 128`,
                                // OR `buffer.readu8(buf, y + g)` inside `writeu8(..., bxor(..., m[consts[k]](...)))`
                                let arg1_is_3 = args[1].as_i64() == Some(3)
                                    || matches!(
                                        extract_var_plus_const_or_ref(&args[1], consts_name),
                                        Some((_, Some(1..=3), _))
                                    )
                                    || matches!(
                                        args[1].strip_parens(),
                                        Expr::BinOp { op: BinOp::Add, .. }
                                    );
                                if is_4byte_varint || arg1_is_3 {
                                    if let Some(slot) = builtin_slot(BuiltinId::BufferReadu8) {
                                        solved.insert(cid, slot as f64);
                                    }
                                }
                            }
                        }
                    }
                    // Also `readu8(buf, pos + consts[k])` inside a 4-byte varint -> `3`!
                    if is_readu8(func) && is_4byte_varint {
                        if let Some((_, None, Some(cid))) =
                            extract_var_plus_const_or_ref(&args[1], consts_name)
                        {
                            solved.insert(cid, 3.0);
                        }
                    }
                }
            }

            // 2. `x - consts[k]` inside 4-byte varint (`G - consts[27]`, `y - consts[297]`, `g - consts[277]`) -> `128`!
            if is_4byte_varint {
                if let Expr::BinOp {
                    op: BinOp::Sub,
                    left,
                    right,
                } = e
                {
                    if left.as_ident().is_some() {
                        if let Some(cid) = match_const_ref(right, consts_name) {
                            solved.insert(cid, 128.0);
                        }
                    }
                }
                // `consts[k] * (x - 128)` inside 4-byte varint:
                if let Expr::BinOp {
                    op: BinOp::Mul,
                    left,
                    right,
                } = e
                {
                    let (cid_opt, other) = if let Some(cid) = match_const_ref(left, consts_name) {
                        (Some(cid), right.strip_parens())
                    } else if let Some(cid) = match_const_ref(right, consts_name) {
                        (Some(cid), left.strip_parens())
                    } else {
                        (None, left.strip_parens())
                    };
                    if let Some(cid) = cid_opt {
                        if let Expr::BinOp {
                            op: BinOp::Sub,
                            right: sr,
                            ..
                        } = other
                        {
                            if sr.as_i64() == Some(128) {
                                // Missing weight from {16384, 2097152}!
                                if has_2097152 && !has_16384 {
                                    solved.insert(cid, 16384.0);
                                } else if has_16384 && !has_2097152 {
                                    solved.insert(cid, 2097152.0);
                                } else if has_16384 && has_2097152 {
                                    // Both 16384 and 2097152 already exist (e.g. `2097152*(x-x%128)`),
                                    // check if `*(x-128)` with 2097152 already appears!
                                    let has_2097152_sub128 = block_has_mul_sub128(stmts, 2097152);
                                    let has_16384_sub128 = block_has_mul_sub128(stmts, 16384);
                                    if has_16384_sub128 && !has_2097152_sub128 {
                                        solved.insert(cid, 2097152.0);
                                    } else if has_2097152_sub128 && !has_16384_sub128 {
                                        solved.insert(cid, 16384.0);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if is_3byte_varint {
                // `consts[k] * (x - 128)` inside 3-byte varint (has 16384, missing 128) -> `128`!
                if let Expr::BinOp {
                    op: BinOp::Mul,
                    left,
                    right,
                } = e
                {
                    let (cid_opt, other) = if let Some(cid) = match_const_ref(left, consts_name) {
                        (Some(cid), right.strip_parens())
                    } else if let Some(cid) = match_const_ref(right, consts_name) {
                        (Some(cid), left.strip_parens())
                    } else {
                        (None, left.strip_parens())
                    };
                    if let Some(cid) = cid_opt {
                        if matches!(other, Expr::BinOp { op: BinOp::Sub, right: sr, .. } if sr.as_i64() == Some(128))
                        {
                            solved.insert(cid, 128.0);
                        }
                    }
                }
            }
        });

        // 3. Return statement byte-cursor advances & Base85 offset & 5-element ForPrep tuples!
        if let Stmt::Return(rvals) = s {
            // 3a. Varint cursor advance `pos + consts[k]` inside `return ...`!
            let expected_adv: Option<f64> = if is_4byte_varint {
                Some(4.0)
            } else if is_3byte_varint {
                Some(3.0)
            } else if is_2byte_varint {
                Some(2.0)
            } else if stmts.len() == 1 && readu8_vars.is_empty() {
                // Single-statement leaf `return STATE, consts[k] + pos, ...` = 1-byte varint finish!
                Some(1.0)
            } else {
                None
            };
            if let Some(adv) = expected_adv {
                for rv in rvals {
                    if let Some((_, None, Some(cid))) =
                        extract_var_plus_const_or_ref(rv, consts_name)
                    {
                        solved.insert(cid, adv);
                    }
                }
            }

            // 3b. Base85 split leaf: `return STATE, ..., 52200625 * (h - OFF), consts[k]` -> `OFF`!
            if rvals.len() >= 2 {
                if let Some(cid) = match_const_ref(rvals.last().unwrap(), consts_name) {
                    for rv in &rvals[..rvals.len() - 1] {
                        if let Some(off) = extract_b85_52200625_offset(rv) {
                            solved.insert(cid, off as f64);
                        }
                    }
                }
            }

            // 3c. `return ..., { ..., x + consts[k], ... }` (5-element for-loop tuple `limit + 0` or `1 + 0`) -> `0`!
            for rv in rvals {
                if let Expr::Table(fs) = rv.strip_parens() {
                    if fs.len() == 5 {
                        for f in fs {
                            if let TableField::ArrayVal(e) = f {
                                if let Some((_, None, Some(cid))) =
                                    extract_var_plus_const_or_ref(e, consts_name)
                                {
                                    solved.insert(cid, 0.0);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. `local ..., p = ..., 1 + consts[k]; local m = 1 - p;` -> `0`!
        if let Stmt::Local { values, .. } = s {
            for v in values {
                if let Expr::BinOp {
                    op: BinOp::Add,
                    left,
                    right,
                } = v.strip_parens()
                {
                    if left.as_i64() == Some(1) {
                        if let Some(cid) = match_const_ref(right, consts_name) {
                            // Check if this statement is followed by `local ... = 1 - ...` or `{..., 1-p, ...}`
                            let has_for_init = stmts.iter().any(|st| {
                                matches!(st, Stmt::Return(rvs) if rvs.iter().any(|r| matches!(r.strip_parens(), Expr::Table(fs) if fs.len() == 5)))
                            });
                            if has_for_init {
                                solved.insert(cid, 0.0);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn block_has_mul_sub128(stmts: &[Stmt], weight: i64) -> bool {
    let mut found = false;
    for s in stmts {
        if matches!(s, Stmt::If { .. } | Stmt::While { .. } | Stmt::Repeat { .. }) {
            continue;
        }
        scan_exprs_in_stmt_shallow(s, &mut |e| {
            if let Expr::BinOp {
                op: BinOp::Mul,
                left,
                right,
            } = e
            {
                let other = if left.as_i64() == Some(weight) {
                    right.strip_parens()
                } else if right.as_i64() == Some(weight) {
                    left.strip_parens()
                } else {
                    return;
                };
                if matches!(other, Expr::BinOp { op: BinOp::Sub, right: sr, .. } if sr.as_i64() == Some(128))
                {
                    found = true;
                }
            }
        });
    }
    found
}

fn extract_b85_52200625_offset(e: &Expr) -> Option<i64> {
    let Expr::BinOp {
        op: BinOp::Mul,
        left,
        right,
    } = e.strip_parens()
    else {
        return None;
    };
    let diff = if left.as_i64() == Some(52200625) {
        right.strip_parens()
    } else if right.as_i64() == Some(52200625) {
        left.strip_parens()
    } else {
        return None;
    };
    if let Expr::BinOp {
        op: BinOp::Sub,
        right: off,
        ..
    } = diff
    {
        let n = off.as_i64()?;
        if (30..=48).contains(&n) {
            return Some(n);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn solve_expr_rules_in_stmt(
    stmt: &Stmt,
    consts_name: &str,
    rt_var: &str,
    known_builtins: &HashMap<BuiltinId, Vec<i64>>,
    local_bi: &HashMap<String, BuiltinId>,
    readu8_vars: &HashSet<String>,
    mod128_vars: &HashSet<String>,
    solved: &mut HashMap<i64, f64>,
) {
    let builtin_slot = |bid: BuiltinId| -> Option<i64> {
        known_builtins.get(&bid).and_then(|v| v.first().copied())
    };
    let is_rt_bi = |e: &Expr, bid: BuiltinId| -> bool {
        if let Some(id) = e.as_ident() {
            if local_bi.get(id) == Some(&bid) {
                return true;
            }
        }
        if let Expr::Index { base, key } = e.strip_parens() {
            if base.as_ident() == Some(rt_var) {
                if let Some(n) = key.as_i64() {
                    return known_builtins
                        .get(&bid)
                        .is_some_and(|vs| vs.contains(&n));
                }
            }
        }
        false
    };

    scan_exprs_in_stmt_shallow(stmt, &mut |e| match e {
        // `(x - consts[k]) * 128 | 16384 | 2097152` -> `128`
        Expr::BinOp {
            op: BinOp::Mul,
            left,
            right,
        } => {
            let check_pair = |w: &Expr, sub: &Expr, solved: &mut HashMap<i64, f64>| {
                if matches!(w.as_i64(), Some(128 | 16384 | 2097152)) {
                    if let Expr::BinOp {
                        op: BinOp::Sub,
                        right: sr,
                        ..
                    } = sub.strip_parens()
                    {
                        if let Some(cid) = match_const_ref(sr, consts_name) {
                            solved.insert(cid, 128.0);
                        }
                    }
                }
                // `consts[k] * (x - x % 128)` or `consts[k] * (x - mod128_var)` -> `2097152`
                if let Some(cid) = match_const_ref(w, consts_name) {
                    if let Expr::BinOp {
                        op: BinOp::Sub,
                        right: sr,
                        ..
                    } = sub.strip_parens()
                    {
                        if is_mod_128(sr)
                            || sr
                                .as_ident()
                                .is_some_and(|id| mod128_vars.contains(id))
                        {
                            solved.insert(cid, 2097152.0);
                        }
                    }
                }
            };
            check_pair(left, right, solved);
            check_pair(right, left, solved);
        }
        // `(x - x % consts[k]) * 2097152` -> `128`
        Expr::BinOp {
            op: BinOp::Sub,
            left,
            right,
        } => {
            if let Some(lv) = left.as_ident() {
                if let Expr::BinOp {
                    op: BinOp::Mod,
                    left: ml,
                    right: mr,
                } = right.strip_parens()
                {
                    if ml.as_ident() == Some(lv) {
                        if let Some(cid) = match_const_ref(mr, consts_name) {
                            // Either `x - x % 1` (floor inside `repeat % 4294967296 until true`)
                            // or `x - x % 128` (varint high bits)!
                            if matches!(stmt, Stmt::Repeat { .. }) {
                                solved.insert(cid, 1.0);
                            } else {
                                solved.insert(cid, 128.0);
                            }
                        }
                    }
                }
            }
        }
        // `(... + N) % consts[k]` -> `256` (LCG / byte ring wrap)
        Expr::BinOp {
            op: BinOp::Mod,
            left,
            right,
        } => {
            if let Some(cid) = match_const_ref(right, consts_name) {
                if matches!(left.strip_parens(), Expr::BinOp { op: BinOp::Add, .. }) {
                    solved.insert(cid, 256.0);
                }
            }
        }
        // `readu8_var < consts[k]` / `consts[k] > readu8_var` / `>=` / `<=` -> `128`!
        Expr::BinOp {
            op: BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
            left,
            right,
        } => {
            if let (Some(lv), Some(cid)) = (left.as_ident(), match_const_ref(right, consts_name)) {
                if readu8_vars.contains(lv) {
                    solved.insert(cid, 128.0);
                }
            } else if let (Some(cid), Some(rv)) =
                (match_const_ref(left, consts_name), right.as_ident())
            {
                if readu8_vars.contains(rv) {
                    solved.insert(cid, 128.0);
                }
            }
        }
        // `m[consts[k]](g, m.rG[x], b)` (3-arg bxor inside `writeu32`/`writeu8`!) -> `bit32.bxor`!
        Expr::Call { func, args } if args.len() == 3 => {
            if is_rt_bi(func, BuiltinId::BufferWriteu32) || is_rt_bi(func, BuiltinId::BufferWriteu8)
            {
                if let Expr::Call {
                    func: bf,
                    args: bargs,
                } = args[2].strip_parens()
                {
                    if bargs.len() == 3 {
                        if let Expr::Index { base, key } = bf.strip_parens() {
                            if base.as_ident() == Some(rt_var) {
                                if let Some(cid) = match_const_ref(key, consts_name) {
                                    if let Some(slot) = builtin_slot(BuiltinId::Bit32Bxor) {
                                        solved.insert(cid, slot as f64);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // `m[consts[k]](g, m.rG[x], b)` passed to local writeu32 alias `v(W, M, m[consts[k]](...))`
        Expr::Call { func, args } if args.len() == 3 => {
            if let Expr::Index { base, key } = func.strip_parens() {
                if base.as_ident() == Some(rt_var) {
                    if let Some(cid) = match_const_ref(key, consts_name) {
                        let has_rg = args.iter().any(|a| {
                            matches!(a.strip_parens(), Expr::Index { base: ib, .. }
                                if matches!(ib.strip_parens(), Expr::Field { base: fb, .. } if fb.as_ident() == Some(rt_var)))
                        });
                        if has_rg {
                            if let Some(slot) = builtin_slot(BuiltinId::Bit32Bxor) {
                                solved.insert(cid, slot as f64);
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    });
}

fn is_mod_128(e: &Expr) -> bool {
    matches!(
        e.strip_parens(),
        Expr::BinOp { op: BinOp::Mod, right, .. } if right.as_i64() == Some(128)
    )
}

fn extract_var_plus_const_or_ref<'a>(
    e: &'a Expr,
    consts_name: &str,
) -> Option<(&'a str, Option<i64>, Option<i64>)> {
    let Expr::BinOp {
        op: BinOp::Add,
        left,
        right,
    } = e.strip_parens()
    else {
        return None;
    };
    if let Some(v) = left.as_ident() {
        if let Some(n) = right.as_i64() {
            return Some((v, Some(n), None));
        }
        if let Some(cid) = match_const_ref(right, consts_name) {
            return Some((v, None, Some(cid)));
        }
    }
    if let Some(v) = right.as_ident() {
        if let Some(n) = left.as_i64() {
            return Some((v, Some(n), None));
        }
        if let Some(cid) = match_const_ref(left, consts_name) {
            return Some((v, None, Some(cid)));
        }
    }
    None
}

// ============================================================================
// Pass 3b: Exact Leaf-Counting Binary-Search Threshold Solver
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum BstOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Debug, Clone, Copy)]
enum BstBound {
    Known(i64),
    ConstRef(i64),
}

fn parse_bst_cmp(e: &Expr, var: &str, consts_name: &str) -> Option<(BstOp, BstBound)> {
    match e.strip_parens() {
        Expr::UnOp {
            op: UnOp::Not,
            expr: inner,
        } => {
            let (op, b) = parse_bst_cmp(inner, var, consts_name)?;
            let inv = match op {
                BstOp::Lt => BstOp::Ge,
                BstOp::Le => BstOp::Gt,
                BstOp::Gt => BstOp::Le,
                BstOp::Ge => BstOp::Lt,
                BstOp::Eq => BstOp::Ne,
                BstOp::Ne => BstOp::Eq,
            };
            Some((inv, b))
        }
        Expr::BinOp { op, left, right } => {
            if left.as_ident() == Some(var) {
                let bound = if let Some(n) = right.as_i64() {
                    BstBound::Known(n)
                } else if let Some(cid) = match_const_ref(right, consts_name) {
                    BstBound::ConstRef(cid)
                } else {
                    return None;
                };
                let bop = match op {
                    BinOp::Lt => BstOp::Lt,
                    BinOp::Le => BstOp::Le,
                    BinOp::Gt => BstOp::Gt,
                    BinOp::Ge => BstOp::Ge,
                    BinOp::Eq => BstOp::Eq,
                    BinOp::Ne => BstOp::Ne,
                    _ => return None,
                };
                return Some((bop, bound));
            }
            if right.as_ident() == Some(var) {
                let bound = if let Some(n) = left.as_i64() {
                    BstBound::Known(n)
                } else if let Some(cid) = match_const_ref(left, consts_name) {
                    BstBound::ConstRef(cid)
                } else {
                    return None;
                };
                let bop = match op {
                    BinOp::Lt => BstOp::Gt,
                    BinOp::Le => BstOp::Ge,
                    BinOp::Gt => BstOp::Lt,
                    BinOp::Ge => BstOp::Le,
                    BinOp::Eq => BstOp::Eq,
                    BinOp::Ne => BstOp::Ne,
                    _ => return None,
                };
                return Some((bop, bound));
            }
            None
        }
        _ => None,
    }
}

/// Binary tree representation of a contiguous integer-keyed `if / elseif / else` dispatch tree.
struct BstNode {
    op: BstOp,
    bound: BstBound,
    then_child: Box<BstTree>,
    else_child: Box<BstTree>,
}

enum BstTree {
    Branch(BstNode),
    Leaf,
}

impl BstTree {
    fn leaf_count(&self) -> i64 {
        match self {
            BstTree::Leaf => 1,
            BstTree::Branch(n) => n.then_child.leaf_count() + n.else_child.leaf_count(),
        }
    }
}

/// True if any statement in `stmts` introduces a *new* local binding named `var`, shadowing the
/// function parameter / outer variable for all subsequent statements in the same block.
fn stmts_shadow_var(stmts: &[Stmt], var: &str) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Local { names, .. } => names.iter().any(|n| n == var),
        Stmt::LocalFunc { name, .. } => name == var,
        _ => false,
    })
}

fn build_bst(stmts: &[Stmt], var: &str, consts_name: &str) -> BstTree {
    let mut inner = stmts;
    while inner.len() == 1 {
        if let Stmt::Do(b) = &inner[0] {
            inner = b.as_slice();
        } else {
            break;
        }
    }
    // Check `o = if op ~= 185 then ... else ...` / `return if op ~= 185 then ... else ...`
    if inner.len() == 1 {
        let maybe_ifexpr = match &inner[0] {
            Stmt::Assign { values, .. } if values.len() == 1 => Some(values[0].strip_parens()),
            Stmt::Return(values) if values.len() == 1 => Some(values[0].strip_parens()),
            _ => None,
        };
        if let Some(Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        }) = maybe_ifexpr
        {
            if parse_bst_cmp(cond, var, consts_name).is_some() {
                return build_bst_from_ifexpr(cond, then_expr, elseifs, else_expr, var, consts_name);
            }
        }
    }
    // Unwrap pure local/save-restore wrapper around a single `If` on `var`
    let if_stmt = if inner.len() == 1 {
        if let Stmt::If { cond, .. } = &inner[0] {
            if parse_bst_cmp(cond, var, consts_name).is_some() {
                Some(&inner[0])
            } else {
                None
            }
        } else {
            None
        }
    } else {
        // Check `local s; if var ... end`
        let pos: Vec<usize> = inner
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                Stmt::If { cond, .. } if parse_bst_cmp(cond, var, consts_name).is_some() => Some(i),
                _ => None,
            })
            .collect();
        if pos.len() == 1
            && !stmts_shadow_var(&inner[..pos[0]], var)
            && inner[..pos[0]]
                .iter()
                .all(|s| matches!(s, Stmt::Local { .. } | Stmt::Assign { .. }))
            && inner[pos[0] + 1..]
                .iter()
                .all(|s| matches!(s, Stmt::Assign { .. }))
        {
            Some(&inner[pos[0]])
        } else {
            None
        }
    };

    let Some(Stmt::If {
        cond,
        then_body,
        elseifs,
        else_body,
    }) = if_stmt
    else {
        return BstTree::Leaf;
    };
    build_bst_from_chain(cond, then_body, elseifs, else_body.as_deref(), var, consts_name)
}

fn build_bst_expr(expr: &Expr, var: &str, consts_name: &str) -> BstTree {
    if let Expr::IfExpr {
        cond,
        then_expr,
        elseifs,
        else_expr,
    } = expr.strip_parens()
    {
        if parse_bst_cmp(cond, var, consts_name).is_some() {
            return build_bst_from_ifexpr(cond, then_expr, elseifs, else_expr, var, consts_name);
        }
    }
    BstTree::Leaf
}

fn build_bst_from_ifexpr(
    cond: &Expr,
    then_expr: &Expr,
    elseifs: &[(Expr, Expr)],
    else_expr: &Expr,
    var: &str,
    consts_name: &str,
) -> BstTree {
    let Some((op, bound)) = parse_bst_cmp(cond, var, consts_name) else {
        return BstTree::Leaf;
    };
    let then_child = Box::new(build_bst_expr(then_expr, var, consts_name));
    let else_child = if let Some(((ec, ee), rest)) = elseifs.split_first() {
        Box::new(build_bst_from_ifexpr(ec, ee, rest, else_expr, var, consts_name))
    } else {
        Box::new(build_bst_expr(else_expr, var, consts_name))
    };
    BstTree::Branch(BstNode {
        op,
        bound,
        then_child,
        else_child,
    })
}

fn build_bst_from_chain(
    cond: &Expr,
    then_body: &[Stmt],
    elseifs: &[(Expr, Vec<Stmt>)],
    else_body: Option<&[Stmt]>,
    var: &str,
    consts_name: &str,
) -> BstTree {
    let Some((op, bound)) = parse_bst_cmp(cond, var, consts_name) else {
        return BstTree::Leaf;
    };
    let then_child = Box::new(build_bst(then_body, var, consts_name));
    let else_child = if let Some(((ec, eb), rest)) = elseifs.split_first() {
        Box::new(build_bst_from_chain(
            ec,
            eb,
            rest,
            else_body,
            var,
            consts_name,
        ))
    } else if let Some(eb) = else_body {
        Box::new(build_bst(eb, var, consts_name))
    } else {
        Box::new(BstTree::Leaf)
    };
    BstTree::Branch(BstNode {
        op,
        bound,
        then_child,
        else_child,
    })
}

/// Infer `[lo, hi]` for a contiguous 1-integer-per-leaf BST from any known literal comparisons,
/// and solve every `BstBound::ConstRef(cid)` in the tree!
fn solve_bst_bounds(tree: &BstTree, solved: &mut HashMap<i64, f64>) -> Option<(i64, i64)> {
    let total = tree.leaf_count();
    if total < 2 {
        return None;
    }
    // Collect implied root `lo` values from every known `<`, `<=`, `>`, `>=` node using exact leaf counts!
    let mut implied_lo: HashMap<i64, usize> = HashMap::new();
    collect_implied_root_lo(tree, 0, total, &mut implied_lo);
    // Pick the unique consensus `root_lo` (if all known comparisons agree!)
    if implied_lo.len() != 1 {
        // If there are `==` / `~=` leaves alongside inequalities, still check consensus from inequalities.
        if implied_lo.is_empty() {
            return None;
        }
    }
    let (&root_lo, _) = implied_lo.iter().max_by_key(|(_, &c)| c)?;
    let root_hi = root_lo + total - 1;
    // Verify consistency: every known inequality in the tree must match `[root_lo, root_hi]`!
    if !verify_bst_range(tree, root_lo, root_hi) {
        return None;
    }
    extract_bst_consts(tree, root_lo, root_hi, solved);
    Some((root_lo, root_hi))
}

fn collect_implied_root_lo(
    tree: &BstTree,
    offset_from_root: i64,
    total_in_subtree: i64,
    out: &mut HashMap<i64, usize>,
) {
    let BstTree::Branch(n) = tree else {
        return;
    };
    let lt = n.then_child.leaf_count();
    let le = n.else_child.leaf_count();
    match n.op {
        BstOp::Lt => {
            // `then` has `[lo, k-1]` (len = lt), `else` has `[k, hi]` (len = le) -> `lo = k - lt`
            if let BstBound::Known(k) = n.bound {
                let root_lo = k - lt - offset_from_root;
                *out.entry(root_lo).or_insert(0) += 1;
            }
            collect_implied_root_lo(&n.then_child, offset_from_root, lt, out);
            collect_implied_root_lo(&n.else_child, offset_from_root + lt, le, out);
        }
        BstOp::Le => {
            // `then` has `[lo, k]` (len = lt), `else` has `[k+1, hi]` (len = le) -> `lo = k + 1 - lt`
            if let BstBound::Known(k) = n.bound {
                let root_lo = k + 1 - lt - offset_from_root;
                *out.entry(root_lo).or_insert(0) += 1;
            }
            collect_implied_root_lo(&n.then_child, offset_from_root, lt, out);
            collect_implied_root_lo(&n.else_child, offset_from_root + lt, le, out);
        }
        BstOp::Ge => {
            // `then` has `[k, hi]` (len = lt), `else` has `[lo, k-1]` (len = le) -> `lo = k - le`
            if let BstBound::Known(k) = n.bound {
                let root_lo = k - le - offset_from_root;
                *out.entry(root_lo).or_insert(0) += 1;
            }
            collect_implied_root_lo(&n.else_child, offset_from_root, le, out);
            collect_implied_root_lo(&n.then_child, offset_from_root + le, lt, out);
        }
        BstOp::Gt => {
            // `then` has `[k+1, hi]` (len = lt), `else` has `[lo, k]` (len = le) -> `lo = k + 1 - le`
            if let BstBound::Known(k) = n.bound {
                let root_lo = k + 1 - le - offset_from_root;
                *out.entry(root_lo).or_insert(0) += 1;
            }
            collect_implied_root_lo(&n.else_child, offset_from_root, le, out);
            collect_implied_root_lo(&n.then_child, offset_from_root + le, lt, out);
        }
        BstOp::Eq | BstOp::Ne => {
            // Only gives exact root_lo when total_in_subtree == 2 and we can't know which side is lo vs hi without context
            let _ = total_in_subtree;
        }
    }
}

fn verify_bst_range(tree: &BstTree, lo: i64, hi: i64) -> bool {
    let BstTree::Branch(n) = tree else {
        return lo == hi;
    };
    let lt = n.then_child.leaf_count();
    let le = n.else_child.leaf_count();
    if lt + le != hi - lo + 1 {
        return false;
    }
    match n.op {
        BstOp::Lt => {
            let k = lo + lt;
            if let BstBound::Known(kn) = n.bound {
                if kn != k {
                    return false;
                }
            }
            verify_bst_range(&n.then_child, lo, k - 1) && verify_bst_range(&n.else_child, k, hi)
        }
        BstOp::Le => {
            let k = lo + lt - 1;
            if let BstBound::Known(kn) = n.bound {
                if kn != k {
                    return false;
                }
            }
            verify_bst_range(&n.then_child, lo, k) && verify_bst_range(&n.else_child, k + 1, hi)
        }
        BstOp::Ge => {
            let k = lo + le;
            if let BstBound::Known(kn) = n.bound {
                if kn != k {
                    return false;
                }
            }
            verify_bst_range(&n.else_child, lo, k - 1) && verify_bst_range(&n.then_child, k, hi)
        }
        BstOp::Gt => {
            let k = lo + le - 1;
            if let BstBound::Known(kn) = n.bound {
                if kn != k {
                    return false;
                }
            }
            verify_bst_range(&n.else_child, lo, k) && verify_bst_range(&n.then_child, k + 1, hi)
        }
        BstOp::Eq => {
            if let BstBound::Known(kn) = n.bound {
                kn >= lo && kn <= hi
            } else {
                true
            }
        }
        BstOp::Ne => {
            if let BstBound::Known(kn) = n.bound {
                kn >= lo && kn <= hi
            } else {
                true
            }
        }
    }
}

fn extract_bst_consts(tree: &BstTree, lo: i64, hi: i64, solved: &mut HashMap<i64, f64>) {
    let BstTree::Branch(n) = tree else {
        return;
    };
    let lt = n.then_child.leaf_count();
    let le = n.else_child.leaf_count();
    match n.op {
        BstOp::Lt => {
            let k = lo + lt;
            if let BstBound::ConstRef(cid) = n.bound {
                solved.insert(cid, k as f64);
            }
            extract_bst_consts(&n.then_child, lo, k - 1, solved);
            extract_bst_consts(&n.else_child, k, hi, solved);
        }
        BstOp::Le => {
            let k = lo + lt - 1;
            if let BstBound::ConstRef(cid) = n.bound {
                solved.insert(cid, k as f64);
            }
            extract_bst_consts(&n.then_child, lo, k, solved);
            extract_bst_consts(&n.else_child, k + 1, hi, solved);
        }
        BstOp::Ge => {
            let k = lo + le;
            if let BstBound::ConstRef(cid) = n.bound {
                solved.insert(cid, k as f64);
            }
            extract_bst_consts(&n.else_child, lo, k - 1, solved);
            extract_bst_consts(&n.then_child, k, hi, solved);
        }
        BstOp::Gt => {
            let k = lo + le - 1;
            if let BstBound::ConstRef(cid) = n.bound {
                solved.insert(cid, k as f64);
            }
            extract_bst_consts(&n.else_child, lo, k, solved);
            extract_bst_consts(&n.then_child, k + 1, hi, solved);
        }
        BstOp::Eq | BstOp::Ne => {
            // If `lo == hi`, the sole element is uniquely forced.
            // On a 2-leaf subtree `[lo, lo+1]`, Luraph's BST codegen always compares against `hi` (`lo + 1`).
            if lo == hi {
                if let BstBound::ConstRef(cid) = n.bound {
                    solved.insert(cid, lo as f64);
                }
            } else if hi == lo + 1 && lt == 1 && le == 1 {
                if let BstBound::ConstRef(cid) = n.bound {
                    solved.insert(cid, hi as f64);
                }
            }
        }
    }
}

fn solve_cff_helper_thresholds(
    fb: &FuncBody,
    consts_name: &str,
    solved: &mut HashMap<i64, f64>,
) -> Option<(String, i64, i64)> {
    // A CFF helper's body has a top-level `if state <= K ...` (possibly after `local b;`)
    let top_if = fb.body.iter().find(|s| matches!(s, Stmt::If { .. }))?;
    let Stmt::If { cond, .. } = top_if else {
        return None;
    };
    let state_var = match cond.strip_parens() {
        Expr::BinOp {
            op: BinOp::Le | BinOp::Lt | BinOp::Ge | BinOp::Gt,
            left,
            right,
        } => {
            if let Some(l) = left.as_ident() {
                if right.as_i64().is_some() || match_const_ref(right, consts_name).is_some() {
                    Some(l.to_string())
                } else {
                    None
                }
            } else if let Some(r) = right.as_ident() {
                if left.as_i64().is_some() || match_const_ref(left, consts_name).is_some() {
                    Some(r.to_string())
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    }?;
    // State var must be a parameter of `fb`!
    if !fb.params.iter().any(|p| p == &state_var) {
        return None;
    }
    let tree = build_bst(std::slice::from_ref(top_if), &state_var, consts_name);
    if let Some((lo, hi)) = solve_bst_bounds(&tree, solved) {
        return Some((state_var, lo, hi));
    }
    None
}

/// Solve `consts[k]` inside inline-CFF `while true do if state <= ... end` functions
/// (such as curried `ChunkDecryptor` factories like `[8038]` and inline state machines like `KS`).
fn solve_inline_cff_while_consts(
    fb: &FuncBody,
    consts_name: &str,
    known_builtins: &HashMap<BuiltinId, Vec<i64>>,
    solved: &mut HashMap<i64, f64>,
) {
    let rt_var = fb.params.first().map(|s| s.as_str()).unwrap_or("");
    // Unwrap up to 2 nested `return function(...) ... end` curried layers
    let mut cur_body: &[Stmt] = &fb.body;
    for _ in 0..2 {
        if let Some(Stmt::Return(vs)) = cur_body.last() {
            if let Some(Expr::Func(inner)) = vs.first().map(|e| e.strip_parens()) {
                cur_body = &inner.body;
                continue;
            }
        }
        break;
    }

    let is_readu8 = |e: &Expr| -> bool {
        if let Expr::Index { base, key } = e.strip_parens() {
            if base.as_ident() == Some(rt_var) {
                if let Some(slot) = key.as_i64() {
                    return known_builtins
                        .get(&BuiltinId::BufferReadu8)
                        .is_some_and(|v| v.contains(&slot));
                }
            }
        }
        false
    };

    // Find `while true do ... end` whose dispatch statement is `if state_var <= K ...`
    for stmt in cur_body {
        let Stmt::While { cond, body } = stmt else {
            continue;
        };
        if !matches!(cond.strip_parens(), Expr::Bool(true)) {
            continue;
        }
        let Some(top_if) = body.iter().find(|s| matches!(s, Stmt::If { .. })) else {
            continue;
        };
        let Stmt::If { cond: icond, .. } = top_if else {
            continue;
        };
        let Some(state_var) = (match icond.strip_parens() {
            Expr::BinOp {
                op: BinOp::Le | BinOp::Lt | BinOp::Ge | BinOp::Gt,
                left,
                right,
            } => {
                if let Some(l) = left.as_ident() {
                    if right.as_i64().is_some() || match_const_ref(right, consts_name).is_some() {
                        Some(l.to_string())
                    } else {
                        None
                    }
                } else if let Some(r) = right.as_ident() {
                    if left.as_i64().is_some() || match_const_ref(left, consts_name).is_some() {
                        Some(r.to_string())
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        }) else {
            continue;
        };

        let tree = build_bst(std::slice::from_ref(top_if), &state_var, consts_name);
        let Some((lo, hi)) = solve_bst_bounds(&tree, solved) else {
            continue;
        };

        let mut leaves: Vec<(i64, &[Stmt])> = Vec::new();
        collect_bst_leaves(
            std::slice::from_ref(top_if),
            &state_var,
            consts_name,
            lo,
            hi,
            &mut leaves,
        );
        let leaf_map: HashMap<i64, &[Stmt]> = leaves.iter().copied().collect();

        // Collect 4-byte varint finish leaves: `(buf_var, pos_var) -> sid`
        let mut varint4_finish: HashMap<(String, String), i64> = HashMap::new();
        // Collect `ForPrep` transitions: `target_step_sid -> step_slot_1based`
        let mut for_prep_step_slot: HashMap<i64, i64> = HashMap::new();

        for &(sid, lstmts) in &leaves {
            let has_2m = lstmts.iter().any(|s| contains_num_in_stmt(s, 2097152.0));
            let has_16k = lstmts.iter().any(|s| contains_num_in_stmt(s, 16384.0));
            let has_4mod = lstmts
                .iter()
                .any(|s| contains_num_in_stmt(s, 16843009.0) || contains_num_in_stmt(s, 4.0));

            // Track local `readu8(buf, pos + k)` vars in this leaf
            let mut r8_vars: HashSet<String> = HashSet::new();
            for s in lstmts {
                if let Stmt::Local { names, values } = s {
                    for (n, v) in names.iter().zip(values.iter()) {
                        if let Expr::Call { func, args } = v.strip_parens() {
                            if is_readu8(func) && args.len() == 2 {
                                r8_vars.insert(n.clone());
                                if has_2m {
                                    if let (Some(bv), Some((pv, Some(3), None))) = (
                                        args[0].as_ident(),
                                        extract_var_plus_const_or_ref(&args[1], consts_name),
                                    ) {
                                        varint4_finish.insert((bv.to_string(), pv.to_string()), sid);
                                    }
                                }
                            }
                        }
                    }
                    // Rule A: 4-byte-stride loop prep `local K, H = r - 1, consts[c] + 0` -> `4`
                    if has_4mod && values.len() == 2 {
                        if let (
                            Expr::BinOp { op: BinOp::Sub, right: r0, .. },
                            Expr::BinOp { op: BinOp::Add, left: l1, right: r1 },
                        ) = (values[0].strip_parens(), values[1].strip_parens())
                        {
                            if r0.as_i64() == Some(1) && r1.as_i64() == Some(0) {
                                if let Some(cid) = match_const_ref(l1, consts_name) {
                                    solved.insert(cid, 4.0);
                                }
                            }
                        }
                    }
                } else if let Stmt::Assign { targets, values } = s {
                    for (t, v) in targets.iter().zip(values.iter()) {
                        if let Expr::Call { func, args } = v.strip_parens() {
                            if is_readu8(func) && args.len() == 2 {
                                if let Some(tn) = t.as_ident() {
                                    r8_vars.insert(tn.to_string());
                                }
                                if has_2m {
                                    if let (Some(bv), Some((pv, Some(3), None))) = (
                                        args[0].as_ident(),
                                        extract_var_plus_const_or_ref(&args[1], consts_name),
                                    ) {
                                        varint4_finish.insert((bv.to_string(), pv.to_string()), sid);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Rule D: `% consts[c]` in 4-byte varint -> `128`, `r8_var < consts[c]` -> `128`,
            //         and `g[consts[c]], g[2]` (KS state tuple) / `m:SG(g[2][_], g[consts[c]], ...)` (YG) -> `1`!
            for s in lstmts {
                if let Stmt::Assign { values, .. } = s {
                    for wi in 0..values.len().saturating_sub(1) {
                        if let (
                            Expr::Index { base: b0, key: k0 },
                            Expr::Index { base: b1, key: k1 },
                        ) = (values[wi].strip_parens(), values[wi + 1].strip_parens())
                        {
                            if b0.as_ident().is_some()
                                && b0.as_ident() == b1.as_ident()
                                && k1.as_i64() == Some(2)
                            {
                                if let Some(cid) = match_const_ref(k0, consts_name) {
                                    solved.insert(cid, 1.0);
                                }
                            }
                        }
                    }
                }
                scan_exprs_in_stmt_shallow(s, &mut |e| match e {
                    Expr::MethodCall { base, args, .. }
                        if base.as_ident() == Some(rt_var) && args.len() >= 2 =>
                    {
                        // `m:SG(g[2][_], g[consts[3]], ...)` -> `1`
                        if let (
                            Expr::Index { base: a0b, .. },
                            Expr::Index { base: a1b, key: a1k },
                        ) = (args[0].strip_parens(), args[1].strip_parens())
                        {
                            if let Expr::Index { base: g0, key: g0k } = a0b.strip_parens() {
                                if g0.as_ident().is_some()
                                    && g0.as_ident() == a1b.as_ident()
                                    && g0k.as_i64() == Some(2)
                                {
                                    if let Some(cid) = match_const_ref(a1k, consts_name) {
                                        solved.insert(cid, 1.0);
                                    }
                                }
                            }
                        }
                    }
                    Expr::BinOp {
                        op: BinOp::Mod,
                        right,
                        ..
                    } if has_2m || has_16k => {
                        if let Some(cid) = match_const_ref(right, consts_name) {
                            solved.insert(cid, 128.0);
                        }
                    }
                    Expr::BinOp {
                        op: BinOp::Lt | BinOp::Ge,
                        left,
                        right,
                    } => {
                        if left.as_ident().is_some_and(|id| r8_vars.contains(id)) {
                            if let Some(cid) = match_const_ref(right, consts_name) {
                                solved.insert(cid, 128.0);
                            }
                        } else if right.as_ident().is_some_and(|id| r8_vars.contains(id)) {
                            if let Some(cid) = match_const_ref(left, consts_name) {
                                solved.insert(cid, 128.0);
                            }
                        }
                    }
                    _ => {}
                });
            }

            // Rule B (collect): `local g, y = W - 1, 1 + 0; local _ = {nil, k - y, y, p, g + 0}; G, p = S, _;`
            let mut step_vars: HashSet<String> = HashSet::new();
            let mut table_step_slot: HashMap<String, i64> = HashMap::new();
            for s in lstmts {
                if let Stmt::Local { names, values } = s {
                    for (n, v) in names.iter().zip(values.iter()) {
                        if let Expr::BinOp {
                            op: BinOp::Add,
                            left,
                            right,
                        } = v.strip_parens()
                        {
                            if right.as_i64() == Some(0)
                                && matches!(left.as_i64(), Some(1 | 4))
                            {
                                step_vars.insert(n.clone());
                            }
                        }
                        if let Expr::Table(tfs) = v.strip_parens() {
                            if tfs.len() == 5 {
                                for (ti, tf) in tfs.iter().enumerate() {
                                    if let TableField::ArrayVal(ae) = tf {
                                        if ae.as_ident().is_some_and(|id| step_vars.contains(id)) {
                                            table_step_slot.insert(n.clone(), (ti + 1) as i64);
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if let Stmt::Assign { targets, values } = s {
                    if targets.first().and_then(|t| t.as_ident()) == Some(state_var.as_str()) {
                        if let Some(target_sid) = values.first().and_then(|v| v.as_i64()) {
                            for v in values.iter().skip(1) {
                                if let Some(id) = v.as_ident() {
                                    if let Some(&slot) = table_step_slot.get(id) {
                                        for_prep_step_slot.insert(target_sid, slot);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Apply Rule B (`ForStep` missing step slot) and Rule C (3rd-byte varint -> 4-byte finish)
        for (&target_sid, &step_slot) in &for_prep_step_slot {
            if let Some(&lstmts) = leaf_map.get(&target_sid) {
                if let Some(Stmt::Local { values, .. }) = lstmts.first() {
                    if values.len() == 3 {
                        if let Expr::Index { key, .. } = values[1].strip_parens() {
                            if let Some(cid) = match_const_ref(key, consts_name) {
                                solved.insert(cid, step_slot as f64);
                            }
                        }
                    }
                }
            }
        }

        for &(_, lstmts) in &leaves {
            let mut r8_byte2: Option<(String, String, String)> = None; // (var, buf, pos)
            for s in lstmts {
                if let Stmt::Local { names, values } = s {
                    if names.len() == 1 && values.len() == 1 {
                        if let Expr::Call { func, args } = values[0].strip_parens() {
                            if is_readu8(func) && args.len() == 2 {
                                if let (Some(bv), Some((pv, Some(2), None))) = (
                                    args[0].as_ident(),
                                    extract_var_plus_const_or_ref(&args[1], consts_name),
                                ) {
                                    r8_byte2 =
                                        Some((names[0].clone(), bv.to_string(), pv.to_string()));
                                }
                            }
                        }
                    }
                } else if let Stmt::Assign { targets, values } = s {
                    if let Some((ref rv, ref bv, ref pv)) = r8_byte2 {
                        if targets.first().and_then(|t| t.as_ident()) == Some(state_var.as_str()) {
                            if let Some(v0) = values.first() {
                                if let Expr::BinOp {
                                    op: BinOp::Or,
                                    left,
                                    right,
                                } = v0.strip_parens()
                                {
                                    if let Expr::BinOp {
                                        op: BinOp::And,
                                        left: cond_e,
                                        ..
                                    } = left.strip_parens()
                                    {
                                        let is_lt_128 = matches!(
                                            cond_e.strip_parens(),
                                            Expr::BinOp { op: BinOp::Lt, left: cl, right: cr }
                                                if cl.as_ident() == Some(rv.as_str()) && cr.as_i64() == Some(128)
                                        );
                                        if is_lt_128 {
                                            if let Some(cid) = match_const_ref(right, consts_name) {
                                                if let Some(&fin_sid) =
                                                    varint4_finish.get(&(bv.clone(), pv.clone()))
                                                {
                                                    solved.insert(cid, fin_sid as f64);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Also solve upval-cell accesses (`v[consts[k]][v[5]]` -> `6`, `v[6][v[consts[k]]]` -> `5`)
        // and 2-state exit transitions (`if m <= 0 then return else ..., m = ..., consts[k] end` -> `0`)
        // in bootstrap CFF natives (e.g. `[13897]`, `[3857]`, `[14216]`, `[12103]`).
        let mut exit_sids: Vec<i64> = Vec::new();
        for &(sid, lstmts) in &leaves {
            if lstmts.len() == 1 && matches!(lstmts[0], Stmt::Return(_)) {
                exit_sids.push(sid);
            }
            for s in lstmts {
                scan_exprs_in_stmt_shallow(s, &mut |e| {
                    if let Expr::Index { base, key } = e {
                        if let (
                            Expr::Index { base: b1, key: k1 },
                            Expr::Index { base: b2, key: k2 },
                        ) = (base.strip_parens(), key.strip_parens())
                        {
                            if b1.as_ident().is_some() && b1.as_ident() == b2.as_ident() {
                                if k2.as_i64() == Some(5) {
                                    if let Some(cid) = match_const_ref(k1, consts_name) {
                                        solved.insert(cid, 6.0);
                                    }
                                } else if k1.as_i64() == Some(6) {
                                    if let Some(cid) = match_const_ref(k2, consts_name) {
                                        solved.insert(cid, 5.0);
                                    }
                                }
                            }
                        }
                    }
                });
            }
        }
        if exit_sids.len() == 1 && leaves.len() == 2 {
            let exit_sid = exit_sids[0];
            for &(sid, lstmts) in &leaves {
                if sid == exit_sid {
                    continue;
                }
                if let Some(Stmt::Assign { targets, values }) = lstmts.last() {
                    for (t, v) in targets.iter().zip(values.iter()) {
                        if t.as_ident() == Some(state_var.as_str()) {
                            if let Some(cid) = match_const_ref(v, consts_name) {
                                solved.insert(cid, exit_sid as f64);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Pass 3b-ii: Outer CFF Dispatcher Thresholds & State-Transition Graph Solver
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetSlot {
    Known(i64),
    ConstRef(i64),
}

#[derive(Debug, Clone)]
struct ForLayout {
    nil_idx: Option<i64>,
    step_idx: Option<i64>,
    idx_idx: Option<i64>,
    limit_idx: Option<i64>,
    prev_idx: Option<i64>,
}

#[derive(Debug, Clone)]
enum CffStateKind {
    VarintByte {
        depth: u8, // 0, 1, 2, or 255 = unknown offset `consts[c] + pos`
        offset_cid: Option<i64>,
        pos_disp_var: Option<String>,
        lt_target: TargetSlot,
        ge_target: TargetSlot,
    },
    VarintFinish {
        bytes: u8, // 1, 2, 3, 4
        pos_disp_var: Option<String>,
        target: TargetSlot,
    },
    ForPrep {
        tuple_disp_var: Option<String>,
        layout: ForLayout,
        target: TargetSlot,
    },
    ForStep {
        tuple_disp_var: Option<String>,
        idx_slot: Option<i64>,
        step_slot: Option<i64>,
        limit_slot: Option<i64>,
        missing_step_cid: Option<i64>,
        body_target: TargetSlot,
        exit_target: TargetSlot,
    },
    ForPop {
        #[allow(dead_code)]
        tuple_disp_var: Option<String>,
        missing_prev_cid: Option<i64>,
        target: TargetSlot,
    },
    CacheCheck {
        hit_target: TargetSlot,
        miss_target: TargetSlot,
    },
    CondBranch {
        t1: TargetSlot,
        t2: TargetSlot,
    },
    SingleReturn {
        target: TargetSlot,
    },
    Exit,
}

#[derive(Debug, Clone)]
struct CffStateNode {
    #[allow(dead_code)]
    id: i64,
    kind: CffStateKind,
    /// If the state is `local O = m[10](G, consts[c])` (constant 0 offset read at start of buffer)
    const_offset_cid: Option<i64>,
    /// If the state returns `consts[c], state, ...` (status code `1` in `u` helper of `vG`)
    status_code_cid: Option<i64>,
}

fn solve_cff_dispatchers_and_graphs(
    fields: &[TableField],
    str_func_indices: &HashMap<String, usize>,
    deser_names: &HashSet<String>,
    consts_name: &str,
    known_builtins: &HashMap<BuiltinId, Vec<i64>>,
    solved: &mut HashMap<i64, f64>,
) {
    // Compute `(lo, hi)` state range for every CFF helper method first.
    let mut helper_ranges: HashMap<String, (String, i64, i64)> = HashMap::new();
    for name in deser_names {
        let Some(&idx) = str_func_indices.get(name) else {
            continue;
        };
        let Some(fb) = field_func_body(&fields[idx]) else {
            continue;
        };
        if let Some(info) = solve_cff_helper_thresholds(fb, consts_name, solved) {
            helper_ranges.insert(name.clone(), info);
        }
    }

    // Identify every CFF dispatcher method: contains `while <cond_var> do if <state_var> <= ... m:HELPER(...)`!
    for name in deser_names {
        let Some(&idx) = str_func_indices.get(name) else {
            continue;
        };
        let Some(fb) = field_func_body(&fields[idx]) else {
            continue;
        };
        let rt_var = fb.params.first().map(|s| s.as_str()).unwrap_or("");
        if rt_var.is_empty() {
            continue;
        }
        // Find `while <flag> do <if_tree> end`
        let Some((state_var, while_body)) = find_cff_dispatcher_while(&fb.body, consts_name) else {
            continue;
        };

        // 1. Solve outer dispatcher `if state <= consts[c]` thresholds from `helper_ranges`!
        let mut helper_calls: Vec<(String, Vec<String>, Vec<String>, bool)> = Vec::new();
        solve_outer_disp_thresholds_and_collect_calls(
            while_body,
            &state_var,
            rt_var,
            consts_name,
            &helper_ranges,
            solved,
            &mut helper_calls,
        );

        if helper_calls.len() < 4 {
            continue;
        }

        // Also find the init state from the first `m:INIT()` call before `while`!
        let mut init_state: Option<i64> = None;
        for s in &fb.body {
            if matches!(s, Stmt::While { .. }) {
                break;
            }
            if let Stmt::Local { values, .. } = s {
                if let Some(Expr::MethodCall { base, method, .. }) =
                    values.first().map(|e| e.strip_parens())
                {
                    if base.as_ident() == Some(rt_var) {
                        if let Some(&iidx) = str_func_indices.get(method) {
                            if let Some(ifb) = field_func_body(&fields[iidx]) {
                                if let Some(Stmt::Return(rvs)) = ifb.body.last() {
                                    if rvs.len() >= 2 {
                                        if let Some(st) = rvs[1].as_i64() {
                                            init_state = Some(st);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Decompose EVERY helper called by this dispatcher into per-state `CffStateNode`s!
        let mut states: HashMap<i64, CffStateNode> = HashMap::new();
        let mut max_state: i64 = 0;

        for (hname, call_args, call_lhs, has_status_prefix) in &helper_calls {
            let Some(&hidx) = str_func_indices.get(hname) else {
                continue;
            };
            let Some(hfb) = field_func_body(&fields[hidx]) else {
                continue;
            };
            // Determine helper's `[lo, hi]` range (either directly or from outer dispatcher context).
            let Some((h_svar, lo, hi)) = helper_ranges.get(hname).cloned() else {
                continue;
            };
            max_state = max_state.max(hi);
            // Map helper parameter names -> dispatcher variable names!
            // Note: duplicate param names in Lua: LAST occurrence wins.
            let mut param_to_disp: HashMap<String, String> = HashMap::new();
            for (pi, pname) in hfb.params.iter().skip(1).enumerate() {
                if let Some(dvar) = call_args.get(pi) {
                    param_to_disp.insert(pname.clone(), dvar.clone());
                }
            }

            let Some(top_if) = hfb.body.iter().find(|s| matches!(s, Stmt::If { .. })) else {
                continue;
            };
            let mut leaves: Vec<(i64, &[Stmt])> = Vec::new();
            collect_bst_leaves(
                std::slice::from_ref(top_if),
                &h_svar,
                consts_name,
                lo,
                hi,
                &mut leaves,
            );
            let h_rt = hfb.params.first().map(|s| s.as_str()).unwrap_or("");
            for (sid, lstmts) in leaves {
                let node = classify_cff_state(
                    sid,
                    lstmts,
                    h_rt,
                    consts_name,
                    known_builtins,
                    &param_to_disp,
                    call_lhs,
                    *has_status_prefix,
                );
                if let Some(cid) = node.const_offset_cid {
                    // `m[10](G, consts[123])` reading byte 0 of buffer at constant index `0`!
                    solved.insert(cid, 0.0);
                }
                if let Some(cid) = node.status_code_cid {
                    // `return consts[68], 220, ...` where sibling returns `return 1, 214, ...` -> `1`!
                    solved.insert(cid, 1.0);
                }
                states.insert(sid, node);
            }
        }

        // 3. Solve missing state-transition targets & ForStep/ForPop tuple slots via graph invariants!
        solve_cff_graph_targets(&mut states, max_state, init_state, solved);
    }
}

fn find_cff_dispatcher_while<'a>(
    stmts: &'a [Stmt],
    consts_name: &str,
) -> Option<(String, &'a [Stmt])> {
    for s in stmts {
        if let Stmt::While { cond, body } = s {
            if cond.as_ident().is_some() && body.len() == 1 {
                if let Stmt::If { cond: ic, .. } = &body[0] {
                    if let Expr::BinOp {
                        op: BinOp::Le | BinOp::Lt,
                        left,
                        right,
                    } = ic.strip_parens()
                    {
                        if let Some(sv) = left.as_ident() {
                            if right.as_i64().is_some()
                                || match_const_ref(right, consts_name).is_some()
                            {
                                return Some((sv.to_string(), body.as_slice()));
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

/// Walk the outer CFF dispatcher `if/elseif/else` tree, solving any `state <= consts[c]` from the
/// exact max state of the called helper(s) in its `then_body`, and collecting all helper calls!
fn solve_outer_disp_thresholds_and_collect_calls(
    stmts: &[Stmt],
    state_var: &str,
    rt_var: &str,
    consts_name: &str,
    helper_ranges: &HashMap<String, (String, i64, i64)>,
    solved: &mut HashMap<i64, f64>,
    calls_out: &mut Vec<(String, Vec<String>, Vec<String>, bool)>,
) -> Option<(i64, i64)> {
    if stmts.len() == 1 {
        if let Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        } = &stmts[0]
        {
            if let Some((op, bound)) = parse_bst_cmp(cond, state_var, consts_name) {
                let then_rng = solve_outer_disp_thresholds_and_collect_calls(
                    then_body,
                    state_var,
                    rt_var,
                    consts_name,
                    helper_ranges,
                    solved,
                    calls_out,
                );
                if matches!(op, BstOp::Le) {
                    if let (BstBound::ConstRef(cid), Some((_, thi))) = (bound, then_rng) {
                        solved.insert(cid, thi as f64);
                    }
                }
                let mut cur_lo = then_rng.map(|r| r.0);
                let mut cur_hi = then_rng.map(|r| r.1);

                for (ec, eb) in elseifs {
                    let erng = solve_outer_disp_thresholds_and_collect_calls(
                        eb,
                        state_var,
                        rt_var,
                        consts_name,
                        helper_ranges,
                        solved,
                        calls_out,
                    );
                    if let Some((BstOp::Le, BstBound::ConstRef(cid))) =
                        parse_bst_cmp(ec, state_var, consts_name)
                    {
                        if let Some((_, ehi)) = erng {
                            solved.insert(cid, ehi as f64);
                        }
                    }
                    if let Some((lo, hi)) = erng {
                        cur_lo = Some(cur_lo.map_or(lo, |x| x.min(lo)));
                        cur_hi = Some(cur_hi.map_or(hi, |x| x.max(hi)));
                    }
                }
                if let Some(eb) = else_body {
                    let erng = solve_outer_disp_thresholds_and_collect_calls(
                        eb,
                        state_var,
                        rt_var,
                        consts_name,
                        helper_ranges,
                        solved,
                        calls_out,
                    );
                    if let Some((lo, hi)) = erng {
                        cur_lo = Some(cur_lo.map_or(lo, |x| x.min(lo)));
                        cur_hi = Some(cur_hi.map_or(hi, |x| x.max(hi)));
                    }
                }
                return match (cur_lo, cur_hi) {
                    (Some(l), Some(h)) => Some((l, h)),
                    _ => None,
                };
            }
        }
    }

    // Leaf of outer dispatcher: `lhs... = m:HELPER(args...)` (possibly followed by `if T == 1/2 then lhs2 = rhs2 end`)
    let mut range: Option<(i64, i64)> = None;
    if let Some(Stmt::Assign { targets, values }) = stmts.first() {
        if values.len() == 1 {
            if let Expr::MethodCall { base, method, args } = values[0].strip_parens() {
                if base.as_ident() == Some(rt_var) {
                    let arg_names: Vec<String> = args
                        .iter()
                        .map(|a| a.as_ident().unwrap_or("").to_string())
                        .collect();
                    let mut lhs_names: Vec<String> = targets
                        .iter()
                        .map(|t| t.as_ident().unwrap_or("").to_string())
                        .collect();
                    let mut has_status_prefix = false;
                    // Check for status-code unpack:
                    //   `T, h, O, ... = m:sG(...); if T == 2 then b, C, Y, ... = h, O, ... elseif T == 1 then return ... end`
                    if let Some(Stmt::If {
                        then_body, elseifs, ..
                    }) = stmts.get(1)
                    {
                        for branch in std::iter::once(then_body)
                            .chain(elseifs.iter().map(|(_, b)| b))
                        {
                            if let Some(Stmt::Assign { targets: t2, .. }) = branch.first() {
                                if t2.first().and_then(|e| e.as_ident()) == Some(state_var) {
                                    lhs_names = t2
                                        .iter()
                                        .map(|t| t.as_ident().unwrap_or("").to_string())
                                        .collect();
                                    has_status_prefix = true;
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(&(_, lo, hi)) = helper_ranges.get(method) {
                        range = Some((lo, hi));
                    }
                    calls_out.push((method.clone(), arg_names, lhs_names, has_status_prefix));
                }
            }
        }
    }
    range
}

fn collect_bst_leaves<'a>(
    stmts: &'a [Stmt],
    var: &str,
    consts_name: &str,
    lo: i64,
    hi: i64,
    out: &mut Vec<(i64, &'a [Stmt])>,
) {
    if lo == hi {
        out.push((lo, stmts));
        return;
    }
    let mut inner = stmts;
    while inner.len() == 1 {
        if let Stmt::Do(b) = &inner[0] {
            inner = b.as_slice();
        } else {
            break;
        }
    }
    let if_stmt = if inner.len() == 1 {
        match &inner[0] {
            Stmt::If { cond, .. } if parse_bst_cmp(cond, var, consts_name).is_some() => Some(&inner[0]),
            _ => None,
        }
    } else {
        let pos: Vec<usize> = inner
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                Stmt::If { cond, .. } if parse_bst_cmp(cond, var, consts_name).is_some() => Some(i),
                _ => None,
            })
            .collect();
        if pos.len() == 1
            && !stmts_shadow_var(&inner[..pos[0]], var)
            && inner[..pos[0]]
                .iter()
                .all(|s| matches!(s, Stmt::Local { .. } | Stmt::Assign { .. }))
            && inner[pos[0] + 1..]
                .iter()
                .all(|s| matches!(s, Stmt::Assign { .. }))
        {
            Some(&inner[pos[0]])
        } else {
            None
        }
    };
    let Some(Stmt::If {
        cond,
        then_body,
        elseifs,
        else_body,
    }) = if_stmt
    else {
        return;
    };
    collect_bst_chain_leaves(
        cond,
        then_body,
        elseifs,
        else_body.as_deref(),
        var,
        consts_name,
        lo,
        hi,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
fn collect_bst_chain_leaves<'a>(
    cond: &Expr,
    then_body: &'a [Stmt],
    elseifs: &'a [(Expr, Vec<Stmt>)],
    else_body: Option<&'a [Stmt]>,
    var: &str,
    consts_name: &str,
    lo: i64,
    hi: i64,
    out: &mut Vec<(i64, &'a [Stmt])>,
) {
    let Some((op, _)) = parse_bst_cmp(cond, var, consts_name) else {
        return;
    };
    let t_tree = build_bst(then_body, var, consts_name);
    let lt = t_tree.leaf_count();
    let e_tree = if let Some(((ec, eb), rest)) = elseifs.split_first() {
        build_bst_from_chain(ec, eb, rest, else_body, var, consts_name)
    } else if let Some(eb) = else_body {
        build_bst(eb, var, consts_name)
    } else {
        BstTree::Leaf
    };
    let le = e_tree.leaf_count();
    if lt + le != hi - lo + 1 {
        return;
    }
    let (t_lo, t_hi, e_lo, e_hi) = match op {
        BstOp::Lt | BstOp::Le => (lo, lo + lt - 1, lo + lt, hi),
        BstOp::Ge | BstOp::Gt => (lo + le, hi, lo, lo + le - 1),
        BstOp::Eq if hi == lo + 1 && lt == 1 && le == 1 => (hi, hi, lo, lo),
        BstOp::Ne if hi == lo + 1 && lt == 1 && le == 1 => (lo, lo, hi, hi),
        _ => return,
    };
    collect_bst_leaves(then_body, var, consts_name, t_lo, t_hi, out);
    if let Some(((ec, eb), rest)) = elseifs.split_first() {
        collect_bst_chain_leaves(ec, eb, rest, else_body, var, consts_name, e_lo, e_hi, out);
    } else if let Some(eb) = else_body {
        collect_bst_leaves(eb, var, consts_name, e_lo, e_hi, out);
    } else {
        out.push((e_lo, &[]));
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_cff_state(
    sid: i64,
    stmts: &[Stmt],
    rt_var: &str,
    consts_name: &str,
    known_builtins: &HashMap<BuiltinId, Vec<i64>>,
    param_to_disp: &HashMap<String, String>,
    call_lhs: &[String],
    has_status_prefix: bool,
) -> CffStateNode {
    let is_readu8 = |e: &Expr| -> bool {
        if let Expr::Index { base, key } = e.strip_parens() {
            if base.as_ident() == Some(rt_var) {
                if let Some(n) = key.as_i64() {
                    return known_builtins
                        .get(&BuiltinId::BufferReadu8)
                        .is_some_and(|vs| vs.contains(&n));
                }
            }
        }
        false
    };
    let map_disp = |v: &str| -> Option<String> { param_to_disp.get(v).cloned() };

    let mut const_offset_cid: Option<i64> = None;
    let mut status_code_cid: Option<i64> = None;

    // Extract return expression(s) (accounting for status prefix `return 1/2, STATE, ...`)
    let parse_target = |e: &Expr| -> Option<TargetSlot> {
        if let Some(n) = e.as_i64() {
            Some(TargetSlot::Known(n))
        } else {
            match_const_ref(e, consts_name).map(TargetSlot::ConstRef)
        }
    };
    let ret_state_idx = if has_status_prefix { 1 } else { 0 };

    // Check `return 2;` (exit) or `return consts[68], 220, ...` (status prefix const!)
    if let Some(Stmt::Return(rvs)) = stmts.last() {
        if has_status_prefix {
            if rvs.len() == 1 {
                return CffStateNode {
                    id: sid,
                    kind: CffStateKind::Exit,
                    const_offset_cid: None,
                    status_code_cid: None,
                };
            }
            if let Some(cid) = match_const_ref(&rvs[0], consts_name) {
                status_code_cid = Some(cid);
            }
        }
    }

    // 1. Check `ForStep`: `local a,b,c = T[i],T[j],T[k]; local sum,neg = a+b, b<=0; ...; if cond then return B else return E end`
    if let Some(Stmt::Local { names, values }) = stmts.first() {
        if names.len() == 3 && values.len() == 3 {
            if let (
                Expr::Index { base: b0, key: k0 },
                Expr::Index { base: b1, key: k1 },
                Expr::Index { base: b2, key: k2 },
            ) = (
                values[0].strip_parens(),
                values[1].strip_parens(),
                values[2].strip_parens(),
            ) {
                if b0.as_ident().is_some()
                    && b0.as_ident() == b1.as_ident()
                    && b0.as_ident() == b2.as_ident()
                {
                    if let Some(Stmt::If {
                        then_body,
                        else_body: Some(eb),
                        ..
                    }) = stmts.last()
                    {
                        let bt = then_body.first().and_then(|s| match s {
                            Stmt::Return(rvs) => rvs.get(ret_state_idx).and_then(parse_target),
                            _ => None,
                        });
                        let et = eb.first().and_then(|s| match s {
                            Stmt::Return(rvs) => rvs.get(ret_state_idx).and_then(parse_target),
                            _ => None,
                        });
                        if let (Some(body_target), Some(exit_target)) = (bt, et) {
                            let tdisp = b0.as_ident().and_then(map_disp);
                            return CffStateNode {
                                id: sid,
                                kind: CffStateKind::ForStep {
                                    tuple_disp_var: tdisp,
                                    idx_slot: k0.as_i64(),
                                    step_slot: k1.as_i64(),
                                    limit_slot: k2.as_i64(),
                                    missing_step_cid: match_const_ref(k1, consts_name),
                                    body_target,
                                    exit_target,
                                },
                                const_offset_cid,
                                status_code_cid,
                            };
                        }
                    }
                }
            }
        }
    }

    // 2. Check `ForPop`: `local m = G[consts[46]]; ...; return STATE, m, ...`
    if let Some(Stmt::Local { names, values }) = stmts.first() {
        if names.len() == 1 && values.len() == 1 {
            if let Expr::Index { base, key } = values[0].strip_parens() {
                if let Some(cid) = match_const_ref(key, consts_name) {
                    if let Some(Stmt::Return(rvs)) = stmts.last() {
                        if let Some(target) = rvs.get(ret_state_idx).and_then(parse_target) {
                            let tdisp = base.as_ident().and_then(map_disp);
                            return CffStateNode {
                                id: sid,
                                kind: CffStateKind::ForPop {
                                    tuple_disp_var: tdisp,
                                    missing_prev_cid: Some(cid),
                                    target,
                                },
                                const_offset_cid,
                                status_code_cid,
                            };
                        }
                    }
                }
            }
        }
    }

    // 3. Check `ForPrep`: `return STATE, { e1, e2, e3, e4, e5 }, ...`
    if let Some(Stmt::Return(rvs)) = stmts.last() {
        if let Some(target) = rvs.get(ret_state_idx).and_then(parse_target) {
            for (ridx, rv) in rvs.iter().enumerate() {
                if let Expr::Table(fs) = rv.strip_parens() {
                    if fs.len() == 5 {
                        let layout = analyze_for_prep_tuple(stmts, fs, param_to_disp);
                        let lhs_idx = if has_status_prefix {
                            ridx.saturating_sub(1)
                        } else {
                            ridx
                        };
                        let tuple_disp_var = call_lhs.get(lhs_idx).cloned();
                        return CffStateNode {
                            id: sid,
                            kind: CffStateKind::ForPrep {
                                tuple_disp_var,
                                layout,
                                target,
                            },
                            const_offset_cid,
                            status_code_cid,
                        };
                    }
                }
            }
        }
    }

    // 4. Check `VarintByte`: reads `local b = m[readu8](buf, pos [+ 1 | + 2 | + consts[c]])`
    //    and branches on `b < 128` / `128 <= b` / `b >= 128` / `128 > b`!
    let mut read_info: Option<(String, Option<String>, u8, Option<i64>)> = None;
    for s in stmts {
        if let Stmt::Local { names, values } = s {
            for (vi, v) in values.iter().enumerate() {
                if let Expr::Call { func, args } = v.strip_parens() {
                    if args.len() == 2 && is_readu8(func) {
                        if let Some(bvar) = names.get(vi) {
                            let (pvar, depth, off_cid) = if let Some(pv) = args[1].as_ident() {
                                (map_disp(pv), 0u8, None)
                            } else if let Some((pv, off_opt, cid_opt)) =
                                extract_var_plus_const_or_ref(&args[1], consts_name)
                            {
                                let d = match off_opt {
                                    Some(1) => 1,
                                    Some(2) => 2,
                                    Some(3) => 3,
                                    _ => 255,
                                };
                                (map_disp(pv), d, cid_opt)
                            } else if let Some(cid) = match_const_ref(&args[1], consts_name) {
                                const_offset_cid = Some(cid);
                                (None, 0u8, None)
                            } else {
                                (None, 0u8, None)
                            };
                            if depth != 3 {
                                read_info = Some((bvar.clone(), pvar, depth, off_cid));
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some((bvar, pos_disp_var, depth, offset_cid)) = read_info {
        if let Some((lt_target, ge_target)) =
            extract_128_branch(stmts.last().unwrap(), &bvar, ret_state_idx, consts_name)
        {
            return CffStateNode {
                id: sid,
                kind: CffStateKind::VarintByte {
                    depth,
                    offset_cid,
                    pos_disp_var,
                    lt_target,
                    ge_target,
                },
                const_offset_cid,
                status_code_cid,
            };
        }
    }

    // 5. Check `VarintFinish{1,2,3,4}`:
    if let Some(Stmt::Return(rvs)) = stmts.last() {
        if let Some(target) = rvs.get(ret_state_idx).and_then(parse_target) {
            let mut has_128 = false;
            let mut has_16384 = false;
            let mut has_2097152 = false;
            for s in stmts {
                scan_exprs_in_stmt_shallow(s, &mut |e| match e {
                    Expr::Num(n) => {
                        if *n == 16384.0 {
                            has_16384 = true;
                        } else if *n == 2097152.0 {
                            has_2097152 = true;
                        }
                    }
                    Expr::BinOp {
                        op: BinOp::Mul,
                        left,
                        right,
                    } if left.as_i64() == Some(128) || right.as_i64() == Some(128) => {
                        has_128 = true;
                    }
                    _ => {}
                });
            }
            let mut adv_pos: Option<(String, i64)> = None;
            for rv in rvs {
                if let Some((pv, Some(k), _)) = extract_var_plus_const_or_ref(rv, consts_name) {
                    if (1..=4).contains(&k) {
                        adv_pos = Some((map_disp(pv).unwrap_or_else(|| pv.to_string()), k));
                        break;
                    }
                }
            }
            let bytes = if has_2097152 {
                4
            } else if has_16384 {
                3
            } else if has_128 {
                2
            } else if stmts.len() == 1 && adv_pos.as_ref().is_some_and(|(_, k)| *k == 1) {
                1
            } else {
                0
            };
            if bytes >= 1 {
                return CffStateNode {
                    id: sid,
                    kind: CffStateKind::VarintFinish {
                        bytes,
                        pos_disp_var: adv_pos.map(|(p, _)| p),
                        target,
                    },
                    const_offset_cid,
                    status_code_cid,
                };
            }
            // Check single-return 1-byte finish `return STATE, g, _, 1` (constant pos=1 from byte 0)
            if stmts.len() == 1 && rvs.iter().any(|r| r.as_i64() == Some(1)) {
                return CffStateNode {
                    id: sid,
                    kind: CffStateKind::VarintFinish {
                        bytes: 1,
                        pos_disp_var: None,
                        target,
                    },
                    const_offset_cid,
                    status_code_cid,
                };
            }
        }
    }

    // 6. Check `CacheCheck` (`local W = g[M]; if W then return HIT else return MISS end`)
    if let Some(Stmt::If {
        cond,
        then_body,
        elseifs,
        else_body: Some(eb),
    }) = stmts.last()
    {
        if elseifs.is_empty() {
            let ht = then_body.first().and_then(|s| match s {
                Stmt::Return(rvs) => rvs.get(ret_state_idx).and_then(parse_target),
                _ => None,
            });
            let mt = eb.first().and_then(|s| match s {
                Stmt::Return(rvs) => rvs.get(ret_state_idx).and_then(parse_target),
                _ => None,
            });
            if let (Some(hit_target), Some(miss_target)) = (ht, mt) {
                if cond.as_ident().is_some() {
                    return CffStateNode {
                        id: sid,
                        kind: CffStateKind::CacheCheck {
                            hit_target,
                            miss_target,
                        },
                        const_offset_cid,
                        status_code_cid,
                    };
                }
                return CffStateNode {
                    id: sid,
                    kind: CffStateKind::CondBranch {
                        t1: hit_target,
                        t2: miss_target,
                    },
                    const_offset_cid,
                    status_code_cid,
                };
            }
        }
    }

    // 7. Generic `return cond and A or B, ...` or `return TARGET, ...`
    if let Some(Stmt::Return(rvs)) = stmts.last() {
        if let Some(se) = rvs.get(ret_state_idx) {
            if let Some(target) = parse_target(se) {
                return CffStateNode {
                    id: sid,
                    kind: CffStateKind::SingleReturn { target },
                    const_offset_cid,
                    status_code_cid,
                };
            }
            if let Some((t1, t2)) = extract_and_or_targets(se, consts_name) {
                return CffStateNode {
                    id: sid,
                    kind: CffStateKind::CondBranch { t1, t2 },
                    const_offset_cid,
                    status_code_cid,
                };
            }
        }
    }

    CffStateNode {
        id: sid,
        kind: CffStateKind::Exit,
        const_offset_cid,
        status_code_cid,
    }
}

fn analyze_for_prep_tuple(
    stmts: &[Stmt],
    fields: &[TableField],
    param_to_disp: &HashMap<String, String>,
) -> ForLayout {
    // Identify locals holding `step` (`1+0` or `4+0`), `idx` (`1-step` / `0-step` / `v-step`), `limit` (`x+0`).
    let mut step_vars: HashSet<String> = HashSet::new();
    let mut idx_vars: HashSet<String> = HashSet::new();
    for s in stmts {
        if let Stmt::Local { names, values } = s {
            for (n, v) in names.iter().zip(values.iter()) {
                match v.strip_parens() {
                    Expr::BinOp {
                        op: BinOp::Add,
                        left,
                        right,
                    } if (left.as_i64() == Some(1) || left.as_i64() == Some(4))
                        && right.as_i64() == Some(0) =>
                    {
                        step_vars.insert(n.clone());
                    }
                    Expr::BinOp {
                        op: BinOp::Sub,
                        right,
                        ..
                    } if right.as_ident().is_some_and(|r| step_vars.contains(r)) => {
                        idx_vars.insert(n.clone());
                    }
                    _ => {}
                }
            }
        }
    }

    let mut layout = ForLayout {
        nil_idx: None,
        step_idx: None,
        idx_idx: None,
        limit_idx: None,
        prev_idx: None,
    };
    for (pos, f) in fields.iter().enumerate() {
        let slot = (pos as i64) + 1;
        let TableField::ArrayVal(e) = f else {
            continue;
        };
        match e.strip_parens() {
            Expr::Nil => layout.nil_idx = Some(slot),
            Expr::BinOp {
                op: BinOp::Sub,
                right,
                ..
            } if right.as_ident().is_some_and(|r| step_vars.contains(r)) => {
                layout.idx_idx = Some(slot);
            }
            Expr::BinOp {
                op: BinOp::Add,
                right,
                ..
            } if right.as_i64() == Some(0) => {
                layout.limit_idx = Some(slot);
            }
            Expr::Ident(id) => {
                if step_vars.contains(id) {
                    layout.step_idx = Some(slot);
                } else if idx_vars.contains(id) {
                    layout.idx_idx = Some(slot);
                } else if param_to_disp.contains_key(id) {
                    layout.prev_idx = Some(slot);
                }
            }
            _ => {}
        }
    }
    layout
}

fn extract_and_or_targets(e: &Expr, consts_name: &str) -> Option<(TargetSlot, TargetSlot)> {
    let parse_t = |x: &Expr| -> Option<TargetSlot> {
        if let Some(n) = x.as_i64() {
            Some(TargetSlot::Known(n))
        } else {
            match_const_ref(x, consts_name).map(TargetSlot::ConstRef)
        }
    };
    if let Expr::BinOp {
        op: BinOp::Or,
        left,
        right,
    } = e.strip_parens()
    {
        if let Expr::BinOp {
            op: BinOp::And,
            right: a_val,
            ..
        } = left.strip_parens()
        {
            let t1 = parse_t(a_val)?;
            let t2 = parse_t(right)?;
            return Some((t1, t2));
        }
    }
    None
}

fn extract_128_branch(
    stmt: &Stmt,
    bvar: &str,
    ret_state_idx: usize,
    consts_name: &str,
) -> Option<(TargetSlot, TargetSlot)> {
    let parse_t = |x: &Expr| -> Option<TargetSlot> {
        if let Some(n) = x.as_i64() {
            Some(TargetSlot::Known(n))
        } else {
            match_const_ref(x, consts_name).map(TargetSlot::ConstRef)
        }
    };
    let cmp_is_lt128 = |c: &Expr| -> Option<bool> {
        let Expr::BinOp { op, left, right } = c.strip_parens() else {
            return None;
        };
        if left.as_ident() == Some(bvar) && right.as_i64() == Some(128) {
            return match op {
                BinOp::Lt => Some(true),
                BinOp::Ge => Some(false),
                _ => None,
            };
        }
        if right.as_ident() == Some(bvar) && left.as_i64() == Some(128) {
            return match op {
                BinOp::Gt => Some(true),
                BinOp::Le => Some(false),
                _ => None,
            };
        }
        None
    };

    match stmt {
        Stmt::Return(rvs) => {
            let se = rvs.get(ret_state_idx)?;
            let Expr::BinOp {
                op: BinOp::Or,
                left,
                right,
            } = se.strip_parens()
            else {
                return None;
            };
            let Expr::BinOp {
                op: BinOp::And,
                left: cond,
                right: t_val,
            } = left.strip_parens()
            else {
                return None;
            };
            let is_lt = cmp_is_lt128(cond)?;
            let tv = parse_t(t_val)?;
            let fv = parse_t(right)?;
            Some(if is_lt { (tv, fv) } else { (fv, tv) })
        }
        Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body: Some(eb),
        } if elseifs.is_empty() => {
            let is_lt = cmp_is_lt128(cond)?;
            let tv = then_body.first().and_then(|s| match s {
                Stmt::Return(rvs) => rvs.get(ret_state_idx).and_then(parse_t),
                _ => None,
            })?;
            let fv = eb.first().and_then(|s| match s {
                Stmt::Return(rvs) => rvs.get(ret_state_idx).and_then(parse_t),
                _ => None,
            })?;
            Some(if is_lt { (tv, fv) } else { (fv, tv) })
        }
        _ => None,
    }
}

fn solve_cff_graph_targets(
    states: &mut HashMap<i64, CffStateNode>,
    max_state: i64,
    init_state: Option<i64>,
    solved: &mut HashMap<i64, f64>,
) {
    let resolve_slot = |slot: TargetSlot, solved: &HashMap<i64, f64>| -> Option<i64> {
        match slot {
            TargetSlot::Known(n) => Some(n),
            TargetSlot::ConstRef(cid) => solved.get(&cid).map(|&v| v as i64),
        }
    };

    for _iter in 0..10 {
        let before = solved.len();

        // Compute current in-degrees from all known outgoing edges + init_state
        let mut in_deg: HashMap<i64, usize> = HashMap::new();
        if let Some(init) = init_state {
            *in_deg.entry(init).or_insert(0) += 1;
        }
        for node in states.values() {
            for t in state_targets(&node.kind) {
                if let Some(dst) = resolve_slot(t, solved) {
                    *in_deg.entry(dst).or_insert(0) += 1;
                }
            }
        }
        let unreferenced: HashSet<i64> = (0..=max_state)
            .filter(|s| states.contains_key(s) && in_deg.get(s).copied().unwrap_or(0) == 0)
            .collect();

        // Build `varint_cont[state]`: the known final continuation state `K` reached by a
        // VarintByte/VarintFinish node (propagated bottom-up!).
        let mut varint_cont: HashMap<i64, i64> = HashMap::new();
        for _ in 0..5 {
            for (&sid, node) in states.iter() {
                match &node.kind {
                    CffStateKind::VarintFinish { target, .. } => {
                        if let Some(k) = resolve_slot(*target, solved) {
                            varint_cont.insert(sid, k);
                        }
                    }
                    CffStateKind::VarintByte {
                        lt_target,
                        ge_target,
                        ..
                    } => {
                        let k1 = resolve_slot(*lt_target, solved)
                            .and_then(|d| varint_cont.get(&d).copied());
                        let k2 = resolve_slot(*ge_target, solved)
                            .and_then(|d| varint_cont.get(&d).copied());
                        if let Some(k) = k1.or(k2) {
                            varint_cont.insert(sid, k);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Build parent map for varint nodes: `child -> parent VarintByte`
        let mut varint_parent: HashMap<i64, i64> = HashMap::new();
        for (&sid, node) in states.iter() {
            if let CffStateKind::VarintByte {
                lt_target,
                ge_target,
                ..
            } = &node.kind
            {
                if let Some(c) = resolve_slot(*lt_target, solved) {
                    varint_parent.insert(c, sid);
                }
                if let Some(c) = resolve_slot(*ge_target, solved) {
                    varint_parent.insert(c, sid);
                }
            }
        }

        // Snapshot state IDs in deterministic order
        let mut sids: Vec<i64> = states.keys().copied().collect();
        sids.sort_unstable();

        // Rule 1: VarintFinish with missing `target` -> inherit continuation `K` from parent VarintByte!
        for &sid in &sids {
            if let CffStateKind::VarintFinish {
                target: TargetSlot::ConstRef(cid),
                ..
            } = states[&sid].kind
            {
                if !solved.contains_key(&cid) {
                    let mut cur = sid;
                    for _ in 0..4 {
                        if let Some(&p) = varint_parent.get(&cur) {
                            if let Some(&k) = varint_cont.get(&p) {
                                solved.insert(cid, k as f64);
                                break;
                            }
                            cur = p;
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        // Rule 2: VarintByte with missing `offset_cid` (`I`: `consts[39] + _`) -> infer from child Finish/Byte!
        for &sid in &sids {
            if let CffStateKind::VarintByte {
                offset_cid: Some(cid),
                lt_target,
                ge_target,
                ..
            } = states[&sid].kind
            {
                if !solved.contains_key(&cid) {
                    let lt_bytes = resolve_slot(lt_target, solved).and_then(|d| match states.get(&d)?.kind {
                        CffStateKind::VarintFinish { bytes, .. } => Some(bytes),
                        _ => None,
                    });
                    let ge_depth = resolve_slot(ge_target, solved).and_then(|d| match states.get(&d)?.kind {
                        CffStateKind::VarintByte { depth, .. } if depth <= 2 => Some(depth),
                        CffStateKind::VarintFinish { bytes: 4, .. } => Some(3),
                        _ => None,
                    });
                    if let Some(b) = lt_bytes {
                        if b >= 2 && b <= 3 {
                            solved.insert(cid, (b - 1) as f64);
                        }
                    } else if let Some(gd) = ge_depth {
                        if gd >= 2 && gd <= 3 {
                            solved.insert(cid, (gd - 1) as f64);
                        }
                    }
                }
            }
        }

        let matches_cont = |target: TargetSlot, cont_k: i64, solved: &HashMap<i64, f64>| -> bool {
            if let Some(d) = resolve_slot(target, solved) {
                if d == cont_k {
                    return true;
                }
                if let Some(node) = states.get(&d) {
                    if let CffStateKind::SingleReturn { target: t2 } = node.kind {
                        if resolve_slot(t2, solved) == Some(cont_k) {
                            return true;
                        }
                    }
                }
            }
            false
        };

        // Rule 3: VarintByte with missing `lt_target` or `ge_target` -> match unique sibling by `(depth, cont_K, pos_disp_var)`!
        for &sid in &sids {
            let CffStateKind::VarintByte {
                depth,
                ref pos_disp_var,
                lt_target,
                ge_target,
                ..
            } = states[&sid].kind
            else {
                continue;
            };
            if depth > 2 {
                continue;
            }
            // 3a. Missing `lt_target` (`< 128` -> `VarintFinish { bytes: depth + 1 }`)
            if let TargetSlot::ConstRef(cid) = lt_target {
                if !solved.contains_key(&cid) {
                    if let Some(cont_k) = resolve_slot(ge_target, solved)
                        .and_then(|d| varint_cont.get(&d).copied())
                    {
                        let need_bytes = depth + 1;
                        let mut cands: Vec<i64> = sids
                            .iter()
                            .copied()
                            .filter(|&c| {
                                matches!(
                                    &states[&c].kind,
                                    CffStateKind::VarintFinish { bytes, target, .. }
                                        if *bytes == need_bytes
                                            && matches_cont(*target, cont_k, solved)
                                )
                            })
                            .collect();
                        let unref_cands: Vec<i64> = cands
                            .iter()
                            .copied()
                            .filter(|c| unreferenced.contains(c))
                            .collect();
                        if !unref_cands.is_empty() {
                            cands = unref_cands;
                        }
                        if cands.len() > 1 && pos_disp_var.is_some() {
                            let pos_cands: Vec<i64> = cands
                                .iter()
                                .copied()
                                .filter(|&c| match &states[&c].kind {
                                    CffStateKind::VarintFinish {
                                        pos_disp_var: cp, ..
                                    } => cp == pos_disp_var,
                                    _ => false,
                                })
                                .collect();
                            if !pos_cands.is_empty() {
                                cands = pos_cands;
                            }
                        }
                        if cands.len() == 1 {
                            solved.insert(cid, cands[0] as f64);
                        }
                    }
                }
            }
            // 3b. Missing `ge_target` (`>= 128` -> `VarintByte { depth: depth + 1 }` or `VarintFinish { bytes: 4 }`)
            if let TargetSlot::ConstRef(cid) = ge_target {
                if !solved.contains_key(&cid) {
                    if let Some(cont_k) = resolve_slot(lt_target, solved)
                        .and_then(|d| varint_cont.get(&d).copied())
                    {
                        let mut cands: Vec<i64> = sids
                            .iter()
                            .copied()
                            .filter(|&c| {
                                if depth < 2 {
                                    matches!(
                                        &states[&c].kind,
                                        CffStateKind::VarintByte { depth: cd, .. }
                                            if *cd == depth + 1
                                                && varint_cont.get(&c).copied() == Some(cont_k)
                                    )
                                } else {
                                    matches!(
                                        &states[&c].kind,
                                        CffStateKind::VarintFinish { bytes: 4, target, .. }
                                            if matches_cont(*target, cont_k, solved)
                                    )
                                }
                            })
                            .collect();
                        let unref_cands: Vec<i64> = cands
                            .iter()
                            .copied()
                            .filter(|c| unreferenced.contains(c))
                            .collect();
                        if !unref_cands.is_empty() {
                            cands = unref_cands;
                        }
                        if cands.len() > 1 && pos_disp_var.is_some() {
                            let pos_cands: Vec<i64> = cands
                                .iter()
                                .copied()
                                .filter(|&c| match &states[&c].kind {
                                    CffStateKind::VarintByte {
                                        pos_disp_var: cp, ..
                                    }
                                    | CffStateKind::VarintFinish {
                                        pos_disp_var: cp, ..
                                    } => cp == pos_disp_var,
                                    _ => false,
                                })
                                .collect();
                            if !pos_cands.is_empty() {
                                cands = pos_cands;
                            }
                        }
                        if cands.len() == 1 {
                            solved.insert(cid, cands[0] as f64);
                        }
                    }
                }
            }
        }

        // Rule 4: `ForPrep` -> `ForStep` (match missing `ForPrep.target`, `ForStep.missing_step_cid`, and `ForPop.missing_prev_cid`)!
        // 4a. For every `ForPrep` with a KNOWN `ForStep` target, fill `ForStep.missing_step_cid` and `ForPop.missing_prev_cid`!
        for &sid in &sids {
            let CffStateKind::ForPrep {
                ref layout,
                target,
                ..
            } = states[&sid].kind
            else {
                continue;
            };
            let layout = layout.clone();
            if let Some(step_sid) = resolve_slot(target, solved) {
                if let Some(step_node) = states.get(&step_sid) {
                    if let CffStateKind::ForStep {
                        missing_step_cid,
                        exit_target,
                        ..
                    } = step_node.kind
                    {
                        if let (Some(cid), Some(st_slot)) = (missing_step_cid, layout.step_idx) {
                            solved.insert(cid, st_slot as f64);
                        }
                        if let Some(exit_sid) = resolve_slot(exit_target, solved) {
                            if let Some(exit_node) = states.get(&exit_sid) {
                                if let CffStateKind::ForPop {
                                    missing_prev_cid: Some(pcid),
                                    ..
                                } = exit_node.kind
                                {
                                    if let Some(prev_slot) = layout.prev_idx {
                                        solved.insert(pcid, prev_slot as f64);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // 4b. For every `ForPrep` with a MISSING `target = ConstRef(cid)`, match the unique compatible `ForStep`!
        // Each `ForStep` loop head is entered from its own `ForPrep`; a `ForStep` already targeted by
        // another resolved `ForPrep` is claimed and cannot be the destination of a missing target.
        let claimed_forsteps: HashSet<i64> = states
            .values()
            .filter_map(|node| {
                if let CffStateKind::ForPrep { target, .. } = node.kind {
                    let t = resolve_slot(target, solved)?;
                    if matches!(
                        states.get(&t).map(|n| &n.kind),
                        Some(CffStateKind::ForStep { .. })
                    ) {
                        Some(t)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();
        for &sid in &sids {
            let CffStateKind::ForPrep {
                ref tuple_disp_var,
                ref layout,
                target: TargetSlot::ConstRef(cid),
            } = states[&sid].kind
            else {
                continue;
            };
            if solved.contains_key(&cid) {
                continue;
            }
            let mut cands: Vec<i64> = sids
                .iter()
                .copied()
                .filter(|&c| {
                    let CffStateKind::ForStep {
                        tuple_disp_var: ref st_var,
                        idx_slot,
                        step_slot,
                        limit_slot,
                        ..
                    } = states[&c].kind
                    else {
                        return false;
                    };
                    if tuple_disp_var.is_some() && st_var.is_some() && tuple_disp_var != st_var {
                        return false;
                    }
                    let idx_ok = layout.idx_idx.is_none()
                        || idx_slot.is_none()
                        || layout.idx_idx == idx_slot;
                    let step_ok = layout.step_idx.is_none()
                        || step_slot.is_none()
                        || layout.step_idx == step_slot;
                    let lim_ok = layout.limit_idx.is_none()
                        || limit_slot.is_none()
                        || layout.limit_idx == limit_slot;
                    let not_nil = layout.nil_idx.map_or(true, |ni| {
                        idx_slot != Some(ni) && step_slot != Some(ni) && limit_slot != Some(ni)
                    });
                    let not_prev = layout.prev_idx.map_or(true, |pi| {
                        idx_slot != Some(pi) && step_slot != Some(pi) && limit_slot != Some(pi)
                    });
                    idx_ok && step_ok && lim_ok && not_nil && not_prev
                })
                .collect();
            let unclaimed: Vec<i64> = cands
                .iter()
                .copied()
                .filter(|c| !claimed_forsteps.contains(c))
                .collect();
            if unclaimed.len() == 1 {
                cands = unclaimed;
            }
            let unref_cands: Vec<i64> = cands
                .iter()
                .copied()
                .filter(|c| unreferenced.contains(c))
                .collect();
            if !unref_cands.is_empty() {
                cands = unref_cands;
            }
            if cands.len() == 1 {
                solved.insert(cid, cands[0] as f64);
            }
        }

        // Rule 5: `ForStep` body back-edge & loop-break!
        for &fsid in &sids {
            let CffStateKind::ForStep {
                body_target,
                exit_target,
                ..
            } = states[&fsid].kind
            else {
                continue;
            };
            let Some(body_sid) = resolve_slot(body_target, solved) else {
                continue;
            };
            if let Some(body_node) = states.get(&body_sid) {
                match body_node.kind {
                    CffStateKind::SingleReturn {
                        target: TargetSlot::ConstRef(cid),
                    } => {
                        if !solved.contains_key(&cid) {
                            solved.insert(cid, fsid as f64);
                        }
                    }
                    CffStateKind::CondBranch { t1, t2 } => {
                        // `cond and fsid or consts[cid]` -> `consts[cid] = exit_target` (early break!)
                        if let Some(exit_sid) = resolve_slot(exit_target, solved) {
                            if resolve_slot(t1, solved) == Some(fsid) {
                                if let TargetSlot::ConstRef(cid) = t2 {
                                    if !solved.contains_key(&cid) {
                                        solved.insert(cid, exit_sid as f64);
                                    }
                                }
                            } else if resolve_slot(t2, solved) == Some(fsid) {
                                if let TargetSlot::ConstRef(cid) = t1 {
                                    if !solved.contains_key(&cid) {
                                        solved.insert(cid, exit_sid as f64);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Rule 6: `CacheCheck` (`if W then return consts[cid] else return miss_state`)
        //   Follow straight-line chain from `miss_state` (2..4 hops) until a state returns to `M`
        //   whose successor is a `ForStep` (e.g. `34 -> 20 -> 18 -> 15 (ForStep)` => `hit = 18`!).
        for &sid in &sids {
            let CffStateKind::CacheCheck {
                hit_target: TargetSlot::ConstRef(cid),
                miss_target,
            } = states[&sid].kind
            else {
                continue;
            };
            if solved.contains_key(&cid) {
                continue;
            }
            if let Some(mut cur) = resolve_slot(miss_target, solved) {
                let mut chain: Vec<i64> = vec![cur];
                for _ in 0..4 {
                    let Some(cn) = states.get(&cur) else { break };
                    match cn.kind {
                        CffStateKind::SingleReturn { target } => {
                            if let Some(nxt) = resolve_slot(target, solved) {
                                if matches!(
                                    states.get(&nxt).map(|n| &n.kind),
                                    Some(CffStateKind::ForStep { .. })
                                ) {
                                    // `cur` is the final step writing cached result before returning to `ForStep`!
                                    solved.insert(cid, cur as f64);
                                    break;
                                }
                                if chain.contains(&nxt) {
                                    break;
                                }
                                chain.push(nxt);
                                cur = nxt;
                            } else {
                                break;
                            }
                        }
                        _ => break,
                    }
                }
            }
        }

        if solved.len() == before {
            break;
        }
    }
}

fn state_targets(kind: &CffStateKind) -> Vec<TargetSlot> {
    match kind {
        CffStateKind::VarintByte {
            lt_target,
            ge_target,
            ..
        } => vec![*lt_target, *ge_target],
        CffStateKind::VarintFinish { target, .. }
        | CffStateKind::ForPrep { target, .. }
        | CffStateKind::ForPop { target, .. }
        | CffStateKind::SingleReturn { target } => vec![*target],
        CffStateKind::ForStep {
            body_target,
            exit_target,
            ..
        } => vec![*body_target, *exit_target],
        CffStateKind::CacheCheck {
            hit_target,
            miss_target,
        } => vec![*hit_target, *miss_target],
        CffStateKind::CondBranch { t1, t2 } => vec![*t1, *t2],
        CffStateKind::Exit => Vec::new(),
    }
}

// ============================================================================
// Pass 3c: VM Factory Consts Solver
// ============================================================================

fn solve_vm_factory_consts(
    fb: &mut FuncBody,
    consts_name: &str,
    known_builtins: &HashMap<BuiltinId, Vec<i64>>,
    builtin_slot: &impl Fn(BuiltinId) -> Option<i64>,
    solved: &mut HashMap<i64, f64>,
) {
    let rt_var = fb.params.first().cloned().unwrap_or_default();
    if rt_var.is_empty() {
        return;
    }

    // 1. Solve Level-1 header `m[consts[k]]` by tracking where that alias is called inside the VM!
    let mut header_const_aliases: HashMap<String, i64> = HashMap::new();
    let mut local_bi: HashMap<String, BuiltinId> = HashMap::new();
    for s in &fb.body {
        if let Stmt::Local { names, values } = s {
            for (n, v) in names.iter().zip(values.iter()) {
                if let Expr::Index { base, key } = v.strip_parens() {
                    if base.as_ident() == Some(rt_var.as_str()) {
                        if let Some(slot) = key.as_i64() {
                            for (&bid, slots) in known_builtins {
                                if slots.contains(&slot) {
                                    local_bi.insert(n.clone(), bid);
                                    break;
                                }
                            }
                        } else if let Some(cid) = match_const_ref(key, consts_name) {
                            header_const_aliases.insert(n.clone(), cid);
                        }
                    }
                }
            }
        }
    }

    // Unwrap Level-2 & Level-3 to also track renamed aliases (`local D, R, N, ... = W, b, C, ...`)!
    let mut l2_const_aliases = header_const_aliases.clone();
    let mut l2_bi = local_bi.clone();
    if let Some(Stmt::Return(v1)) = fb.body.last() {
        if let Some(Expr::Func(l2)) = v1.first().map(|e| e.strip_parens()) {
            for s in &l2.body {
                if let Stmt::Local { names, values } = s {
                    for (n, v) in names.iter().zip(values.iter()) {
                        if let Some(id) = v.as_ident() {
                            if let Some(&cid) = header_const_aliases.get(id) {
                                l2_const_aliases.insert(n.clone(), cid);
                            }
                            if let Some(&bid) = local_bi.get(id) {
                                l2_bi.insert(n.clone(), bid);
                            }
                        }
                    }
                }
            }
        }
    }

    // Infer unknown header builtin alias from usage inside VM body (e.g. `alias(buf, off, bxor(readu8(buf, off), key))` -> `buffer.writeu8`)!
    if !l2_const_aliases.is_empty() {
        scan_exprs_in_stmts(&fb.body, &mut |e| {
            if let Expr::Call { func, args } = e {
                if let Some(fn_name) = func.as_ident() {
                    if let Some(&cid) = l2_const_aliases.get(fn_name) {
                        if !solved.contains_key(&cid) && args.len() == 3 {
                            // `writeu8(buf, off, bxor(readu8(buf, off), k))` vs `writeu32(buf, off, bxor(readu32(buf, off), k))`
                            if let Expr::Call {
                                func: bf,
                                args: bargs,
                            } = args[2].strip_parens()
                            {
                                if bf.as_ident().and_then(|x| l2_bi.get(x))
                                    == Some(&BuiltinId::Bit32Bxor)
                                {
                                    let has_r8 = bargs.iter().any(|a| {
                                        matches!(a.strip_parens(), Expr::Call { func: rf, .. }
                                            if rf.as_ident().and_then(|x| l2_bi.get(x)) == Some(&BuiltinId::BufferReadu8))
                                    });
                                    let has_r32 = bargs.iter().any(|a| {
                                        matches!(a.strip_parens(), Expr::Call { func: rf, .. }
                                            if rf.as_ident().and_then(|x| l2_bi.get(x)) == Some(&BuiltinId::BufferReadu32))
                                    });
                                    if has_r8 {
                                        if let Some(slot) = builtin_slot(BuiltinId::BufferWriteu8) {
                                            solved.insert(cid, slot as f64);
                                        }
                                    } else if has_r32 {
                                        if let Some(slot) = builtin_slot(BuiltinId::BufferWriteu32)
                                        {
                                            solved.insert(cid, slot as f64);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    // 2. Run local algebraic rules across the entire VM factory AST!
    solve_local_rules_in_stmts(
        &mut fb.body,
        consts_name,
        &rt_var,
        known_builtins,
        &mut l2_bi,
        solved,
    );

    // 3. VM-specific idioms: xorshift, Imul32, LazyBufferXor, upval cells, for-frames, stack VM, BST opcodes!
    solve_vm_idioms_in_stmts(&fb.body, consts_name, &l2_bi, solved);
}

fn solve_vm_idioms_in_stmts(
    stmts: &[Stmt],
    consts_name: &str,
    local_bi: &HashMap<String, BuiltinId>,
    solved: &mut HashMap<i64, f64>,
) {
    let is_bi = |e: &Expr, bid: BuiltinId| -> bool {
        e.as_ident().and_then(|id| local_bi.get(id)) == Some(&bid)
    };

    // Pass A: First scan the whole factory to learn its canonical upval-cell slots `(storage, index, closed)`
    //         and for-frame slots `{s0..s4}`!
    let mut uv_storage: Option<i64> = None;
    let mut uv_index: Option<i64> = None;
    let mut uv_closed: Option<i64> = None;
    let mut for_frame_5: Option<HashSet<i64>> = None;
    let mut upval_cap_slots: Option<(i64, i64, i64)> = None; // (kind_off, slot_off, len_off)
    let mut chunk_buf_slot: Option<i64> = None;

    scan_vm_factory_invariants(
        stmts,
        local_bi,
        &mut uv_storage,
        &mut uv_index,
        &mut uv_closed,
        &mut for_frame_5,
        &mut upval_cap_slots,
        &mut chunk_buf_slot,
    );

    // Pass B: Walk all statements recursively to solve VM-specific `consts[k]`!
    solve_vm_stmts_rec(
        stmts,
        consts_name,
        &is_bi,
        uv_storage,
        uv_index,
        uv_closed,
        for_frame_5.as_ref(),
        chunk_buf_slot,
        solved,
    );
}

#[allow(clippy::too_many_arguments)]
fn scan_vm_factory_invariants(
    stmts: &[Stmt],
    local_bi: &HashMap<String, BuiltinId>,
    uv_storage: &mut Option<i64>,
    uv_index: &mut Option<i64>,
    uv_closed: &mut Option<i64>,
    for_frame_5: &mut Option<HashSet<i64>>,
    _upval_cap_slots: &mut Option<(i64, i64, i64)>,
    chunk_buf_slot: &mut Option<i64>,
) {
    for i in 0..stmts.len() {
        // Detect upval close triplet: `u[S] = u; u[C] = Z[i]; u[I] = C;`
        if i + 2 < stmts.len() {
            if let (
                Stmt::Assign { targets: t0, values: v0 },
                Stmt::Assign { targets: t1, values: _v1 },
                Stmt::Assign { targets: t2, values: v2 },
            ) = (&stmts[i], &stmts[i + 1], &stmts[i + 2])
            {
                if t0.len() == 1 && t1.len() == 1 && t2.len() == 1 {
                    if let (
                        Expr::Index { base: b0, key: k0 },
                        Expr::Index { base: b1, key: k1 },
                        Expr::Index { base: b2, key: k2 },
                    ) = (
                        t0[0].strip_parens(),
                        t1[0].strip_parens(),
                        t2[0].strip_parens(),
                    ) {
                        if let Some(u) = b0.as_ident() {
                            if b1.as_ident() == Some(u)
                                && b2.as_ident() == Some(u)
                                && v0[0].as_ident() == Some(u)
                            {
                                if let Some(s) = k0.as_i64() {
                                    *uv_storage = Some(s);
                                }
                                if let Some(c) = k1.as_i64() {
                                    *uv_closed = Some(c);
                                }
                                if let Some(idx) = k2.as_i64() {
                                    *uv_index = Some(idx);
                                }
                                if let Some(c) = v2[0].as_i64() {
                                    *uv_closed = Some(c);
                                }
                            }
                        }
                    }
                }
            }
        }
        // Detect 5-field for-frame literal `{[5]=k, [6]=W, [7]=s, [9]=b, [8]=O}` (when all 5 keys are known)
        if let Stmt::Assign { values, .. } = &stmts[i] {
            for v in values {
                if let Expr::Table(fs) = v.strip_parens() {
                    if fs.len() == 5 {
                        let ks: HashSet<i64> = fs
                            .iter()
                            .filter_map(|f| match f {
                                TableField::KeyVal(k, _) => k.as_i64(),
                                _ => None,
                            })
                            .collect();
                        if ks.len() == 5 {
                            *for_frame_5 = Some(ks);
                        }
                    }
                }
            }
        }
        // Also learn `(uv_storage, uv_index)` from `M[S][M[I]]` reads when no close triplet exists (`S, I in 4..=9`, `S != I`)
        if uv_storage.is_none() || uv_index.is_none() {
            scan_exprs_in_stmt_shallow(&stmts[i], &mut |e| {
                if let Expr::Index { base, key } = e {
                    if let (
                        Expr::Index { base: b_in, key: k_in },
                        Expr::Index { base: k_b, key: k_k },
                    ) = (base.strip_parens(), key.strip_parens())
                    {
                        if b_in.as_ident().is_some() && b_in.as_ident() == k_b.as_ident() {
                            if let (Some(s), Some(idx)) = (k_in.as_i64(), k_k.as_i64()) {
                                if (4..=9).contains(&s) && (4..=9).contains(&idx) && s != idx {
                                    if uv_storage.is_none() {
                                        *uv_storage = Some(s);
                                    }
                                    if uv_index.is_none() {
                                        *uv_index = Some(idx);
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
        // Detect `chunk_buf`: `vg, _g = Chunk[5], pos + 1; Gg = readu8(vg, _g)`
        if i + 1 < stmts.len() {
            if let (
                Stmt::Assign { targets, values },
                Stmt::Assign { values: v2, .. },
            ) = (&stmts[i], &stmts[i + 1])
            {
                if targets.len() == 2 && values.len() == 2 && v2.len() == 1 {
                    if let (Expr::Index { key, .. }, Expr::Call { func, args }) =
                        (values[0].strip_parens(), v2[0].strip_parens())
                    {
                        if args.len() == 2
                            && func.as_ident().and_then(|x| local_bi.get(x))
                                == Some(&BuiltinId::BufferReadu8)
                            && args[0].as_ident() == targets[0].as_ident()
                        {
                            if let Some(k) = key.as_i64() {
                                *chunk_buf_slot = Some(k);
                            }
                        }
                    }
                }
            }
        }
        // Recurse
        match &stmts[i] {
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                scan_vm_factory_invariants(
                    then_body,
                    local_bi,
                    uv_storage,
                    uv_index,
                    uv_closed,
                    for_frame_5,
                    _upval_cap_slots,
                    chunk_buf_slot,
                );
                for (_, b) in elseifs {
                    scan_vm_factory_invariants(
                        b,
                        local_bi,
                        uv_storage,
                        uv_index,
                        uv_closed,
                        for_frame_5,
                        _upval_cap_slots,
                        chunk_buf_slot,
                    );
                }
                if let Some(eb) = else_body {
                    scan_vm_factory_invariants(
                        eb,
                        local_bi,
                        uv_storage,
                        uv_index,
                        uv_closed,
                        for_frame_5,
                        _upval_cap_slots,
                        chunk_buf_slot,
                    );
                }
            }
            Stmt::While { body, .. }
            | Stmt::Repeat { body, .. }
            | Stmt::Do(body)
            | Stmt::ForNum { body, .. }
            | Stmt::ForGen { body, .. } => {
                scan_vm_factory_invariants(
                    body,
                    local_bi,
                    uv_storage,
                    uv_index,
                    uv_closed,
                    for_frame_5,
                    _upval_cap_slots,
                    chunk_buf_slot,
                );
            }
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                for v in values {
                    if let Expr::Func(fb) = v.strip_parens() {
                        scan_vm_factory_invariants(
                            &fb.body,
                            local_bi,
                            uv_storage,
                            uv_index,
                            uv_closed,
                            for_frame_5,
                            _upval_cap_slots,
                            chunk_buf_slot,
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_vm_stmts_rec(
    stmts: &[Stmt],
    consts_name: &str,
    is_bi: &impl Fn(&Expr, BuiltinId) -> bool,
    uv_storage: Option<i64>,
    uv_index: Option<i64>,
    uv_closed: Option<i64>,
    for_frame_5: Option<&HashSet<i64>>,
    chunk_buf_slot: Option<i64>,
    solved: &mut HashMap<i64, f64>,
) {
    // 1. If we are inside an infinite VM dispatcher loop (`while true` / `repeat ... until false`),
    //    solve ALL binary-search opcode thresholds, `pc = pc + consts[k]` -> `1`, AND the unique NOP opcode!
    for stmt in stmts {
        if let Some(loop_body) = infinite_vm_loop_body(stmt) {
            // Trailing `pc = pc + consts[k]` -> `1`
            if let Some(Stmt::Assign { targets, values }) = loop_body.last() {
                if targets.len() == 1 && values.len() == 1 {
                    if let Some(pc_v) = targets[0].as_ident() {
                        if let Some((v, None, Some(cid))) =
                            extract_var_plus_const_or_ref(&values[0], consts_name)
                        {
                            if v == pc_v {
                                solved.insert(cid, 1.0);
                            }
                        }
                    }
                }
            }
            let op_fetch = loop_body.first().and_then(|s| match s {
                Stmt::Local { names, values } => {
                    let op_v = names.first()?.clone();
                    let op_col = values.first().and_then(|v| match v.strip_parens() {
                        Expr::Index { base, .. } => base.as_ident().map(|x| x.to_string()),
                        _ => None,
                    });
                    Some((op_v, op_col))
                }
                Stmt::Assign { targets, values } => {
                    let op_v = targets.first()?.as_ident()?.to_string();
                    let op_col = values.first().and_then(|v| match v.strip_parens() {
                        Expr::Index { base, .. } => base.as_ident().map(|x| x.to_string()),
                        _ => None,
                    });
                    Some((op_v, op_col))
                }
                _ => None,
            });
            if let Some((op_var, op_col)) = op_fetch {
                // Skip leading `if op ~= op then ... else <real>` if present
                let mut dispatch_slice = &loop_body[1..loop_body.len().saturating_sub(1)];
                if dispatch_slice.len() == 1 {
                    if let Stmt::If {
                        cond,
                        elseifs,
                        else_body: Some(eb),
                        ..
                    } = &dispatch_slice[0]
                    {
                        if elseifs.is_empty()
                            && matches!(cond.strip_parens(), Expr::BinOp { op: BinOp::Ne, left, right }
                                if left.as_ident() == Some(op_var.as_str()) && right.as_ident() == Some(op_var.as_str()))
                        {
                            dispatch_slice = eb.as_slice();
                        }
                    }
                }
                let tree = build_bst(dispatch_slice, &op_var, consts_name);
                if let Some((lo, hi)) = solve_bst_bounds(&tree, solved) {
                    // Find unique empty/NOP opcode leaf in this dispatcher (for `h[y] = consts[428]`!)
                    let mut leaves: Vec<(i64, &[Stmt])> = Vec::new();
                    collect_bst_leaves(dispatch_slice, &op_var, consts_name, lo, hi, &mut leaves);
                    let empty_ops: Vec<i64> = leaves
                        .iter()
                        .filter_map(|(op, b)| if b.is_empty() { Some(*op) } else { None })
                        .collect();
                    if empty_ops.len() == 1 {
                        let nop_op = empty_ops[0];
                        // Any XorshiftBlockDecrypt or LazyBufferXor self-overwrite block in this dispatcher:
                        // `op_col[pc] = consts[c]` -> `nop_op`, sibling dead operands -> `0`!
                        solve_xorshift_nop_op(
                            dispatch_slice,
                            consts_name,
                            op_col.as_deref(),
                            nop_op,
                            solved,
                        );
                    }
                }
            }
        }
    }

    // 2. Statement-level VM idioms inside `stmts`!
    for i in 0..stmts.len() {
        // 2a. Upval cell close: `u[S] = u; u[C] = Z[i]; u[I] = C;`
        if i + 2 < stmts.len() {
            if let (
                Stmt::Assign { targets: t0, values: v0 },
                Stmt::Assign { targets: t1, values: v1 },
                Stmt::Assign { targets: t2, values: v2 },
            ) = (&stmts[i], &stmts[i + 1], &stmts[i + 2])
            {
                if t0.len() == 1 && t1.len() == 1 && t2.len() == 1 {
                    if let (
                        Expr::Index { base: b0, key: k0 },
                        Expr::Index { base: b1, key: k1 },
                        Expr::Index { base: b2, key: k2 },
                    ) = (
                        t0[0].strip_parens(),
                        t1[0].strip_parens(),
                        t2[0].strip_parens(),
                    ) {
                        if let Some(u) = b0.as_ident() {
                            if b1.as_ident() == Some(u)
                                && b2.as_ident() == Some(u)
                                && v0[0].as_ident() == Some(u)
                            {
                                let _ = v1;
                                if let (Some(cid), Some(s)) =
                                    (match_const_ref(k0, consts_name), uv_storage)
                                {
                                    solved.insert(cid, s as f64);
                                }
                                if let (Some(cid), Some(c)) =
                                    (match_const_ref(k1, consts_name), uv_closed)
                                {
                                    solved.insert(cid, c as f64);
                                }
                                if let (Some(cid), Some(idx)) =
                                    (match_const_ref(k2, consts_name), uv_index)
                                {
                                    solved.insert(cid, idx as f64);
                                }
                                if let (Some(cid), Some(c)) =
                                    (match_const_ref(&v2[0], consts_name), uv_closed)
                                {
                                    solved.insert(cid, c as f64);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2b. Vararg upval close: `u[S] = buf; u[I] = 1;` (or `u[I] = consts[k]; K[O] = nil;`)
        if i + 1 < stmts.len() {
            if let (
                Stmt::Assign { targets: t0, .. },
                Stmt::Assign { targets: t1, values: v1 },
            ) = (&stmts[i], &stmts[i + 1])
            {
                if t0.len() == 1 && t1.len() == 1 {
                    if let (
                        Expr::Index { base: b0, key: k0 },
                        Expr::Index { base: b1, key: k1 },
                    ) = (t0[0].strip_parens(), t1[0].strip_parens())
                    {
                        if b0.as_ident().is_some() && b0.as_ident() == b1.as_ident() {
                            if v1[0].as_i64() == Some(1) {
                                if let (Some(cid), Some(s)) =
                                    (match_const_ref(k0, consts_name), uv_storage)
                                {
                                    solved.insert(cid, s as f64);
                                }
                                if let (Some(cid), Some(idx)) =
                                    (match_const_ref(k1, consts_name), uv_index)
                                {
                                    solved.insert(cid, idx as f64);
                                }
                            } else if k0.as_i64() == uv_storage && k1.as_i64() == uv_index {
                                if let Some(cid) = match_const_ref(&v1[0], consts_name) {
                                    solved.insert(cid, 1.0);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2c. Vararg upval len read in `for O, q in next, K, nil do local E = q[consts[k]]` -> `uv_closed` (4)!
        if let Stmt::ForGen { vars, body, .. } = &stmts[i] {
            if vars.len() == 2 {
                if let Some(Stmt::Local { values, .. }) = body.first() {
                    if values.len() == 1 {
                        if let Expr::Index { base, key } = values[0].strip_parens() {
                            if base.as_ident() == Some(vars[1].as_str()) {
                                if let (Some(cid), Some(c)) =
                                    (match_const_ref(key, consts_name), uv_closed)
                                {
                                    solved.insert(cid, c as f64);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2d. `ForNum` / `ForGen` idioms:
        if let Stmt::ForNum {
            start, step, body, ..
        } = &stmts[i]
        {
            // `for i = consts[k], N, 1` -> `1`
            if step.as_ref().and_then(|e| e.as_i64()) == Some(1) {
                if let Some(cid) = match_const_ref(start, consts_name) {
                    solved.insert(cid, 1.0);
                }
            }
            // `for xg = Mg, Wg - 1, consts[k] do writeu32(...) end` -> `4`
            if let Some(st) = step {
                if let Some(cid) = match_const_ref(st, consts_name) {
                    let has_w32 = body.iter().any(|bs| {
                        matches!(bs, Stmt::Call(Expr::Call { func, .. }) if is_bi(func, BuiltinId::BufferWriteu32))
                    });
                    if has_w32 {
                        solved.insert(cid, 4.0);
                    }
                }
            }
            // Xorshift29 loop body: solve `13`, `14`, `536870911`, `0/7/14/21`, `127`!
            solve_xorshift_loop_body(body, consts_name, is_bi, solved);
        }

        // 2e. `Chunk[consts[k]]` before `readu8(vg, _g)` -> `chunk_buf_slot` (5)!
        if i + 1 < stmts.len() {
            if let (
                Stmt::Assign { targets, values },
                Stmt::Assign { values: v2, .. },
            ) = (&stmts[i], &stmts[i + 1])
            {
                if targets.len() == 2 && values.len() == 2 && v2.len() == 1 {
                    if let (Expr::Index { key, .. }, Expr::Call { func, args }) =
                        (values[0].strip_parens(), v2[0].strip_parens())
                    {
                        if args.len() == 2
                            && is_bi(func, BuiltinId::BufferReadu8)
                            && args[0].as_ident() == targets[0].as_ident()
                        {
                            if let (Some(cid), Some(slot)) =
                                (match_const_ref(key, consts_name), chunk_buf_slot)
                            {
                                solved.insert(cid, slot as f64);
                            }
                        }
                    }
                }
            }
        }

        // 2e-bis. Varint codec-state slot in the `403407616` varint prologue:
        //   `local _, _, F = ..., v[4]; local L = q(F[J], 403407616); F[J] = L;`
        //   `F, J = v[consts[k]], L + 1;`
        // Every other instance of this identical prologue uses literal `v[7]` for the codec state
        // slot (the companion factories where a literal occurrence exists also yield `chunk_buf_slot = 7`).
        if i >= 3 {
            if let Stmt::Assign { targets, values } = &stmts[i] {
                if targets.len() == 2 && values.len() == 2 {
                    if let (
                        Expr::Index { base: vb, key: vk },
                        Expr::BinOp {
                            op: BinOp::Add,
                            right: r1,
                            ..
                        },
                    ) = (values[0].strip_parens(), values[1].strip_parens())
                    {
                        if let (Some(vname), Some(cid), Some(1)) =
                            (vb.as_ident(), match_const_ref(vk, consts_name), r1.as_i64())
                        {
                            let prev3_has_v4 = matches!(
                                &stmts[i - 3],
                                Stmt::Local { values, .. }
                                    if values.iter().any(|e| matches!(
                                        e.strip_parens(),
                                        Expr::Index { base, key }
                                            if base.as_ident() == Some(vname) && key.as_i64() == Some(4)
                                    ))
                            );
                            if prev3_has_v4 && contains_num_in_stmt(&stmts[i - 2], 403407616.0) {
                                solved.insert(cid, 7.0);
                            }
                        }
                    }
                }
            }
        }

        // 2f. Distinguish sequential register lists (`Z[C], Z[C+1], Z[C+consts[k]]` -> `1, 2, ...`, same base)
        //     from sibling column reads (`p[o+2], x[o+consts[170]], B[o+2]` -> `2`, distinct bases)!
        if let Stmt::Assign { targets, values } = &stmts[i] {
            // Targets: `Z[C], Z[C+consts[k]] = ...` (all targets share the same base `Z`)
            if targets.len() >= 2 {
                let first_base = match targets[0].strip_parens() {
                    Expr::Index { base, key } if key.as_ident().is_some() => base.as_ident(),
                    _ => None,
                };
                if let Some(fb) = first_base {
                    let all_same = targets.iter().all(|t| {
                        matches!(t.strip_parens(), Expr::Index { base, .. } if base.as_ident() == Some(fb))
                    });
                    if all_same {
                        for (ti, t) in targets.iter().enumerate() {
                            if ti >= 1 && ti <= 3 {
                                if let Expr::Index { key, .. } = t.strip_parens() {
                                    if let Some((_, None, Some(cid))) =
                                        extract_var_plus_const_or_ref(key, consts_name)
                                    {
                                        solved.insert(cid, ti as f64);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Values: check same-base sequential vs distinct-base sibling column offsets
            if values.len() >= 2 {
                let first_val_base = match values[0].strip_parens() {
                    Expr::Index { base, key } if key.as_ident().is_some() => base.as_ident(),
                    _ => None,
                };
                let all_same_val_base = first_val_base.map_or(false, |fb| {
                    values.iter().all(|v| {
                        matches!(v.strip_parens(), Expr::Index { base, .. } if base.as_ident() == Some(fb))
                    })
                });
                if all_same_val_base {
                    for (vi, v) in values.iter().enumerate() {
                        if vi >= 1 && vi <= 3 {
                            if let Expr::Index { key, .. } = v.strip_parens() {
                                if let Some((_, None, Some(cid))) =
                                    extract_var_plus_const_or_ref(key, consts_name)
                                {
                                    solved.insert(cid, vi as f64);
                                }
                            }
                        }
                    }
                } else {
                    let mut val_bases: HashSet<&str> = HashSet::new();
                    let mut known_pc_offs: HashSet<i64> = HashSet::new();
                    let mut missing_pc_cids: Vec<i64> = Vec::new();
                    let mut all_idx = true;
                    for v in values {
                        if let Expr::Index { base, key } = v.strip_parens() {
                            if let Some(b) = base.as_ident() {
                                val_bases.insert(b);
                            } else {
                                all_idx = false;
                                break;
                            }
                            if let Some((_, k_opt, cid_opt)) =
                                extract_var_plus_const_or_ref(key, consts_name)
                            {
                                if let Some(k) = k_opt {
                                    known_pc_offs.insert(k);
                                } else if let Some(cid) = cid_opt {
                                    missing_pc_cids.push(cid);
                                }
                            }
                        } else {
                            all_idx = false;
                            break;
                        }
                    }
                    if all_idx
                        && val_bases.len() == values.len()
                        && known_pc_offs.len() == 1
                        && !missing_pc_cids.is_empty()
                    {
                        let k = *known_pc_offs.iter().next().unwrap();
                        for cid in missing_pc_cids {
                            solved.insert(cid, k as f64);
                        }
                    }
                }
            }
        }

        // 2g. Stack VM push/pop: `X += consts[k]; Y[X] = ...` / `X -= consts[k]; Y[X] = ...` -> `1`!
        if let Stmt::CompoundAssign {
            op: CompoundOp::Add | CompoundOp::Sub,
            value,
            ..
        } = &stmts[i]
        {
            if let Some(cid) = match_const_ref(value, consts_name) {
                solved.insert(cid, 1.0);
            }
        }
        // `if h == consts[k] then return end` -> `0`!
        if let Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body: None,
        } = &stmts[i]
        {
            if elseifs.is_empty()
                && then_body.len() == 1
                && matches!(&then_body[0], Stmt::Return(vs) if vs.is_empty())
            {
                if let Expr::BinOp {
                    op: BinOp::Eq,
                    right,
                    ..
                } = cond.strip_parens()
                {
                    if let Some(cid) = match_const_ref(right, consts_name) {
                        solved.insert(cid, 0.0);
                    }
                }
            }
        }
        // `h, b, O = X - consts[k], X - 2, Y[X]` -> `1`!
        if let Stmt::Assign { targets, values } = &stmts[i] {
            if values.len() >= 2 {
                if let (
                    Expr::BinOp {
                        op: BinOp::Sub,
                        left: l0,
                        right: r0,
                    },
                    Expr::BinOp {
                        op: BinOp::Sub,
                        left: l1,
                        right: r1,
                    },
                ) = (values[0].strip_parens(), values[1].strip_parens())
                {
                    if l0.as_ident().is_some()
                        && l0.as_ident() == l1.as_ident()
                        && r1.as_i64() == Some(2)
                    {
                        if let Some(cid) = match_const_ref(r0, consts_name) {
                            solved.insert(cid, 1.0);
                        }
                    }
                }
            }
            // Numeric ForPrep sibling `+ 0`: `W, s = Z[C+2] + consts[k], Z[C+1] + 0` -> `0`!
            if values.len() == 2 {
                if let (
                    Expr::BinOp { op: BinOp::Add, right: r0, .. },
                    Expr::BinOp { op: BinOp::Add, right: r1, .. },
                ) = (values[0].strip_parens(), values[1].strip_parens())
                {
                    if r1.as_i64() == Some(0) {
                        if let Some(cid) = match_const_ref(r0, consts_name) {
                            solved.insert(cid, 0.0);
                        }
                    } else if r0.as_i64() == Some(0) {
                        if let Some(cid) = match_const_ref(r1, consts_name) {
                            solved.insert(cid, 0.0);
                        }
                    }
                }
            }
            // 4-byte varint finish inside LazyBufferXor: `L, V = <... 2097152 ...>, e + consts[k]` -> `4`!
            if values.len() == 2 && contains_num(&values[0], 2097152.0) {
                if let Some((_, None, Some(cid))) =
                    extract_var_plus_const_or_ref(&values[1], consts_name)
                {
                    solved.insert(cid, 4.0);
                }
            }
            // Stack VM XorshiftBlockDecrypt: `h, b, O = y[k]+consts[445], y[k+1], y[k+2]` (or `d(y[k+consts[k]], ...)`) -> `1`!
            if values.len() == 3 {
                if let Expr::Index { base: b2, key: k2 } = values[2].strip_parens() {
                    if let Some((pc_v, Some(2), None)) = extract_var_plus_const_or_ref(k2, consts_name) {
                        if let Some(col_v) = b2.as_ident() {
                            if let Expr::BinOp { op: BinOp::Add, left, right } = values[0].strip_parens() {
                                if matches!(left.strip_parens(), Expr::Index { base, key }
                                    if base.as_ident() == Some(col_v) && key.as_ident() == Some(pc_v))
                                {
                                    if let Some(cid) = match_const_ref(right, consts_name) {
                                        solved.insert(cid, 1.0);
                                    }
                                }
                            }
                            scan_expr_rec(&values[1], &mut |e| {
                                if let Expr::Index { base, key } = e {
                                    if base.as_ident() == Some(col_v) {
                                        if let Some((v, None, Some(cid))) =
                                            extract_var_plus_const_or_ref(key, consts_name)
                                        {
                                            if v == pc_v {
                                                solved.insert(cid, 1.0);
                                            }
                                        }
                                    }
                                }
                            });
                        }
                    }
                }
            }
            // SwitchDisp right before `break`: `y = target + consts[417]; break` -> `1`!
            if i + 1 < stmts.len() && matches!(stmts[i + 1], Stmt::Break) && targets.len() == 1 && values.len() == 1 {
                if let Expr::BinOp { op: BinOp::Add, right, .. } = values[0].strip_parens() {
                    if let Some(cid) = match_const_ref(right, consts_name) {
                        solved.insert(cid, 1.0);
                    }
                }
            }
            // Stack VM SWAP: `h = X - consts[452]; b = Y[h]; Y[h] = Y[X]; Y[X] = b` -> `1`!
            if i + 3 < stmts.len() && targets.len() == 1 && values.len() == 1 {
                if let Expr::BinOp { op: BinOp::Sub, left, right } = values[0].strip_parens() {
                    if let (Some(h_var), Some(x_var), Some(cid)) = (
                        targets[0].as_ident(),
                        left.as_ident(),
                        match_const_ref(right, consts_name),
                    ) {
                        if let (
                            Stmt::Assign { targets: t1, values: v1 },
                            Stmt::Assign { targets: t2, values: v2 },
                            Stmt::Assign { targets: t3, values: v3 },
                        ) = (&stmts[i + 1], &stmts[i + 2], &stmts[i + 3])
                        {
                            if t1.len() == 1 && v1.len() == 1 && t2.len() == 1 && v2.len() == 1 && t3.len() == 1 && v3.len() == 1 {
                                let b_var = t1[0].as_ident();
                                let ok_swap = b_var.is_some()
                                    && v3[0].as_ident() == b_var
                                    && matches!(t2[0].strip_parens(), Expr::Index { key, .. } if key.as_ident() == Some(h_var))
                                    && matches!(v2[0].strip_parens(), Expr::Index { key, .. } if key.as_ident() == Some(x_var))
                                    && matches!(t3[0].strip_parens(), Expr::Index { key, .. } if key.as_ident() == Some(x_var));
                                if ok_swap {
                                    solved.insert(cid, 1.0);
                                }
                            }
                        }
                    }
                }
            }
            // Consecutive 2-statement For-Frame Pop reading all 5 keys of `for_frame_5` (`k,s = X[5],X[consts[204]]; W,b,X = X[6],X[9],X[8]` -> `7`)!
            if i + 1 < stmts.len() {
                if let (Some(ff), Stmt::Assign { values: v_next, .. }) = (for_frame_5, &stmts[i + 1]) {
                    let mut base_id: Option<&str> = None;
                    let mut seen: HashSet<i64> = HashSet::new();
                    let mut missing: Vec<i64> = Vec::new();
                    let mut all_idx = true;
                    for v in values.iter().chain(v_next.iter()) {
                        if let Expr::Index { base, key } = v.strip_parens() {
                            if let Some(b) = base.as_ident() {
                                if base_id.is_none() {
                                    base_id = Some(b);
                                } else if base_id != Some(b) {
                                    all_idx = false;
                                    break;
                                }
                                if let Some(n) = key.as_i64() {
                                    seen.insert(n);
                                } else if let Some(cid) = match_const_ref(key, consts_name) {
                                    missing.push(cid);
                                }
                            } else {
                                all_idx = false;
                                break;
                            }
                        } else {
                            all_idx = false;
                            break;
                        }
                    }
                    if all_idx && missing.len() == 1 && seen.len() + 1 == ff.len() {
                        let rem: Vec<i64> = ff.difference(&seen).copied().collect();
                        if rem.len() == 1 {
                            solved.insert(missing[0], rem[0] as f64);
                        }
                    }
                }
            }
            // 4-consecutive-assign DynamicOpUnpack shift set `{0, 7, 14, 21}` (`consts[199]`, `consts[242]`)!
            if i + 3 < stmts.len() {
                let mut shifts_seen: HashSet<i64> = HashSet::new();
                let mut missing_shifts: Vec<i64> = Vec::new();
                let mut col_unpacks = 0usize;
                for s_off in 0..4 {
                    if let Stmt::Assign { targets: ts, values: vs } = &stmts[i + s_off] {
                        if ts.len() == 1 && vs.len() == 1 {
                            if let Expr::Call { func: bf, args: bargs } = vs[0].strip_parens() {
                                if is_bi(bf, BuiltinId::Bit32Bxor) && bargs.len() == 3 {
                                    if let Expr::Call { func: af, args: aargs } = bargs[2].strip_parens() {
                                        if is_bi(af, BuiltinId::Bit32Band) && aargs.len() == 2 && aargs[1].as_i64() == Some(127) {
                                            col_unpacks += 1;
                                            if let Expr::Call { func: rf, args: rargs } = aargs[0].strip_parens() {
                                                if is_bi(rf, BuiltinId::Bit32Rshift) && rargs.len() == 2 {
                                                    if let Some(n) = rargs[1].as_i64() {
                                                        shifts_seen.insert(n);
                                                    } else if let Some(cid) = match_const_ref(&rargs[1], consts_name) {
                                                        missing_shifts.push(cid);
                                                    }
                                                }
                                            } else if aargs[0].as_ident().is_some() {
                                                shifts_seen.insert(0);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if col_unpacks == 4 && missing_shifts.len() == 1 {
                    let expected: HashSet<i64> = [0, 7, 14, 21].into_iter().collect();
                    let rem: Vec<i64> = expected.difference(&shifts_seen).copied().collect();
                    if rem.len() == 1 {
                        solved.insert(missing_shifts[0], rem[0] as f64);
                    }
                }
            }
        }
        // 3-stride closure upval descriptor read: `local S, i = I[Z + consts[419]], I[Z + 1]` -> `2`!
        if let Stmt::Local { values, .. } = &stmts[i] {
            if values.len() == 2 {
                if let (
                    Expr::Index { base: b0, key: k0 },
                    Expr::Index { base: b1, key: k1 },
                ) = (values[0].strip_parens(), values[1].strip_parens())
                {
                    if b0.as_ident().is_some() && b0.as_ident() == b1.as_ident() {
                        if let (
                            Some((v0, None, Some(cid))),
                            Some((v1, Some(1), None)),
                        ) = (
                            extract_var_plus_const_or_ref(k0, consts_name),
                            extract_var_plus_const_or_ref(k1, consts_name),
                        ) {
                            if v0 == v1 {
                                solved.insert(cid, 2.0);
                            }
                        }
                    }
                }
            }
        }
        // Closure upval capture kind `if L == consts[459] then e = e or {}; ... {[6]=..., [4]=..., [5]=...}` -> `1`!
        if let Stmt::If { cond, then_body, .. } = &stmts[i] {
            if then_body.len() <= 8
                && then_body.iter().all(|bs| infinite_vm_loop_body(bs).is_none())
            {
                if let Expr::BinOp { op: BinOp::Eq, right, .. } = cond.strip_parens() {
                    if let Some(cid) = match_const_ref(right, consts_name) {
                        let has_3field_uv = then_body.iter().any(|bs| {
                            let mut found = false;
                            scan_exprs_in_stmts(std::slice::from_ref(bs), &mut |e| {
                                if let Expr::Table(fs) = e {
                                    if fs.len() == 3 {
                                        let has_idx4 = fs.iter().any(|f| matches!(f, TableField::KeyVal(k, _) if k.as_i64() == uv_closed));
                                        if has_idx4 {
                                            found = true;
                                        }
                                    }
                                }
                            });
                            found
                        });
                        if has_3field_uv {
                            solved.insert(cid, 1.0);
                        }
                    }
                }
            }
        }
        // `repeat local J = H % 4294967296; if J ~= J then P = 0; break; end; P = J - J % consts[425]; until true;` -> `1`!
        if let Stmt::Repeat { body, .. } = &stmts[i] {
            if body.len() >= 3 && contains_num_in_stmt(&body[0], 4294967296.0) {
                if let Stmt::Assign { values, .. } = &body[2] {
                    if let Some(Expr::BinOp { op: BinOp::Sub, right, .. }) = values.first().map(|e| e.strip_parens()) {
                        if let Expr::BinOp { op: BinOp::Mod, right: mr, .. } = right.strip_parens() {
                            if let Some(cid) = match_const_ref(mr, consts_name) {
                                solved.insert(cid, 1.0);
                            }
                        }
                    }
                }
            }
        }

        // 2h. Expression-level VM idioms (Imul32, DynamicOpUnpack bitwidths, table.move, unpack, upval-cell, for-frame, if-exprs)
        scan_exprs_in_stmt_shallow(&stmts[i], &mut |e| match e {
            // `C[consts[k]][C[5]]` -> `uv_storage` (6), `C[6][C[consts[k]]]` -> `uv_index` (5)!
            Expr::Index { base, key } => {
                if let Expr::Index {
                    base: b_in,
                    key: k_in,
                } = base.strip_parens()
                {
                    if let Expr::Index { base: k_b, key: k_k } = key.strip_parens() {
                        if b_in.as_ident().is_some() && b_in.as_ident() == k_b.as_ident() {
                            if k_k.as_i64() == uv_index {
                                if let (Some(cid), Some(s)) =
                                    (match_const_ref(k_in, consts_name), uv_storage)
                                {
                                    solved.insert(cid, s as f64);
                                }
                            } else if k_in.as_i64() == uv_storage {
                                if let (Some(cid), Some(idx)) =
                                    (match_const_ref(k_k, consts_name), uv_index)
                                {
                                    solved.insert(cid, idx as f64);
                                }
                            }
                        }
                    }
                }
            }
            // Table literals: 3-field upval cell `{[6]=Z, [4]=C[r+consts[477]], [consts[k]]=i}` -> missing of {4,5,6} & `+3`;
            //                 5-field for-frame `{[5]=k, [6]=W, [7]=s, [consts[k]]=b, [8]=O}` -> missing of `for_frame_5`!
            Expr::Table(fs) => {
                if fs.len() == 3 {
                    if let (Some(s), Some(idx), Some(c)) = (uv_storage, uv_index, uv_closed) {
                        let expected: HashSet<i64> = [s, idx, c].into_iter().collect();
                        solve_missing_table_key(fs, &expected, consts_name, solved);
                        // `[4] = C[r + consts[477]]` -> `3` (3-stride upval tuple's vararg length slot)!
                        for f in fs {
                            if let TableField::KeyVal(k, v) = f {
                                if k.as_i64() == Some(c) {
                                    if let Expr::Index { key: ik, .. } = v.strip_parens() {
                                        if let Some((_, None, Some(cid))) =
                                            extract_var_plus_const_or_ref(ik, consts_name)
                                        {
                                            solved.insert(cid, 3.0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if fs.len() == 5 {
                    if let Some(ff) = for_frame_5 {
                        solve_missing_table_key(fs, ff, consts_name, solved);
                    }
                }
            }
            // `C < consts[k] and 7 or (C < 2097152 and 14 or 21)` (any of the 5 constants may be `consts[k]`)!
            Expr::BinOp {
                op: BinOp::Or,
                left,
                right,
            } => {
                if let (
                    Expr::BinOp {
                        op: BinOp::And,
                        left: c1,
                        right: v1,
                    },
                    Expr::BinOp {
                        op: BinOp::Or,
                        left: inner_and,
                        right: v3,
                    },
                ) = (left.strip_parens(), right.strip_parens())
                {
                    if let Expr::BinOp {
                        op: BinOp::And,
                        left: c2,
                        right: v2,
                    } = inner_and.strip_parens()
                    {
                        let r1_opt = match c1.strip_parens() {
                            Expr::BinOp { op: BinOp::Lt, right, .. } => Some(right),
                            _ => None,
                        };
                        let r2_opt = match c2.strip_parens() {
                            Expr::BinOp { op: BinOp::Lt, right, .. } => Some(right),
                            _ => None,
                        };
                        if let (Some(r1), Some(r2)) = (r1_opt, r2_opt) {
                            let match_count = (r1.as_i64() == Some(16384)) as u8
                                + (v1.as_i64() == Some(7)) as u8
                                + (r2.as_i64() == Some(2097152)) as u8
                                + (v2.as_i64() == Some(14)) as u8
                                + (v3.as_i64() == Some(21)) as u8;
                            if match_count >= 3 {
                                if let Some(cid) = match_const_ref(r1, consts_name) {
                                    solved.insert(cid, 16384.0);
                                }
                                if let Some(cid) = match_const_ref(v1, consts_name) {
                                    solved.insert(cid, 7.0);
                                }
                                if let Some(cid) = match_const_ref(r2, consts_name) {
                                    solved.insert(cid, 2097152.0);
                                }
                                if let Some(cid) = match_const_ref(v2, consts_name) {
                                    solved.insert(cid, 14.0);
                                }
                                if let Some(cid) = match_const_ref(v3, consts_name) {
                                    solved.insert(cid, 21.0);
                                }
                            }
                        }
                    }
                }
            }
            // `bit32.band(x, consts[k])` / `bit32.rshift(x, consts[k])` / `table.move` / `unpack`!
            Expr::Call { func, args } => {
                if is_bi(func, BuiltinId::Bit32Band) && args.len() == 2 {
                    if let Some(cid) = match_const_ref(&args[1], consts_name) {
                        // `band(rshift(n, 29), consts[k])` -> `7`; `band(rshift(n, 28), consts[k])` -> `15`; `band(rshift(n, 0/7/14/21), consts[k])` -> `127`
                        if let Expr::Call {
                            func: rf,
                            args: rargs,
                        } = args[0].strip_parens()
                        {
                            if is_bi(rf, BuiltinId::Bit32Rshift) && rargs.len() == 2 {
                                match rargs[1].as_i64() {
                                    Some(29) => {
                                        solved.insert(cid, 7.0);
                                    }
                                    Some(28) => {
                                        solved.insert(cid, 15.0);
                                    }
                                    Some(0 | 7 | 14 | 21) => {
                                        solved.insert(cid, 127.0);
                                    }
                                    _ => {}
                                }
                            } else if is_bi(rf, BuiltinId::Bit32Bxor) && rargs.len() == 2 {
                                // `band(bxor(n, band(rshift(n, 29), 7)), consts[k])` -> `536870911`!
                                if contains_num(&args[0], 29.0) {
                                    solved.insert(cid, 536870911.0);
                                }
                            }
                        } else if contains_num_in_stmt(&stmts[i], 4294967295.0) {
                            // `Imul32`: `band(x, consts[k]), band(y, 4294967295)` or `band(a*b + c*d, consts[k])` (65535)!
                            if contains_num_in_stmt(&stmts[i], 65535.0)
                                || matches!(args[0].strip_parens(), Expr::BinOp { op: BinOp::Add, .. })
                            {
                                if matches!(args[0].strip_parens(), Expr::BinOp { op: BinOp::Add, .. })
                                    || contains_num_in_stmt(&stmts[i], 16.0)
                                {
                                    solved.insert(cid, 65535.0);
                                } else {
                                    solved.insert(cid, 4294967295.0);
                                }
                            } else {
                                solved.insert(cid, 4294967295.0);
                            }
                        } else if contains_num_in_stmt(&stmts[i], 65535.0) {
                            solved.insert(cid, 65535.0);
                        }
                    }
                    // Also `band(rshift(n, consts[k]), 7)` -> `29`, `band(rshift(n, consts[k]), 15)` -> `28`!
                    if let Expr::Call {
                        func: rf,
                        args: rargs,
                    } = args[0].strip_parens()
                    {
                        if is_bi(rf, BuiltinId::Bit32Rshift) && rargs.len() == 2 {
                            if let Some(cid) = match_const_ref(&rargs[1], consts_name) {
                                match args[1].as_i64() {
                                    Some(7) => {
                                        solved.insert(cid, 29.0);
                                    }
                                    Some(15) => {
                                        solved.insert(cid, 28.0);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                } else if is_bi(func, BuiltinId::Bit32Lshift) && args.len() == 2 {
                    // Imul32: `lshift(band(..., 65535), consts[415])` -> `16`!
                    if let Some(cid) = match_const_ref(&args[1], consts_name) {
                        if contains_num(&args[0], 65535.0) {
                            solved.insert(cid, 16.0);
                        }
                    }
                } else if is_bi(func, BuiltinId::Bit32Rshift) && args.len() == 2 {
                    // Imul32: `band(mg, 65535), rshift(mg, consts[224])` -> `16`!
                    if let Some(cid) = match_const_ref(&args[1], consts_name) {
                        if contains_num_in_stmt(&stmts[i], 65535.0) {
                            solved.insert(cid, 16.0);
                        }
                    }
                } else if is_bi(func, BuiltinId::TableMove) && args.len() == 5 {
                    // `table.move(src, 1, count, dst_start, dst)` OR `table.move(Z, pg, pg+hg-1, 1, buf)`!
                    if let Some(cid) = match_const_ref(&args[1], consts_name) {
                        solved.insert(cid, 1.0);
                    }
                    if let Expr::BinOp { op: BinOp::Sub, right, .. } = args[2].strip_parens() {
                        if let Some(cid) = match_const_ref(right, consts_name) {
                            solved.insert(cid, 1.0);
                        }
                    }
                    if let Some(cid) = match_const_ref(&args[3], consts_name) {
                        // `w(Z, pg, pg+hg-1, consts[k], Og)` -> `1`
                        if matches!(args[2].strip_parens(), Expr::BinOp { op: BinOp::Sub, .. }) {
                            solved.insert(cid, 1.0);
                        }
                    }
                } else if (is_bi(func, BuiltinId::TableUnpack) || is_bi(func, BuiltinId::Unpack))
                    && args.len() == 3
                {
                    // `unpack(Z, C + consts[k], C + y)` -> `1`!
                    if let Some((_, None, Some(cid))) =
                        extract_var_plus_const_or_ref(&args[1], consts_name)
                    {
                        solved.insert(cid, 1.0);
                    }
                } else if is_bi(func, BuiltinId::Bit32Bxor) && args.len() == 2 {
                    // `bxor(col[pc], band(bxor(...), consts[k]))` -> `127` (7-bit inline operand mask)
                    for (a, b) in [(&args[0], &args[1]), (&args[1], &args[0])] {
                        if matches!(a.strip_parens(), Expr::Index { .. }) {
                            if let Expr::Call { func: af, args: aargs } = b.strip_parens() {
                                if is_bi(af, BuiltinId::Bit32Band) && aargs.len() == 2 {
                                    if let Some(cid) = match_const_ref(&aargs[1], consts_name) {
                                        if matches!(aargs[0].strip_parens(), Expr::Call { func: xf, .. } if is_bi(xf, BuiltinId::Bit32Bxor)) {
                                            solved.insert(cid, 127.0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // `x * consts[k]` right next to `% 4` (LazyBufferXor) -> `16843009`; `x - x % consts[k]` -> `4`!
            Expr::BinOp {
                op: BinOp::Mul,
                left,
                right,
            } => {
                if let Some(cid) = match_const_ref(right, consts_name)
                    .or_else(|| match_const_ref(left, consts_name))
                {
                    if i + 1 < stmts.len() && contains_num_in_stmt(&stmts[i + 1], 4.0) {
                        solved.insert(cid, 16843009.0);
                    }
                }
            }
            Expr::BinOp {
                op: BinOp::Mod,
                right,
                ..
            } => {
                if let Some(cid) = match_const_ref(right, consts_name) {
                    if i + 1 < stmts.len() && contains_num_in_stmt(&stmts[i + 1], 4.0) {
                        solved.insert(cid, 4.0);
                    } else if contains_num_in_stmt(&stmts[i], 2097152.0)
                        || contains_num_in_stmt(&stmts[i], 16384.0)
                    {
                        // 4-byte varint `Gg % consts[213] * 128 + (Gg - Gg % 128) * 2097152` -> `128`!
                        solved.insert(cid, 128.0);
                    }
                }
            }
            // `if O <= consts[455] then C >= b else C <= b` (stack-VM numeric for-loop direction) -> `0`!
            Expr::IfExpr {
                cond,
                then_expr,
                else_expr,
                ..
            } => {
                if let Expr::BinOp {
                    op: BinOp::Le,
                    right,
                    ..
                } = cond.strip_parens()
                {
                    if matches!(then_expr.strip_parens(), Expr::BinOp { op: BinOp::Ge, .. })
                        && matches!(else_expr.strip_parens(), Expr::BinOp { op: BinOp::Le, .. })
                    {
                        if let Some(cid) = match_const_ref(right, consts_name) {
                            solved.insert(cid, 0.0);
                        }
                    }
                }
                // `x = (if O[2] then G[x+1] - 2 else p[x+1] - consts[341]) + 2` -> `2`!
                if let (
                    Expr::BinOp {
                        op: BinOp::Sub,
                        right: tr,
                        ..
                    },
                    Expr::BinOp {
                        op: BinOp::Sub,
                        right: er,
                        ..
                    },
                ) = (then_expr.strip_parens(), else_expr.strip_parens())
                {
                    if let (Some(k), Some(cid)) = (tr.as_i64(), match_const_ref(er, consts_name)) {
                        solved.insert(cid, k as f64);
                    } else if let (Some(cid), Some(k)) =
                        (match_const_ref(tr, consts_name), er.as_i64())
                    {
                        solved.insert(cid, k as f64);
                    }
                }
            }
            _ => {}
        });

        // Recurse into nested statements!
        match &stmts[i] {
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                solve_vm_stmts_rec(
                    then_body,
                    consts_name,
                    is_bi,
                    uv_storage,
                    uv_index,
                    uv_closed,
                    for_frame_5,
                    chunk_buf_slot,
                    solved,
                );
                for (_, b) in elseifs {
                    solve_vm_stmts_rec(
                        b,
                        consts_name,
                        is_bi,
                        uv_storage,
                        uv_index,
                        uv_closed,
                        for_frame_5,
                        chunk_buf_slot,
                        solved,
                    );
                }
                if let Some(eb) = else_body {
                    solve_vm_stmts_rec(
                        eb,
                        consts_name,
                        is_bi,
                        uv_storage,
                        uv_index,
                        uv_closed,
                        for_frame_5,
                        chunk_buf_slot,
                        solved,
                    );
                }
            }
            Stmt::While { body, .. }
            | Stmt::Repeat { body, .. }
            | Stmt::Do(body)
            | Stmt::ForNum { body, .. }
            | Stmt::ForGen { body, .. } => {
                solve_vm_stmts_rec(
                    body,
                    consts_name,
                    is_bi,
                    uv_storage,
                    uv_index,
                    uv_closed,
                    for_frame_5,
                    chunk_buf_slot,
                    solved,
                );
            }
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                for v in values {
                    if let Expr::Func(fb) = v.strip_parens() {
                        solve_vm_stmts_rec(
                            &fb.body,
                            consts_name,
                            is_bi,
                            uv_storage,
                            uv_index,
                            uv_closed,
                            for_frame_5,
                            chunk_buf_slot,
                            solved,
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

fn solve_missing_table_key(
    fields: &[TableField],
    expected: &HashSet<i64>,
    consts_name: &str,
    solved: &mut HashMap<i64, f64>,
) {
    let mut present: HashSet<i64> = HashSet::new();
    let mut missing_cids: Vec<i64> = Vec::new();
    for f in fields {
        if let TableField::KeyVal(k, _) = f {
            if let Some(n) = k.as_i64() {
                present.insert(n);
            } else if let Some(cid) = match_const_ref(k, consts_name) {
                missing_cids.push(cid);
            }
        }
    }
    if missing_cids.len() == 1 && present.len() + 1 == expected.len() {
        let rem: Vec<i64> = expected.difference(&present).copied().collect();
        if rem.len() == 1 {
            solved.insert(missing_cids[0], rem[0] as f64);
        }
    }
}

fn solve_xorshift_loop_body(
    body: &[Stmt],
    consts_name: &str,
    is_bi: &impl Fn(&Expr, BuiltinId) -> bool,
    solved: &mut HashMap<i64, f64>,
) {
    if body.len() < 4 {
        return;
    }
    // Check if first 3 statements are the xorshift29 step:
    //   0: y = band(bxor(y, lshift(y, 13)), 536870911)
    //   1: y = bxor(y, rshift(y, 13))
    //   2: y = band(bxor(y, lshift(y, 14)), 536870911)
    let is_xs = body[..3].iter().any(|s| contains_num_in_stmt(s, 536870911.0))
        && body[..3].iter().any(|s| contains_num_in_stmt(s, 13.0) || contains_num_in_stmt(s, 14.0));
    if !is_xs {
        return;
    }
    // Statement 0: lshift(..., 13) and band(..., 536870911)
    scan_exprs_in_stmt_shallow(&body[0], &mut |e| {
        if let Expr::Call { func, args } = e {
            if args.len() == 2 {
                if let Some(cid) = match_const_ref(&args[1], consts_name) {
                    if is_bi(func, BuiltinId::Bit32Lshift) {
                        solved.insert(cid, 13.0);
                    } else if is_bi(func, BuiltinId::Bit32Band) {
                        solved.insert(cid, 536870911.0);
                    }
                }
            }
        }
    });
    // Statement 1: rshift(..., 13)
    scan_exprs_in_stmt_shallow(&body[1], &mut |e| {
        if let Expr::Call { func, args } = e {
            if args.len() == 2 && is_bi(func, BuiltinId::Bit32Rshift) {
                if let Some(cid) = match_const_ref(&args[1], consts_name) {
                    solved.insert(cid, 13.0);
                }
            }
        }
    });
    // Statement 2: lshift(..., 14) and band(..., 536870911)
    scan_exprs_in_stmt_shallow(&body[2], &mut |e| {
        if let Expr::Call { func, args } = e {
            if args.len() == 2 {
                if let Some(cid) = match_const_ref(&args[1], consts_name) {
                    if is_bi(func, BuiltinId::Bit32Lshift) {
                        solved.insert(cid, 14.0);
                    } else if is_bi(func, BuiltinId::Bit32Band) {
                        solved.insert(cid, 536870911.0);
                    }
                }
            }
        }
    });
    // Statements 3..: column XORs with shifts `{0, 7, 14, 21}` (or `{0, 7}` in 2-col stack VM) and mask `127`!
    let mut shifts_seen: HashSet<i64> = HashSet::new();
    let mut missing_shift_cids: Vec<i64> = Vec::new();
    let mut col_xor_count = 0usize;
    for s in &body[3..] {
        let mut has_rshift_in_s = false;
        scan_exprs_in_stmt_shallow(s, &mut |e| {
            if let Expr::Call { func, args } = e {
                if args.len() == 2 {
                    if is_bi(func, BuiltinId::Bit32Band) {
                        if let Some(cid) = match_const_ref(&args[1], consts_name) {
                            solved.insert(cid, 127.0);
                        }
                    } else if is_bi(func, BuiltinId::Bit32Rshift) {
                        has_rshift_in_s = true;
                        if let Some(n) = args[1].as_i64() {
                            shifts_seen.insert(n);
                        } else if let Some(cid) = match_const_ref(&args[1], consts_name) {
                            missing_shift_cids.push(cid);
                        }
                    }
                }
            }
        });
        if has_rshift_in_s {
            col_xor_count += 1;
        }
    }
    if missing_shift_cids.len() == 1 {
        let expected: HashSet<i64> = if col_xor_count == 4 {
            [0, 7, 14, 21].into_iter().collect()
        } else if col_xor_count == 2 {
            [0, 7].into_iter().collect()
        } else {
            HashSet::new()
        };
        let rem: Vec<i64> = expected.difference(&shifts_seen).copied().collect();
        if rem.len() == 1 {
            solved.insert(missing_shift_cids[0], rem[0] as f64);
        }
    }
}

fn solve_xorshift_nop_op(
    stmts: &[Stmt],
    consts_name: &str,
    op_col: Option<&str>,
    nop_op: i64,
    solved: &mut HashMap<i64, f64>,
) {
    for i in 0..stmts.len() {
        if i > 0 && matches!(stmts[i - 1], Stmt::ForNum { .. }) {
            let is_xs_for = contains_num_in_stmt(&stmts[i - 1], 536870911.0);
            // LazyBufferXor ends with `for pg = Wg, Og - 1, 1 do writeu8(...) end` followed by
            // 1..=4 column-overwrite statements (`p[o]=...; B[o]=...; x[o]=...; h[o]=NOP;`)!
            let is_lazy_tail = !is_xs_for
                && matches!(
                    &stmts[i - 1],
                    Stmt::ForNum { step: Some(st), body, .. }
                        if st.as_i64() == Some(1) && body.len() == 1 && matches!(body[0], Stmt::Call(_))
                );
            if is_xs_for || is_lazy_tail {
                // Collect up to 4 contiguous `col[pc] = val` statements right after the loop!
                let mut block: Vec<(&str, &Expr)> = Vec::new();
                for s in stmts[i..].iter().take(4) {
                    if let Stmt::Assign { targets, values } = s {
                        if targets.len() == 1 && values.len() == 1 {
                            if let Expr::Index { base, .. } = targets[0].strip_parens() {
                                if let Some(col) = base.as_ident() {
                                    block.push((col, &values[0]));
                                    continue;
                                }
                            }
                        }
                    }
                    break;
                }
                if !block.is_empty() {
                    let has_op_col_nop = op_col.map_or(false, |oc| {
                        block.iter().any(|(c, v)| {
                            *c == oc
                                && (v.as_i64() == Some(nop_op)
                                    || match_const_ref(v, consts_name).is_some())
                        })
                    });
                    for (col, val) in &block {
                        if let Some(cid) = match_const_ref(val, consts_name) {
                            if Some(*col) == op_col || (op_col.is_none() && is_xs_for && block.len() == 1) {
                                solved.insert(cid, nop_op as f64);
                            } else if has_op_col_nop {
                                // Dead operand column of a self-overwritten NOP instruction: safe `0`.
                                solved.insert(cid, 0.0);
                            }
                        }
                    }
                }
            }
        }
        match &stmts[i] {
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                solve_xorshift_nop_op(then_body, consts_name, op_col, nop_op, solved);
                for (_, b) in elseifs {
                    solve_xorshift_nop_op(b, consts_name, op_col, nop_op, solved);
                }
                if let Some(eb) = else_body {
                    solve_xorshift_nop_op(eb, consts_name, op_col, nop_op, solved);
                }
            }
            Stmt::Do(b) => solve_xorshift_nop_op(b, consts_name, op_col, nop_op, solved),
            _ => {}
        }
    }
}

// ============================================================================
// AST Traversal & Substitution Utilities
// ============================================================================

fn contains_num(e: &Expr, target: f64) -> bool {
    let mut found = false;
    scan_expr_rec(e, &mut |x| {
        if let Expr::Num(n) = x {
            if *n == target {
                found = true;
            }
        }
    });
    found
}

fn contains_num_in_stmt(s: &Stmt, target: f64) -> bool {
    let mut found = false;
    scan_exprs_in_stmt_shallow(s, &mut |x| {
        if let Expr::Num(n) = x {
            if *n == target {
                found = true;
            }
        }
    });
    if !found {
        if let Stmt::ForNum { body, .. } | Stmt::While { body, .. } | Stmt::Repeat { body, .. } | Stmt::Do(body) = s {
            for bs in body {
                if contains_num_in_stmt(bs, target) {
                    return true;
                }
            }
        }
    }
    found
}

fn scan_exprs_in_stmts(stmts: &[Stmt], cb: &mut impl FnMut(&Expr)) {
    for s in stmts {
        scan_exprs_in_stmt_shallow(s, cb);
        match s {
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                scan_exprs_in_stmts(then_body, cb);
                for (_, b) in elseifs {
                    scan_exprs_in_stmts(b, cb);
                }
                if let Some(eb) = else_body {
                    scan_exprs_in_stmts(eb, cb);
                }
            }
            Stmt::While { body, .. }
            | Stmt::Repeat { body, .. }
            | Stmt::Do(body)
            | Stmt::ForNum { body, .. }
            | Stmt::ForGen { body, .. } => scan_exprs_in_stmts(body, cb),
            Stmt::LocalFunc { body, .. } | Stmt::FuncDecl { body, .. } => {
                scan_exprs_in_stmts(&body.body, cb);
            }
            _ => {}
        }
    }
}

fn scan_exprs_in_stmt_shallow(s: &Stmt, cb: &mut impl FnMut(&Expr)) {
    match s {
        Stmt::Local { values, .. } | Stmt::Return(values) => {
            for v in values {
                scan_expr_rec(v, cb);
            }
        }
        Stmt::Assign { targets, values } => {
            for t in targets {
                scan_expr_rec(t, cb);
            }
            for v in values {
                scan_expr_rec(v, cb);
            }
        }
        Stmt::CompoundAssign { target, value, .. } => {
            scan_expr_rec(target, cb);
            scan_expr_rec(value, cb);
        }
        Stmt::Call(e) => scan_expr_rec(e, cb),
        Stmt::If { cond, elseifs, .. } => {
            scan_expr_rec(cond, cb);
            for (c, _) in elseifs {
                scan_expr_rec(c, cb);
            }
        }
        Stmt::While { cond, .. } | Stmt::Repeat { cond, .. } => scan_expr_rec(cond, cb),
        Stmt::ForNum {
            start, end, step, ..
        } => {
            scan_expr_rec(start, cb);
            scan_expr_rec(end, cb);
            if let Some(st) = step {
                scan_expr_rec(st, cb);
            }
        }
        Stmt::ForGen { iters, .. } => {
            for it in iters {
                scan_expr_rec(it, cb);
            }
        }
        Stmt::Do(_) | Stmt::LocalFunc { .. } | Stmt::FuncDecl { .. } | Stmt::Break | Stmt::Continue => {}
    }
}

fn scan_expr_rec(e: &Expr, cb: &mut impl FnMut(&Expr)) {
    cb(e);
    match e {
        Expr::BinOp { left, right, .. } => {
            scan_expr_rec(left, cb);
            scan_expr_rec(right, cb);
        }
        Expr::UnOp { expr, .. } | Expr::Paren(expr) | Expr::Field { base: expr, .. } => {
            scan_expr_rec(expr, cb);
        }
        Expr::Index { base, key } => {
            scan_expr_rec(base, cb);
            scan_expr_rec(key, cb);
        }
        Expr::Call { func, args } => {
            scan_expr_rec(func, cb);
            for a in args {
                scan_expr_rec(a, cb);
            }
        }
        Expr::MethodCall { base, args, .. } => {
            scan_expr_rec(base, cb);
            for a in args {
                scan_expr_rec(a, cb);
            }
        }
        Expr::Table(fs) => {
            for f in fs {
                match f {
                    TableField::KeyVal(k, v) => {
                        scan_expr_rec(k, cb);
                        scan_expr_rec(v, cb);
                    }
                    TableField::NameVal(_, v) | TableField::ArrayVal(v) => scan_expr_rec(v, cb),
                }
            }
        }
        Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        } => {
            scan_expr_rec(cond, cb);
            scan_expr_rec(then_expr, cb);
            for (c, t) in elseifs {
                scan_expr_rec(c, cb);
                scan_expr_rec(t, cb);
            }
            scan_expr_rec(else_expr, cb);
        }
        Expr::Func(fb) => scan_exprs_in_stmts(&fb.body, cb),
        _ => {}
    }
}

fn substitute_consts_in_stmts(
    stmts: &mut [Stmt],
    consts_name: &str,
    solved: &HashMap<i64, f64>,
) {
    for s in stmts {
        match s {
            Stmt::Local { values, .. } | Stmt::Return(values) => {
                for v in values {
                    substitute_consts_in_expr(v, consts_name, solved);
                }
            }
            Stmt::Assign { targets, values } => {
                for t in targets {
                    substitute_consts_in_expr(t, consts_name, solved);
                }
                for v in values {
                    substitute_consts_in_expr(v, consts_name, solved);
                }
            }
            Stmt::CompoundAssign { target, value, .. } => {
                substitute_consts_in_expr(target, consts_name, solved);
                substitute_consts_in_expr(value, consts_name, solved);
            }
            Stmt::Call(e) => substitute_consts_in_expr(e, consts_name, solved),
            Stmt::Do(b) => substitute_consts_in_stmts(b, consts_name, solved),
            Stmt::While { cond, body } | Stmt::Repeat { body, cond } => {
                substitute_consts_in_expr(cond, consts_name, solved);
                substitute_consts_in_stmts(body, consts_name, solved);
            }
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                substitute_consts_in_expr(cond, consts_name, solved);
                substitute_consts_in_stmts(then_body, consts_name, solved);
                for (c, b) in elseifs {
                    substitute_consts_in_expr(c, consts_name, solved);
                    substitute_consts_in_stmts(b, consts_name, solved);
                }
                if let Some(eb) = else_body {
                    substitute_consts_in_stmts(eb, consts_name, solved);
                }
            }
            Stmt::ForNum {
                start,
                end,
                step,
                body,
                ..
            } => {
                substitute_consts_in_expr(start, consts_name, solved);
                substitute_consts_in_expr(end, consts_name, solved);
                if let Some(st) = step {
                    substitute_consts_in_expr(st, consts_name, solved);
                }
                substitute_consts_in_stmts(body, consts_name, solved);
            }
            Stmt::ForGen { iters, body, .. } => {
                for it in iters {
                    substitute_consts_in_expr(it, consts_name, solved);
                }
                substitute_consts_in_stmts(body, consts_name, solved);
            }
            Stmt::LocalFunc { body, .. } | Stmt::FuncDecl { body, .. } => {
                substitute_consts_in_stmts(&mut Rc::make_mut(body).body, consts_name, solved);
            }
            Stmt::Break | Stmt::Continue => {}
        }
    }
}

fn substitute_consts_in_expr(e: &mut Expr, consts_name: &str, solved: &HashMap<i64, f64>) {
    if let Some(cid) = match_const_ref(e, consts_name) {
        if let Some(&val) = solved.get(&cid) {
            *e = Expr::Num(val);
            return;
        }
    }
    match e {
        Expr::BinOp { left, right, .. } => {
            substitute_consts_in_expr(left, consts_name, solved);
            substitute_consts_in_expr(right, consts_name, solved);
        }
        Expr::UnOp { expr, .. } | Expr::Paren(expr) | Expr::Field { base: expr, .. } => {
            substitute_consts_in_expr(expr, consts_name, solved);
        }
        Expr::Index { base, key } => {
            substitute_consts_in_expr(base, consts_name, solved);
            substitute_consts_in_expr(key, consts_name, solved);
        }
        Expr::Call { func, args } => {
            substitute_consts_in_expr(func, consts_name, solved);
            for a in args {
                substitute_consts_in_expr(a, consts_name, solved);
            }
        }
        Expr::MethodCall { base, args, .. } => {
            substitute_consts_in_expr(base, consts_name, solved);
            for a in args {
                substitute_consts_in_expr(a, consts_name, solved);
            }
        }
        Expr::Table(fs) => {
            for f in fs {
                match f {
                    TableField::KeyVal(k, v) => {
                        substitute_consts_in_expr(k, consts_name, solved);
                        substitute_consts_in_expr(v, consts_name, solved);
                    }
                    TableField::NameVal(_, v) | TableField::ArrayVal(v) => {
                        substitute_consts_in_expr(v, consts_name, solved);
                    }
                }
            }
        }
        Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        } => {
            substitute_consts_in_expr(cond, consts_name, solved);
            substitute_consts_in_expr(then_expr, consts_name, solved);
            for (c, t) in elseifs {
                substitute_consts_in_expr(c, consts_name, solved);
                substitute_consts_in_expr(t, consts_name, solved);
            }
            substitute_consts_in_expr(else_expr, consts_name, solved);
        }
        Expr::Func(fb) => substitute_consts_in_stmts(&mut Rc::make_mut(fb).body, consts_name, solved),
        _ => {}
    }
}

// ============================================================================
// Test support (doc-hidden): thin wrappers around private solver passes so
// integration tests in `tests/pipeline_tests.rs` can exercise each rule in isolation.
// ============================================================================
#[doc(hidden)]
pub mod test_support {
    use super::*;
    use crate::luau::parse;

    fn parse_fn(src: &str) -> FuncBody {
        let chunk = parse(src.as_bytes()).expect("test snippet must parse");
        match chunk.stmts.into_iter().next() {
            Some(Stmt::LocalFunc { body, .. }) | Some(Stmt::FuncDecl { body, .. }) => (*body).clone(),
            other => panic!("expected function declaration, got {:?}", other),
        }
    }

    fn sorted_map(solved: &HashMap<i64, f64>) -> Vec<(i64, i64)> {
        let mut v: Vec<(i64, i64)> = solved.iter().map(|(&k, &val)| (k, val as i64)).collect();
        v.sort_unstable();
        v
    }

    /// Pass 2: `solve_jit_upval_unpack` on a synthetic Level-1/Level-2 upvalue unpacker.
    pub fn jit_upval_unpack(src: &str) -> Vec<(i64, i64)> {
        let mut fb = parse_fn(src);
        let mut solved = HashMap::new();
        solve_jit_upval_unpack(&mut fb, "consts", &mut solved);
        sorted_map(&solved)
    }

    /// Leaf-counting BST bound solver on a synthetic function body.
    pub fn bst_bounds(src: &str, var: &str) -> Vec<(i64, i64)> {
        let fb = parse_fn(src);
        let tree = build_bst(&fb.body, var, "consts");
        let mut solved = HashMap::new();
        let _ = solve_bst_bounds(&tree, &mut solved);
        sorted_map(&solved)
    }

    /// CFF helper threshold/range detection (exercises shadowed-local handling in `build_bst`).
    pub fn cff_helper_range(src: &str) -> Option<(String, i64, i64, Vec<(i64, i64)>)> {
        let fb = parse_fn(src);
        let mut solved = HashMap::new();
        let (var, lo, hi) = solve_cff_helper_thresholds(&fb, "consts", &mut solved)?;
        Some((var, lo, hi, sorted_map(&solved)))
    }

    /// Full VM-factory const pass (`solve_vm_factory_consts`) with explicit builtin slot bindings.
    pub fn solve_vm_factory(src: &str, builtins: &[(BuiltinId, i64)]) -> Vec<(i64, i64)> {
        let mut fb = parse_fn(src);
        let mut known: HashMap<BuiltinId, Vec<i64>> = HashMap::new();
        for &(bid, slot) in builtins {
            known.entry(bid).or_default().push(slot);
        }
        let bs = |bid: BuiltinId| known.get(&bid).and_then(|v| v.first().copied());
        let mut solved = HashMap::new();
        solve_vm_factory_consts(&mut fb, "consts", &known, &bs, &mut solved);
        sorted_map(&solved)
    }

    /// CFF state-graph solver on a constructed 2-hop split-varint-finish graph
    /// (`VarintByte(depth=2)` -> constref -> `VarintFinish`) plus decoy nodes.
    pub fn cff_two_hop_split_varint_finish() -> Vec<(i64, i64)> {
        let node = |id: i64, kind: CffStateKind| CffStateNode {
            id,
            kind,
            const_offset_cid: None,
            status_code_cid: None,
        };
        let mut states: HashMap<i64, CffStateNode> = HashMap::new();
        // 205: `return p >= 128 and 176 or consts[61], ...` (depth 2 = 3-byte varint)
        states.insert(
            205,
            node(
                205,
                CffStateKind::VarintByte {
                    depth: 2,
                    offset_cid: None,
                    pos_disp_var: Some("G".into()),
                    lt_target: TargetSlot::ConstRef(61),
                    ge_target: TargetSlot::Known(176),
                },
            ),
        );
        // 176: intermediate finish (2-byte, returns continuation status 207)
        states.insert(
            176,
            node(
                176,
                CffStateKind::VarintFinish {
                    bytes: 2,
                    pos_disp_var: Some("y".into()),
                    target: TargetSlot::Known(207),
                },
            ),
        );
        // 44: the unique 3-byte finish whose continuation is 207
        states.insert(
            44,
            node(
                44,
                CffStateKind::VarintFinish {
                    bytes: 3,
                    pos_disp_var: Some("G".into()),
                    target: TargetSlot::Known(207),
                },
            ),
        );
        // Decoys: wrong byte count (2) and wrong continuation (208).
        states.insert(
            45,
            node(
                45,
                CffStateKind::VarintFinish {
                    bytes: 2,
                    pos_disp_var: Some("G".into()),
                    target: TargetSlot::Known(207),
                },
            ),
        );
        states.insert(
            46,
            node(
                46,
                CffStateKind::VarintFinish {
                    bytes: 3,
                    pos_disp_var: Some("G".into()),
                    target: TargetSlot::Known(208),
                },
            ),
        );
        let mut solved = HashMap::new();
        solve_cff_graph_targets(&mut states, 208, None, &mut solved);
        sorted_map(&solved)
    }
}

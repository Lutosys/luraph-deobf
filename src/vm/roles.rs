use std::collections::{HashMap, HashSet};

use crate::deser::{BuiltinId, OuterEntryRole};
use crate::luau::ast::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VmRole {
    RuntimeTable,
    Chunk,
    InitDisp,
    EntryPc,
    StackSize,
    KeysTable,
    LineInfo,
    IntCol(u8),
    ConstCol(u8),
    Upvals,
    RegFile,
    Pc,
    DispId,
    KeyReg(u8), // 0 = KeyH, 1 = KeyL
    Env,
    OpenUpvals,
    VarargUpvals,
    ForStack,
    ForIter,
    ForLimit,
    ForStep,
    ForVar,
    Builtin(BuiltinId),
    ForIterHelper,
    ErrorHandler,
}

#[derive(Debug, Clone)]
pub struct VmFactoryRoles {
    pub factory_key: String,
    /// Map from *effective* (last-occurrence shadowed) Level-1 param name -> argument index in `factory_args`.
    pub param_indices: HashMap<String, usize>,
    /// Semantic role of each active variable name inside the inner dispatcher body.
    pub var_roles: HashMap<String, VmRole>,
    /// Factory arg index for each of the 4 integer columns `0..4`.
    pub int_col_arg_idx: [Option<usize>; 4],
    /// Factory arg index for each of the 4 lazy constant columns `0..4`.
    pub const_col_arg_idx: [Option<usize>; 4],
    /// Variable name for each of the 4 integer columns `0..4`.
    pub int_col_names: [Option<String>; 4],
    /// Variable name for each of the 4 constant columns `0..4`.
    pub const_col_names: [Option<String>; 4],
    pub init_disp_arg_idx: Option<usize>,
    pub entry_pc_arg_idx: Option<usize>,
    pub stack_size_arg_idx: Option<usize>,
    /// Level-1 keys table arg index (e.g. `u = {k1, k2}` in `776fcb`)
    pub keys_arg_idx: Option<usize>,
    /// Level-2 individual key arg indices (e.g. `function(v, C, C, R, F)` where `v=KeyH, C=KeyL` in `0f123e49`)
    pub key_l2_arg_idx: [Option<usize>; 2],
    /// Level-2 upvals table arg index (e.g. `0` in `776fcb`, `3` in `0f123e49`)
    pub upvals_l2_arg_idx: Option<usize>,
    pub chunk_arg_idx: Option<usize>,
    pub line_info_arg_idx: Option<usize>,
    pub is_pcall_wrapped: bool,
    pub for_frame_fields: Option<[i64; 5]>,
    pub upval_cell_slots: UpvalCellSlots,
}

#[derive(Debug, Clone, Copy)]
pub struct UpvalCellSlots {
    pub storage_field: i64,
    pub index_field: i64,
    pub closed_field: i64,
}

impl Default for UpvalCellSlots {
    fn default() -> Self {
        Self {
            storage_field: 6,
            index_field: 5,
            closed_field: 4,
        }
    }
}

pub struct UnwrappedVm<'a> {
    pub level1: &'a FuncBody,
    pub level2: &'a FuncBody,
    pub level3: &'a FuncBody,
    pub disp_stmts: &'a [Stmt],
    pub is_pcall_wrapped: bool,
}

pub fn unwrap_vm_factory<'a>(fb: &'a FuncBody) -> Option<UnwrappedVm<'a>> {
    let level2 = find_returned_inner_func(&fb.body)?;
    let level3 = find_returned_inner_func(&level2.body)?;

    if let Some(pcall_fn) = find_pcall_inner_func(&level3.body) {
        return Some(UnwrappedVm {
            level1: fb,
            level2,
            level3,
            disp_stmts: &pcall_fn.body,
            is_pcall_wrapped: true,
        });
    }

    Some(UnwrappedVm {
        level1: fb,
        level2,
        level3,
        disp_stmts: &level3.body,
        is_pcall_wrapped: false,
    })
}

fn find_returned_inner_func<'a>(stmts: &'a [Stmt]) -> Option<&'a FuncBody> {
    if let Some(Stmt::Return(vals)) = stmts.last() {
        if let Some(first) = vals.first() {
            match first.strip_parens() {
                Expr::Func(fb) => return Some(fb),
                Expr::Ident(name) => {
                    for s in stmts.iter().rev() {
                        match s {
                            Stmt::LocalFunc { name: n, body } if n == name => return Some(body),
                            Stmt::Local { names, values } => {
                                for (i, n) in names.iter().enumerate() {
                                    if n == name {
                                        if let Some(Expr::Func(fb)) =
                                            values.get(i).map(|e| e.strip_parens())
                                        {
                                            return Some(fb);
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn find_pcall_inner_func<'a>(stmts: &'a [Stmt]) -> Option<&'a FuncBody> {
    for s in stmts {
        match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } => {
                for v in values {
                    if let Expr::Call { args, .. } = v.strip_parens() {
                        if let Some(Expr::Func(fb)) = args.first().map(|e| e.strip_parens()) {
                            if has_while_true(&fb.body) {
                                return Some(fb);
                            }
                        }
                    }
                }
            }
            Stmt::Call(Expr::Call { args, .. }) => {
                if let Some(Expr::Func(fb)) = args.first().map(|e| e.strip_parens()) {
                    if has_while_true(&fb.body) {
                        return Some(fb);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn has_while_true(stmts: &[Stmt]) -> bool {
    for s in stmts {
        match s {
            Stmt::While { cond, .. } if matches!(cond.strip_parens(), Expr::Bool(true)) => {
                return true;
            }
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                if has_while_true(then_body)
                    || elseifs.iter().any(|(_, b)| has_while_true(b))
                    || else_body.as_ref().map_or(false, |b| has_while_true(b))
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

#[derive(Debug, Clone)]
enum HeaderVal {
    L1Param(usize),
    L2Param(usize),
    Role(VmRole),
    Unknown,
}

#[derive(Default)]
struct HeaderCaptures {
    keys_param: Option<usize>,
    stack_size_param: Option<usize>,
    init_disp_param: Option<usize>,
    assign_from_l1: HashMap<String, usize>,
    assign_from_l2: HashMap<String, usize>,
}

/// Analyze a VM factory AST with exact sequential lexical scoping across Levels 1, 2, 3
/// AND shadowing-aware dispatcher AST scanning.
pub fn analyze_vm_roles(
    factory_key: &str,
    fb: &FuncBody,
    outer_roles: &HashMap<String, OuterEntryRole>,
) -> Option<VmFactoryRoles> {
    let unwrapped = unwrap_vm_factory(fb)?;

    // 1. Level-1 effective parameters (left-to-right, LAST occurrence wins for duplicate param names!)
    let mut param_indices: HashMap<String, usize> = HashMap::new();
    let mut env: HashMap<String, HeaderVal> = HashMap::new();
    for (idx, name) in unwrapped.level1.params.iter().enumerate() {
        param_indices.insert(name.clone(), idx);
        env.insert(name.clone(), HeaderVal::L1Param(idx));
    }
    let rt_name = unwrapped.level1.params.first()?.clone();
    env.insert(rt_name.clone(), HeaderVal::Role(VmRole::RuntimeTable));

    step_header_stmts(
        &unwrapped.level1.body,
        outer_roles,
        &mut env,
        &mut HeaderCaptures::default(),
    );

    // 2. Level-2 effective parameters (left-to-right, LAST occurrence wins!)
    let mut l2_param_indices: HashMap<String, usize> = HashMap::new();
    for (idx, name) in unwrapped.level2.params.iter().enumerate() {
        l2_param_indices.insert(name.clone(), idx);
        env.insert(name.clone(), HeaderVal::L2Param(idx));
    }
    step_header_stmts(
        &unwrapped.level2.body,
        outer_roles,
        &mut env,
        &mut HeaderCaptures::default(),
    );

    // 3. Level-3 VM entry header: execute sequentially until the first dispatcher / pcall!
    let mut cap = HeaderCaptures::default();
    for stmt in &unwrapped.level3.body {
        match stmt {
            Stmt::Local { names, values } => {
                if values.first().map_or(false, |v| is_pcall_with_while(v)) {
                    break;
                }
                let snap = env.clone();
                for (idx, name) in names.iter().enumerate() {
                    let val = match values.get(idx) {
                        None => HeaderVal::Unknown,
                        Some(v) => eval_header_expr(v, outer_roles, &snap, &mut cap),
                    };
                    match val {
                        HeaderVal::L1Param(pidx) => {
                            cap.assign_from_l1.insert(name.clone(), pidx);
                        }
                        HeaderVal::L2Param(pidx) => {
                            cap.assign_from_l2.insert(name.clone(), pidx);
                        }
                        _ => {}
                    }
                    env.insert(name.clone(), val);
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                // Capture `if t == 153 then _, o, S, ml = U, v, t, C; while true ...`
                if let Expr::BinOp {
                    op: BinOp::Eq,
                    left,
                    right,
                } = cond.strip_parens()
                {
                    if let (Some(l), Some(_)) = (left.as_ident(), right.as_i64()) {
                        if let Some(HeaderVal::L1Param(pidx)) = env.get(l) {
                            cap.init_disp_param = Some(*pidx);
                        }
                    } else if let (Some(_), Some(r)) = (left.as_i64(), right.as_ident()) {
                        if let Some(HeaderVal::L1Param(pidx)) = env.get(r) {
                            cap.init_disp_param = Some(*pidx);
                        }
                    }
                }
                for branch in [Some(then_body.as_slice()), else_body.as_deref()] {
                    if let Some(bstmts) = branch {
                        for is in bstmts {
                            if let Stmt::Assign { targets, values } = is {
                                for (t, v) in targets.iter().zip(values.iter()) {
                                    if let (Some(tn), Some(vn)) = (t.as_ident(), v.as_ident()) {
                                        match env.get(vn) {
                                            Some(HeaderVal::L1Param(pidx)) => {
                                                cap.assign_from_l1.insert(tn.to_string(), *pidx);
                                            }
                                            Some(HeaderVal::L2Param(pidx)) => {
                                                cap.assign_from_l2.insert(tn.to_string(), *pidx);
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            } else if matches!(is, Stmt::While { .. }) {
                                break;
                            }
                        }
                    }
                }
                break;
            }
            Stmt::While { .. } => break,
            _ => {}
        }
    }

    // Build initial `var_roles`, `live_l1_vars`, and `live_l2_vars` strictly from live inner-scope `env`!
    let mut var_roles: HashMap<String, VmRole> = HashMap::new();
    let mut live_l1_vars: HashMap<String, usize> = HashMap::new();
    let mut live_l2_vars: HashMap<String, usize> = HashMap::new();
    for (name, hv) in &env {
        match hv {
            HeaderVal::Role(r) => {
                var_roles.insert(name.clone(), *r);
            }
            HeaderVal::L1Param(pidx) => {
                live_l1_vars.insert(name.clone(), *pidx);
            }
            HeaderVal::L2Param(pidx) => {
                live_l2_vars.insert(name.clone(), *pidx);
            }
            HeaderVal::Unknown => {}
        }
    }

    // Remove inner pcall scratch locals (`local w, H, Y, ...`) if they shadow outer bindings
    if unwrapped.is_pcall_wrapped {
        if let Some(Stmt::Local { names, values }) = unwrapped.disp_stmts.first() {
            if values.is_empty() {
                for n in names {
                    var_roles.remove(n);
                    live_l1_vars.remove(n);
                    live_l2_vars.remove(n);
                }
            }
        }
    }

    // 4. Shadowing-aware scan of dispatcher loops!
    let mut scan = DispScan::default();
    scan_dispatchers_for_roles(
        unwrapped.disp_stmts,
        &live_l1_vars,
        &live_l2_vars,
        &var_roles,
        &mut scan,
    );

    // Resolve `Pc` & `EntryPc`
    let mut entry_pc_arg_idx = None;
    if let Some(ref pcv) = scan.pc_var {
        if let Some(&pidx) = cap.assign_from_l1.get(pcv) {
            entry_pc_arg_idx = Some(pidx);
        } else if let Some(&pidx) = live_l1_vars.get(pcv) {
            entry_pc_arg_idx = Some(pidx);
        }
        var_roles.insert(pcv.clone(), VmRole::Pc);
        live_l1_vars.remove(pcv);
    }

    // Resolve `DispId` & `InitDisp`
    let mut init_disp_arg_idx = cap.init_disp_param;
    if let Some(ref dv) = scan.disp_var {
        if let Some(&pidx) = cap.assign_from_l1.get(dv) {
            init_disp_arg_idx = Some(pidx);
        } else if let Some(&pidx) = live_l1_vars.get(dv) {
            init_disp_arg_idx = Some(pidx);
        }
        var_roles.insert(dv.clone(), VmRole::DispId);
        live_l1_vars.remove(dv);
    }
    if let Some(id_pidx) = init_disp_arg_idx {
        for (vn, &pi) in &live_l1_vars {
            if pi == id_pidx && !var_roles.contains_key(vn) {
                var_roles.insert(vn.clone(), VmRole::InitDisp);
            }
        }
    }

    // Resolve `KeyReg(0)` and `KeyReg(1)` — BOTH from Level-1 `u[1]`/`u[2]`, SMC shifts, AND Level-2 param copies (`o, ml = v, C`)!
    let mut key_l2_arg_idx = [None; 2];
    let mut assigned_keys: Vec<(String, u8)> = var_roles
        .iter()
        .filter_map(|(k, r)| match r {
            VmRole::KeyReg(idx) => Some((k.clone(), *idx)),
            _ => None,
        })
        .collect();
    let mut next_key_idx = assigned_keys.len() as u8;
    for kv in &scan.key_vars {
        if next_key_idx >= 2 {
            break;
        }
        if !assigned_keys.iter().any(|(n, _)| n == kv) {
            var_roles.insert(kv.clone(), VmRole::KeyReg(next_key_idx));
            assigned_keys.push((kv.clone(), next_key_idx));
            next_key_idx += 1;
        }
    }
    // Also pick up any Level-3 local initialized from a Level-2 param (e.g. `ml = C`) that isn't Upvals/Pc/Disp/RegFile!
    if next_key_idx < 2 {
        let mut l2_copied: Vec<(String, usize)> = cap
            .assign_from_l2
            .iter()
            .filter(|(n, _)| {
                !var_roles.contains_key(*n)
                    && !scan.upval_candidates.contains(*n)
                    && !assigned_keys.iter().any(|(k, _)| k == *n)
            })
            .map(|(n, &i)| (n.clone(), i))
            .collect();
        l2_copied.sort_by_key(|(_, i)| *i);
        for (kv, l2i) in l2_copied {
            if next_key_idx >= 2 {
                break;
            }
            var_roles.insert(kv.clone(), VmRole::KeyReg(next_key_idx));
            key_l2_arg_idx[next_key_idx as usize] = Some(l2i);
            assigned_keys.push((kv, next_key_idx));
            next_key_idx += 1;
        }
    }
    for (kv, kidx) in &assigned_keys {
        if key_l2_arg_idx[*kidx as usize].is_none() {
            if let Some(&l2i) = cap.assign_from_l2.get(kv).or_else(|| live_l2_vars.get(kv)) {
                key_l2_arg_idx[*kidx as usize] = Some(l2i);
            }
        }
    }

    // Resolve `Upvals` (from dispatcher usage `U[col[pc]]` or fallback to Level-2 param 0!)
    let mut upvals_l2_arg_idx = None;
    for uv in &scan.upval_candidates {
        if let Some(&l2i) = live_l2_vars.get(uv).or_else(|| cap.assign_from_l2.get(uv)) {
            if !matches!(var_roles.get(uv), Some(VmRole::KeyReg(_))) {
                var_roles.insert(uv.clone(), VmRole::Upvals);
                upvals_l2_arg_idx = Some(l2i);
                break;
            }
        }
    }
    if upvals_l2_arg_idx.is_none() {
        // Fallback: any remaining live Level-2 param not used as a KeyReg
        let mut l2_sorted: Vec<(String, usize)> = live_l2_vars
            .iter()
            .filter(|(n, _)| !var_roles.contains_key(*n) && !cap.assign_from_l2.values().any(|_| false))
            .map(|(n, &i)| (n.clone(), i))
            .collect();
        l2_sorted.sort_by_key(|(_, i)| *i);
        // Exclude Level-2 params that were copied into KeyReg!
        let key_l2_set: HashSet<usize> = key_l2_arg_idx.iter().flatten().copied().collect();
        if let Some((uv_name, l2i)) = l2_sorted.into_iter().find(|(_, i)| !key_l2_set.contains(i)) {
            var_roles.insert(uv_name, VmRole::Upvals);
            upvals_l2_arg_idx = Some(l2i);
        } else if let Some(p0) = unwrapped.level2.params.first() {
            if !var_roles.contains_key(p0) {
                var_roles.insert(p0.clone(), VmRole::Upvals);
                upvals_l2_arg_idx = Some(0);
            }
        }
    }

    // Find `LineInfo` from error-handler call `P(K, D, s, b)` in Level 3 (after pcall)
    let mut line_info_arg_idx = None;
    if unwrapped.is_pcall_wrapped {
        if let Some(li_name) = find_error_handler_line_info(&unwrapped.level3.body, &var_roles) {
            if let Some(&pidx) = live_l1_vars.get(&li_name).or_else(|| param_indices.get(&li_name))
            {
                line_info_arg_idx = Some(pidx);
                if live_l1_vars.contains_key(&li_name) {
                    var_roles.insert(li_name, VmRole::LineInfo);
                }
            }
        }
    }

    // Resolve `Chunk`: MUST be indexed by BOTH [4] and [5] (or in chunk_candidates & NOT indexed by pc!),
    // with exact fallback to Level-1 param index 1!
    let indexed_by_pc_set: HashSet<String> = scan.indexed_by_pc.iter().cloned().collect();
    let mut chunk_arg_idx = None;
    let mut chunk_sorted: Vec<(String, usize)> = scan
        .chunk_candidates
        .iter()
        .filter_map(|c| {
            let pidx = *live_l1_vars.get(c)?;
            if indexed_by_pc_set.contains(c) || var_roles.contains_key(c) {
                return None;
            }
            Some((c.clone(), pidx))
        })
        .collect();
    chunk_sorted.sort_by_key(|(_, pi)| *pi);
    if let Some((cname, pidx)) = chunk_sorted.first() {
        chunk_arg_idx = Some(*pidx);
        var_roles.insert(cname.clone(), VmRole::Chunk);
    } else {
        for (vn, &pidx) in &live_l1_vars {
            if pidx == 1 && !var_roles.contains_key(vn) && !indexed_by_pc_set.contains(vn) {
                chunk_arg_idx = Some(1);
                var_roles.insert(vn.clone(), VmRole::Chunk);
                break;
            }
        }
    }
    if chunk_arg_idx.is_none() {
        chunk_arg_idx = Some(1);
    }

    // Identify the 4 IntCols:
    // Priority 1: `op_cols_seen` (loaded via `local op = col[pc]` in dispatcher heads)
    // Priority 2: `smc_mutated_cols` (mutated inside unshadowed `col[pc_or_y] = ...` in SMC/Xorshift/DynamicOp/LazyBuf)
    // Priority 3: remaining live L1 params indexed by `[pc]` whose `col[pc]` is used as a register index `R[col[pc]]`!
    let mut int_cols: Vec<(String, usize)> = Vec::new();
    let push_int = |c: &str, int_cols: &mut Vec<(String, usize)>| {
        if int_cols.len() >= 4 {
            return;
        }
        if let Some(&pidx) = live_l1_vars.get(c) {
            if !var_roles.contains_key(c) && !int_cols.iter().any(|(n, _)| n == c) {
                int_cols.push((c.to_string(), pidx));
            }
        }
    };
    for c in &scan.op_cols_seen {
        push_int(c, &mut int_cols);
    }
    let mut mut_list: Vec<(String, usize)> = scan
        .mutated_cols
        .iter()
        .filter_map(|c| {
            let pidx = *live_l1_vars.get(c)?;
            if !var_roles.contains_key(c) && indexed_by_pc_set.contains(c) {
                Some((c.clone(), pidx))
            } else {
                None
            }
        })
        .collect();
    mut_list.sort_by_key(|(_, pi)| *pi);
    for (c, _) in mut_list {
        push_int(&c, &mut int_cols);
    }
    let mut reg_idx_list: Vec<(String, usize)> = scan
        .reg_index_cols
        .iter()
        .filter_map(|c| {
            let pidx = *live_l1_vars.get(c)?;
            if !var_roles.contains_key(c) && indexed_by_pc_set.contains(c) {
                Some((c.clone(), pidx))
            } else {
                None
            }
        })
        .collect();
    reg_idx_list.sort_by_key(|(_, pi)| *pi);
    for (c, _) in reg_idx_list {
        push_int(&c, &mut int_cols);
    }
    int_cols.sort_by_key(|(_, pi)| *pi);

    let int_col_set: HashSet<String> = int_cols.iter().map(|(n, _)| n.clone()).collect();
    let mut int_col_arg_idx = [None; 4];
    let mut int_col_names = [None, None, None, None];
    for (slot, (name, pidx)) in int_cols.iter().take(4).enumerate() {
        int_col_arg_idx[slot] = Some(*pidx);
        int_col_names[slot] = Some(name.clone());
        var_roles.insert(name.clone(), VmRole::IntCol(slot as u8));
    }

    // Identify the 4 ConstCols: live L1 params indexed by `[pc]` (or `[pc+k]`) NOT in IntCols or already assigned!
    let mut const_cols: Vec<(String, usize)> = Vec::new();
    for c in &scan.indexed_by_pc {
        if let Some(&pidx) = live_l1_vars.get(c) {
            if !int_col_set.contains(c)
                && !var_roles.contains_key(c)
                && !const_cols.iter().any(|(n, _)| n == c)
                && Some(pidx) != chunk_arg_idx
                && Some(pidx) != cap.keys_param
                && Some(pidx) != cap.stack_size_param
                && Some(pidx) != entry_pc_arg_idx
                && Some(pidx) != init_disp_arg_idx
                && Some(pidx) != line_info_arg_idx
            {
                const_cols.push((c.clone(), pidx));
            }
        }
    }
    const_cols.sort_by_key(|(_, pi)| *pi);
    let mut const_col_arg_idx = [None; 4];
    let mut const_col_names = [None, None, None, None];
    for (slot, (name, pidx)) in const_cols.iter().take(4).enumerate() {
        const_col_arg_idx[slot] = Some(*pidx);
        const_col_names[slot] = Some(name.clone());
        var_roles.insert(name.clone(), VmRole::ConstCol(slot as u8));
    }

    // Detect `ForStack`/`ForIter`/`ForLimit`/`ForStep`/`ForVar` and `OpenUpvals`/`VarargUpvals`/`UpvalCellSlots`
    let mut for_frame_fields = None;
    let mut upval_cell_slots = UpvalCellSlots::default();
    let closure_locals: HashSet<String> = env.keys().cloned().collect();
    let reg_file_var = var_roles
        .iter()
        .find_map(|(k, r)| if *r == VmRole::RegFile { Some(k.clone()) } else { None });
    if let Some(ref rf) = reg_file_var {
        detect_upval_and_for_roles(
            unwrapped.disp_stmts,
            rf,
            &closure_locals,
            &mut var_roles,
            &mut for_frame_fields,
            &mut upval_cell_slots,
        );
    }

    Some(VmFactoryRoles {
        factory_key: factory_key.to_string(),
        param_indices,
        var_roles,
        int_col_arg_idx,
        const_col_arg_idx,
        int_col_names,
        const_col_names,
        init_disp_arg_idx,
        entry_pc_arg_idx,
        stack_size_arg_idx: cap.stack_size_param,
        keys_arg_idx: cap.keys_param,
        key_l2_arg_idx,
        upvals_l2_arg_idx,
        chunk_arg_idx,
        line_info_arg_idx,
        is_pcall_wrapped: unwrapped.is_pcall_wrapped,
        for_frame_fields,
        upval_cell_slots,
    })
}

fn is_pcall_with_while(expr: &Expr) -> bool {
    if let Expr::Call { args, .. } = expr.strip_parens() {
        if let Some(Expr::Func(fb)) = args.first().map(|e| e.strip_parens()) {
            return has_while_true(&fb.body);
        }
    }
    false
}

fn step_header_stmts(
    stmts: &[Stmt],
    outer_roles: &HashMap<String, OuterEntryRole>,
    env: &mut HashMap<String, HeaderVal>,
    cap: &mut HeaderCaptures,
) {
    for stmt in stmts {
        if let Stmt::Local { names, values } = stmt {
            let snap = env.clone();
            for (idx, name) in names.iter().enumerate() {
                let val = match values.get(idx) {
                    None => HeaderVal::Unknown,
                    Some(v) => eval_header_expr(v, outer_roles, &snap, cap),
                };
                match val {
                    HeaderVal::L1Param(pidx) => {
                        cap.assign_from_l1.insert(name.clone(), pidx);
                    }
                    HeaderVal::L2Param(pidx) => {
                        cap.assign_from_l2.insert(name.clone(), pidx);
                    }
                    _ => {}
                }
                env.insert(name.clone(), val);
            }
        }
    }
}

fn eval_header_expr(
    expr: &Expr,
    outer_roles: &HashMap<String, OuterEntryRole>,
    env: &HashMap<String, HeaderVal>,
    cap: &mut HeaderCaptures,
) -> HeaderVal {
    match expr.strip_parens() {
        Expr::Ident(id) => env.get(id).cloned().unwrap_or(HeaderVal::Unknown),
        Expr::Index { base, key } => {
            let Some(bname) = base.as_ident() else {
                return HeaderVal::Unknown;
            };
            match env.get(bname) {
                Some(HeaderVal::Role(VmRole::RuntimeTable)) => {
                    let kstr = if let Some(n) = key.as_i64() {
                        format!("{}", n)
                    } else if let Expr::Str(s) = key.strip_parens() {
                        String::from_utf8_lossy(s).into_owned()
                    } else {
                        return HeaderVal::Unknown;
                    };
                    if let Some(orole) = outer_roles.get(&kstr) {
                        if let Some(r) = outer_role_to_vm_role(orole) {
                            return HeaderVal::Role(r);
                        }
                    }
                    HeaderVal::Unknown
                }
                Some(HeaderVal::L1Param(pidx)) => {
                    if let Some(k) = key.as_i64() {
                        if k == 1 || k == 2 {
                            cap.keys_param = Some(*pidx);
                            return HeaderVal::Role(VmRole::KeyReg((k - 1) as u8));
                        }
                    }
                    HeaderVal::Unknown
                }
                _ => HeaderVal::Unknown,
            }
        }
        Expr::Field { base, field } => {
            if let Some(bname) = base.as_ident() {
                if matches!(env.get(bname), Some(HeaderVal::Role(VmRole::RuntimeTable))) {
                    if let Some(orole) = outer_roles.get(field) {
                        if let Some(r) = outer_role_to_vm_role(orole) {
                            return HeaderVal::Role(r);
                        }
                    }
                }
            }
            HeaderVal::Unknown
        }
        Expr::Call { func, args } => {
            if let Some(fname) = func.as_ident() {
                if matches!(
                    env.get(fname),
                    Some(HeaderVal::Role(VmRole::Builtin(BuiltinId::TableCreate)))
                ) && args.len() == 1
                {
                    if let Some(sz_name) = args[0].as_ident() {
                        if let Some(HeaderVal::L1Param(pidx)) = env.get(sz_name) {
                            cap.stack_size_param = Some(*pidx);
                        }
                    }
                    return HeaderVal::Role(VmRole::RegFile);
                }
            }
            HeaderVal::Unknown
        }
        Expr::BinOp {
            op: BinOp::Eq,
            left,
            right,
        } => {
            if let (Some(l), Some(_)) = (left.as_ident(), right.as_i64()) {
                if let Some(HeaderVal::L1Param(pidx)) = env.get(l) {
                    cap.init_disp_param = Some(*pidx);
                }
            } else if let (Some(_), Some(r)) = (left.as_i64(), right.as_ident()) {
                if let Some(HeaderVal::L1Param(pidx)) = env.get(r) {
                    cap.init_disp_param = Some(*pidx);
                }
            }
            HeaderVal::Unknown
        }
        _ => HeaderVal::Unknown,
    }
}

fn outer_role_to_vm_role(r: &OuterEntryRole) -> Option<VmRole> {
    match r {
        OuterEntryRole::Builtin(BuiltinId::Getfenv) => Some(VmRole::Env),
        OuterEntryRole::Builtin(bid) => Some(VmRole::Builtin(*bid)),
        OuterEntryRole::ForIterHelper => Some(VmRole::ForIterHelper),
        OuterEntryRole::DeserializerMethod => Some(VmRole::ErrorHandler),
        _ => None,
    }
}

fn find_error_handler_line_info(stmts: &[Stmt], roles: &HashMap<String, VmRole>) -> Option<String> {
    for s in stmts {
        match s {
            Stmt::Call(Expr::Call { func, args }) => {
                if let Some(fname) = func.as_ident() {
                    if roles.get(fname) == Some(&VmRole::ErrorHandler) && args.len() == 4 {
                        if let Some(li) = args[3].as_ident() {
                            return Some(li.to_string());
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
                if let Some(x) = find_error_handler_line_info(then_body, roles) {
                    return Some(x);
                }
                for (_, b) in elseifs {
                    if let Some(x) = find_error_handler_line_info(b, roles) {
                        return Some(x);
                    }
                }
                if let Some(eb) = else_body {
                    if let Some(x) = find_error_handler_line_info(eb, roles) {
                        return Some(x);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

#[derive(Default)]
struct DispScan {
    pc_var: Option<String>,
    disp_var: Option<String>,
    op_cols_seen: Vec<String>,
    mutated_cols: HashSet<String>,
    reg_index_cols: HashSet<String>,
    indexed_by_pc: Vec<String>,
    chunk_candidates: HashSet<String>,
    key_vars: Vec<String>,
    upval_candidates: Vec<String>,
}

fn scan_dispatchers_for_roles(
    stmts: &[Stmt],
    live_l1_vars: &HashMap<String, usize>,
    live_l2_vars: &HashMap<String, usize>,
    known_roles: &HashMap<String, VmRole>,
    scan: &mut DispScan,
) {
    let reg_file = known_roles
        .iter()
        .find_map(|(k, r)| if *r == VmRole::RegFile { Some(k.clone()) } else { None })
        .unwrap_or_default();

    for stmt in stmts {
        match stmt {
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                if let Expr::BinOp {
                    op: BinOp::Eq,
                    left,
                    right,
                } = cond.strip_parens()
                {
                    if let (Some(id), Some(_)) = (left.as_ident(), right.as_i64()) {
                        if has_while_true(then_body) {
                            scan.disp_var = Some(id.to_string());
                        }
                    } else if let (Some(_), Some(id)) = (left.as_i64(), right.as_ident()) {
                        if has_while_true(then_body) {
                            scan.disp_var = Some(id.to_string());
                        }
                    }
                }
                scan_dispatchers_for_roles(then_body, live_l1_vars, live_l2_vars, known_roles, scan);
                for (_, b) in elseifs {
                    scan_dispatchers_for_roles(b, live_l1_vars, live_l2_vars, known_roles, scan);
                }
                if let Some(eb) = else_body {
                    scan_dispatchers_for_roles(eb, live_l1_vars, live_l2_vars, known_roles, scan);
                }
            }
            Stmt::While { cond, body } if matches!(cond.strip_parens(), Expr::Bool(true)) => {
                if let Some(last) = body.last() {
                    if let Some(p) = extract_pc_inc_var(last) {
                        scan.pc_var = Some(p);
                    }
                }
                let head_rhs = match body.first() {
                    Some(Stmt::Local { values, .. }) | Some(Stmt::Assign { values, .. }) => {
                        values.first()
                    }
                    _ => None,
                };
                if let Some(Expr::Index { base, key }) = head_rhs.map(|e| e.strip_parens()) {
                    if let Some(col_name) = base.as_ident() {
                        if !scan.op_cols_seen.contains(&col_name.to_string()) {
                            scan.op_cols_seen.push(col_name.to_string());
                        }
                    }
                    if scan.pc_var.is_none() {
                        if let Some(k) = key.as_ident() {
                            scan.pc_var = Some(k.to_string());
                        }
                    }
                }
                let pcv = scan.pc_var.clone().unwrap_or_default();
                let mut shadowed = HashSet::new();
                // The first `local op = col[pc]` declares `op` as shadowed inside the loop body!
                if let Some(Stmt::Local { names, .. }) = body.first() {
                    for n in names {
                        shadowed.insert(n.clone());
                    }
                }
                collect_col_accesses_scoped(
                    &body[1..],
                    &pcv,
                    &reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &mut shadowed,
                    scan,
                );
            }
            _ => {}
        }
    }
}

fn extract_pc_inc_var(stmt: &Stmt) -> Option<String> {
    match stmt {
        Stmt::CompoundAssign {
            target,
            op: CompoundOp::Add,
            value,
        } if value.as_i64() == Some(1) => target.as_ident().map(|s| s.to_string()),
        Stmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
            let t = targets[0].as_ident()?;
            if let Expr::BinOp {
                op: BinOp::Add,
                left,
                right,
            } = values[0].strip_parens()
            {
                if (left.as_ident() == Some(t) && right.as_i64() == Some(1))
                    || (right.as_ident() == Some(t) && left.as_i64() == Some(1))
                {
                    return Some(t.to_string());
                }
            }
            None
        }
        _ => None,
    }
}

fn is_pc_or_pc_plus_const(expr: &Expr, pc_var: &str) -> bool {
    if pc_var.is_empty() {
        return false;
    }
    match expr.strip_parens() {
        Expr::Ident(id) => id == pc_var,
        Expr::BinOp {
            op: BinOp::Add,
            left,
            right,
        } => {
            (left.as_ident() == Some(pc_var) && right.as_i64().is_some())
                || (right.as_ident() == Some(pc_var) && left.as_i64().is_some())
        }
        _ => false,
    }
}

fn collect_col_accesses_scoped(
    stmts: &[Stmt],
    pc_var: &str,
    reg_file: &str,
    live_l1_vars: &HashMap<String, usize>,
    live_l2_vars: &HashMap<String, usize>,
    known_roles: &HashMap<String, VmRole>,
    shadowed: &mut HashSet<String>,
    scan: &mut DispScan,
) {
    let mut local_shadow = shadowed.clone();

    // Detect `disp = col[pc]; pc = col[pc] + 1; break`
    if stmts.len() >= 3 && matches!(stmts.last(), Some(Stmt::Break)) {
        if let Stmt::Assign { targets, values } = &stmts[0] {
            if targets.len() == 1 && values.len() == 1 {
                if let (Some(d), Expr::Index { key, .. }) =
                    (targets[0].as_ident(), values[0].strip_parens())
                {
                    if key.as_ident() == Some(pc_var)
                        && !local_shadow.contains(d)
                        && scan.disp_var.is_none()
                    {
                        scan.disp_var = Some(d.to_string());
                    }
                }
            }
        }
    }

    for stmt in stmts {
        match stmt {
            Stmt::Local { names, values } => {
                // Evaluate RHS BEFORE adding newly declared locals to `local_shadow`!
                for v in values {
                    collect_expr_cols_scoped(
                        v,
                        pc_var,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &local_shadow,
                        scan,
                    );
                }
                for n in names {
                    local_shadow.insert(n.clone());
                }
            }
            Stmt::Assign { targets, values } => {
                for t in targets {
                    if let Expr::Index { base, .. } = t.strip_parens() {
                        if let Some(b) = base.as_ident() {
                            if !local_shadow.contains(b) && live_l1_vars.contains_key(b) {
                                scan.mutated_cols.insert(b.to_string());
                            }
                        }
                    }
                    collect_expr_cols_scoped(
                        t,
                        pc_var,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &local_shadow,
                        scan,
                    );
                }
                for v in values {
                    collect_expr_cols_scoped(
                        v,
                        pc_var,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &local_shadow,
                        scan,
                    );
                }
            }
            Stmt::Return(values) => {
                for v in values {
                    collect_expr_cols_scoped(
                        v,
                        pc_var,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &local_shadow,
                        scan,
                    );
                }
            }
            Stmt::CompoundAssign { target, value, .. } => {
                collect_expr_cols_scoped(
                    target,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
                collect_expr_cols_scoped(
                    value,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
            }
            Stmt::Call(e) => {
                collect_expr_cols_scoped(
                    e,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
            }
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                collect_expr_cols_scoped(
                    cond,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
                collect_col_accesses_scoped(
                    then_body,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &mut local_shadow,
                    scan,
                );
                for (c, b) in elseifs {
                    collect_expr_cols_scoped(
                        c,
                        pc_var,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &local_shadow,
                        scan,
                    );
                    collect_col_accesses_scoped(
                        b,
                        pc_var,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &mut local_shadow,
                        scan,
                    );
                }
                if let Some(eb) = else_body {
                    collect_col_accesses_scoped(
                        eb,
                        pc_var,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &mut local_shadow,
                        scan,
                    );
                }
            }
            Stmt::While { cond, body } | Stmt::Repeat { body, cond } => {
                collect_expr_cols_scoped(
                    cond,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
                collect_col_accesses_scoped(
                    body,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &mut local_shadow,
                    scan,
                );
            }
            Stmt::ForNum {
                var,
                start,
                end,
                step,
                body,
            } => {
                collect_expr_cols_scoped(
                    start,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
                collect_expr_cols_scoped(
                    end,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
                if let Some(s) = step {
                    collect_expr_cols_scoped(
                        s,
                        pc_var,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &local_shadow,
                        scan,
                    );
                }
                let mut fsh = local_shadow.clone();
                fsh.insert(var.clone());
                collect_col_accesses_scoped(
                    body,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &mut fsh,
                    scan,
                );
            }
            Stmt::ForGen { vars, iters, body } => {
                for it in iters {
                    collect_expr_cols_scoped(
                        it,
                        pc_var,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &local_shadow,
                        scan,
                    );
                }
                let mut fsh = local_shadow.clone();
                for v in vars {
                    fsh.insert(v.clone());
                }
                collect_col_accesses_scoped(
                    body,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &mut fsh,
                    scan,
                );
            }
            Stmt::Do(b) => collect_col_accesses_scoped(
                b,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                &mut local_shadow,
                scan,
            ),
            _ => {}
        }
    }
}

fn collect_expr_cols_scoped(
    e: &Expr,
    pc_var: &str,
    reg_file: &str,
    live_l1_vars: &HashMap<String, usize>,
    live_l2_vars: &HashMap<String, usize>,
    known_roles: &HashMap<String, VmRole>,
    shadowed: &HashSet<String>,
    scan: &mut DispScan,
) {
    match e {
        Expr::Index { base, key } => {
            if let Some(b) = base.as_ident() {
                if !shadowed.contains(b) {
                    if live_l1_vars.contains_key(b) {
                        if is_pc_or_pc_plus_const(key, pc_var) {
                            if !scan.indexed_by_pc.contains(&b.to_string()) {
                                scan.indexed_by_pc.push(b.to_string());
                            }
                        } else if matches!(key.as_i64(), Some(1..=16)) {
                            scan.chunk_candidates.insert(b.to_string());
                        }
                    } else if live_l2_vars.contains_key(b) {
                        // Indexing a live Level-2 parameter by `col[pc]` or `slot` -> `Upvals`!
                        if !scan.upval_candidates.contains(&b.to_string()) {
                            scan.upval_candidates.push(b.to_string());
                        }
                    }
                    // If `RegFile[col[pc]]`, then `col` is definitely an `IntCol`!
                    if b == reg_file {
                        if let Expr::Index { base: cb, key: ck } = key.strip_parens() {
                            if let Some(cn) = cb.as_ident() {
                                if !shadowed.contains(cn)
                                    && live_l1_vars.contains_key(cn)
                                    && is_pc_or_pc_plus_const(ck, pc_var)
                                {
                                    scan.reg_index_cols.insert(cn.to_string());
                                }
                            }
                        }
                    }
                }
            }
            collect_expr_cols_scoped(
                base,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
            collect_expr_cols_scoped(
                key,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
        }
        Expr::Call { func, args } => {
            // Detect `rshift(KEY_VAR, 29)` or `rshift(KEY_VAR, 28)` -> KEY_VAR is KeyH / KeyL!
            if let Some(fname) = func.as_ident() {
                if !shadowed.contains(fname)
                    && known_roles.get(fname) == Some(&VmRole::Builtin(BuiltinId::Bit32Rshift))
                    && args.len() == 2
                {
                    if matches!(args[1].as_i64(), Some(29) | Some(28)) {
                        if let Some(kv) = args[0].as_ident() {
                            if !shadowed.contains(kv)
                                && !live_l1_vars.contains_key(kv)
                                && !scan.key_vars.contains(&kv.to_string())
                            {
                                scan.key_vars.push(kv.to_string());
                            }
                        }
                    }
                }
            }
            collect_expr_cols_scoped(
                func,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
            for a in args {
                collect_expr_cols_scoped(
                    a,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    shadowed,
                    scan,
                );
            }
        }
        Expr::BinOp { left, right, .. } => {
            collect_expr_cols_scoped(
                left,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
            collect_expr_cols_scoped(
                right,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
        }
        Expr::UnOp { expr, .. } | Expr::Paren(expr) | Expr::Field { base: expr, .. } => {
            collect_expr_cols_scoped(
                expr,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
        }
        Expr::MethodCall { base, args, .. } => {
            collect_expr_cols_scoped(
                base,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
            for a in args {
                collect_expr_cols_scoped(
                    a,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    shadowed,
                    scan,
                );
            }
        }
        Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        } => {
            collect_expr_cols_scoped(
                cond,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
            collect_expr_cols_scoped(
                then_expr,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
            for (c, t) in elseifs {
                collect_expr_cols_scoped(
                    c,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    shadowed,
                    scan,
                );
                collect_expr_cols_scoped(
                    t,
                    pc_var,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    shadowed,
                    scan,
                );
            }
            collect_expr_cols_scoped(
                else_expr,
                pc_var,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
        }
        Expr::Table(fields) => {
            for f in fields {
                match f {
                    TableField::KeyVal(k, v) => {
                        collect_expr_cols_scoped(
                            k,
                            pc_var,
                            reg_file,
                            live_l1_vars,
                            live_l2_vars,
                            known_roles,
                            shadowed,
                            scan,
                        );
                        collect_expr_cols_scoped(
                            v,
                            pc_var,
                            reg_file,
                            live_l1_vars,
                            live_l2_vars,
                            known_roles,
                            shadowed,
                            scan,
                        );
                    }
                    TableField::NameVal(_, v) | TableField::ArrayVal(v) => {
                        collect_expr_cols_scoped(
                            v,
                            pc_var,
                            reg_file,
                            live_l1_vars,
                            live_l2_vars,
                            known_roles,
                            shadowed,
                            scan,
                        );
                    }
                }
            }
        }
        _ => {}
    }
}

fn detect_upval_and_for_roles(
    stmts: &[Stmt],
    reg_file: &str,
    closure_locals: &HashSet<String>,
    roles: &mut HashMap<String, VmRole>,
    for_frame_fields: &mut Option<[i64; 5]>,
    upval_slots: &mut UpvalCellSlots,
) {
    for i in 0..stmts.len() {
        if let Stmt::CompoundAssign {
            target,
            op: CompoundOp::Add,
            value,
        } = &stmts[i]
        {
            if let (Some(iter_v), Some(step_v)) = (target.as_ident(), value.as_ident()) {
                if let Some(Stmt::Assign { values, .. }) = stmts.get(i + 1) {
                    if let Some(Expr::IfExpr {
                        cond,
                        then_expr,
                        ..
                    }) = values.first().map(|e| e.strip_parens())
                    {
                        if let Expr::BinOp {
                            op: BinOp::Le,
                            left,
                            right,
                        } = cond.strip_parens()
                        {
                            if left.as_ident() == Some(step_v) && right.as_i64() == Some(0) {
                                if let Expr::BinOp {
                                    op: BinOp::Ge,
                                    left: tl,
                                    right: tr,
                                } = then_expr.strip_parens()
                                {
                                    if tl.as_ident() == Some(iter_v) {
                                        if let Some(lim_v) = tr.as_ident() {
                                            roles.insert(iter_v.to_string(), VmRole::ForIter);
                                            roles.insert(step_v.to_string(), VmRole::ForStep);
                                            roles.insert(lim_v.to_string(), VmRole::ForLimit);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Stmt::Assign { targets, values } = &stmts[i] {
            if targets.len() == 4 && values.len() == 4 {
                if let Some(Stmt::Assign {
                    targets: t2,
                    values: v2,
                }) = stmts.get(i + 1)
                {
                    if t2.len() == 1 && v2.len() == 1 {
                        if let (Some(fs_name), Expr::Index { base, key }) =
                            (t2[0].as_ident(), v2[0].strip_parens())
                        {
                            if base.as_ident() == Some(fs_name) {
                                if let Some(next_k) = key.as_i64() {
                                    let all_from_fs = values.iter().all(|v| {
                                        matches!(v.strip_parens(), Expr::Index { base: b, .. } if b.as_ident() == Some(fs_name))
                                    });
                                    if all_from_fs {
                                        roles.insert(fs_name.to_string(), VmRole::ForStack);
                                        let mut flds = [0i64; 5];
                                        flds[4] = next_k;
                                        for (ti, tgt) in targets.iter().enumerate() {
                                            let Some(tname) = tgt.as_ident() else { continue };
                                            let k = match values[ti].strip_parens() {
                                                Expr::Index { key, .. } => key.as_i64().unwrap_or(0),
                                                _ => 0,
                                            };
                                            match roles.get(tname) {
                                                Some(VmRole::ForIter) => flds[0] = k,
                                                Some(VmRole::ForLimit) => flds[1] = k,
                                                Some(VmRole::ForStep) => flds[2] = k,
                                                _ => {
                                                    roles.insert(tname.to_string(), VmRole::ForVar);
                                                    flds[3] = k;
                                                }
                                            }
                                        }
                                        *for_frame_fields = Some(flds);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if targets.len() == 1 && values.len() == 1 && i + 4 < stmts.len() {
                if let (Some(fs_name), Expr::Index { base, key }) = (
                    match &stmts[i + 4] {
                        Stmt::Assign { targets: t, .. } if t.len() == 1 => t[0].as_ident(),
                        _ => None,
                    },
                    match &stmts[i + 4] {
                        Stmt::Assign { values: v, .. } if v.len() == 1 => v[0].strip_parens(),
                        _ => &Expr::Nil,
                    },
                ) {
                    if base.as_ident() == Some(fs_name) {
                        if let Some(next_k) = key.as_i64() {
                            let mut ok = true;
                            let mut pairs = Vec::new();
                            for j in 0..4 {
                                if let Stmt::Assign {
                                    targets: tj,
                                    values: vj,
                                } = &stmts[i + j]
                                {
                                    if tj.len() == 1 && vj.len() == 1 {
                                        if let (Some(tn), Expr::Index { base: bj, key: kj }) =
                                            (tj[0].as_ident(), vj[0].strip_parens())
                                        {
                                            if bj.as_ident() == Some(fs_name) {
                                                if let Some(kn) = kj.as_i64() {
                                                    pairs.push((tn.to_string(), kn));
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                                ok = false;
                                break;
                            }
                            if ok {
                                roles.insert(fs_name.to_string(), VmRole::ForStack);
                                let mut flds = [0i64; 5];
                                flds[4] = next_k;
                                for (tn, kn) in pairs {
                                    match roles.get(&tn) {
                                        Some(VmRole::ForIter) => flds[0] = kn,
                                        Some(VmRole::ForLimit) => flds[1] = kn,
                                        Some(VmRole::ForStep) => flds[2] = kn,
                                        _ => {
                                            roles.insert(tn, VmRole::ForVar);
                                            flds[3] = kn;
                                        }
                                    }
                                }
                                *for_frame_fields = Some(flds);
                            }
                        }
                    }
                }
            }
        }

        if let Stmt::If {
            cond, then_body, ..
        } = &stmts[i]
        {
            if let Some(tbl_var) = cond.as_ident() {
                if let Some(Stmt::ForGen {
                    vars,
                    iters,
                    body: fbody,
                }) = then_body.first()
                {
                    if iters.len() >= 2 && iters[1].as_ident() == Some(tbl_var) {
                        if vars.len() == 1 {
                            if closure_locals.contains(tbl_var) && !roles.contains_key(tbl_var) {
                                roles.insert(tbl_var.to_string(), VmRole::OpenUpvals);
                            }
                            extract_open_upval_slots(fbody, reg_file, upval_slots);
                        } else if vars.len() == 2 {
                            if closure_locals.contains(tbl_var) && !roles.contains_key(tbl_var) {
                                roles.insert(tbl_var.to_string(), VmRole::VarargUpvals);
                            }
                        }
                    }
                }
            }
            if i > 0 {
                if let Stmt::Local { names, values } = &stmts[i - 1] {
                    if names.len() == 2 && values.len() == 2 {
                        if let (Some(w_name), Some(m_name)) =
                            (values[0].as_ident(), values[1].as_ident())
                        {
                            if cond.as_ident() == Some(names[0].as_str()) {
                                if let Some(Stmt::ForGen {
                                    vars, body: fbody, ..
                                }) = then_body.first()
                                {
                                    if vars.len() == 1 {
                                        if closure_locals.contains(w_name) {
                                            roles.insert(w_name.to_string(), VmRole::OpenUpvals);
                                        }
                                        if closure_locals.contains(m_name) {
                                            roles.insert(m_name.to_string(), VmRole::VarargUpvals);
                                        }
                                        extract_open_upval_slots(fbody, reg_file, upval_slots);
                                    }
                                }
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
                detect_upval_and_for_roles(then_body, reg_file, closure_locals, roles, for_frame_fields, upval_slots);
                for (_, b) in elseifs {
                    detect_upval_and_for_roles(b, reg_file, closure_locals, roles, for_frame_fields, upval_slots);
                }
                if let Some(eb) = else_body {
                    detect_upval_and_for_roles(eb, reg_file, closure_locals, roles, for_frame_fields, upval_slots);
                }
            }
            Stmt::While { body, .. }
            | Stmt::Repeat { body, .. }
            | Stmt::Do(body)
            | Stmt::ForNum { body, .. }
            | Stmt::ForGen { body, .. } => {
                detect_upval_and_for_roles(body, reg_file, closure_locals, roles, for_frame_fields, upval_slots);
            }
            _ => {}
        }
    }
}

fn extract_open_upval_slots(stmts: &[Stmt], reg_file: &str, slots: &mut UpvalCellSlots) {
    for s in stmts {
        match s {
            Stmt::If { then_body, .. } => extract_open_upval_slots(then_body, reg_file, slots),
            Stmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
                if let Expr::Index { base, key } = targets[0].strip_parens() {
                    let Some(uname) = base.as_ident() else { continue };
                    let Some(k) = key.as_i64() else { continue };
                    match values[0].strip_parens() {
                        Expr::Ident(v) if v == uname => slots.storage_field = k,
                        Expr::Index { base: rb, .. } if rb.as_ident() == Some(reg_file) => {
                            slots.closed_field = k;
                        }
                        Expr::Num(n) if n.fract() == 0.0 => slots.index_field = k,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
}

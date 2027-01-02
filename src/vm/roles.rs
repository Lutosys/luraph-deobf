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
    StackPtr,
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
pub struct StackShadowKey {
    pub disp_id: u32,
    pub shadow_name: String,
    pub alias_name: String,
    pub l2_arg_idx: usize,
    /// Secondary scoped local (e.g. `f = l` in `local c, f = y, l`) tracked as KeyReg(2).
    pub extra_name: String,
    /// Which outer key register initializes `extra_name` (usually KeyReg(0)).
    pub extra_key_src: Option<u8>,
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
    pub key_l2_arg_idx: [Option<usize>; 3],
    /// Level-2 upvals table arg index (e.g. `0` in `776fcb`, `3` in `0f123e49`)
    pub upvals_l2_arg_idx: Option<usize>,
    pub chunk_arg_idx: Option<usize>,
    pub line_info_arg_idx: Option<usize>,
    pub is_pcall_wrapped: bool,
    pub for_frame_fields: Option<[i64; 5]>,
    pub upval_cell_slots: UpvalCellSlots,
    /// True for Luraph stack-VM factories (explicit operand stack + stack pointer role).
    pub is_stack_vm: bool,
    /// Factory arg index supplying the initial stack top / frame base `g`.
    pub stack_top_arg_idx: Option<usize>,
    /// Level-1 arg indices array (effective param name -> arg idx).
    pub stack_ptr_name: Option<String>,
    /// Optional per-dispatcher shadowed local key pair (e.g. factory 111 `Y==184`:
    /// `C = c; local c, f = y, l`, where `c` is initialized from an L2 arg).
    pub stack_shadow_key: Option<StackShadowKey>,
    /// All per-dispatcher shadowed local key declarations (`if disp == D then local d = L; ...`).
    pub disp_shadow_keys: Vec<StackShadowKey>,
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
        if crate::stage1::infinite_vm_loop_body(s).is_some() {
            return true;
        }
        if let Stmt::If {
            then_body,
            elseifs,
            else_body,
            ..
        } = s
        {
            if has_while_true(then_body)
                || elseifs.iter().any(|(_, b)| has_while_true(b))
                || else_body.as_ref().map_or(false, |b| has_while_true(b))
            {
                return true;
            }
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
                            } else if crate::stage1::infinite_vm_loop_body(is).is_some() {
                                break;
                            }
                        }
                    }
                }
                break;
            }
            s if crate::stage1::infinite_vm_loop_body(s).is_some() => break,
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
    let mut key_l2_arg_idx = [None; 3];
    let mut assigned_keys: Vec<(String, u8)> = var_roles
        .iter()
        .filter_map(|(k, r)| match r {
            VmRole::KeyReg(idx) => Some((k.clone(), *idx)),
            _ => None,
        })
        .collect();
    let mut next_key_idx = assigned_keys.len() as u8;
    for kv in &scan.key_vars {
        if next_key_idx >= 3 {
            break;
        }
        if !assigned_keys.iter().any(|(n, _)| n == kv) {
            var_roles.insert(kv.clone(), VmRole::KeyReg(next_key_idx));
            assigned_keys.push((kv.clone(), next_key_idx));
            next_key_idx += 1;
        }
    }
    // Also pick up any Level-3 local initialized from a Level-2 param (e.g. `ml = C`) that isn't Upvals/Pc/Disp/RegFile!
    if next_key_idx < 3 {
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
            if next_key_idx >= 3 {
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

    // Detect per-dispatcher shadowed local key pairs in `if Y == <disp>` blocks
    // (factory 111 pattern: `C = c; local c, f = y, l; while true do ...`, register-VM
    // `if i == 139 then local d = L; while true do ...` where `d` shadows an outer ConstCol,
    // and assignment-initialized key reuse `if b == 162 then D = a; while true do ...` where
    // another dispatcher reuses `D` for a different role such as `ForVar`).
    let mut disp_shadow_keys: Vec<StackShadowKey> = Vec::new();
    if let Some(disp_var) = scan.disp_var.as_ref() {
        collect_disp_shadow_keys(
            unwrapped.disp_stmts,
            disp_var,
            &live_l2_vars,
            &cap.assign_from_l2,
            &var_roles,
            &mut key_l2_arg_idx,
            &mut disp_shadow_keys,
        );
    }
    let stack_shadow_key = disp_shadow_keys.first().cloned();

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
    if chunk_arg_idx.is_none()
        && !live_l1_vars
            .iter()
            .any(|(vn, &pidx)| pidx == 1 && indexed_by_pc_set.contains(vn))
    {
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
            if !var_roles.contains_key(c)
                && !int_cols.iter().any(|(n, pi)| n == c || *pi == pidx)
            {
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
    let int_col_pidxs: HashSet<usize> = int_cols.iter().map(|(_, p)| *p).collect();
    let mut int_col_arg_idx = [None; 4];
    let mut int_col_names = [None, None, None, None];
    for (slot, (name, pidx)) in int_cols.iter().take(4).enumerate() {
        int_col_arg_idx[slot] = Some(*pidx);
        int_col_names[slot] = Some(name.clone());
        var_roles.insert(name.clone(), VmRole::IntCol(slot as u8));
        // Propagate the same IntCol role to any live L1 parameter/alias sharing `pidx`
        // (e.g. `local bLy = d; ... P[wIg[izJ]] = d`).
        for (vn, &vpi) in &live_l1_vars {
            if vpi == *pidx && !var_roles.contains_key(vn) {
                var_roles.insert(vn.clone(), VmRole::IntCol(slot as u8));
            }
        }
    }

    // Identify the 4 ConstCols: live L1 params indexed by `[pc]` (or `[pc+k]`) NOT in IntCols or already assigned!
    let mut const_cols: Vec<(String, usize)> = Vec::new();
    for c in &scan.indexed_by_pc {
        if let Some(&pidx) = live_l1_vars.get(c) {
            if !int_col_set.contains(c)
                && !int_col_pidxs.contains(&pidx)
                && !var_roles.contains_key(c)
                && !const_cols.iter().any(|(n, pi)| n == c || *pi == pidx)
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
        for (vn, &vpi) in &live_l1_vars {
            if vpi == *pidx && !var_roles.contains_key(vn) {
                var_roles.insert(vn.clone(), VmRole::ConstCol(slot as u8));
            }
        }
    }

    // Detect Stack-VM stack pointer role: the most frequently used bare identifier indexing
    // the RegFile stack table (`C[b]`, `C[b - 1]`, ...) that is not already a known role.
    let mut stack_ptr_name: Option<String> = None;
    let mut stack_top_arg_idx: Option<usize> = None;
    if let Some(reg_file_name) = var_roles
        .iter()
        .find_map(|(k, r)| if *r == VmRole::RegFile { Some(k.clone()) } else { None })
    {
        let mut counts: HashMap<String, usize> = HashMap::new();
        count_stack_ptr_keys(unwrapped.disp_stmts, &reg_file_name, &var_roles, &mut counts);
        let mut cands: Vec<(String, usize)> = counts
            .into_iter()
            .filter(|(k, c)| *c >= 5 && !var_roles.contains_key(k) && !param_indices.contains_key(k))
            .collect();
        cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (sp_name, _) in cands {
            if let Some(arg_idx) = find_stack_top_arg_idx(&unwrapped.level3.body, &sp_name, &env) {
                var_roles.insert(sp_name.clone(), VmRole::StackPtr);
                stack_top_arg_idx = Some(arg_idx);
                stack_ptr_name = Some(sp_name);
                break;
            }
        }
    }
    let is_stack_vm = stack_ptr_name.is_some();

    // Detect `ForStack`/`ForIter`/`ForLimit`/`ForStep`/`ForVar` and `OpenUpvals`/`VarargUpvals`/`UpvalCellSlots`
    let mut for_frame_fields = None;
    let mut upval_cell_slots = UpvalCellSlots::default();
    let closure_locals: HashSet<String> = env.keys().cloned().collect();
    let reg_file_var = var_roles
        .iter()
        .find_map(|(k, r)| if *r == VmRole::RegFile { Some(k.clone()) } else { None });
    if let Some(ref rf) = reg_file_var {
        // Pass 1: discover ForIter / ForLimit / ForStep and OpenUpvals / VarargUpvals first so
        // Pass 2 can map ForPop fields (ForIter/ForLimit/ForStep/ForVar/ForStack) regardless of
        // handler order in the dispatch tree.
        detect_upval_and_for_roles(
            unwrapped.disp_stmts,
            rf,
            &closure_locals,
            &mut var_roles,
            &mut for_frame_fields,
            &mut upval_cell_slots,
            false,
        );
        detect_upval_and_for_roles(
            unwrapped.disp_stmts,
            rf,
            &closure_locals,
            &mut var_roles,
            &mut for_frame_fields,
            &mut upval_cell_slots,
            true,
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
        is_stack_vm,
        stack_top_arg_idx,
        stack_ptr_name,
        stack_shadow_key,
        disp_shadow_keys,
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
            s if crate::stage1::infinite_vm_loop_body(s).is_some() => {
                let body = crate::stage1::infinite_vm_loop_body(s).unwrap();
                if let Some(last) = body.last() {
                    if let Some(p) = extract_pc_inc_var(last) {
                        scan.pc_var = Some(p);
                    }
                }
                // Check for optional per-iteration PC alias at loop head:
                //   `local izJ = C; local Z_, q_ = (bLy)[izJ]; ...`
                let mut pc_alias_opt: Option<(String, String)> = None;
                if body.len() >= 2 {
                    if let Stmt::Local { names, values } = &body[0] {
                        if names.len() == 1 && values.len() == 1 {
                            if let Some(src_pc) = values[0].as_ident() {
                                let matches_pc = scan
                                    .pc_var
                                    .as_deref()
                                    .map_or(true, |pv| pv == src_pc);
                                if matches_pc {
                                    let second_rhs = match &body[1] {
                                        Stmt::Local { values, .. }
                                        | Stmt::Assign { values, .. } => values.first(),
                                        _ => None,
                                    };
                                    if let Some(Expr::Index { key, .. }) =
                                        second_rhs.map(|e| e.strip_parens())
                                    {
                                        if key.as_ident() == Some(names[0].as_str()) {
                                            pc_alias_opt =
                                                Some((names[0].clone(), src_pc.to_string()));
                                            if scan.pc_var.is_none() {
                                                scan.pc_var = Some(src_pc.to_string());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let op_stmt_idx = if pc_alias_opt.is_some() { 1 } else { 0 };
                let head_rhs = match body.get(op_stmt_idx) {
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
                        if live_l1_vars.contains_key(col_name)
                            && !scan.indexed_by_pc.contains(&col_name.to_string())
                        {
                            scan.indexed_by_pc.push(col_name.to_string());
                        }
                    }
                    if scan.pc_var.is_none() {
                        if let Some(k) = key.as_ident() {
                            scan.pc_var = Some(k.to_string());
                        }
                    }
                }
                let mut pc_aliases: HashSet<String> = HashSet::new();
                if let Some(ref pcv) = scan.pc_var {
                    pc_aliases.insert(pcv.clone());
                }
                let mut shadowed = HashSet::new();
                if let Some((ref alias_name, _)) = pc_alias_opt {
                    pc_aliases.insert(alias_name.clone());
                    shadowed.insert(alias_name.clone());
                }
                // The `local op = col[pc]` stmt declares `op` (and any sibling scratch locals) as shadowed inside the loop body!
                if let Some(Stmt::Local { names, .. }) = body.get(op_stmt_idx) {
                    for n in names {
                        shadowed.insert(n.clone());
                    }
                }
                let scan_start = (op_stmt_idx + 1).min(body.len());
                collect_col_accesses_scoped(
                    &body[scan_start..],
                    &pc_aliases,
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

fn is_pc_or_pc_plus_const(expr: &Expr, pc_aliases: &HashSet<String>) -> bool {
    if pc_aliases.is_empty() {
        return false;
    }
    match expr.strip_parens() {
        Expr::Ident(id) => pc_aliases.contains(id),
        Expr::BinOp {
            op: BinOp::Add,
            left,
            right,
        } => {
            (left.as_ident().map_or(false, |id| pc_aliases.contains(id))
                && right.as_i64().is_some())
                || (right.as_ident().map_or(false, |id| pc_aliases.contains(id))
                    && left.as_i64().is_some())
        }
        _ => false,
    }
}

fn collect_col_accesses_scoped(
    stmts: &[Stmt],
    pc_aliases: &HashSet<String>,
    reg_file: &str,
    live_l1_vars: &HashMap<String, usize>,
    live_l2_vars: &HashMap<String, usize>,
    known_roles: &HashMap<String, VmRole>,
    shadowed: &mut HashSet<String>,
    scan: &mut DispScan,
) {
    let mut local_shadow = shadowed.clone();
    let mut local_pc_aliases = pc_aliases.clone();

    // Detect `disp = col[pc]; pc = col[pc] + 1; break`
    if stmts.len() >= 3 && matches!(stmts.last(), Some(Stmt::Break)) {
        if let Stmt::Assign { targets, values } = &stmts[0] {
            if targets.len() == 1 && values.len() == 1 {
                if let (Some(d), Expr::Index { key, .. }) =
                    (targets[0].as_ident(), values[0].strip_parens())
                {
                    if key
                        .as_ident()
                        .map_or(false, |id| local_pc_aliases.contains(id))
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
                        &local_pc_aliases,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &local_shadow,
                        scan,
                    );
                }
                let prev_pc = local_pc_aliases.clone();
                for (i, n) in names.iter().enumerate() {
                    local_shadow.insert(n.clone());
                    let is_pc_copy = values
                        .get(i)
                        .and_then(|v| v.as_ident())
                        .map_or(false, |src| prev_pc.contains(src));
                    if is_pc_copy {
                        local_pc_aliases.insert(n.clone());
                    } else {
                        local_pc_aliases.remove(n);
                    }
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
                        &local_pc_aliases,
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
                        &local_pc_aliases,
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
                        &local_pc_aliases,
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
                    &local_pc_aliases,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
                collect_expr_cols_scoped(
                    value,
                    &local_pc_aliases,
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
                    &local_pc_aliases,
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
                    &local_pc_aliases,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
                collect_col_accesses_scoped(
                    then_body,
                    &local_pc_aliases,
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
                        &local_pc_aliases,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &local_shadow,
                        scan,
                    );
                    collect_col_accesses_scoped(
                        b,
                        &local_pc_aliases,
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
                        &local_pc_aliases,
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
                    &local_pc_aliases,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
                collect_col_accesses_scoped(
                    body,
                    &local_pc_aliases,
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
                    &local_pc_aliases,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    &local_shadow,
                    scan,
                );
                collect_expr_cols_scoped(
                    end,
                    &local_pc_aliases,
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
                        &local_pc_aliases,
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
                let mut fpc = local_pc_aliases.clone();
                fpc.remove(var);
                collect_col_accesses_scoped(
                    body,
                    &fpc,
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
                        &local_pc_aliases,
                        reg_file,
                        live_l1_vars,
                        live_l2_vars,
                        known_roles,
                        &local_shadow,
                        scan,
                    );
                }
                let mut fsh = local_shadow.clone();
                let mut fpc = local_pc_aliases.clone();
                for v in vars {
                    fsh.insert(v.clone());
                    fpc.remove(v);
                }
                collect_col_accesses_scoped(
                    body,
                    &fpc,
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
                &local_pc_aliases,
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
    pc_aliases: &HashSet<String>,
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
                        if is_pc_or_pc_plus_const(key, pc_aliases) {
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
                                    && is_pc_or_pc_plus_const(ck, pc_aliases)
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
                pc_aliases,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
            collect_expr_cols_scoped(
                key,
                pc_aliases,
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
                pc_aliases,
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
                    pc_aliases,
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
                pc_aliases,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
            collect_expr_cols_scoped(
                right,
                pc_aliases,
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
                pc_aliases,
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
                pc_aliases,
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
                    pc_aliases,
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
                pc_aliases,
                reg_file,
                live_l1_vars,
                live_l2_vars,
                known_roles,
                shadowed,
                scan,
            );
            collect_expr_cols_scoped(
                then_expr,
                pc_aliases,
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
                    pc_aliases,
                    reg_file,
                    live_l1_vars,
                    live_l2_vars,
                    known_roles,
                    shadowed,
                    scan,
                );
                collect_expr_cols_scoped(
                    t,
                    pc_aliases,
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
                pc_aliases,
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
                            pc_aliases,
                            reg_file,
                            live_l1_vars,
                            live_l2_vars,
                            known_roles,
                            shadowed,
                            scan,
                        );
                        collect_expr_cols_scoped(
                            v,
                            pc_aliases,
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
                            pc_aliases,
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
    detect_for_pop: bool,
) {
    for i in 0..stmts.len() {
        if !detect_for_pop {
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
            // Detect ForGenPrep:
            //   FS = {[k1]=FS, ...}; (5-field self-linked table)
            //   ..., coro = ..., wrap(helper);
            //   coro(RT, R[b], R[b+1], R[b+2]);
            //   ITER = coro;
            //   VAR = int_col[pc];
            //   PC = int_col[pc];
            if let Stmt::Assign { targets, values } = &stmts[i] {
                let self_table_fs = targets.iter().zip(values.iter()).find_map(|(t, v)| {
                    let fs = t.as_ident()?;
                    if !closure_locals.contains(fs) {
                        return None;
                    }
                    let Expr::Table(fields) = v.strip_parens() else {
                        return None;
                    };
                    if fields.len() != 5 {
                        return None;
                    }
                    let has_self = fields.iter().any(|f| match f {
                        TableField::KeyVal(_, fv) | TableField::NameVal(_, fv) | TableField::ArrayVal(fv) => {
                            fv.as_ident() == Some(fs)
                        }
                    });
                    if has_self { Some(fs.to_string()) } else { None }
                });
                if let Some(fs) = self_table_fs {
                    if let Some((call_rel, coro_tmp)) = stmts[i + 1..].iter().enumerate().find_map(|(off, s)| {
                        let Stmt::Call(Expr::Call { func, args }) = s else {
                            return None;
                        };
                        if args.len() != 4 {
                            return None;
                        }
                        let cn = func.as_ident()?;
                        let primes_regs = args[1..4].iter().all(|a| {
                            matches!(a.strip_parens(), Expr::Index { base, .. } if base.as_ident() == Some(reg_file))
                        });
                        if primes_regs {
                            Some((i + 1 + off, cn.to_string()))
                        } else {
                            None
                        }
                    }) {
                        let coro_from_call = stmts[i + 1..call_rel].iter().any(|s| {
                            let pairs: (&[Expr], &[Expr]) = match s {
                                Stmt::Assign { targets, values } => (targets.as_slice(), values.as_slice()),
                                _ => return false,
                            };
                            pairs.0.iter().zip(pairs.1.iter()).any(|(t, v)| {
                                t.as_ident() == Some(coro_tmp.as_str())
                                    && matches!(v.strip_parens(), Expr::Call { args, .. } if args.len() == 1)
                            })
                        });
                        if coro_from_call {
                            if !roles.contains_key(&fs) {
                                roles.insert(fs.clone(), VmRole::ForStack);
                            }
                            let mut iter_var_found: Option<String> = None;
                            for s in &stmts[call_rel + 1..] {
                                if let Stmt::Assign { targets, values } = s {
                                    for (t, v) in targets.iter().zip(values.iter()) {
                                        let Some(tn) = t.as_ident() else { continue };
                                        if !closure_locals.contains(tn) || tn == fs {
                                            continue;
                                        }
                                        if v.as_ident() == Some(coro_tmp.as_str()) {
                                            if !roles.contains_key(tn) {
                                                roles.insert(tn.to_string(), VmRole::ForIter);
                                            }
                                            iter_var_found = Some(tn.to_string());
                                        } else if !roles.contains_key(tn)
                                            && iter_var_found.as_deref() != Some(tn)
                                        {
                                            if let Expr::Index { base, .. } = v.strip_parens() {
                                                if matches!(
                                                    base.as_ident().and_then(|b| roles.get(b)),
                                                    Some(VmRole::IntCol(_))
                                                ) {
                                                    roles.insert(tn.to_string(), VmRole::ForVar);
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
            // Detect ForGenStep when ForGenPrep is not present in the same factory:
            //   local ok, v1 [, v2, ...] = ITER();
            //   if ok then R[b] = v1; ...; pc = body else pc = exit end
            let gen_step_iter: Option<(String, String)> = match &stmts[i] {
                Stmt::Local { names, values } => {
                    values.iter().enumerate().find_map(|(pos, v)| {
                        let Expr::Call { func, args } = v.strip_parens() else {
                            return None;
                        };
                        if !args.is_empty() {
                            return None;
                        }
                        let it = func.as_ident()?;
                        let ok = names.get(pos)?;
                        if names.len() >= pos + 2 && closure_locals.contains(it) && !roles.contains_key(it) {
                            Some((it.to_string(), ok.clone()))
                        } else {
                            None
                        }
                    })
                }
                Stmt::Assign { targets, values } => {
                    values.iter().enumerate().find_map(|(pos, v)| {
                        let Expr::Call { func, args } = v.strip_parens() else {
                            return None;
                        };
                        if !args.is_empty() {
                            return None;
                        }
                        let it = func.as_ident()?;
                        let ok = targets.get(pos)?.as_ident()?;
                        if targets.len() >= pos + 2 && closure_locals.contains(it) && !roles.contains_key(it) {
                            Some((it.to_string(), ok.to_string()))
                        } else {
                            None
                        }
                    })
                }
                _ => None,
            };
            if let Some((iter_v, ok_v)) = gen_step_iter {
                if let Some(Stmt::If {
                    cond,
                    then_body,
                    else_body: Some(eb),
                    ..
                }) = stmts.get(i + 1)
                {
                    if cond.as_ident() == Some(ok_v.as_str()) {
                        let writes_reg = then_body.iter().any(|ts| match ts {
                            Stmt::Assign { targets, .. } => targets.iter().any(|t| {
                                matches!(t.strip_parens(), Expr::Index { base, .. } if base.as_ident() == Some(reg_file))
                            }),
                            Stmt::ForNum { body, .. } => body.iter().any(|bs| match bs {
                                Stmt::Assign { targets, .. } => targets.iter().any(|t| {
                                    matches!(t.strip_parens(), Expr::Index { base, .. } if base.as_ident() == Some(reg_file))
                                }),
                                _ => false,
                            }),
                            _ => false,
                        });
                        let exit_sets_pc = eb.len() == 1
                            && matches!(&eb[0], Stmt::Assign { targets, .. } if targets.len() == 1
                                && targets[0].as_ident().and_then(|n| roles.get(n)) == Some(&VmRole::Pc));
                        if writes_reg && exit_sets_pc {
                            roles.insert(iter_v, VmRole::ForIter);
                        }
                    }
                }
            }
        } else if for_frame_fields.is_none() {
            // Generalized ForPop detector: matches ANY split of the 5 field restores across
            // 1..=5 consecutive `Stmt::Assign` statements (e.g., 5, 4+1, 3+2, 2+3, 1+1+1+1+1)
            // where every assignment has the form `var = fs[const_int]`, all 5 read from the
            // same base `fs` with distinct integer keys, all 5 LHS vars are distinct, and
            // `fs = fs[next_k]` appears in the final statement of the group.
            let mut fs_name: Option<String> = None;
            let mut pairs: Vec<(String, i64, usize)> = Vec::with_capacity(5);
            let mut ok = true;
            let mut last_stmt_off = 0usize;
            for off in 0..5 {
                let Some(Stmt::Assign { targets, values }) = stmts.get(i + off) else {
                    ok = false;
                    break;
                };
                if targets.is_empty()
                    || targets.len() != values.len()
                    || pairs.len() + targets.len() > 5
                {
                    ok = false;
                    break;
                }
                for (t, v) in targets.iter().zip(values.iter()) {
                    let Some(tn) = t.as_ident() else {
                        ok = false;
                        break;
                    };
                    let Expr::Index { base, key } = v.strip_parens() else {
                        ok = false;
                        break;
                    };
                    let (Some(bn), Some(kn)) = (base.as_ident(), key.as_i64()) else {
                        ok = false;
                        break;
                    };
                    if let Some(ref existing_fs) = fs_name {
                        if existing_fs != bn {
                            ok = false;
                            break;
                        }
                    } else {
                        fs_name = Some(bn.to_string());
                    }
                    pairs.push((tn.to_string(), kn, off));
                }
                if !ok {
                    break;
                }
                last_stmt_off = off;
                if pairs.len() == 5 {
                    break;
                }
            }
            if ok && pairs.len() == 5 {
                if let Some(fs) = fs_name {
                    let distinct_targets: HashSet<&str> =
                        pairs.iter().map(|(t, _, _)| t.as_str()).collect();
                    let distinct_keys: HashSet<i64> = pairs.iter().map(|(_, k, _)| *k).collect();
                    let self_pop: Option<i64> = pairs
                        .iter()
                        .find(|(t, _, off)| t == &fs && *off == last_stmt_off)
                        .map(|(_, k, _)| *k);
                    if distinct_targets.len() == 5 && distinct_keys.len() == 5 {
                        if let Some(next_k) = self_pop {
                            roles.insert(fs.clone(), VmRole::ForStack);
                            let mut flds = [0i64; 5];
                            flds[4] = next_k;
                            let has_known_for_var = pairs
                                .iter()
                                .any(|(t, _, _)| t != &fs && roles.get(t) == Some(&VmRole::ForVar));
                            for (tn, kn, _) in pairs {
                                if tn == fs {
                                    continue;
                                }
                                match roles.get(&tn) {
                                    Some(VmRole::ForIter) => flds[0] = kn,
                                    Some(VmRole::ForLimit) => flds[1] = kn,
                                    Some(VmRole::ForStep) => flds[2] = kn,
                                    Some(VmRole::ForVar) => flds[3] = kn,
                                    _ if !has_known_for_var => {
                                        roles.insert(tn, VmRole::ForVar);
                                        flds[3] = kn;
                                    }
                                    _ => {}
                                }
                            }
                            *for_frame_fields = Some(flds);
                        }
                    }
                }
            }
        }

        if !detect_for_pop {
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
                    } else {
                        // Single-slot `CloseUpvals` pattern:
                        // `if tbl_var then local idx = col[pc]; local cell = tbl_var[idx];
                        //    if cell then cell[s]=cell; cell[v]=reg_file[idx]; cell[i]=v; tbl_var[idx]=nil end ... end`
                        let mut matched_close_uv = false;
                        for ts in then_body {
                            if let Stmt::If { then_body: inner, .. } = ts {
                                let mut has_tbl_nil = false;
                                let mut has_rf_copy = false;
                                for ins in inner {
                                    if let Stmt::Assign { targets, values } = ins {
                                        if targets.len() == 1 && values.len() == 1 {
                                            if let Expr::Index { base, .. } = targets[0].strip_parens() {
                                                if base.as_ident() == Some(tbl_var)
                                                    && matches!(values[0].strip_parens(), Expr::Nil)
                                                {
                                                    has_tbl_nil = true;
                                                }
                                            }
                                            if let Expr::Index { base, .. } = values[0].strip_parens() {
                                                if base.as_ident() == Some(reg_file) {
                                                    has_rf_copy = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                if has_tbl_nil && has_rf_copy {
                                    matched_close_uv = true;
                                    extract_open_upval_slots(inner, reg_file, upval_slots);
                                }
                            }
                        }
                        if matched_close_uv && !roles.contains_key(tbl_var) {
                            roles.insert(tbl_var.to_string(), VmRole::OpenUpvals);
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
        }

        match &stmts[i] {
            Stmt::If {
                then_body,
                elseifs,
                else_body,
                ..
            } => {
                detect_upval_and_for_roles(then_body, reg_file, closure_locals, roles, for_frame_fields, upval_slots, detect_for_pop);
                for (_, b) in elseifs {
                    detect_upval_and_for_roles(b, reg_file, closure_locals, roles, for_frame_fields, upval_slots, detect_for_pop);
                }
                if let Some(eb) = else_body {
                    detect_upval_and_for_roles(eb, reg_file, closure_locals, roles, for_frame_fields, upval_slots, detect_for_pop);
                }
            }
            Stmt::While { body, .. }
            | Stmt::Repeat { body, .. }
            | Stmt::Do(body)
            | Stmt::ForNum { body, .. }
            | Stmt::ForGen { body, .. } => {
                detect_upval_and_for_roles(body, reg_file, closure_locals, roles, for_frame_fields, upval_slots, detect_for_pop);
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

/// Minimal synthetic role map used by doc-hidden test helpers in dispatch/lifter.
#[doc(hidden)]
pub fn test_minimal_roles() -> VmFactoryRoles {
    VmFactoryRoles {
        factory_key: String::new(),
        param_indices: HashMap::new(),
        var_roles: HashMap::new(),
        int_col_arg_idx: [None; 4],
        const_col_arg_idx: [None; 4],
        int_col_names: [None, None, None, None],
        const_col_names: [None, None, None, None],
        init_disp_arg_idx: None,
        entry_pc_arg_idx: None,
        stack_size_arg_idx: None,
        keys_arg_idx: None,
        key_l2_arg_idx: [None, None, None],
        upvals_l2_arg_idx: None,
        chunk_arg_idx: None,
        line_info_arg_idx: None,
        is_pcall_wrapped: false,
        for_frame_fields: None,
        upval_cell_slots: UpvalCellSlots::default(),
        is_stack_vm: false,
        stack_top_arg_idx: None,
        stack_ptr_name: None,
        stack_shadow_key: None,
        disp_shadow_keys: Vec::new(),
    }
}

fn collect_disp_shadow_keys(
    stmts: &[Stmt],
    disp_var: &str,
    live_l2_vars: &HashMap<String, usize>,
    assign_from_l2: &HashMap<String, usize>,
    var_roles: &HashMap<String, VmRole>,
    key_l2_arg_idx: &mut [Option<usize>; 3],
    out: &mut Vec<StackShadowKey>,
) {
    let inspect_disp_branch = |disp_id: u32,
                               then_body: &[Stmt],
                               key_l2_arg_idx: &mut [Option<usize>; 3],
                               out: &mut Vec<StackShadowKey>| {
        if out.iter().any(|sh| sh.disp_id == disp_id) {
            return;
        }
        // Pass 1: prefer `Stmt::Local` shadow-key declarations (`C = c; local c, f = y, l`
        // or `local d = L`) so a preceding alias save like `C = c` never preempts the
        // `local` declaration. Pass 2: fall back to assignment-initialized key reuse
        // (`if b == 162 then D = a; while true do ...`) where `a` is an L2 param.
        for pass in 0..2 {
            let mut matched = false;
            for st in then_body {
                if crate::stage1::infinite_vm_loop_body(st).is_some() {
                    break;
                }
                let mut shadow_found: Option<(String, usize)> = None;
                let mut extra_name = String::new();
                let mut extra_key_src: Option<u8> = None;
                match (pass, st) {
                    (0, Stmt::Local { names, values }) => {
                        for (n, v) in names.iter().zip(values.iter()) {
                            let Some(vin) = v.as_ident() else { continue };
                            let l2_opt = live_l2_vars
                                .get(vin)
                                .or_else(|| assign_from_l2.get(vin))
                                .copied();
                            if matches!(var_roles.get(n), Some(VmRole::KeyReg(_))) {
                                if let Some(l2i) = l2_opt {
                                    shadow_found = Some((n.clone(), l2i));
                                }
                            } else if let Some(VmRole::KeyReg(k)) = var_roles.get(vin).copied() {
                                if extra_name.is_empty() {
                                    extra_name = n.clone();
                                    extra_key_src = Some(k);
                                }
                            } else if shadow_found.is_none() {
                                if let Some(l2i) = l2_opt {
                                    if block_uses_var_as_key(then_body, n, var_roles) {
                                        shadow_found = Some((n.clone(), l2i));
                                    }
                                }
                            }
                        }
                    }
                    (1, Stmt::Assign { targets, values }) => {
                        for (t, v) in targets.iter().zip(values.iter()) {
                            let (Some(n), Some(vin)) = (t.as_ident(), v.as_ident()) else {
                                continue;
                            };
                            if matches!(var_roles.get(vin), Some(VmRole::KeyReg(_))) {
                                continue;
                            }
                            let l2_opt = live_l2_vars
                                .get(vin)
                                .or_else(|| assign_from_l2.get(vin))
                                .copied();
                            if let Some(l2i) = l2_opt {
                                if matches!(var_roles.get(n), Some(VmRole::KeyReg(_)))
                                    || block_uses_var_as_key(then_body, n, var_roles)
                                {
                                    shadow_found = Some((n.to_string(), l2i));
                                    break;
                                }
                            }
                        }
                    }
                    _ => continue,
                }
                if let Some((n, l2i)) = shadow_found {
                    let mut alias_name = String::new();
                    if matches!(st, Stmt::Local { .. }) {
                        for st2 in then_body {
                            if let Stmt::Assign { targets, values } = st2 {
                                if targets.len() == 1 && values.len() == 1 {
                                    if values[0].as_ident() == Some(n.as_str()) {
                                        if let Some(t) = targets[0].as_ident() {
                                            if t != n {
                                                alias_name = t.to_string();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if key_l2_arg_idx[0].is_none() {
                        key_l2_arg_idx[0] = Some(l2i);
                    }
                    out.push(StackShadowKey {
                        disp_id,
                        shadow_name: n,
                        alias_name,
                        l2_arg_idx: l2i,
                        extra_name,
                        extra_key_src,
                    });
                    matched = true;
                    break;
                }
            }
            if matched {
                break;
            }
        }
    };

    for stmt in stmts {
        let Stmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        } = stmt
        else {
            continue;
        };
        let extract_disp = |c: &Expr| -> Option<u32> {
            let Expr::BinOp {
                op: BinOp::Eq,
                left,
                right,
            } = c.strip_parens()
            else {
                return None;
            };
            if left.as_ident() == Some(disp_var) {
                right.as_i64().map(|v| v as u32)
            } else if right.as_ident() == Some(disp_var) {
                left.as_i64().map(|v| v as u32)
            } else {
                None
            }
        };
        if let Some(did) = extract_disp(cond) {
            inspect_disp_branch(did, then_body, key_l2_arg_idx, out);
        } else {
            collect_disp_shadow_keys(
                then_body,
                disp_var,
                live_l2_vars,
                assign_from_l2,
                var_roles,
                key_l2_arg_idx,
                out,
            );
        }
        for (ec, eb) in elseifs {
            if let Some(did) = extract_disp(ec) {
                inspect_disp_branch(did, eb, key_l2_arg_idx, out);
            } else {
                collect_disp_shadow_keys(
                    eb,
                    disp_var,
                    live_l2_vars,
                    assign_from_l2,
                    var_roles,
                    key_l2_arg_idx,
                    out,
                );
            }
        }
        if let Some(eb) = else_body {
            collect_disp_shadow_keys(
                eb,
                disp_var,
                live_l2_vars,
                assign_from_l2,
                var_roles,
                key_l2_arg_idx,
                out,
            );
        }
    }
}

fn block_uses_var_as_key(
    stmts: &[Stmt],
    name: &str,
    var_roles: &HashMap<String, VmRole>,
) -> bool {
    fn expr_uses(e: &Expr, name: &str, var_roles: &HashMap<String, VmRole>) -> bool {
        match e {
            Expr::Call { func, args } => {
                if let Some(fn_name) = func.strip_parens().as_ident() {
                    if var_roles.get(fn_name) == Some(&VmRole::Builtin(BuiltinId::Bit32Rshift))
                        && args.len() == 2
                        && args[0].strip_parens().as_ident() == Some(name)
                        && matches!(args[1].as_i64(), Some(14) | Some(28) | Some(29))
                    {
                        return true;
                    }
                }
                expr_uses(func, name, var_roles)
                    || args.iter().any(|a| expr_uses(a, name, var_roles))
            }
            Expr::Paren(inner) | Expr::UnOp { expr: inner, .. } => {
                expr_uses(inner, name, var_roles)
            }
            Expr::BinOp { left, right, .. } => {
                expr_uses(left, name, var_roles) || expr_uses(right, name, var_roles)
            }
            Expr::Index { base, key } => {
                expr_uses(base, name, var_roles) || expr_uses(key, name, var_roles)
            }
            Expr::Field { base, .. } => expr_uses(base, name, var_roles),
            Expr::MethodCall { base, args, .. } => {
                expr_uses(base, name, var_roles)
                    || args.iter().any(|a| expr_uses(a, name, var_roles))
            }
            Expr::IfExpr {
                cond,
                then_expr,
                elseifs,
                else_expr,
            } => {
                expr_uses(cond, name, var_roles)
                    || expr_uses(then_expr, name, var_roles)
                    || elseifs
                        .iter()
                        .any(|(c, e)| expr_uses(c, name, var_roles) || expr_uses(e, name, var_roles))
                    || expr_uses(else_expr, name, var_roles)
            }
            _ => false,
        }
    }
    for s in stmts {
        let hit = match s {
            Stmt::Assign { targets, values } => {
                targets.iter().any(|t| expr_uses(t, name, var_roles))
                    || values.iter().any(|v| expr_uses(v, name, var_roles))
            }
            Stmt::Local { values, .. } => values.iter().any(|v| expr_uses(v, name, var_roles)),
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                expr_uses(cond, name, var_roles)
                    || block_uses_var_as_key(then_body, name, var_roles)
                    || elseifs.iter().any(|(c, b)| {
                        expr_uses(c, name, var_roles) || block_uses_var_as_key(b, name, var_roles)
                    })
                    || else_body
                        .as_ref()
                        .map_or(false, |b| block_uses_var_as_key(b, name, var_roles))
            }
            Stmt::While { cond, body } | Stmt::Repeat { body, cond } => {
                expr_uses(cond, name, var_roles) || block_uses_var_as_key(body, name, var_roles)
            }
            Stmt::ForNum {
                start,
                end,
                step,
                body,
                ..
            } => {
                expr_uses(start, name, var_roles)
                    || expr_uses(end, name, var_roles)
                    || step.as_ref().map_or(false, |e| expr_uses(e, name, var_roles))
                    || block_uses_var_as_key(body, name, var_roles)
            }
            Stmt::ForGen { iters, body, .. } => {
                iters.iter().any(|e| expr_uses(e, name, var_roles))
                    || block_uses_var_as_key(body, name, var_roles)
            }
            Stmt::Do(b) => block_uses_var_as_key(b, name, var_roles),
            Stmt::Call(e) => expr_uses(e, name, var_roles),
            Stmt::Return(vs) => vs.iter().any(|v| expr_uses(v, name, var_roles)),
            Stmt::CompoundAssign { target, value, .. } => {
                expr_uses(target, name, var_roles) || expr_uses(value, name, var_roles)
            }
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}


fn count_stack_ptr_keys(
    stmts: &[Stmt],
    reg_file: &str,
    known_roles: &HashMap<String, VmRole>,
    counts: &mut HashMap<String, usize>,
) {
    let mut shadowed: HashSet<String> = HashSet::new();
    count_stack_ptr_block(stmts, reg_file, known_roles, 0, &mut shadowed, counts);
}

fn count_stack_ptr_block(
    stmts: &[Stmt],
    reg_file: &str,
    known_roles: &HashMap<String, VmRole>,
    depth: usize,
    shadowed: &mut HashSet<String>,
    counts: &mut HashMap<String, usize>,
) {
    for s in stmts {
        match s {
            Stmt::Local { names, values } => {
                for v in values {
                    count_stack_ptr_expr(v, reg_file, known_roles, shadowed, counts);
                }
                if depth > 0 {
                    for n in names {
                        shadowed.insert(n.clone());
                    }
                }
            }
            Stmt::Assign { targets, values } => {
                for v in values {
                    count_stack_ptr_expr(v, reg_file, known_roles, shadowed, counts);
                }
                for t in targets {
                    count_stack_ptr_expr(t, reg_file, known_roles, shadowed, counts);
                }
            }
            Stmt::CompoundAssign { target, value, .. } => {
                count_stack_ptr_expr(target, reg_file, known_roles, shadowed, counts);
                count_stack_ptr_expr(value, reg_file, known_roles, shadowed, counts);
            }
            Stmt::Call(e) => count_stack_ptr_expr(e, reg_file, known_roles, shadowed, counts),
            Stmt::If { cond, then_body, elseifs, else_body } => {
                count_stack_ptr_expr(cond, reg_file, known_roles, shadowed, counts);
                {
                    let mut sh = shadowed.clone();
                    count_stack_ptr_block(then_body, reg_file, known_roles, depth + 1, &mut sh, counts);
                }
                for (c, b) in elseifs {
                    count_stack_ptr_expr(c, reg_file, known_roles, shadowed, counts);
                    let mut sh = shadowed.clone();
                    count_stack_ptr_block(b, reg_file, known_roles, depth + 1, &mut sh, counts);
                }
                if let Some(eb) = else_body {
                    let mut sh = shadowed.clone();
                    count_stack_ptr_block(eb, reg_file, known_roles, depth + 1, &mut sh, counts);
                }
            }
            Stmt::ForNum { var, start, end, step, body } => {
                count_stack_ptr_expr(start, reg_file, known_roles, shadowed, counts);
                count_stack_ptr_expr(end, reg_file, known_roles, shadowed, counts);
                if let Some(st) = step { count_stack_ptr_expr(st, reg_file, known_roles, shadowed, counts); }
                let mut sh = shadowed.clone();
                sh.insert(var.clone());
                count_stack_ptr_block(body, reg_file, known_roles, depth + 1, &mut sh, counts);
            }
            Stmt::ForGen { vars, iters, body } => {
                for it in iters { count_stack_ptr_expr(it, reg_file, known_roles, shadowed, counts); }
                let mut sh = shadowed.clone();
                for v in vars { sh.insert(v.clone()); }
                count_stack_ptr_block(body, reg_file, known_roles, depth + 1, &mut sh, counts);
            }
            Stmt::While { cond, body } | Stmt::Repeat { body, cond } => {
                count_stack_ptr_expr(cond, reg_file, known_roles, shadowed, counts);
                let mut sh = shadowed.clone();
                count_stack_ptr_block(body, reg_file, known_roles, depth + 1, &mut sh, counts);
            }
            Stmt::Do(b) => {
                let mut sh = shadowed.clone();
                count_stack_ptr_block(b, reg_file, known_roles, depth + 1, &mut sh, counts);
            }
            Stmt::Return(vs) => {
                for v in vs { count_stack_ptr_expr(v, reg_file, known_roles, shadowed, counts); }
            }
            _ => {}
        }
    }
}

fn count_stack_ptr_expr(
    e: &Expr,
    reg_file: &str,
    known_roles: &HashMap<String, VmRole>,
    shadowed: &HashSet<String>,
    counts: &mut HashMap<String, usize>,
) {
    match e {
        Expr::Index { base, key } => {
            if base.as_ident() == Some(reg_file) {
                let mut found: Option<String> = None;
                match key.strip_parens() {
                    Expr::Ident(k) => found = Some(k.clone()),
                    Expr::BinOp { op: BinOp::Add | BinOp::Sub, left, right } => {
                        if let Some(k) = left.as_ident() {
                            if right.as_i64().is_some() { found = Some(k.to_string()); }
                        } else if let Some(k) = right.as_ident() {
                            if left.as_i64().is_some() { found = Some(k.to_string()); }
                        }
                    }
                    _ => {}
                }
                if let Some(k) = found {
                    if !known_roles.contains_key(&k) && !shadowed.contains(&k) {
                        *counts.entry(k).or_insert(0) += 1;
                    }
                }
            }
            count_stack_ptr_expr(base, reg_file, known_roles, shadowed, counts);
            count_stack_ptr_expr(key, reg_file, known_roles, shadowed, counts);
        }
        Expr::BinOp { left, right, .. } => {
            count_stack_ptr_expr(left, reg_file, known_roles, shadowed, counts);
            count_stack_ptr_expr(right, reg_file, known_roles, shadowed, counts);
        }
        Expr::UnOp { expr, .. } | Expr::Paren(expr) | Expr::Field { base: expr, .. } => {
            count_stack_ptr_expr(expr, reg_file, known_roles, shadowed, counts);
        }
        Expr::Call { func, args } => {
            count_stack_ptr_expr(func, reg_file, known_roles, shadowed, counts);
            for a in args { count_stack_ptr_expr(a, reg_file, known_roles, shadowed, counts); }
        }
        Expr::MethodCall { base, args, .. } => {
            count_stack_ptr_expr(base, reg_file, known_roles, shadowed, counts);
            for a in args { count_stack_ptr_expr(a, reg_file, known_roles, shadowed, counts); }
        }
        Expr::IfExpr { cond, then_expr, elseifs, else_expr } => {
            count_stack_ptr_expr(cond, reg_file, known_roles, shadowed, counts);
            count_stack_ptr_expr(then_expr, reg_file, known_roles, shadowed, counts);
            for (c, t) in elseifs {
                count_stack_ptr_expr(c, reg_file, known_roles, shadowed, counts);
                count_stack_ptr_expr(t, reg_file, known_roles, shadowed, counts);
            }
            count_stack_ptr_expr(else_expr, reg_file, known_roles, shadowed, counts);
        }
        Expr::Table(fields) => {
            for f in fields {
                match f {
                    TableField::ArrayVal(v) | TableField::NameVal(_, v) => {
                        count_stack_ptr_expr(v, reg_file, known_roles, shadowed, counts);
                    }
                    TableField::KeyVal(k, v) => {
                        count_stack_ptr_expr(k, reg_file, known_roles, shadowed, counts);
                        count_stack_ptr_expr(v, reg_file, known_roles, shadowed, counts);
                    }
                }
            }
        }
        Expr::Func(fb) => {
            let mut sh = shadowed.clone();
            count_stack_ptr_block(&fb.body, reg_file, known_roles, 1, &mut sh, counts);
        }
        _ => {}
    }
}

fn find_stack_top_arg_idx(
    stmts: &[Stmt],
    sp_name: &str,
    env: &HashMap<String, HeaderVal>,
) -> Option<usize> {
    for s in stmts {
        match s {
            Stmt::Assign { targets, values } => {
                for (t, v) in targets.iter().zip(values.iter()) {
                    if t.as_ident() == Some(sp_name) {
                        if let Some(vn) = v.strip_parens().as_ident() {
                            if let Some(HeaderVal::L1Param(idx)) = env.get(vn) {
                                return Some(*idx);
                            }
                        }
                    }
                }
            }
            Stmt::Local { names, values } => {
                for (n, v) in names.iter().zip(values.iter()) {
                    if n == sp_name {
                        if let Some(vn) = v.strip_parens().as_ident() {
                            if let Some(HeaderVal::L1Param(idx)) = env.get(vn) {
                                return Some(*idx);
                            }
                        }
                    }
                }
            }
            Stmt::If { then_body, elseifs, else_body, .. } => {
                if let Some(x) = find_stack_top_arg_idx(then_body, sp_name, env) { return Some(x); }
                for (_, b) in elseifs {
                    if let Some(x) = find_stack_top_arg_idx(b, sp_name, env) { return Some(x); }
                }
                if let Some(eb) = else_body {
                    if let Some(x) = find_stack_top_arg_idx(eb, sp_name, env) { return Some(x); }
                }
            }
            Stmt::Do(b) => { if let Some(x) = find_stack_top_arg_idx(b, sp_name, env) { return Some(x); } }
            _ => {}
        }
    }
    None
}

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use crate::cfg::CfgBuildStats;
use crate::deser::value::fmt_num;
use crate::deser::ProtoId;
use crate::fast_hash::FxHashSet;
use crate::ir::{IrBinOp, IrModule, IrUnOp};
use crate::opt::{
    collect_mutated_upvals, infer_module_semantics, is_valid_luau_ident_bytes, optimize_func_with,
    OutCapture, OutExpr, OutLhs, OutStmt,
};
use crate::structurer::{is_vm_bootstrap_func, structure_func_with_reserved, StructuredFunc};
use crate::vm::LiftedVmFactory;

mod rename;

#[derive(Debug, Clone)]
pub struct CodegenOptions {
    pub keep_bootstrap: bool,
    pub source_name: String,
}

/// Optimize, structure, and emit clean, valid, precedence-aware Luau source for an `IrModule`.
pub fn emit_module_luau(
    module: &mut IrModule,
    stats: &CfgBuildStats,
    opts: &CodegenOptions,
) -> String {
    // 1. Collect module-wide mutated upvalues so read-only captured constants (e.g. `UDim2.new`, `task.spawn`, `fn_K`)
    //    propagate cleanly across calls while truly mutated upvalues stay conservatively sound!
    let mutated_upvals = collect_mutated_upvals(module);
    let total_funcs = module.funcs.len().max(1);
    for (fi, f) in module.funcs.iter_mut().enumerate() {
        if crate::progress::is_enabled() {
            let pct = 85u8.saturating_add(((4 * (fi + 1)) / total_funcs).min(4) as u8);
            crate::progress::emit(
                pct,
                &format!("Stage 6: Optimizing IR ({}/{} funcs)", fi + 1, total_funcs),
            );
        }
        if !stats.unpacked_chunk2 && is_vm_bootstrap_func(f, module.root_proto_id) {
            f.is_bootstrap = true;
        }
        if !opts.keep_bootstrap && is_internal_lph_jit(f) {
            f.is_bootstrap = true;
        }
        optimize_func_with(f, Some(&mutated_upvals));
    }

    // 2. Assign stable function names
    let mut proto_names: HashMap<ProtoId, String> = HashMap::new();
    for f in &module.funcs {
        let name = if f.proto_id == module.root_proto_id {
            "main".to_string()
        } else if f.is_native_jit {
            format!("jit_{}", f.proto_id)
        } else {
            format!("fn_{}", f.proto_id)
        };
        proto_names.insert(f.proto_id, name);
    }

    // 2b. Run module-wide Roblox Full-API-Dump semantic type inference & event callback parameter naming
    let sem_map = infer_module_semantics(module);

    // 3. Structure every kept function (sharing `proto_names` & pre-built reserved set across all funcs)
    let reserved_names: FxHashSet<&str> = proto_names.values().map(|s| s.as_str()).collect();
    let mut structured: Vec<StructuredFunc> = Vec::new();
    let mut root_func: Option<StructuredFunc> = None;
    for (fi, f) in module.funcs.iter().enumerate() {
        if crate::progress::is_enabled() {
            let pct = 89u8.saturating_add(((6 * (fi + 1)) / total_funcs).min(6) as u8);
            crate::progress::emit(
                pct,
                &format!("Stage 7: Structuring CFG ({}/{} funcs)", fi + 1, total_funcs),
            );
        }
        let sem = sem_map.get(&f.proto_id);
        if f.proto_id == module.root_proto_id {
            root_func = Some(structure_func_with_reserved(
                f,
                &proto_names,
                &reserved_names,
                sem,
            ));
        } else if opts.keep_bootstrap || !f.is_bootstrap {
            structured.push(structure_func_with_reserved(
                f,
                &proto_names,
                &reserved_names,
                sem,
            ));
        }
    }
    structured.sort_by_key(|f| f.proto_id);
    crate::progress::emit(96, "Stage 8: Emitting Luau source");

    // 3b. Partition non-root protos into:
    //     - lexically nested closures emitted inline at their `OutExpr::Closure` creation sites (binding real parent upvalues),
    //     - hoisted top-level helpers (zero-upvalue functions, bare `FnRef` targets, cyclic closures, or unreachable protos).
    let mut sf_by_pid: HashMap<ProtoId, StructuredFunc> = HashMap::new();
    for sf in structured {
        sf_by_pid.insert(sf.proto_id, sf);
    }

    let mut closure_edges: HashMap<ProtoId, HashSet<ProtoId>> = HashMap::new();
    let mut inline_targets: HashSet<ProtoId> = HashSet::new();
    let mut bare_refs: HashSet<ProtoId> = HashSet::new();
    if let Some(ref root) = root_func {
        scan_stmt_list_closure_refs(
            &root.body,
            root.proto_id,
            &sf_by_pid,
            &mut closure_edges,
            &mut inline_targets,
            &mut bare_refs,
        );
    }
    for (&pid, sf) in &sf_by_pid {
        scan_stmt_list_closure_refs(
            &sf.body,
            pid,
            &sf_by_pid,
            &mut closure_edges,
            &mut inline_targets,
            &mut bare_refs,
        );
    }

    // Detect any proto participating in a mutual inline-closure cycle so it remains hoisted as a safe fallback.
    let mut cyclic_pids: HashSet<ProtoId> = HashSet::new();
    for &start in &inline_targets {
        let mut seen = HashSet::new();
        let mut stack: Vec<ProtoId> = closure_edges
            .get(&start)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        while let Some(u) = stack.pop() {
            if u == start {
                cyclic_pids.insert(start);
                break;
            }
            if seen.insert(u) {
                if let Some(nexts) = closure_edges.get(&u) {
                    stack.extend(nexts.iter().copied());
                }
            }
        }
    }

    let mut hoisted_set: HashSet<ProtoId> = HashSet::new();
    for &pid in sf_by_pid.keys() {
        if !inline_targets.contains(&pid)
            || bare_refs.contains(&pid)
            || cyclic_pids.contains(&pid)
        {
            hoisted_set.insert(pid);
        }
    }
    // Ensure every non-root proto is either hoisted or reachable via inline closure nesting from root / a hoisted proto.
    let mut reachable_from_emitted: HashSet<ProtoId> = HashSet::new();
    let mut work: Vec<ProtoId> = Vec::new();
    if let Some(ref root) = root_func {
        work.push(root.proto_id);
    }
    for &pid in &hoisted_set {
        if reachable_from_emitted.insert(pid) {
            work.push(pid);
        }
    }
    loop {
        while let Some(u) = work.pop() {
            if let Some(nexts) = closure_edges.get(&u) {
                for &v in nexts {
                    if reachable_from_emitted.insert(v) {
                        work.push(v);
                    }
                }
            }
        }
        let mut missing: Vec<ProtoId> = sf_by_pid
            .keys()
            .copied()
            .filter(|pid| !reachable_from_emitted.contains(pid))
            .collect();
        if missing.is_empty() {
            break;
        }
        missing.sort_unstable();
        let pick = missing[0];
        hoisted_set.insert(pick);
        if reachable_from_emitted.insert(pick) {
            work.push(pick);
        }
    }

    let mut hoisted_pids: Vec<ProtoId> = hoisted_set.into_iter().collect();
    hoisted_pids.sort_unstable();
    rename::apply_reconstructor_names(&mut root_func, &mut sf_by_pid, &hoisted_pids);
    // Determine which hoisted helpers are referenced by an earlier-emitted helper (or a closure
    // nested inside one); only those need a forward `local a, b` declaration. Everything else can
    // be emitted in the friendlier `local function name(...)` form.
    let hoisted_index: HashMap<ProtoId, usize> = hoisted_pids
        .iter()
        .enumerate()
        .map(|(i, &pid)| (pid, i))
        .collect();
    let mut forward_needed: HashSet<ProtoId> = HashSet::new();
    for (i, &pid) in hoisted_pids.iter().enumerate() {
        let Some(sf) = sf_by_pid.get(&pid) else {
            continue;
        };
        let mut seen_closures: HashSet<ProtoId> = HashSet::new();
        let mut refs: HashSet<ProtoId> = HashSet::new();
        collect_hoisted_refs_in_func(
            sf,
            &sf_by_pid,
            &mut seen_closures,
            &mut refs,
        );
        for r in refs {
            if let Some(&j) = hoisted_index.get(&r) {
                if j > i {
                    forward_needed.insert(r);
                }
            }
        }
    }
    let hoisted_names: HashSet<String> = hoisted_pids
        .iter()
        .filter_map(|pid| sf_by_pid.get(pid).map(|sf| sf.name.clone()))
        .collect();

    let mut ctx = EmitCtx {
        sf_by_pid: &sf_by_pid,
        hoisted_names: &hoisted_names,
        active_stack: Vec::new(),
    };

    // 4. Emit header & pretty Luau source
    let mut out = String::with_capacity(16 * 1024);
    let lift_pct = if stats.total_instrs + stats.unlifted_instrs > 0 {
        (stats.total_instrs as f64 / (stats.total_instrs + stats.unlifted_instrs) as f64) * 100.0
    } else {
        100.0
    };
    let _ = writeln!(out, "-- Deobfuscated from Luraph v15.2 by luraph_deobf");
    let _ = writeln!(out, "-- Source: {}", opts.source_name);
    if stats.unpacked_chunk2 {
        let _ = writeln!(
            out,
            "-- Stage-2.5: Unpacked Chunk #2 (user root=proto#{}, bootstrap_steps={})",
            module.root_proto_id, stats.unpack_vm_steps
        );
    } else if let Some(ref note) = stats.unpack_note {
        let clean_note = note.replace('\n', " ").replace('\r', "");
        let _ = writeln!(out, "-- Stage-2.5: Fallback Chunk #1 ({})", clean_note);
    }
    let _ = writeln!(
        out,
        "-- Protos: {} VM + {} native JIT | Blocks: {} | Ops lifted: {} ({:.2}%) | SMC: xorshift={}, dyn_unpack={}, lazy_xor={}",
        stats.vm_protos_lifted,
        stats.native_protos_discovered,
        stats.total_blocks,
        stats.total_instrs,
        lift_pct,
        stats.smc_xorshifts,
        stats.smc_dyn_unpacks,
        stats.smc_lazy_xors
    );
    let _ = writeln!(out);

    // Forward-declare only helpers referenced by an earlier-emitted helper.
    if !forward_needed.is_empty() {
        let names: Vec<&str> = hoisted_pids
            .iter()
            .filter(|pid| forward_needed.contains(pid))
            .filter_map(|pid| sf_by_pid.get(pid).map(|f| f.name.as_str()))
            .collect();
        for chunk in names.chunks(20) {
            let _ = writeln!(out, "local {}", chunk.join(", "));
        }
        let _ = writeln!(out);
    }

    // Emit each hoisted helper function
    let empty_env: HashMap<u32, String> = HashMap::new();
    for pid in &hoisted_pids {
        if let Some(sf) = sf_by_pid.get(pid) {
            let as_local_fn = !forward_needed.contains(pid);
            ctx.active_stack.push(*pid);
            emit_helper_function(&mut out, sf, &empty_env, &mut ctx, as_local_fn);
            ctx.active_stack.pop();
            let _ = writeln!(out);
        }
    }

    // Emit main entry body at top level
    if let Some(root) = root_func {
        ctx.active_stack.push(root.proto_id);
        emit_top_level_decls(&mut out, &root, 0, &empty_env, &[]);
        emit_stmt_list(&mut out, &root.body, 0, &empty_env, &mut ctx);
        ctx.active_stack.pop();
    }

    if opts.keep_bootstrap {
        out
    } else {
        strip_junkie_wrapper(out)
    }
}

/// Remove the Junkie/Luraph loader + anti-tamper wrapper from an emitted chunk,
/// leaving only the user script's helper functions.  The root proto of a Junkie
/// protected script is the authentication/loader driver (`JNKIE - Protected ...`);
/// its top-level helper functions are a contiguous Junkie SDK prefix followed by
/// Detects Luraph Stage-2 internal native-JIT helpers and 6-arg VM-compiled anti-tamper
/// bytecode-buffer scramblers (e.g. `_LPH_RT[88](arg[4])` / `buffer.readu32`/`writeu32` traps).
/// Stripped by default when `!opts.keep_bootstrap`, preserved under `--keep-bootstrap`.
fn is_internal_lph_jit(f: &crate::ir::IrFunc) -> bool {
    use crate::deser::BuiltinId;
    use crate::ir::{CallArgs, ConstVal, IrBinOp, IrCond, IrOp, IrVal, ReturnVals, Terminator};
    let val_uses_rt = |v: &IrVal| matches!(v, IrVal::RuntimeTable | IrVal::RuntimeField(_));
    let call_args_use_rt = |args: &CallArgs| match args {
        CallArgs::Fixed(vs) => vs.iter().any(val_uses_rt),
        CallArgs::RangeWithPack { fixed, .. } => fixed.iter().any(val_uses_rt),
        _ => false,
    };
    let mut uses_rt = false;
    let mut has_band_16383 = false;
    let mut has_indirect_jump = false;
    let mut has_buf_len = false;
    let mut has_buf_read = false;
    let mut has_buf_write = false;
    let mut has_i31_mask = false;
    let check_builtin = |bid: BuiltinId, has_buf_len: &mut bool, has_buf_read: &mut bool, has_buf_write: &mut bool| {
        match bid {
            BuiltinId::BufferLen => *has_buf_len = true,
            BuiltinId::BufferReadu32 | BuiltinId::BufferReadi32 | BuiltinId::BufferReadu8 => {
                *has_buf_read = true;
            }
            BuiltinId::BufferWriteu32 | BuiltinId::BufferWritei32 | BuiltinId::BufferWriteu8 => {
                *has_buf_write = true;
            }
            _ => {}
        }
    };
    for bb in &f.blocks {
        match &bb.term {
            Terminator::IndirectJump { .. } => {
                has_indirect_jump = true;
            }
            Terminator::CondJump { cond, .. } => match cond {
                IrCond::Truthy(v) | IrCond::Falsy(v) => {
                    if val_uses_rt(v) {
                        uses_rt = true;
                    }
                }
                IrCond::Cmp { lhs, rhs, .. } => {
                    if val_uses_rt(lhs) || val_uses_rt(rhs) {
                        uses_rt = true;
                    }
                }
            },
            Terminator::Return(rv) => match rv {
                ReturnVals::Fixed(vs) | ReturnVals::FixedPlusPack { fixed: vs, .. } => {
                    if vs.iter().any(val_uses_rt) {
                        uses_rt = true;
                    }
                }
                _ => {}
            },
            _ => {}
        }
        for (_, op) in &bb.ops {
            match op {
                IrOp::Move { src, .. }
                | IrOp::UnOp { val: src, .. }
                | IrOp::SetUpval { val: src, .. }
                | IrOp::SetKey { val: src, .. }
                | IrOp::LoadGlobal { key: src, .. } => {
                    if val_uses_rt(src) {
                        uses_rt = true;
                    }
                    if let IrVal::Const(ConstVal::Builtin(bid)) = src {
                        check_builtin(*bid, &mut has_buf_len, &mut has_buf_read, &mut has_buf_write);
                    }
                }
                IrOp::SetGlobal { key, val } => {
                    if val_uses_rt(key) || val_uses_rt(val) {
                        uses_rt = true;
                    }
                }
                IrOp::MoveDyn {
                    dst_base,
                    dst_off,
                    src,
                } => {
                    if val_uses_rt(dst_base) || val_uses_rt(dst_off) || val_uses_rt(src) {
                        uses_rt = true;
                    }
                }
                IrOp::BinOp {
                    op: bop,
                    lhs,
                    rhs,
                    ..
                } => {
                    if val_uses_rt(lhs) || val_uses_rt(rhs) {
                        uses_rt = true;
                    }
                    if *bop == IrBinOp::BitAnd {
                        if matches!(rhs, IrVal::Const(ConstVal::Num(n)) if *n == 16383.0)
                            || matches!(lhs, IrVal::Const(ConstVal::Num(n)) if *n == 16383.0)
                        {
                            has_band_16383 = true;
                        }
                        if matches!(rhs, IrVal::Const(ConstVal::Num(n)) if *n == 2147483647.0)
                            || matches!(lhs, IrVal::Const(ConstVal::Num(n)) if *n == 2147483647.0)
                        {
                            has_i31_mask = true;
                        }
                    }
                }
                IrOp::BuiltinCall { builtin, args, .. } => {
                    if args.iter().any(val_uses_rt) {
                        uses_rt = true;
                    }
                    check_builtin(*builtin, &mut has_buf_len, &mut has_buf_read, &mut has_buf_write);
                    if *builtin == BuiltinId::Bit32Band {
                        if args
                            .iter()
                            .any(|a| matches!(a, IrVal::Const(ConstVal::Num(n)) if *n == 16383.0))
                        {
                            has_band_16383 = true;
                        }
                        if args.iter().any(
                            |a| matches!(a, IrVal::Const(ConstVal::Num(n)) if *n == 2147483647.0),
                        ) {
                            has_i31_mask = true;
                        }
                    }
                }
                IrOp::GetTable { tbl, key, .. } => {
                    if val_uses_rt(tbl) || val_uses_rt(key) {
                        uses_rt = true;
                    }
                }
                IrOp::SetTable { tbl, key, val } => {
                    if val_uses_rt(tbl) || val_uses_rt(key) || val_uses_rt(val) {
                        uses_rt = true;
                    }
                }
                IrOp::SetListFixed { tbl, elems, .. } => {
                    if val_uses_rt(tbl) || elems.iter().any(val_uses_rt) {
                        uses_rt = true;
                    }
                }
                IrOp::MethodPrep { obj, method, .. } => {
                    if val_uses_rt(obj) || val_uses_rt(method) {
                        uses_rt = true;
                    }
                }
                IrOp::Call { func, args, .. } => {
                    if val_uses_rt(func) || call_args_use_rt(args) {
                        uses_rt = true;
                    }
                    if let IrVal::Const(ConstVal::Builtin(bid)) = func {
                        check_builtin(*bid, &mut has_buf_len, &mut has_buf_read, &mut has_buf_write);
                    }
                }
                IrOp::MethodCall { obj, args, .. } => {
                    if val_uses_rt(obj) || call_args_use_rt(args) {
                        uses_rt = true;
                    }
                }
                IrOp::GetUpvalTable { key, .. } => {
                    if val_uses_rt(key) {
                        uses_rt = true;
                    }
                }
                IrOp::SetUpvalTable { key, val, .. } => {
                    if val_uses_rt(key) || val_uses_rt(val) {
                        uses_rt = true;
                    }
                }
                _ => {}
            }
        }
    }
    if f.is_native_jit {
        return uses_rt || (has_band_16383 && has_indirect_jump);
    }
    // Luraph v15.2 VM-compiled 6-arg bytecode-buffer corruption trap
    f.num_params == 6 && !f.is_vararg && has_buf_len && has_buf_read && has_buf_write && has_i31_mask
}

/// the user script's functions, with the occasional late-emitted buffer helper.
fn strip_junkie_wrapper(src: String) -> String {
    if !(src.contains("JNKIE") || src.contains("jnkie.com") || src.contains("JUNKIE-DEVELOPMENT")) {
        return src;
    }
    let lines: Vec<&str> = src.split('\n').collect();
    let parse_fn_start = |line: &str| -> Option<(String, Option<u32>)> {
        if line.starts_with(char::is_whitespace) || line.starts_with("--") {
            return None;
        }
        let name = if let Some(rest) = line.strip_prefix("local function ") {
            rest.split(|c: char| c == '(' || c.is_whitespace()).next()?.to_string()
        } else if line.starts_with("fn") && line.contains(" = function") {
            line.split_whitespace().next()?.to_string()
        } else {
            return None;
        };
        if !name.starts_with("fn") {
            return None;
        }
        let idx = if name.len() == 2 {
            Some(1)
        } else {
            name[2..].parse::<u32>().ok()
        };
        Some((name, idx))
    };

    let mut blocks: Vec<(usize, usize, String, Option<u32>)> = Vec::new();
    let mut pos = 0usize;
    while pos < lines.len() {
        if let Some((name, idx)) = parse_fn_start(lines[pos]) {
            let mut end = pos;
            let one_line = lines[pos].trim_end().ends_with(" end") || lines[pos].trim_end().ends_with(" end;");
            if !one_line {
                let mut j = pos + 1;
                while j < lines.len() {
                    if lines[j].trim_end() == "end" || lines[j].trim_end() == "end;" {
                        end = j;
                        break;
                    }
                    j += 1;
                }
                if end == pos {
                    end = (lines.len() - 1).min(pos);
                }
            }
            blocks.push((pos, end, name, idx));
            pos = end + 1;
        } else {
            pos += 1;
        }
    }
    if blocks.is_empty() {
        return src;
    }

    let body_of = |b: &(usize, usize, String, Option<u32>)| -> String {
        lines[b.0..=b.1].join("\n")
    };
    let first_wrapper_idx = blocks
        .iter()
        .filter_map(|b| {
            let idx = b.3?;
            let body = body_of(b);
            if body.contains("return arg.GetService(arg, \"") || body.contains("return arg.new(\"") {
                Some(idx)
            } else {
                None
            }
        })
        .min();

    let has_large_bxor_pair = |body: &str| -> bool {
        let Some(pos) = body.find("bit32.bxor(") else {
            return false;
        };
        let rest = &body[pos + 11..];
        let Some(end) = rest.find(')') else {
            return false;
        };
        let inner = &rest[..end];
        let mut parts = inner.split(',');
        let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) else {
            return false;
        };
        let a = a.trim();
        let b = b.trim();
        a.len() >= 7
            && a.bytes().all(|c| c.is_ascii_digit())
            && ((b.len() >= 7 && b.bytes().all(|c| c.is_ascii_digit()))
                || b == "uv1 % 268435456")
    };
    let is_late_bxor_stub = |body: &str| -> bool {
        let line_cnt = body.lines().count();
        if line_cnt > 28 {
            return false;
        }
        if !body.starts_with("local function fn") && !body.contains(" = function(arg)") {
            return false;
        }
        if body.contains("uv1 % 268435456") && body.contains("bit32.bxor(") {
            return true;
        }
        line_cnt <= 22
            && has_large_bxor_pair(body)
            && (body.contains("while true do")
                || body.contains("-- unresolved indirect jump"))
    };
    let is_uv1_const_stub = |body: &str| -> bool {
        let mut ls = body.lines().map(str::trim).filter(|l| !l.is_empty());
        let Some(l0) = ls.next() else { return false; };
        if !l0.ends_with("(...)") {
            return false;
        }
        let Some(l1) = ls.next() else { return false; };
        if l1 != "local uv1" && l1 != "local uv1, v1" {
            return false;
        }
        let Some(l2) = ls.next() else { return false; };
        let Some(rhs) = l2.strip_prefix("uv1 = ") else {
            return false;
        };
        if rhs.is_empty() || !rhs.bytes().all(|c| c.is_ascii_digit()) {
            return false;
        }
        let Some(l3) = ls.next() else { return false; };
        l3.starts_with("return ")
    };

    let count_occurrences = |s: &str, pat: &str| s.matches(pat).count();
    let has_clear_user_ui = |body: &str| -> bool {
        body.contains("ScreenGui")
            || body.contains("AddTab")
            || body.contains("AddToggle")
            || body.contains("AddButton")
            || body.contains("rbxassetid://")
            || body.contains("CoreGui")
            || body.contains("gethui")
            || body.contains("StarterGui")
    };
    let is_strong_sdk = |body: &str| -> bool {
        if body.contains("JNKIE")
            || body.contains("jnkie.com")
            || body.contains("JUNKIE-DEVELOPMENT")
            || body.contains("GetSecret")
            || body.contains("J2_")
        {
            return true;
        }
        // User scripts with clear Roblox UI markers legitimately read ServerStatsItem (ping),
        // GetTeleportSetting, or buffer.* — never drop them on non-Junkie-exclusive strings.
        if has_clear_user_ui(body) {
            return false;
        }
        if body.contains("EXECUTING")
            || body.contains("hellow")
            || body.contains("Invalid key length")
            || (body.lines().count() <= 10 && body.contains("error(\"J\","))
            || body.contains("Invalid nonce length")
            || body.contains("GetTeleportSetting")
            || body.contains("SetTeleportSetting")
            || body.contains("C stack overflow")
            || body.contains("ServerStatsItem")
            || body.contains("PerformanceStats")
            || body.contains("FrameRateManager")
            || body.contains("MemoryTrackingEnabled")
            || body.contains("GetMemoryUsageMbForTag")
            || body.contains("tostring(({}).n)")
            || body.contains("UI2DTriangleCount")
            || body.contains("RenderGPUFrameTime")
            || body.contains("DataSendKbps")
            || body.contains("DataReceiveKbps")
            || (body.contains("OverlapParams.new") && body.contains("2147483629"))
            || (body.contains("buffer.len") && body.contains("buffer.write"))
            || (body.contains("_LPH_INTCOL0")
                && body.contains("_LPH_INTCOL1")
                && body.contains("_LPH_INTCOL2")
                && body.contains("_LPH_INTCOL3"))
            || is_late_bxor_stub(body)
        {
            return true;
        }
        false
    };
    let is_broad_sdk = |body: &str| -> bool {
        if is_strong_sdk(body) || is_uv1_const_stub(body) {
            return true;
        }
        // Functions with clear Roblox user UI markers without unambiguous Junkie-only
        // strings are user payloads, not Junkie SDK helpers.
        if has_clear_user_ui(body) {
            return false;
        }
        if count_occurrences(body, "bit32.") >= 20 {
            return true;
        }
        for needle in [
            "SCRIPT_KEY",
            "isfunctionhooked",
            "hookfunction",
            "newcclosure",
            "SharedTable",
            "debug.info",
            "utf8.graphemes",
            "crypt.",
            "ServerStatsItem",
            "PerformanceStats",
            "RenderBreakdown",
            "RenderCPUFrameTime",
            "RenderGPUFrameTime",
            "UI2DTriangleCount",
            "ShadowsTriangleCount",
            "DataSendKbps",
            "DataReceiveKbps",
            "GetRelativeVelocityAtFloor",
            "InstanceCount",
            "ContactsCount",
            "TotalRakIn",
            "DataPingDetails",
            "Packets Thread",
            "Workspace.FPS",
            "Workspace.Heartbeat",
            "HeartbeatTime",
            "FrameTime * 1000000000",
            "PhysicsStepTime",
            "PhysicsReceiveKbps",
            "FrameRateManager",
            "MemoryTrackingEnabled",
            "GetMemoryUsageMbForTag",
            "Luau.AverageGcTime",
            "Luau.threads",
            "SceneTriangleCount",
            "SceneDrawcallCount",
            "ShadowsDrawcallCount",
            "PrimitivesCount",
            "MovingPrimitivesCount",
            "HeartbeatTimeMs",
            "PhysicsStepTimeMs",
            "GetTotalScriptPlusExecutionTime",
            "game.GetService(game, \"Stats\")",
            "GetJobsInfo",
            "RbxAnalyticsService",
            "GetPlaySessionId",
            "GetSessionId",
            "typeof(http.request)",
            "error(\"J\",",
            "return pcall()",
            "coroutine.wrap",
            "getfenv",
            "OverlapParams.new",
            "task.wait(5)",
            "TeleportSetting",
            "r = \"No script key",
            "tostring(({}).n)",
            "({}).n",
            "\"0123456789abcdef\"",
            "string.match(string.format(\"%*\", {}), \"0x(%x+)\")",
            "local v = uv1(uv2, arg2)\n\targ[arg2] = v",
        ] {
            if body.contains(needle) {
                return true;
            }
        }
        false
    };

    // Keep tiny user helper stubs that sit immediately before the first wrapper
    // (`return {}`, `return arg()`, empty body) while still dropping the whole
    // Junkie SDK prefix before them.
    let first_wrapper_idx = first_wrapper_idx.filter(|&w| w <= 140);
    let mut prefix_cutoff = first_wrapper_idx;
    if let Some(w) = first_wrapper_idx {
        let mut cut = w;
        loop {
            let prev = blocks
                .iter()
                .filter(|b| b.3.map_or(false, |i| i < cut))
                .max_by_key(|b| b.3.unwrap_or(0));
            let Some(pb) = prev else { break; };
            let compact: String = body_of(pb).chars().filter(|c| !c.is_whitespace()).collect();
            let after_header = compact
                .find('(')
                .and_then(|open| compact[open..].find(')').map(|c| open + c + 1))
                .map(|p| &compact[p..]);
            let empty_body = after_header == Some("end");
            let is_stub = empty_body
                || compact.ends_with("return{}end")
                || compact.ends_with("returnarg()end");
            if is_stub {
                cut = pb.3.unwrap_or(cut);
            } else {
                break;
            }
        }
        prefix_cutoff = Some(cut);
    } else {
        // Fallback for Junkie scripts whose user code does not start with a
        // `GetService`/`new` wrapper: locate the last Junkie SDK tail anchor
        // in the early prefix (`idx <= 135`) before clear user code begins.
        let mut last_anchor: Option<u32> = None;
        let is_clear_user_body = |body: &str| -> bool {
            for marker in [
                "rbxassetid://",
                "CoreGui",
                "gethui",
                "isfile",
                "writefile",
                "ScreenGui",
                "AddTab",
                "AddToggle",
                "AddButton",
                "StarterGui",
                "loadstring",
            ] {
                if body.contains(marker) {
                    return true;
                }
            }
            false
        };
        for b in &blocks {
            let Some(idx) = b.3 else { continue; };
            if idx > 135 {
                break;
            }
            let body = body_of(b);
            if idx >= 40 && !is_strong_sdk(&body) && has_clear_user_ui(&body) {
                break;
            }
            if idx >= 70 && !is_broad_sdk(&body) && is_clear_user_body(&body) {
                break;
            }
            let has_uv1_bxor_guard = body.contains("bit32.bxor(uv1, ")
                && body.contains(") == ")
                && body
                    .split("bit32.bxor(uv1, ")
                    .nth(1)
                    .and_then(|s| s.split(')').next())
                    .map_or(false, |d| d.len() >= 7 && d.bytes().all(|c| c.is_ascii_digit()));
            let is_tail_anchor = body.contains("tostring(({}).n)")
                || body.contains("({}).n")
                || body.contains("\"0123456789abcdef\"")
                || body.contains("local v = uv1(uv2, arg2)\n\targ[arg2] = v")
                || body.contains("string.match(string.format(\"%*\", {}), \"0x(%x+)\")")
                || (idx <= 135 && body.lines().count() <= 22 && has_large_bxor_pair(&body))
                || (idx <= 135 && has_uv1_bxor_guard)
                || (idx <= 105 && (body.contains("_LPH_RT") || body.contains("_LPH_INTCOL0")))
                || (idx <= 115
                    && body.contains("_LPH_CHUNK")
                    && body.contains("_LPH_INTCOL0")
                    && body.contains("_LPH_INTCOL1"))
                || (idx <= 95 && is_broad_sdk(&body));
            if is_tail_anchor {
                last_anchor = Some(idx);
            }
        }
        if let Some(la) = last_anchor {
            prefix_cutoff = Some(la + 1);
        }
    }

    let mut removed_names: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut keep_block: Vec<bool> = Vec::with_capacity(blocks.len());
    for b in &blocks {
        let body = body_of(b);
        let idx = b.3;
        let prefix = idx
            .zip(prefix_cutoff)
            .map_or(false, |(i, w)| i < w);
        let remove = prefix
            || match idx.zip(prefix_cutoff) {
                Some((i, w)) if i >= w => is_strong_sdk(&body),
                _ => is_broad_sdk(&body),
            };
        if remove {
            removed_names.insert(b.2.clone());
        }
        keep_block.push(!remove);
    }

    let last_end = blocks.last().map(|b| b.1).unwrap_or(0);
    let mut root_start = last_end + 1;
    while root_start < lines.len() && lines[root_start].trim().is_empty() {
        root_start += 1;
    }
    let root_is_junkie = root_start < lines.len() && {
        let root_txt = lines[root_start..].join("\n");
        root_txt.contains("JNKIE")
            || root_txt.contains("jnkie.com")
            || root_txt.contains("SCRIPT_KEY")
            || root_txt.contains("EXECUTING")
    };

    let mut out_lines: Vec<String> = Vec::new();
    // Header + forward declarations (drop removed names from `local fnA, fnB` declarations).
    for &line in &lines[..blocks[0].0] {
        let trimmed = line.trim_start();
        if line.starts_with("local fn") && !line.starts_with("local function") {
            let rest = line.trim_start_matches("local ").trim();
            if rest.split(", ").all(|n| n.starts_with("fn")) {
                let kept: Vec<&str> = rest
                    .split(", ")
                    .filter(|n| !removed_names.contains(n.trim()))
                    .collect();
                if kept.is_empty() {
                    continue;
                }
                out_lines.push(format!("local {}", kept.join(", ")));
                continue;
            }
        }
        out_lines.push(line.to_string());
        let _ = trimmed;
    }
    for (bi, b) in blocks.iter().enumerate() {
        if keep_block[bi] {
            for &line in &lines[b.0..=b.1] {
                out_lines.push(line.to_string());
            }
            out_lines.push(String::new());
        }
    }
    if !root_is_junkie && root_start < lines.len() {
        for &line in &lines[root_start..] {
            out_lines.push(line.to_string());
        }
    } else if root_is_junkie && root_start < lines.len() {
        if let Some(user_root) = extract_junkie_v3_inline_root(&lines[root_start..]) {
            out_lines.extend(user_root);
        }
    }
    // Trim excessive blank lines at EOF while keeping a final newline.
    while out_lines.last().map_or(false, |l| l.trim().is_empty()) {
        out_lines.pop();
    }
    let mut res = out_lines.join("\n");
    res.push('\n');
    res
}

/// Extract an embedded Junkie v3 top-level user script from a Junkie-wrapped root chunk.
/// Junkie v3 places the user payload inline inside the auth wrapper's innermost guard scope
/// (after the final `J2_*` check and before trailing `UserSettings():HasTag` / `J2_*` checks),
/// with optional inline `pcall(_LPH_RT[N](key, "<buf_0x...>", ...))` checkpoint blocks.
/// Pure-auth Junkie v2 roots return `None` so existing v2 stripping stays unchanged.
fn extract_junkie_v3_inline_root(root_lines: &[&str]) -> Option<Vec<String>> {
    let leading_tabs = |s: &str| -> usize { s.bytes().take_while(|&b| b == b'\t').count() };
    let is_junkie_marker = |s: &str| -> bool {
        s.contains("J2_")
            || s.contains("JNKIE")
            || s.contains("jnkie.com")
            || s.contains("love.lua")
            || s.contains("GetTutorialState")
            || s.contains("HasTag")
            || s.contains("_LPH_INTCOL")
            || s.contains("_LPH_CHUNK")
            || s.contains("SCRIPT_KEY")
            || s.contains("EXECUTING")
    };
    let is_strong_user_anchor = |s: &str| -> bool {
        if is_junkie_marker(s)
            || s.contains("GetMemoryUsageMbForTag")
            || s.contains("PerformanceStats")
        {
            return false;
        }
        s.contains("CreateWindow")
            || s.contains("EditOpenButton")
            || s.contains("AddTab")
            || s.contains("AddToggle")
            || s.contains("AddButton")
            || s.contains("ScreenGui")
            || s.contains("HumanoidRootPart")
            || s.contains("CharacterAdded")
            || s.contains("FireServer")
            || s.contains("InvokeServer")
            || s.contains("ViewportSize")
            || s.contains("HomeTab")
            || s.contains("MainTab")
            || s.contains("BlatantTab")
            || s.contains("SettingsTab")
    };

    let anchor_idx = root_lines.iter().position(|l| is_strong_user_anchor(l))?;

    // Walk backward from the first user-payload anchor to determine the enclosing user block's
    // indentation (`base_tabs`) and the preceding Junkie auth guard boundary.
    let mut min_tabs = leading_tabs(root_lines[anchor_idx]);
    let mut junkie_before: Option<usize> = None;
    let mut i = anchor_idx;
    while i > 0 {
        i -= 1;
        let line = root_lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_junkie_marker(line) {
            junkie_before = Some(i);
            break;
        }
        let t = leading_tabs(line);
        if t < min_tabs {
            min_tabs = t;
        }
    }
    let base_tabs = min_tabs;

    // Advance from the preceding Junkie marker past its enclosing `end` at `base_tabs`.
    let mut user_start = match junkie_before {
        Some(j) => {
            let mut k = j + 1;
            while k < anchor_idx {
                let line = root_lines[k];
                let trimmed = line.trim();
                if !trimmed.is_empty() && leading_tabs(line) <= base_tabs {
                    if trimmed == "end" {
                        k += 1;
                    }
                    break;
                }
                k += 1;
            }
            k
        }
        None => 0,
    };
    while user_start < root_lines.len() && root_lines[user_start].trim().is_empty() {
        user_start += 1;
    }
    if user_start >= root_lines.len() || leading_tabs(root_lines[user_start]) < base_tabs {
        return None;
    }

    let is_epilogue_usersettings = |idx: usize| -> bool {
        let t = root_lines[idx].trim();
        if !(t.ends_with("= UserSettings") || t.contains("UserSettings()")) {
            return false;
        }
        let lim = (idx + 12).min(root_lines.len());
        root_lines[idx..lim].iter().any(|l| {
            let lt = leading_tabs(l);
            (l.trim().is_empty() || lt >= base_tabs)
                && (l.contains("HasTag") || l.contains("GetTutorialState"))
        })
    };

    // Walk forward through the user block at `>= base_tabs` until the scope closes (`tabs < base_tabs`)
    // or a trailing Junkie epilogue (`UserSettings():HasTag`, `J2_*`, `_LPH_INTCOL`, etc.) starts.
    let mut user_end = user_start;
    let mut last_top_stmt_start = user_start;
    for idx in user_start..root_lines.len() {
        let line = root_lines[idx];
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let t = leading_tabs(line);
        if t < base_tabs {
            break;
        }
        if t == base_tabs {
            if is_junkie_marker(line) || is_epilogue_usersettings(idx) {
                break;
            }
            if !matches!(trimmed, "end" | "else" | "}") && !trimmed.starts_with("elseif ") {
                last_top_stmt_start = idx;
            }
        } else if is_junkie_marker(line) {
            user_end = last_top_stmt_start;
            break;
        }
        user_end = idx + 1;
    }
    while user_end > user_start && root_lines[user_end - 1].trim().is_empty() {
        user_end -= 1;
    }
    if user_end <= user_start {
        return None;
    }

    // Dedent the extracted user root block by `base_tabs`.
    let dedented: Vec<String> = root_lines[user_start..user_end]
        .iter()
        .map(|line| {
            if line.trim().is_empty() {
                String::new()
            } else {
                let strip = leading_tabs(line).min(base_tabs);
                line[strip..].to_string()
            }
        })
        .collect();

    // Strip any inline Junkie v3 `pcall(_LPH_RT[N](key, "<buf_0x...>", byte_tbl, len))` checkpoints.
    let cleaned = strip_inline_junkie_rt_blocks(&dedented);
    let non_empty = cleaned.iter().filter(|l| !l.trim().is_empty()).count();
    if non_empty < 30 {
        return None;
    }

    // Only emit the extracted user root if it reparses cleanly as standalone Luau.
    let candidate = cleaned.join("\n");
    if crate::luau::parser::parse(candidate.as_bytes()).is_err() {
        return None;
    }
    Some(cleaned)
}

fn strip_inline_junkie_rt_blocks(lines: &[String]) -> Vec<String> {
    fn is_ident(s: &str) -> bool {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    }
    fn parse_rt_load(s: &str) -> Option<&str> {
        if s.starts_with('\t') {
            return None;
        }
        let t = s.trim();
        let (lhs, rhs) = t.split_once(" = _LPH_RT[")?;
        let digits = rhs.strip_suffix(']')?;
        if is_ident(lhs) && !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            Some(lhs)
        } else {
            None
        }
    }
    let has_hex24_field = |s: &str| -> bool {
        let mut rest = s;
        while let Some(pos) = rest.find("._") {
            let after = &rest[pos + 2..];
            let hex_len = after.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
            if hex_len >= 24 {
                return true;
            }
            rest = after;
        }
        false
    };

    let mut drop_mask = vec![false; lines.len()];
    let mut i = 0usize;
    while i < lines.len() {
        if let Some(rt_var) = parse_rt_load(&lines[i]) {
            let buf_lim = (i + 6).min(lines.len());
            let has_buf = lines[i + 1..buf_lim]
                .iter()
                .any(|l| l.contains("\"<buf_0x"));
            if has_buf {
                // Walk backward up to 55 lines for the key-assembly sequence (`obj._<24hex>`).
                let min_back = i.saturating_sub(55);
                let mut block_start = i;
                let mut j = i;
                while j > min_back {
                    j -= 1;
                    let line = &lines[j];
                    let t = line.trim();
                    if t.is_empty() {
                        continue;
                    }
                    if line.starts_with('\t')
                        || t == "end"
                        || t.starts_with("if ")
                        || t.starts_with("for ")
                        || t.starts_with("while ")
                        || t.contains("function(")
                        || t.starts_with("return ")
                    {
                        break;
                    }
                    if has_hex24_field(t) {
                        block_start = j;
                    }
                }
                // Include an immediately preceding `<var> = pcall` assignment if present.
                let mut pcall_var: Option<String> = None;
                let mut p = block_start;
                while p > 0 {
                    p -= 1;
                    let t = lines[p].trim();
                    if t.is_empty() {
                        continue;
                    }
                    if !lines[p].starts_with('\t') {
                        if let Some(lhs) = t.strip_suffix(" = pcall") {
                            if is_ident(lhs) {
                                block_start = p;
                                pcall_var = Some(lhs.to_string());
                            }
                        }
                    }
                    break;
                }

                // Walk forward past the byte table, `<rt_var>(..., "<buf_0x...", ...)`, and `pcall(<rt_var>)`.
                let max_fwd = (i + 90).min(lines.len());
                let mut call_idx: Option<usize> = None;
                for k in (i + 1)..max_fwd {
                    let line = &lines[k];
                    if !line.starts_with('\t')
                        && line.contains("\"<buf_0x")
                        && line.contains(&format!("{rt_var}("))
                    {
                        call_idx = Some(k);
                        break;
                    }
                }
                if let Some(ci) = call_idx {
                    let mut block_end = ci;
                    for k in (ci + 1)..max_fwd {
                        let t = lines[k].trim();
                        if t.is_empty() {
                            continue;
                        }
                        if !lines[k].starts_with('\t') {
                            let direct_pcall = t == format!("pcall({rt_var})");
                            let indirect_pcall = pcall_var
                                .as_deref()
                                .map_or(false, |pv| t == format!("{pv}({rt_var})"));
                            if direct_pcall || indirect_pcall {
                                block_end = k;
                            }
                        }
                        break;
                    }
                    for slot in &mut drop_mask[block_start..=block_end] {
                        *slot = true;
                    }
                    i = block_end + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    for (idx, line) in lines.iter().enumerate() {
        if drop_mask[idx] {
            continue;
        }
        if line.trim().is_empty()
            && (out.is_empty() || out.last().map_or(false, |prev| prev.trim().is_empty()))
        {
            continue;
        }
        out.push(line.clone());
    }
    while out.last().map_or(false, |l| l.trim().is_empty()) {
        out.pop();
    }
    out
}

struct EmitCtx<'a> {
    sf_by_pid: &'a HashMap<ProtoId, StructuredFunc>,
    hoisted_names: &'a HashSet<String>,
    active_stack: Vec<ProtoId>,
}

fn scan_stmt_list_closure_refs(
    stmts: &[OutStmt],
    parent_pid: ProtoId,
    sf_by_pid: &HashMap<ProtoId, StructuredFunc>,
    closure_edges: &mut HashMap<ProtoId, HashSet<ProtoId>>,
    inline_targets: &mut HashSet<ProtoId>,
    bare_refs: &mut HashSet<ProtoId>,
) {
    for s in stmts {
        match s {
            OutStmt::Assign { targets, values } => {
                for t in targets {
                    if let OutLhs::Index(b, k) = t {
                        scan_expr_closure_refs(b, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                        scan_expr_closure_refs(k, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                    }
                }
                for v in values {
                    scan_expr_closure_refs(v, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                }
            }
            OutStmt::LocalAssign { values, .. } | OutStmt::Return(values) => {
                for v in values {
                    scan_expr_closure_refs(v, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                }
            }
            OutStmt::ExprCall(e) => {
                scan_expr_closure_refs(e, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            }
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                scan_expr_closure_refs(cond, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                scan_stmt_list_closure_refs(then_body, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                for (ec, eb) in elseifs {
                    scan_expr_closure_refs(ec, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                    scan_stmt_list_closure_refs(eb, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                }
                scan_stmt_list_closure_refs(else_body, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            }
            OutStmt::While { cond, body } | OutStmt::Repeat { body, cond } => {
                scan_expr_closure_refs(cond, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                scan_stmt_list_closure_refs(body, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            }
            OutStmt::ForNum {
                start,
                limit,
                step,
                body,
                ..
            } => {
                scan_expr_closure_refs(start, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                scan_expr_closure_refs(limit, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                scan_expr_closure_refs(step, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                scan_stmt_list_closure_refs(body, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            }
            OutStmt::ForGen { iters, body, .. } => {
                for it in iters {
                    scan_expr_closure_refs(it, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                }
                scan_stmt_list_closure_refs(body, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            }
            OutStmt::Irreducible { cases, .. } => {
                for (_, cb) in cases {
                    scan_stmt_list_closure_refs(cb, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                }
            }
            OutStmt::LocalDecl(_) | OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
        }
    }
}

fn scan_expr_closure_refs(
    e: &OutExpr,
    parent_pid: ProtoId,
    sf_by_pid: &HashMap<ProtoId, StructuredFunc>,
    closure_edges: &mut HashMap<ProtoId, HashSet<ProtoId>>,
    inline_targets: &mut HashSet<ProtoId>,
    bare_refs: &mut HashSet<ProtoId>,
) {
    match e {
        OutExpr::Closure { proto_id, .. } => {
            if sf_by_pid.contains_key(proto_id) {
                inline_targets.insert(*proto_id);
                closure_edges.entry(parent_pid).or_default().insert(*proto_id);
            }
        }
        OutExpr::FnRef(pid, _) => {
            if sf_by_pid.contains_key(pid) {
                bare_refs.insert(*pid);
            }
        }
        OutExpr::BinOp { lhs, rhs, .. } => {
            scan_expr_closure_refs(lhs, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            scan_expr_closure_refs(rhs, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => {
            scan_expr_closure_refs(val, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
        }
        OutExpr::Index { base, key } => {
            scan_expr_closure_refs(base, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            scan_expr_closure_refs(key, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
        }
        OutExpr::Call { func, args } => {
            scan_expr_closure_refs(func, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            for a in args {
                scan_expr_closure_refs(a, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            }
        }
        OutExpr::MethodCall { obj, args, .. } => {
            scan_expr_closure_refs(obj, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            for a in args {
                scan_expr_closure_refs(a, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            }
        }
        OutExpr::Table(fs) => {
            for (k, v) in fs {
                if let Some(ke) = k {
                    scan_expr_closure_refs(ke, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
                }
                scan_expr_closure_refs(v, parent_pid, sf_by_pid, closure_edges, inline_targets, bare_refs);
            }
        }
        _ => {}
    }
}

/// Format a clean Luau-comment VM ISA & handler report for standalone Stage-2 VMs
/// (e.g. `776fcb7df2cee0f9.lua`) or files with corrupted payload streams.
pub fn format_vm_isa_report(
    source_name: &str,
    diagnostic: &str,
    factories: &HashMap<String, LiftedVmFactory>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "-- Luraph v15.2 Static VM ISA Report (luraph_deobf)");
    let _ = writeln!(out, "-- Source: {}", source_name);
    let _ = writeln!(out, "-- Diagnostic: {}", diagnostic);
    let _ = writeln!(out, "-- Detected VM Factories: {}", factories.len());
    let mut keys: Vec<&String> = factories.keys().collect();
    keys.sort();
    for k in keys {
        let lf = &factories[k];
        let pct = if lf.total_handlers > 0 {
            (lf.lifted_handlers as f64 / lf.total_handlers as f64) * 100.0
        } else {
            100.0
        };
        let _ = writeln!(out, "--");
        let _ = writeln!(
            out,
            "-- Factory [{}]: dispatchers={} handlers={}/{} ({:.2}% lifted) pcall_wrapped={}",
            k,
            lf.dispatchers.len(),
            lf.lifted_handlers,
            lf.total_handlers,
            pct,
            lf.roles.is_pcall_wrapped
        );
        let _ = writeln!(
            out,
            "--   int_cols={:?} const_cols={:?} init_disp_arg={:?} entry_pc_arg={:?} chunk_arg={:?}",
            lf.roles.int_col_names,
            lf.roles.const_col_names,
            lf.roles.init_disp_arg_idx,
            lf.roles.entry_pc_arg_idx,
            lf.roles.chunk_arg_idx
        );
        let mut disp_ids: Vec<u32> = lf.dispatchers.keys().copied().collect();
        disp_ids.sort_unstable();
        for did in disp_ids {
            let d = &lf.dispatchers[&did];
            let _ = writeln!(
                out,
                "--   Dispatcher #{}: op_col={} handlers={}",
                did,
                d.op_col,
                d.handlers.len()
            );
        }
    }
    out
}

fn collect_hoisted_refs_in_func(
    sf: &StructuredFunc,
    sf_by_pid: &HashMap<ProtoId, StructuredFunc>,
    seen_closures: &mut HashSet<ProtoId>,
    refs: &mut HashSet<ProtoId>,
) {
    collect_hoisted_refs_in_stmts(&sf.body, sf_by_pid, seen_closures, refs);
}

fn collect_hoisted_refs_in_stmts(
    stmts: &[OutStmt],
    sf_by_pid: &HashMap<ProtoId, StructuredFunc>,
    seen_closures: &mut HashSet<ProtoId>,
    refs: &mut HashSet<ProtoId>,
) {
    for s in stmts {
        match s {
            OutStmt::LocalDecl(_) | OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
            OutStmt::LocalAssign { values, .. } | OutStmt::Return(values) => {
                for v in values {
                    collect_hoisted_refs_in_expr(v, sf_by_pid, seen_closures, refs);
                }
            }
            OutStmt::Assign { targets, values } => {
                for t in targets {
                    if let OutLhs::Index(b, k) = t {
                        collect_hoisted_refs_in_expr(b, sf_by_pid, seen_closures, refs);
                        collect_hoisted_refs_in_expr(k, sf_by_pid, seen_closures, refs);
                    }
                }
                for v in values {
                    collect_hoisted_refs_in_expr(v, sf_by_pid, seen_closures, refs);
                }
            }
            OutStmt::ExprCall(e) => {
                collect_hoisted_refs_in_expr(e, sf_by_pid, seen_closures, refs)
            }
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                collect_hoisted_refs_in_expr(cond, sf_by_pid, seen_closures, refs);
                collect_hoisted_refs_in_stmts(then_body, sf_by_pid, seen_closures, refs);
                for (ec, eb) in elseifs {
                    collect_hoisted_refs_in_expr(ec, sf_by_pid, seen_closures, refs);
                    collect_hoisted_refs_in_stmts(eb, sf_by_pid, seen_closures, refs);
                }
                collect_hoisted_refs_in_stmts(else_body, sf_by_pid, seen_closures, refs);
            }
            OutStmt::While { cond, body } | OutStmt::Repeat { body, cond } => {
                collect_hoisted_refs_in_expr(cond, sf_by_pid, seen_closures, refs);
                collect_hoisted_refs_in_stmts(body, sf_by_pid, seen_closures, refs);
            }
            OutStmt::ForNum {
                start,
                limit,
                step,
                body,
                ..
            } => {
                collect_hoisted_refs_in_expr(start, sf_by_pid, seen_closures, refs);
                collect_hoisted_refs_in_expr(limit, sf_by_pid, seen_closures, refs);
                collect_hoisted_refs_in_expr(step, sf_by_pid, seen_closures, refs);
                collect_hoisted_refs_in_stmts(body, sf_by_pid, seen_closures, refs);
            }
            OutStmt::ForGen { iters, body, .. } => {
                for it in iters {
                    collect_hoisted_refs_in_expr(it, sf_by_pid, seen_closures, refs);
                }
                collect_hoisted_refs_in_stmts(body, sf_by_pid, seen_closures, refs);
            }
            OutStmt::Irreducible { cases, .. } => {
                for (_, cb) in cases {
                    collect_hoisted_refs_in_stmts(cb, sf_by_pid, seen_closures, refs);
                }
            }
        }
    }
}

fn collect_hoisted_refs_in_expr(
    e: &OutExpr,
    sf_by_pid: &HashMap<ProtoId, StructuredFunc>,
    seen_closures: &mut HashSet<ProtoId>,
    refs: &mut HashSet<ProtoId>,
) {
    match e {
        OutExpr::FnRef(pid, _) => {
            refs.insert(*pid);
        }
        OutExpr::Closure { proto_id, .. } => {
            if seen_closures.insert(*proto_id) {
                if let Some(child) = sf_by_pid.get(proto_id) {
                    collect_hoisted_refs_in_stmts(
                        &child.body,
                        sf_by_pid,
                        seen_closures,
                        refs,
                    );
                }
            }
        }
        OutExpr::BinOp { lhs, rhs, .. } => {
            collect_hoisted_refs_in_expr(lhs, sf_by_pid, seen_closures, refs);
            collect_hoisted_refs_in_expr(rhs, sf_by_pid, seen_closures, refs);
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => {
            collect_hoisted_refs_in_expr(val, sf_by_pid, seen_closures, refs)
        }
        OutExpr::Index { base, key } => {
            collect_hoisted_refs_in_expr(base, sf_by_pid, seen_closures, refs);
            collect_hoisted_refs_in_expr(key, sf_by_pid, seen_closures, refs);
        }
        OutExpr::Call { func, args } => {
            collect_hoisted_refs_in_expr(func, sf_by_pid, seen_closures, refs);
            for a in args {
                collect_hoisted_refs_in_expr(a, sf_by_pid, seen_closures, refs);
            }
        }
        OutExpr::MethodCall { obj, args, .. } => {
            collect_hoisted_refs_in_expr(obj, sf_by_pid, seen_closures, refs);
            for a in args {
                collect_hoisted_refs_in_expr(a, sf_by_pid, seen_closures, refs);
            }
        }
        OutExpr::Table(fs) => {
            for (k, v) in fs {
                if let Some(ke) = k {
                    collect_hoisted_refs_in_expr(ke, sf_by_pid, seen_closures, refs);
                }
                collect_hoisted_refs_in_expr(v, sf_by_pid, seen_closures, refs);
            }
        }
        _ => {}
    }
}

fn emit_helper_function(
    out: &mut String,
    sf: &StructuredFunc,
    upval_env: &HashMap<u32, String>,
    ctx: &mut EmitCtx<'_>,
    as_local_function: bool,
) {
    let mut sig_parts = sf.params.clone();
    if sf.is_vararg {
        sig_parts.push("...".to_string());
    }
    if as_local_function {
        let _ = writeln!(out, "local function {}({})", sf.name, sig_parts.join(", "));
    } else {
        let _ = writeln!(out, "{} = function({})", sf.name, sig_parts.join(", "));
    }
    emit_top_level_decls(out, sf, 1, upval_env, &[]);
    emit_stmt_list(out, &sf.body, 1, upval_env, ctx);
    let _ = writeln!(out, "end");
}

fn emit_top_level_decls(
    out: &mut String,
    sf: &StructuredFunc,
    indent: usize,
    upval_env: &HashMap<u32, String>,
    vararg_decls: &[(String, Vec<String>)],
) {
    let mut decls: Vec<String> = Vec::new();
    if sf.uses_rt {
        decls.push("_LPH_RT".to_string());
    }
    if sf.uses_chunk {
        decls.push("_LPH_CHUNK".to_string());
    }
    if sf.uses_regs_table {
        decls.push("_regs".to_string());
    }
    for &u in &sf.upvals_used {
        if !upval_env.contains_key(&u) {
            decls.push(format!("uv{}", u));
        }
    }
    for l in &sf.locals {
        if !decls.contains(l) {
            decls.push(l.clone());
        }
    }
    for chunk in decls.chunks(16) {
        write_indent(out, indent);
        let _ = writeln!(out, "local {}", chunk.join(", "));
    }
    for (vname, elems) in vararg_decls {
        write_indent(out, indent);
        if elems.is_empty() {
            let _ = writeln!(out, "local {} = {{}}", vname);
        } else {
            let _ = writeln!(out, "local {} = {{ {} }}", vname, elems.join(", "));
        }
    }
}

fn write_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push('\t');
    }
}

fn stmt_is_section_break(stmt: &OutStmt) -> bool {
    match stmt {
        OutStmt::If { .. }
        | OutStmt::While { .. }
        | OutStmt::Repeat { .. }
        | OutStmt::ForNum { .. }
        | OutStmt::ForGen { .. }
        | OutStmt::Irreducible { .. }
        | OutStmt::Return(_) => true,
        OutStmt::LocalAssign { values, .. } | OutStmt::Assign { values, .. } => {
            values.iter().any(expr_needs_block_spacing)
        }
        OutStmt::ExprCall(e) => expr_needs_block_spacing(e),
        _ => false,
    }
}

fn expr_needs_block_spacing(e: &OutExpr) -> bool {
    match e {
        OutExpr::Closure { .. } => true,
        OutExpr::Table(fs) => {
            table_is_multiline(fs)
                || fs
                    .iter()
                    .any(|(k, v)| k.as_ref().is_some_and(expr_needs_block_spacing) || expr_needs_block_spacing(v))
        }
        OutExpr::Call { func, args } => {
            expr_needs_block_spacing(func) || args.iter().any(expr_needs_block_spacing)
        }
        OutExpr::MethodCall { obj, args, .. } => {
            expr_needs_block_spacing(obj) || args.iter().any(expr_needs_block_spacing)
        }
        OutExpr::BinOp { lhs, rhs, .. } => {
            expr_needs_block_spacing(lhs) || expr_needs_block_spacing(rhs)
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => expr_needs_block_spacing(val),
        OutExpr::Index { base, key } => {
            expr_needs_block_spacing(base) || expr_needs_block_spacing(key)
        }
        _ => false,
    }
}

fn emit_stmt_list(
    out: &mut String,
    stmts: &[OutStmt],
    indent: usize,
    upval_env: &HashMap<u32, String>,
    ctx: &mut EmitCtx<'_>,
) {
    let mut prev: Option<&OutStmt> = None;
    for stmt in stmts {
        if let Some(p) = prev {
            if (stmt_is_section_break(p) || stmt_is_section_break(stmt))
                && !out.ends_with("\n\n")
            {
                out.push('\n');
            }
        }
        let is_terminal = matches!(
            stmt,
            OutStmt::Return(_) | OutStmt::Break | OutStmt::Continue
        );
        emit_stmt(out, stmt, indent, upval_env, ctx);
        if is_terminal {
            // Luau strictly forbids any statement after `return`/`break`/`continue` in the same block!
            break;
        }
        prev = Some(stmt);
    }
}

fn emit_stmt(
    out: &mut String,
    stmt: &OutStmt,
    indent: usize,
    upval_env: &HashMap<u32, String>,
    ctx: &mut EmitCtx<'_>,
) {
    match stmt {
        OutStmt::LocalDecl(names) => {
            if names.is_empty() {
                return;
            }
            for chunk in names.chunks(16) {
                write_indent(out, indent);
                let _ = writeln!(out, "local {}", chunk.join(", "));
            }
        }
        OutStmt::LocalAssign { names, values } => {
            if names.is_empty() {
                return;
            }
            if names.len() == 1 && values.len() == 1 {
                if let OutExpr::Closure {
                    proto_id, captures, ..
                } = &values[0]
                {
                    if let Some(orig_sf) = ctx.sf_by_pid.get(proto_id) {
                        if !ctx.active_stack.contains(proto_id) {
                            write_indent(out, indent);
                            out.push_str("local ");
                            emit_inline_closure(
                                out,
                                orig_sf,
                                captures,
                                Some(names[0].as_str()),
                                indent,
                                upval_env,
                                ctx,
                            );
                            out.push('\n');
                            return;
                        }
                    }
                }
            }
            write_indent(out, indent);
            out.push_str("local ");
            out.push_str(&names.join(", "));
            out.push_str(" = ");
            if values.is_empty() {
                out.push_str("nil");
            } else {
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    emit_expr(out, v, 0, indent, upval_env, ctx);
                }
            }
            out.push('\n');
        }
        OutStmt::Assign { targets, values } => {
            if targets.is_empty() {
                return;
            }
            write_indent(out, indent);
            // Prefix `;` when LHS starts with `(` (including nested `(expr)[k].f = v`) so Luau never parses it as calling the previous line!
            if let OutLhs::Index(base, _) = &targets[0] {
                if starts_with_paren_prefix(base) {
                    out.push(';');
                }
            }
            for (i, t) in targets.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                emit_lhs(out, t, indent, upval_env, ctx);
            }
            out.push_str(" = ");
            if values.is_empty() {
                out.push_str("nil");
            } else {
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    emit_expr(out, v, 0, indent, upval_env, ctx);
                }
            }
            out.push('\n');
        }
        OutStmt::ExprCall(e) => {
            // Guarantee valid Luau call-statement syntax (prefix `;` if call receiver starts with `(`)
            write_indent(out, indent);
            match e {
                OutExpr::Call { func, .. } => {
                    if starts_with_paren_prefix(func) {
                        out.push(';');
                    }
                    emit_expr(out, e, 0, indent, upval_env, ctx);
                }
                OutExpr::MethodCall { obj, .. } => {
                    if starts_with_paren_prefix(obj) {
                        out.push(';');
                    }
                    emit_expr(out, e, 0, indent, upval_env, ctx);
                }
                other => {
                    out.push_str("local _ = ");
                    emit_expr(out, other, 0, indent, upval_env, ctx);
                }
            }
            out.push('\n');
        }
        OutStmt::Return(vals) => {
            write_indent(out, indent);
            if vals.is_empty() {
                out.push_str("return\n");
            } else {
                out.push_str("return ");
                for (i, v) in vals.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    emit_expr(out, v, 0, indent, upval_env, ctx);
                }
                out.push('\n');
            }
        }
        OutStmt::Break => {
            write_indent(out, indent);
            out.push_str("break\n");
        }
        OutStmt::Continue => {
            write_indent(out, indent);
            out.push_str("continue\n");
        }
        OutStmt::Comment(text) => {
            write_indent(out, indent);
            let clean = text.replace('\n', " ").replace('\r', "");
            let _ = writeln!(out, "-- {}", clean);
        }
        OutStmt::If {
            cond,
            then_body,
            elseifs,
            else_body,
        } => {
            write_indent(out, indent);
            out.push_str("if ");
            emit_expr(out, cond, 0, indent, upval_env, ctx);
            out.push_str(" then\n");
            emit_stmt_list(out, then_body, indent + 1, upval_env, ctx);
            for (ec, eb) in elseifs {
                write_indent(out, indent);
                out.push_str("elseif ");
                emit_expr(out, ec, 0, indent, upval_env, ctx);
                out.push_str(" then\n");
                emit_stmt_list(out, eb, indent + 1, upval_env, ctx);
            }
            if !else_body.is_empty() {
                write_indent(out, indent);
                out.push_str("else\n");
                emit_stmt_list(out, else_body, indent + 1, upval_env, ctx);
            }
            write_indent(out, indent);
            out.push_str("end\n");
        }
        OutStmt::While { cond, body } => {
            write_indent(out, indent);
            out.push_str("while ");
            emit_expr(out, cond, 0, indent, upval_env, ctx);
            out.push_str(" do\n");
            emit_stmt_list(out, body, indent + 1, upval_env, ctx);
            write_indent(out, indent);
            out.push_str("end\n");
        }
        OutStmt::Repeat { body, cond } => {
            write_indent(out, indent);
            out.push_str("repeat\n");
            emit_stmt_list(out, body, indent + 1, upval_env, ctx);
            write_indent(out, indent);
            out.push_str("until ");
            emit_expr(out, cond, 0, indent, upval_env, ctx);
            out.push('\n');
        }
        OutStmt::ForNum {
            var,
            start,
            limit,
            step,
            body,
        } => {
            write_indent(out, indent);
            let _ = write!(out, "for {} = ", var);
            emit_expr(out, start, 0, indent, upval_env, ctx);
            out.push_str(", ");
            emit_expr(out, limit, 0, indent, upval_env, ctx);
            if !matches!(step, OutExpr::Num(n) if *n == 1.0) {
                out.push_str(", ");
                emit_expr(out, step, 0, indent, upval_env, ctx);
            }
            out.push_str(" do\n");
            emit_stmt_list(out, body, indent + 1, upval_env, ctx);
            write_indent(out, indent);
            out.push_str("end\n");
        }
        OutStmt::ForGen { vars, iters, body } => {
            write_indent(out, indent);
            let vlist = if vars.is_empty() {
                "_".to_string()
            } else {
                vars.join(", ")
            };
            let _ = write!(out, "for {} in ", vlist);
            if iters.is_empty() {
                out.push_str("pairs({})");
            } else {
                for (i, it) in iters.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    emit_expr(out, it, 0, indent, upval_env, ctx);
                }
            }
            out.push_str(" do\n");
            emit_stmt_list(out, body, indent + 1, upval_env, ctx);
            write_indent(out, indent);
            out.push_str("end\n");
        }
        OutStmt::Irreducible {
            state_var,
            init_state,
            cases,
        } => {
            write_indent(out, indent);
            let _ = writeln!(out, "local {} = {}", state_var, init_state);
            write_indent(out, indent);
            out.push_str("while true do\n");
            for (i, (st_id, cbody)) in cases.iter().enumerate() {
                write_indent(out, indent + 1);
                if i == 0 {
                    let _ = writeln!(out, "if {} == {} then", state_var, st_id);
                } else {
                    let _ = writeln!(out, "elseif {} == {} then", state_var, st_id);
                }
                emit_stmt_list(out, cbody, indent + 2, upval_env, ctx);
            }
            if !cases.is_empty() {
                write_indent(out, indent + 1);
                out.push_str("else\n");
                write_indent(out, indent + 2);
                out.push_str("break\n");
                write_indent(out, indent + 1);
                out.push_str("end\n");
            } else {
                write_indent(out, indent + 1);
                out.push_str("break\n");
            }
            write_indent(out, indent);
            out.push_str("end\n");
        }
    }
}

fn emit_lhs(
    out: &mut String,
    lhs: &OutLhs,
    indent: usize,
    upval_env: &HashMap<u32, String>,
    ctx: &mut EmitCtx<'_>,
) {
    match lhs {
        OutLhs::Var(n) | OutLhs::Global(n) => out.push_str(n),
        OutLhs::Upval(u) => {
            if let Some(bound) = upval_env.get(u) {
                out.push_str(bound);
            } else {
                let _ = write!(out, "uv{}", u);
            }
        }
        OutLhs::Index(base, key) => {
            emit_prefix_expr(out, base, indent, upval_env, ctx);
            emit_index_suffix(out, key, indent, upval_env, ctx);
        }
    }
}

fn is_natural_prefix_expr(e: &OutExpr) -> bool {
    matches!(
        e,
        OutExpr::Var(_)
            | OutExpr::Global(_)
            | OutExpr::GlobalPath(_)
            | OutExpr::Upval(_)
            | OutExpr::Env
            | OutExpr::Builtin(_)
            | OutExpr::FnRef(_, _)
            | OutExpr::Index { .. }
            | OutExpr::Call { .. }
            | OutExpr::MethodCall { .. }
    )
}

/// True when emitting `e` as a prefix-expression receiver will begin with `(`,
/// including nested chains such as `("s")[k].field` or `(expr):m()()`.
fn starts_with_paren_prefix(e: &OutExpr) -> bool {
    match e {
        OutExpr::Var(_)
        | OutExpr::Global(_)
        | OutExpr::GlobalPath(_)
        | OutExpr::Upval(_)
        | OutExpr::Env
        | OutExpr::Builtin(_)
        | OutExpr::FnRef(_, _) => false,
        OutExpr::Index { base, .. } => starts_with_paren_prefix(base),
        OutExpr::Call { func, .. } => starts_with_paren_prefix(func),
        OutExpr::MethodCall { obj, .. } => starts_with_paren_prefix(obj),
        _ => true,
    }
}

fn emit_prefix_expr(
    out: &mut String,
    e: &OutExpr,
    indent: usize,
    upval_env: &HashMap<u32, String>,
    ctx: &mut EmitCtx<'_>,
) {
    if is_natural_prefix_expr(e) {
        emit_expr(out, e, 100, indent, upval_env, ctx);
    } else {
        out.push('(');
        emit_expr(out, e, 0, indent, upval_env, ctx);
        out.push(')');
    }
}

fn emit_index_suffix(
    out: &mut String,
    key: &OutExpr,
    indent: usize,
    upval_env: &HashMap<u32, String>,
    ctx: &mut EmitCtx<'_>,
) {
    if let OutExpr::Str(bs) = key {
        if is_valid_luau_ident_bytes(bs) {
            out.push('.');
            out.push_str(&String::from_utf8_lossy(bs));
            return;
        }
    }
    out.push('[');
    emit_expr(out, key, 0, indent, upval_env, ctx);
    out.push(']');
}

/// Luau binary operator precedence (returns `None` for bitwise ops emitted as `bit32.*(...)` calls).
fn binop_prec(op: IrBinOp) -> Option<(u8, u8, &'static str)> {
    Some(match op {
        IrBinOp::Eq => (3, 4, "=="),
        IrBinOp::Ne => (3, 4, "~="),
        IrBinOp::Lt => (3, 4, "<"),
        IrBinOp::Le => (3, 4, "<="),
        IrBinOp::Gt => (3, 4, ">"),
        IrBinOp::Ge => (3, 4, ">="),
        IrBinOp::Concat => (5, 5, ".."), // right-associative
        IrBinOp::Add => (6, 7, "+"),
        IrBinOp::Sub => (6, 7, "-"),
        IrBinOp::Mul => (8, 9, "*"),
        IrBinOp::Div => (8, 9, "/"),
        IrBinOp::FloorDiv => (8, 9, "//"),
        IrBinOp::Mod => (8, 9, "%"),
        IrBinOp::Pow => (11, 11, "^"), // right-associative
        _ => return None,
    })
}

fn expr_inline_len(e: &OutExpr) -> usize {
    match e {
        OutExpr::Nil => 3,
        OutExpr::Bool(b) => {
            if *b {
                4
            } else {
                5
            }
        }
        OutExpr::Num(n) => fmt_num(*n).len(),
        OutExpr::Str(bs) => bs.len() + 2,
        OutExpr::Roblox(r) => r.luau_expr().len(),
        OutExpr::Builtin(b) => b.luau_name().len(),
        OutExpr::GlobalPath(parts) => {
            parts.iter().map(|x| x.len()).sum::<usize>() + parts.len().saturating_sub(1)
        }
        OutExpr::Var(n) | OutExpr::Global(n) => n.len(),
        OutExpr::Upval(_) => 4,
        OutExpr::Env => 4,
        OutExpr::Vararg => 3,
        OutExpr::FnRef(_, name) => name.len(),
        OutExpr::Closure { .. } => 10,
        OutExpr::BinOp { lhs, rhs, .. } => expr_inline_len(lhs) + expr_inline_len(rhs) + 3,
        OutExpr::UnOp { val, .. } => expr_inline_len(val) + 4,
        OutExpr::Index { base, key } => expr_inline_len(base) + expr_inline_len(key) + 1,
        OutExpr::Call { func, args } => {
            expr_inline_len(func)
                + 2
                + args.iter().map(expr_inline_len).sum::<usize>()
                + args.len().saturating_sub(1) * 2
        }
        OutExpr::MethodCall { obj, method, args } => {
            expr_inline_len(obj)
                + method.len()
                + 3
                + args.iter().map(expr_inline_len).sum::<usize>()
                + args.len().saturating_sub(1) * 2
        }
        OutExpr::Table(fields) => {
            let mut len = 4usize;
            for (i, (k, v)) in fields.iter().enumerate() {
                if i > 0 {
                    len += 2;
                }
                if let Some(ke) = k {
                    if let OutExpr::Str(bs) = ke {
                        if is_valid_luau_ident_bytes(bs) {
                            len += bs.len();
                        } else {
                            len += expr_inline_len(ke);
                        }
                    } else {
                        len += expr_inline_len(ke);
                    }
                    len += 3;
                }
                len += expr_inline_len(v);
            }
            len
        }
        OutExpr::UnpackPack(p) => expr_inline_len(p) * 2 + 22,
        OutExpr::UnpackSlice(p, _) => expr_inline_len(p) * 2 + 26,
    }
}

fn table_is_multiline(fields: &[(Option<OutExpr>, OutExpr)]) -> bool {
    if fields.len() > 3 {
        return true;
    }
    if fields.iter().any(|(k, v)| {
        matches!(v, OutExpr::Closure { .. })
            || k.as_ref().is_some_and(|ke| matches!(ke, OutExpr::Closure { .. }))
    }) {
        return true;
    }
    if fields
        .iter()
        .any(|(_, v)| matches!(v, OutExpr::Table(inner) if table_is_multiline(inner)))
    {
        return true;
    }
    let mut len = 4usize;
    for (i, (k, v)) in fields.iter().enumerate() {
        if i > 0 {
            len += 2;
        }
        if let Some(ke) = k {
            if let OutExpr::Str(bs) = ke {
                if is_valid_luau_ident_bytes(bs) {
                    len += bs.len();
                } else {
                    len += expr_inline_len(ke);
                }
            } else {
                len += expr_inline_len(ke);
            }
            len += 3;
        }
        len += expr_inline_len(v);
        if len > 78 {
            return true;
        }
    }
    len > 78
}

fn emit_expr(
    out: &mut String,
    expr: &OutExpr,
    min_prec: u8,
    indent: usize,
    upval_env: &HashMap<u32, String>,
    ctx: &mut EmitCtx<'_>,
) {
    match expr {
        OutExpr::Nil => out.push_str("nil"),
        OutExpr::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        OutExpr::Num(n) => {
            let s = fmt_num(*n);
            let needs_paren = min_prec > 10 && (s.starts_with('-') || s.contains('/'));
            if needs_paren {
                out.push('(');
                out.push_str(&s);
                out.push(')');
            } else {
                out.push_str(&s);
            }
        }
        OutExpr::Str(bs) => emit_luau_string(out, bs),
        OutExpr::Roblox(r) => out.push_str(&r.luau_expr()),
        OutExpr::Builtin(b) => out.push_str(b.luau_name()),
        OutExpr::GlobalPath(parts) => out.push_str(&parts.join(".")),
        OutExpr::Var(n) | OutExpr::Global(n) => out.push_str(n),
        OutExpr::Upval(u) => {
            if let Some(bound) = upval_env.get(u) {
                out.push_str(bound);
            } else {
                let _ = write!(out, "uv{}", u);
            }
        }
        OutExpr::Env => out.push_str("_ENV"),
        OutExpr::Vararg => out.push_str("..."),
        OutExpr::FnRef(_, name) => out.push_str(name),
        OutExpr::Closure {
            proto_id,
            fallback_name,
            captures,
        } => {
            if let Some(orig_sf) = ctx.sf_by_pid.get(proto_id) {
                if !ctx.active_stack.contains(proto_id) {
                    emit_inline_closure(out, orig_sf, captures, None, indent, upval_env, ctx);
                    return;
                }
            }
            out.push_str(fallback_name);
        }
        OutExpr::BinOp { op, lhs, rhs } => {
            if let Some((prec, rhs_prec, sym)) = binop_prec(*op) {
                let wrap = prec < min_prec;
                if wrap {
                    out.push('(');
                }
                emit_expr(out, lhs, prec, indent, upval_env, ctx);
                let _ = write!(out, " {} ", sym);
                emit_expr(out, rhs, rhs_prec, indent, upval_env, ctx);
                if wrap {
                    out.push(')');
                }
            } else {
                match op {
                    IrBinOp::BitXor => {
                        out.push_str("bit32.bxor(");
                        emit_expr(out, lhs, 0, indent, upval_env, ctx);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0, indent, upval_env, ctx);
                        out.push(')');
                    }
                    IrBinOp::BitAnd => {
                        out.push_str("bit32.band(");
                        emit_expr(out, lhs, 0, indent, upval_env, ctx);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0, indent, upval_env, ctx);
                        out.push(')');
                    }
                    IrBinOp::BitOr => {
                        out.push_str("bit32.bor(");
                        emit_expr(out, lhs, 0, indent, upval_env, ctx);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0, indent, upval_env, ctx);
                        out.push(')');
                    }
                    IrBinOp::BitLshift => {
                        out.push_str("bit32.lshift(");
                        emit_expr(out, lhs, 0, indent, upval_env, ctx);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0, indent, upval_env, ctx);
                        out.push(')');
                    }
                    IrBinOp::BitRshift => {
                        out.push_str("bit32.rshift(");
                        emit_expr(out, lhs, 0, indent, upval_env, ctx);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0, indent, upval_env, ctx);
                        out.push(')');
                    }
                    IrBinOp::BitArshift => {
                        out.push_str("bit32.arshift(");
                        emit_expr(out, lhs, 0, indent, upval_env, ctx);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0, indent, upval_env, ctx);
                        out.push(')');
                    }
                    IrBinOp::BitLrotate => {
                        out.push_str("bit32.lrotate(");
                        emit_expr(out, lhs, 0, indent, upval_env, ctx);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0, indent, upval_env, ctx);
                        out.push(')');
                    }
                    IrBinOp::BitRrotate => {
                        out.push_str("bit32.rrotate(");
                        emit_expr(out, lhs, 0, indent, upval_env, ctx);
                        out.push_str(", ");
                        emit_expr(out, rhs, 0, indent, upval_env, ctx);
                        out.push(')');
                    }
                    IrBinOp::Imul32 => {
                        out.push_str("bit32.band(");
                        emit_expr(out, lhs, 8, indent, upval_env, ctx);
                        out.push_str(" * ");
                        emit_expr(out, rhs, 9, indent, upval_env, ctx);
                        out.push_str(", 4294967295)");
                    }
                    _ => unreachable!(),
                }
            }
        }
        OutExpr::UnOp { op, val } => match op {
            IrUnOp::Neg => {
                let wrap = 10 < min_prec;
                if wrap {
                    out.push('(');
                }
                out.push('-');
                // Guard against `--` turning into a Lua comment when negating a negative number!
                if matches!(val.as_ref(), OutExpr::Num(n) if *n < 0.0)
                    || matches!(val.as_ref(), OutExpr::UnOp { op: IrUnOp::Neg, .. })
                {
                    out.push('(');
                    emit_expr(out, val, 0, indent, upval_env, ctx);
                    out.push(')');
                } else {
                    emit_expr(out, val, 10, indent, upval_env, ctx);
                }
                if wrap {
                    out.push(')');
                }
            }
            IrUnOp::Not => {
                let wrap = 10 < min_prec;
                if wrap {
                    out.push('(');
                }
                out.push_str("not ");
                emit_expr(out, val, 10, indent, upval_env, ctx);
                if wrap {
                    out.push(')');
                }
            }
            IrUnOp::Len => {
                let wrap = 10 < min_prec;
                if wrap {
                    out.push('(');
                }
                out.push('#');
                emit_expr(out, val, 10, indent, upval_env, ctx);
                if wrap {
                    out.push(')');
                }
            }
            IrUnOp::BitNot => {
                out.push_str("bit32.bnot(");
                emit_expr(out, val, 0, indent, upval_env, ctx);
                out.push(')');
            }
            IrUnOp::ToU32 => {
                out.push_str("bit32.bor(");
                emit_expr(out, val, 0, indent, upval_env, ctx);
                out.push_str(", 0)");
            }
        },
        OutExpr::Index { base, key } => {
            emit_prefix_expr(out, base, indent, upval_env, ctx);
            emit_index_suffix(out, key, indent, upval_env, ctx);
        }
        OutExpr::Call { func, args } => {
            emit_prefix_expr(out, func, indent, upval_env, ctx);
            out.push('(');
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                emit_expr(out, a, 0, indent, upval_env, ctx);
            }
            out.push(')');
        }
        OutExpr::MethodCall { obj, method, args } => {
            emit_prefix_expr(out, obj, indent, upval_env, ctx);
            let _ = write!(out, ":{}(", method);
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                emit_expr(out, a, 0, indent, upval_env, ctx);
            }
            out.push(')');
        }
        OutExpr::Table(fields) => {
            if fields.is_empty() {
                out.push_str("{}");
            } else if table_is_multiline(fields) {
                out.push_str("{\n");
                for (k, v) in fields.iter() {
                    write_indent(out, indent + 1);
                    if let Some(ke) = k {
                        if let OutExpr::Str(bs) = ke {
                            if is_valid_luau_ident_bytes(bs) {
                                out.push_str(&String::from_utf8_lossy(bs));
                                out.push_str(" = ");
                                emit_expr(out, v, 0, indent + 1, upval_env, ctx);
                                out.push_str(",\n");
                                continue;
                            }
                        }
                        out.push('[');
                        emit_expr(out, ke, 0, indent + 1, upval_env, ctx);
                        out.push_str("] = ");
                    }
                    emit_expr(out, v, 0, indent + 1, upval_env, ctx);
                    out.push_str(",\n");
                }
                write_indent(out, indent);
                out.push('}');
            } else {
                out.push_str("{ ");
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    if let Some(ke) = k {
                        if let OutExpr::Str(bs) = ke {
                            if is_valid_luau_ident_bytes(bs) {
                                out.push_str(&String::from_utf8_lossy(bs));
                                out.push_str(" = ");
                                emit_expr(out, v, 0, indent, upval_env, ctx);
                                continue;
                            }
                        }
                        out.push('[');
                        emit_expr(out, ke, 0, indent, upval_env, ctx);
                        out.push_str("] = ");
                    }
                    emit_expr(out, v, 0, indent, upval_env, ctx);
                }
                out.push_str(" }");
            }
        }
        OutExpr::UnpackPack(p) => {
            out.push_str("table.unpack(");
            emit_expr(out, p, 0, indent, upval_env, ctx);
            out.push_str(", 1, ");
            emit_prefix_expr(out, p, indent, upval_env, ctx);
            out.push_str(".n)");
        }
        OutExpr::UnpackSlice(p, start) => {
            out.push_str("table.unpack(");
            emit_expr(out, p, 0, indent, upval_env, ctx);
            let _ = write!(out, ", {}, ", start);
            emit_prefix_expr(out, p, indent, upval_env, ctx);
            out.push_str(".n)");
        }
    }
}

/// Emit a child `StructuredFunc` lexically nested at its `NewClosure` creation site,
/// binding its upvalues to real outer lexical variable names and alpha-renaming any colliding
/// child parameters/locals so captured outer variables are never shadowed.
fn emit_inline_closure(
    out: &mut String,
    orig_sf: &StructuredFunc,
    captures: &[OutCapture],
    local_fn_name: Option<&str>,
    indent: usize,
    parent_upval_env: &HashMap<u32, String>,
    ctx: &mut EmitCtx<'_>,
) {
    let child_zbase = orig_sf.upvals_used.contains(&0);
    let mut child_upval_env: HashMap<u32, String> = HashMap::new();
    let mut vararg_decls: Vec<(String, Vec<String>)> = Vec::new();

    for (slot_idx, cap) in captures.iter().enumerate() {
        let uv_idx = if child_zbase {
            slot_idx as u32
        } else {
            (slot_idx as u32) + 1
        };
        match cap {
            OutCapture::Var(vname) => {
                child_upval_env.insert(uv_idx, vname.clone());
            }
            OutCapture::ParentUpval(pu) => {
                if let Some(resolved) = parent_upval_env.get(pu) {
                    child_upval_env.insert(uv_idx, resolved.clone());
                } else {
                    child_upval_env.insert(uv_idx, format!("uv{}", pu));
                }
            }
            OutCapture::VarargRegs(names) => {
                let vname = format!("_uv_vararg_{}", uv_idx);
                vararg_decls.push((vname.clone(), names.clone()));
                child_upval_env.insert(uv_idx, vname);
            }
        }
    }

    let forbidden: HashSet<String> = child_upval_env.values().cloned().collect();
    let mut declared_in_child: HashSet<String> = HashSet::new();
    let mut all_used_in_child: HashSet<String> = forbidden.clone();
    all_used_in_child.extend(ctx.hoisted_names.iter().cloned());
    for (vn, _) in &vararg_decls {
        all_used_in_child.insert(vn.clone());
    }
    for p in &orig_sf.params {
        declared_in_child.insert(p.clone());
        all_used_in_child.insert(p.clone());
    }
    for l in &orig_sf.locals {
        declared_in_child.insert(l.clone());
        all_used_in_child.insert(l.clone());
    }
    collect_child_declared_and_used(&orig_sf.body, &mut declared_in_child, &mut all_used_in_child);

    let mut collisions: Vec<String> = declared_in_child
        .into_iter()
        .filter(|n| forbidden.contains(n))
        .collect();
    collisions.sort();

    let renamed_sf_owned;
    let sf: &StructuredFunc = if collisions.is_empty() {
        orig_sf
    } else {
        let mut rename_map: HashMap<String, String> = HashMap::new();
        for old in collisions {
            let mut k = 2usize;
            let fresh = loop {
                let cand = format!("{}{}", old, k);
                if all_used_in_child.insert(cand.clone()) {
                    break cand;
                }
                k += 1;
            };
            rename_map.insert(old, fresh);
        }
        let mut cloned = orig_sf.clone();
        for p in &mut cloned.params {
            if let Some(nr) = rename_map.get(p) {
                *p = nr.clone();
            }
        }
        for l in &mut cloned.locals {
            if let Some(nr) = rename_map.get(l) {
                *l = nr.clone();
            }
        }
        rename_stmt_list_vars(&mut cloned.body, &rename_map);
        renamed_sf_owned = cloned;
        &renamed_sf_owned
    };

    let mut sig_parts = sf.params.clone();
    if sf.is_vararg {
        sig_parts.push("...".to_string());
    }
    if let Some(fname) = local_fn_name {
        let _ = write!(out, "function {}({})\n", fname, sig_parts.join(", "));
    } else {
        let _ = write!(out, "function({})\n", sig_parts.join(", "));
    }
    ctx.active_stack.push(sf.proto_id);
    emit_top_level_decls(out, sf, indent + 1, &child_upval_env, &vararg_decls);
    emit_stmt_list(out, &sf.body, indent + 1, &child_upval_env, ctx);
    ctx.active_stack.pop();
    write_indent(out, indent);
    out.push_str("end");
}

fn collect_child_declared_and_used(
    stmts: &[OutStmt],
    declared: &mut HashSet<String>,
    used: &mut HashSet<String>,
) {
    for s in stmts {
        match s {
            OutStmt::LocalDecl(names) => {
                for n in names {
                    declared.insert(n.clone());
                    used.insert(n.clone());
                }
            }
            OutStmt::LocalAssign { names, values } => {
                for n in names {
                    declared.insert(n.clone());
                    used.insert(n.clone());
                }
                for v in values {
                    collect_expr_names(v, used);
                }
            }
            OutStmt::Assign { targets, values } => {
                for t in targets {
                    match t {
                        OutLhs::Var(n) => {
                            used.insert(n.clone());
                        }
                        OutLhs::Index(b, k) => {
                            collect_expr_names(b, used);
                            collect_expr_names(k, used);
                        }
                        OutLhs::Global(_) | OutLhs::Upval(_) => {}
                    }
                }
                for v in values {
                    collect_expr_names(v, used);
                }
            }
            OutStmt::ExprCall(e) => collect_expr_names(e, used),
            OutStmt::Return(vs) => {
                for v in vs {
                    collect_expr_names(v, used);
                }
            }
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                collect_expr_names(cond, used);
                collect_child_declared_and_used(then_body, declared, used);
                for (ec, eb) in elseifs {
                    collect_expr_names(ec, used);
                    collect_child_declared_and_used(eb, declared, used);
                }
                collect_child_declared_and_used(else_body, declared, used);
            }
            OutStmt::While { cond, body } | OutStmt::Repeat { body, cond } => {
                collect_expr_names(cond, used);
                collect_child_declared_and_used(body, declared, used);
            }
            OutStmt::ForNum {
                var,
                start,
                limit,
                step,
                body,
            } => {
                declared.insert(var.clone());
                used.insert(var.clone());
                collect_expr_names(start, used);
                collect_expr_names(limit, used);
                collect_expr_names(step, used);
                collect_child_declared_and_used(body, declared, used);
            }
            OutStmt::ForGen { vars, iters, body } => {
                for v in vars {
                    declared.insert(v.clone());
                    used.insert(v.clone());
                }
                for it in iters {
                    collect_expr_names(it, used);
                }
                collect_child_declared_and_used(body, declared, used);
            }
            OutStmt::Irreducible {
                state_var, cases, ..
            } => {
                declared.insert(state_var.clone());
                used.insert(state_var.clone());
                for (_, cb) in cases {
                    collect_child_declared_and_used(cb, declared, used);
                }
            }
            OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
        }
    }
}

fn collect_expr_names(e: &OutExpr, used: &mut HashSet<String>) {
    match e {
        OutExpr::Var(n) => {
            used.insert(n.clone());
        }
        OutExpr::Closure { captures, .. } => {
            for cap in captures {
                match cap {
                    OutCapture::Var(n) => {
                        used.insert(n.clone());
                    }
                    OutCapture::VarargRegs(ns) => {
                        for n in ns {
                            used.insert(n.clone());
                        }
                    }
                    OutCapture::ParentUpval(_) => {}
                }
            }
        }
        OutExpr::BinOp { lhs, rhs, .. } => {
            collect_expr_names(lhs, used);
            collect_expr_names(rhs, used);
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => collect_expr_names(val, used),
        OutExpr::Index { base, key } => {
            collect_expr_names(base, used);
            collect_expr_names(key, used);
        }
        OutExpr::Call { func, args } => {
            collect_expr_names(func, used);
            for a in args {
                collect_expr_names(a, used);
            }
        }
        OutExpr::MethodCall { obj, args, .. } => {
            collect_expr_names(obj, used);
            for a in args {
                collect_expr_names(a, used);
            }
        }
        OutExpr::Table(fs) => {
            for (k, v) in fs {
                if let Some(ke) = k {
                    collect_expr_names(ke, used);
                }
                collect_expr_names(v, used);
            }
        }
        _ => {}
    }
}

pub(crate) fn rename_stmt_list_vars(stmts: &mut [OutStmt], map: &HashMap<String, String>) {
    for s in stmts {
        match s {
            OutStmt::LocalDecl(names) => {
                for n in names {
                    if let Some(nr) = map.get(n) {
                        *n = nr.clone();
                    }
                }
            }
            OutStmt::LocalAssign { names, values } => {
                for n in names {
                    if let Some(nr) = map.get(n) {
                        *n = nr.clone();
                    }
                }
                for v in values {
                    rename_expr_vars(v, map);
                }
            }
            OutStmt::Assign { targets, values } => {
                for t in targets {
                    match t {
                        OutLhs::Var(n) => {
                            if let Some(nr) = map.get(n) {
                                *n = nr.clone();
                            }
                        }
                        OutLhs::Index(b, k) => {
                            rename_expr_vars(b, map);
                            rename_expr_vars(k, map);
                        }
                        OutLhs::Global(_) | OutLhs::Upval(_) => {}
                    }
                }
                for v in values {
                    rename_expr_vars(v, map);
                }
            }
            OutStmt::ExprCall(e) => rename_expr_vars(e, map),
            OutStmt::Return(vs) => {
                for v in vs {
                    rename_expr_vars(v, map);
                }
            }
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                rename_expr_vars(cond, map);
                rename_stmt_list_vars(then_body, map);
                for (ec, eb) in elseifs {
                    rename_expr_vars(ec, map);
                    rename_stmt_list_vars(eb, map);
                }
                rename_stmt_list_vars(else_body, map);
            }
            OutStmt::While { cond, body } | OutStmt::Repeat { body, cond } => {
                rename_expr_vars(cond, map);
                rename_stmt_list_vars(body, map);
            }
            OutStmt::ForNum {
                var,
                start,
                limit,
                step,
                body,
            } => {
                if let Some(nr) = map.get(var) {
                    *var = nr.clone();
                }
                rename_expr_vars(start, map);
                rename_expr_vars(limit, map);
                rename_expr_vars(step, map);
                rename_stmt_list_vars(body, map);
            }
            OutStmt::ForGen { vars, iters, body } => {
                for v in vars {
                    if let Some(nr) = map.get(v) {
                        *v = nr.clone();
                    }
                }
                for it in iters {
                    rename_expr_vars(it, map);
                }
                rename_stmt_list_vars(body, map);
            }
            OutStmt::Irreducible {
                state_var, cases, ..
            } => {
                if let Some(nr) = map.get(state_var) {
                    *state_var = nr.clone();
                }
                for (_, cb) in cases {
                    rename_stmt_list_vars(cb, map);
                }
            }
            OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
        }
    }
}

fn rename_expr_vars(e: &mut OutExpr, map: &HashMap<String, String>) {
    match e {
        OutExpr::Var(n) => {
            if let Some(nr) = map.get(n) {
                *n = nr.clone();
            }
        }
        OutExpr::Closure { captures, .. } => {
            for cap in captures {
                match cap {
                    OutCapture::Var(n) => {
                        if let Some(nr) = map.get(n) {
                            *n = nr.clone();
                        }
                    }
                    OutCapture::VarargRegs(ns) => {
                        for n in ns {
                            if let Some(nr) = map.get(n) {
                                *n = nr.clone();
                            }
                        }
                    }
                    OutCapture::ParentUpval(_) => {}
                }
            }
        }
        OutExpr::BinOp { lhs, rhs, .. } => {
            rename_expr_vars(lhs, map);
            rename_expr_vars(rhs, map);
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => rename_expr_vars(val, map),
        OutExpr::Index { base, key } => {
            rename_expr_vars(base, map);
            rename_expr_vars(key, map);
        }
        OutExpr::Call { func, args } => {
            rename_expr_vars(func, map);
            for a in args {
                rename_expr_vars(a, map);
            }
        }
        OutExpr::MethodCall { obj, args, .. } => {
            rename_expr_vars(obj, map);
            for a in args {
                rename_expr_vars(a, map);
            }
        }
        OutExpr::Table(fs) => {
            for (k, v) in fs {
                if let Some(ke) = k {
                    rename_expr_vars(ke, map);
                }
                rename_expr_vars(v, map);
            }
        }
        _ => {}
    }
}

pub fn emit_luau_string(out: &mut String, bytes: &[u8]) {
    out.push('"');
    for &b in bytes {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7E => out.push(b as char),
            _ => {
                // Always 3-digit zero-padded decimal escape so a following ASCII digit never merges!
                let _ = write!(out, "\\{:03}", b);
            }
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_junkie_wrapper_extracts_v3_inline_root_and_drops_v2_auth_root() {
        // Junkie v2 pure-auth root: must be completely dropped while keeping user functions.
        let v2_src = "\
-- header
local function fn1()
\tlocal s = \"JNKIE\"
\treturn s
end

local function fn2(arg)
\treturn arg.GetService(arg, \"Players\")
end

local k = getgenv().SCRIPT_KEY
if not k then
\tloadstring(game:HttpGet(\"https://jnkie.com/sdk/love.lua\"))()
\treturn
end
";
        let v2_out = strip_junkie_wrapper(v2_src.to_string());
        assert!(v2_out.contains("local function fn2(arg)"));
        assert!(!v2_out.contains("JNKIE"));
        assert!(!v2_out.contains("jnkie.com"));
        assert!(!v2_out.contains("SCRIPT_KEY"));

        // Junkie v3 inline user root: must extract, dedent, strip inline `_LPH_RT[125]`
        // checkpoints and trailing `UserSettings():HasTag` / `J2_017`, and reparse cleanly.
        let mut v3_root = String::new();
        v3_root.push_str("-- header\n");
        v3_root.push_str("local function fn1()\n\treturn \"JNKIE\"\nend\n\n");
        v3_root.push_str("local function fn2(arg)\n\treturn arg.GetService(arg, \"Players\")\nend\n\n");
        v3_root.push_str("local s = \"JNKIE\"\n");
        v3_root.push_str("if ok then\n");
        v3_root.push_str("\tif not packed then\n\t\tv(\"J2_194\")\n\tend\n\n");
        v3_root.push_str("\tlocal win = lib:CreateWindow({ Title = \"Demo\" })\n");
        v3_root.push_str("\twin:EditOpenButton({ Title = \"Open\" })\n");
        for i in 0..32 {
            v3_root.push_str(&format!("\tlocal x{} = {}\n", i, i));
        }
        v3_root.push_str("\tok7 = pcall\n");
        v3_root.push_str("\tok4 = ok11._01d8f6cda71dba992f52002c\n");
        v3_root.push_str("\theartbeat = _LPH_RT[125]\n");
        v3_root.push_str("\tok5 = \"<buf_0x19af9>\"\n");
        v3_root.push_str("\tresult3 = {\n\t\t1,\n\t\t2,\n\t}\n");
        v3_root.push_str("\theartbeat = heartbeat(typeName2, \"<buf_0x19af9>\", result3, 268)\n");
        v3_root.push_str("\tok7(heartbeat)\n");
        v3_root.push_str("\tlocal tab = win:AddTab({ Title = \"Main\" })\n");
        v3_root.push_str("\tok4 = UserSettings\n");
        v3_root.push_str("\tn32 = ok4().HasTag\n");
        v3_root.push_str("\tv(\"J2_017\")\n");
        v3_root.push_str("end\n");

        let v3_out = strip_junkie_wrapper(v3_root);
        assert!(v3_out.contains("local function fn2(arg)"));
        assert!(v3_out.contains("local win = lib:CreateWindow({ Title = \"Demo\" })"));
        assert!(v3_out.contains("local tab = win:AddTab({ Title = \"Main\" })"));
        assert!(
            v3_out.lines().any(|l| l == "local win = lib:CreateWindow({ Title = \"Demo\" })"),
            "extracted v3 user root must be dedented to 0 tabs"
        );
        assert!(!v3_out.contains("JNKIE"));
        assert!(!v3_out.contains("J2_"));
        assert!(!v3_out.contains("_LPH_RT"));
        assert!(!v3_out.contains("<buf_0x"));
        assert!(!v3_out.contains("HasTag"));
        assert!(
            crate::luau::parser::parse(v3_out.as_bytes()).is_ok(),
            "stripped v3 output must reparse cleanly as Luau"
        );
    }
}

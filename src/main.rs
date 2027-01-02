use std::cell::RefCell;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::rc::Rc;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use luraph_deobf::cff::lift_native_protos;
use luraph_deobf::cfg::{
    build_extra_module_cfg_with_hints, build_module_cfg, build_module_cfg_with_hints,
    build_module_cfg_with_vm, build_module_cfg_with_vm_and_hints,
    build_root_only_cfg_with_vm_hints, brute_instantiate_raw_descriptors,
    collect_probe_game_ids, collect_probe_place_ids, count_remaining_proto_descriptors,
    format_ir_module, remaining_proto_descriptor_cids, snapshot_pristine_chunk, CfgBuildStats,
    PristineChunkSnapshot,
};
use luraph_deobf::codegen::{emit_module_luau, format_vm_isa_report, CodegenOptions};
use luraph_deobf::deser::value::{LuaTable, TableSnapshot, Val};
use luraph_deobf::deser::{deserialize_stage2, RawProtoKind};
use luraph_deobf::deser::extract::classify_outer_table;
use luraph_deobf::progress;
use luraph_deobf::stage1::{
    classify_and_unpack, extract_outer_setmetatable, normalize_stage2_chunk,
    parse_luau_with_recovery, SampleKind,
};
use luraph_deobf::vm::analyze_all_vm_factories;
use luraph_deobf::vm_exec::{
    resolve_unknown_dyn_salts_and_disps, unpack_user_chunk_detailed, FallbackHints,
};

struct CliArgs {
    input: PathBuf,
    output: Option<PathBuf>,
    dump_stage2: bool,
    dump_disasm: bool,
    dump_ir: bool,
    keep_bootstrap: bool,
    no_unpack: bool,
    no_precheck: bool,
    script_key: Option<String>,
    smc_patch: bool,
    smc_handler: Option<PathBuf>,
    jobs: usize,
    stats: bool,
    progress: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: luraph_deobf <input.lua|dir> [-o <out_file|out_dir>] [--dump-stage2] [--dump-disasm] [--dump-ir] [--keep-bootstrap] [--no-unpack] [--no-precheck] [--script-key KEY] [--smc-patch] [--smc-handler FILE] [--jobs N] [--stats] [--progress]"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        std::process::exit(if args.is_empty() { 1 } else { 0 });
    }

    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut dump_stage2 = false;
    let mut dump_disasm = false;
    let mut dump_ir = false;
    let mut keep_bootstrap = false;
    let mut no_unpack = false;
    let mut no_precheck = false;
    let mut script_key: Option<String> = None;
    let mut smc_patch = false;
    let mut smc_handler: Option<PathBuf> = None;
    let mut jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut stats = false;
    let mut progress_flag = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing path after -o/--output".into());
                }
                output = Some(PathBuf::from(&args[i]));
            }
            "--dump-stage2" => dump_stage2 = true,
            "--dump-disasm" => dump_disasm = true,
            "--dump-ir" => dump_ir = true,
            "--keep-bootstrap" => keep_bootstrap = true,
            "--no-unpack" => no_unpack = true,
            "--no-precheck" => no_precheck = true,
            "--script-key" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing key after --script-key".into());
                }
                script_key = Some(args[i].clone());
            }
            "--smc-patch" => smc_patch = true,
            "--smc-handler" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing file path after --smc-handler".into());
                }
                smc_handler = Some(PathBuf::from(&args[i]));
            }
            "-j" | "--jobs" => {
                i += 1;
                if i >= args.len() {
                    return Err("missing number after --jobs".into());
                }
                jobs = args[i]
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --jobs value '{}'", args[i]))?
                    .max(1);
            }
            "--stats" => stats = true,
            "--progress" => progress_flag = true,
            flag if flag.starts_with('-') => {
                return Err(format!("unknown flag '{}'", flag));
            }
            pos => {
                if input.is_none() {
                    input = Some(PathBuf::from(pos));
                } else {
                    return Err(format!("unexpected positional argument '{}'", pos));
                }
            }
        }
        i += 1;
    }

    let input = input.ok_or_else(|| "missing <input.lua|dir>".to_string())?;
    Ok(CliArgs {
        input,
        output,
        dump_stage2,
        dump_disasm,
        dump_ir,
        keep_bootstrap,
        no_unpack,
        no_precheck,
        script_key,
        smc_patch,
        smc_handler,
        jobs,
        stats,
        progress: progress_flag,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileOutcome {
    DeobfOk,
    StandaloneIsaReport,
    CorruptedIsaReport,
    SkippedNonLuraph,
    ParseOrIoError,
}

struct FileResult {
    idx: usize,
    fname: String,
    outcome: FileOutcome,
    reparse_ok: bool,
    reparse_err: Option<String>,
    diag: String,
    cfg_stats: CfgBuildStats,
    native_lifted: usize,
    emitted_bytes: usize,
    elapsed_ms: f64,
    stdout_payload: Option<String>,
}

fn stem_name(p: &Path) -> String {
    p.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string())
}

fn resolve_out_path(cli: &CliArgs, input_file: &Path, is_dir_mode: bool, ext: &str) -> Option<PathBuf> {
    let out = cli.output.as_ref()?;
    if is_dir_mode || out.is_dir() {
        Some(out.join(format!("{}.{}", stem_name(input_file), ext)))
    } else if ext == "luau" {
        Some(out.clone())
    } else {
        let parent = out.parent().unwrap_or_else(|| Path::new("."));
        Some(parent.join(format!("{}.{}", stem_name(out), ext)))
    }
}

fn write_optional_file(path: Option<PathBuf>, content: &[u8]) -> Result<(), String> {
    if let Some(p) = path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {}", e))?;
            }
        }
        fs::write(&p, content).map_err(|e| format!("write '{}' failed: {}", p.display(), e))?;
    }
    Ok(())
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

type IntColSnapshot = Vec<(Rc<RefCell<LuaTable>>, TableSnapshot)>;

fn snapshot_proto_int_cols(
    session: &luraph_deobf::deser::Stage2Session,
    lifted_factories: &HashMap<String, luraph_deobf::vm::LiftedVmFactory>,
    pid: usize,
) -> IntColSnapshot {
    let mut out = IntColSnapshot::new();
    let Some(cap) = session.evaluator.captured_protos.get(pid) else { return out; };
    let Some(fac) = lifted_factories.get(&cap.factory_key) else { return out; };
    for c in 0..4 {
        let Some(aidx) = fac.roles.int_col_arg_idx[c] else { continue; };
        if let Some(Val::Table(tbl)) = cap.factory_args.get(aidx) {
            out.push((tbl.clone(), tbl.borrow().snapshot()));
        }
    }
    out
}

fn restore_int_col_snapshot(snap: &IntColSnapshot) {
    for (tbl, ts) in snap {
        tbl.borrow_mut().restore(ts);
    }
}

/// After the first static Stage-4 lift, if the user chunk still contains lazy prototype
/// descriptors that were never instantiated (hidden/runtime-gated branches), run a bounded
/// permissive dynamic probe of the user root proto to let the real VM instantiate those closures
/// (recording their Level-2 keys/upvalues), re-lift the main prototype with runtime-observed key
/// hints, then incrementally lift only the newly captured prototypes.
fn try_probe_extra_module<'a>(
    session: &mut luraph_deobf::deser::Stage2Session,
    lifted_factories: &'a HashMap<String, luraph_deobf::vm::LiftedVmFactory>,
    vm: &mut luraph_deobf::vm_exec::BootstrapVm<'a>,
    report: &luraph_deobf::vm_exec::UnpackReport,
    module: &mut luraph_deobf::ir::IrModule,
    native_pids: &mut Vec<usize>,
    stats: &mut CfgBuildStats,
    main_snap: &IntColSnapshot,
) -> bool {
    if env::var("LURAPH_NO_PROBE").is_ok() {
        return false;
    }
    let threshold: usize = env::var("LURAPH_PROBE_THRESHOLD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let missing = count_remaining_proto_descriptors(
        session,
        lifted_factories,
        report.user_root_proto_id,
    );
    if missing < threshold {
        return false;
    }
    let mut ids = collect_probe_game_ids(module);
    let place_ids = collect_probe_place_ids(module);
    let saved_game_id = vm.env.data_model_game_id;
    let saved_place_id = vm.env.data_model_place_id;
    let env_place_id = env::var("LURAPH_PLACE_ID")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok());
    // Only use an explicit PlaceId override: auto-probing sea-specific IDs can enter
    // proxy-driven allocation loops in some branches; the default GameId profile is stable.
    let preferred_place_id = env_place_id.unwrap_or(saved_place_id);
    if ids.is_empty() {
        if saved_game_id == 0 && saved_place_id == 0 {
            return false;
        }
        ids.push(saved_game_id);
    }
    ids.sort_by_key(|&v| if v <= 4_000_000_000 { 0 } else { 1 });
    ids.dedup();
    ids.truncate(6);

    vm.env.enable_executor_globals(&mut session.evaluator);
    vm.env.enable_permissive_globals(&mut session.evaluator);
    let cap_start = session.evaluator.captured_protos.len();
    let dbg_missing = env::var("LURAPH_DBG_MISSING").is_ok();
    if dbg_missing {
        eprintln!(
            "[DBG PROBE] start_cap={} missing={} ids={:?}",
            cap_start, missing, ids
        );
    }
    let mut any_profile = false;
    if dbg_missing {
        eprintln!("[DBG PROBE] place_ids={:?} preferred_place={}", place_ids, preferred_place_id);
    }
    for (pidx, &gid) in ids.iter().enumerate() {
        progress::emit_stage(
            78,
            &format!(
                "Stage 4: Probing {} missing descriptors (profile {}/{})",
                missing,
                pidx + 1,
                ids.len()
            ),
        );
        vm.env.data_model_game_id = gid;
        vm.env.data_model_place_id = if pidx == 0 { preferred_place_id } else { saved_place_id };
        let before = session.evaluator.captured_protos.len();
        let probe_res = vm.probe_run_user_root(
            &mut session.evaluator,
            &report.user_root_closure,
            report.user_root_proto_id,
            report.user_root_args.clone(),
            6_000_000,
            2000,
        );
        let gained = session.evaluator.captured_protos.len().saturating_sub(before);
        if dbg_missing {
            eprintln!(
                "[DBG PROBE] gid={} place={} result={:?} gained={} cap={}",
                gid,
                vm.env.data_model_place_id,
                probe_res.as_ref().map(|v| v.len()),
                gained,
                session.evaluator.captured_protos.len()
            );
        }
        if gained > 0 {
            any_profile = true;
        }
        if gained >= 20 {
            break;
        }
    }
    if env::var("LURAPH_NO_EXPLORE").is_err() && any_profile {
        progress::emit_stage(
            79,
            &format!(
                "Stage 4: Exploring closures (+{} protos)",
                session.evaluator.captured_protos.len().saturating_sub(cap_start)
            ),
        );
        let calls: usize = env::var("LURAPH_EXPLORE_CALLS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1500);
        let steps: u64 = env::var("LURAPH_EXPLORE_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5000);
        let rounds: usize = env::var("LURAPH_EXPLORE_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let (calls_done, gained) =
            vm.probe_explore_closures(&mut session.evaluator, calls, steps, rounds);
        if env::var("LURAPH_DBG_MISSING").is_ok() {
            eprintln!("[DBG EXPLORE] calls={} gained={} cap={}", calls_done, gained, session.evaluator.captured_protos.len());
        }
        if gained > 0 {
            any_profile = true;
        }
    }
    vm.env.data_model_game_id = saved_game_id;
    vm.env.data_model_place_id = saved_place_id;
    vm.restore_probe_pristine_cols();
    if !any_profile {
        return false;
    }
    restore_int_col_snapshot(main_snap);

    let hints = FallbackHints {
        jump_regs: HashMap::new(),
        dyn_keys: vm.observed_dyn_keys.clone(),
    };

    // Re-lift the main prototype with pristine columns and runtime-observed SMC key hints.
    let mut changed = false;
    let old_main_idx = module
        .funcs
        .iter()
        .position(|f| f.proto_id == report.user_root_proto_id);
    let old_main_stats = old_main_idx.map(|i| {
        let f = &module.funcs[i];
        (f.blocks.len(), f.total_instrs_lifted, f.unlifted_instrs)
    });
    let (root_mod, _root_np, root_stats) = build_root_only_cfg_with_vm_hints(
        session,
        lifted_factories,
        Some((vm, report)),
        Some(&hints),
    );
    if let Some(new_main) = root_mod
        .funcs
        .into_iter()
        .find(|f| f.proto_id == report.user_root_proto_id)
    {
        let new_blocks = new_main.blocks.len();
        let new_instrs = new_main.total_instrs_lifted;
        let new_unlifted = new_main.unlifted_instrs;
        if let Some(i) = old_main_idx {
            if let Some((ob, oi, ou)) = old_main_stats {
                stats.total_blocks = stats.total_blocks.saturating_sub(ob) + new_blocks;
                stats.total_instrs = stats.total_instrs.saturating_sub(oi) + new_instrs;
                stats.unlifted_instrs = stats.unlifted_instrs.saturating_sub(ou) + new_unlifted;
            }
            module.funcs[i] = new_main;
        } else {
            module.funcs.push(new_main);
        }
        stats.smc_xorshifts += root_stats.smc_xorshifts;
        stats.smc_dyn_unpacks += root_stats.smc_dyn_unpacks;
        stats.smc_lazy_xors += root_stats.smc_lazy_xors;
        stats.const_ok += root_stats.const_ok;
        stats.const_err += root_stats.const_err;
        stats.const_timeout += root_stats.const_timeout;
        stats.const_eval_steps += root_stats.const_eval_steps;
        stats.smc_errors.extend(root_stats.smc_errors);
        stats.unlifted_details.extend(root_stats.unlifted_details);
        changed = true;
    }

    let cap_end = session.evaluator.captured_protos.len();
    if dbg_missing {
        let mut n_vm = 0usize;
        let mut n_jit = 0usize;
        for i in cap_start..cap_end {
            if let Some(c) = session.evaluator.captured_protos.get(i) {
                match c.kind {
                    RawProtoKind::Vm => n_vm += 1,
                    RawProtoKind::NativeJit => n_jit += 1,
                }
            }
        }
        eprintln!("[DBG PROBE] cap_end={} new_range_total={} new_range_vm={} new_range_jit={}", cap_end, cap_end.saturating_sub(cap_start), n_vm, n_jit);
    }
    if cap_end > cap_start {
        let new_pids: Vec<usize> = (cap_start..cap_end)
            .filter(|&i| {
                session
                    .evaluator
                    .captured_protos
                    .get(i)
                    .map(|c| c.kind == RawProtoKind::Vm)
                    .unwrap_or(false)
            })
            .collect();
        if !new_pids.is_empty() {
            let nm = new_pids.len();
            progress::emit_stage(79, &format!("Stage 4: Lifting {} probed prototypes", nm));
            let (extra_mod, extra_native, extra_stats) = build_extra_module_cfg_with_hints(
                session,
                lifted_factories,
                Some((vm, report)),
                &new_pids,
                Some(&hints),
            );
            if dbg_missing {
                eprintln!(
                    "[DBG EXTRA] cap_range={}..{} new_vm={} extra_funcs={} extra_native={} extra_blocks={} extra_ops={} extra_errs={}",
                    cap_start, cap_end, nm, extra_mod.funcs.len(), extra_native.len(),
                    extra_stats.total_blocks, extra_stats.total_instrs, extra_stats.smc_errors.len()
                );
            }
            if !extra_mod.funcs.is_empty() {
                module.funcs.extend(extra_mod.funcs);
                native_pids.extend(extra_native);
                stats.merge_from(&extra_stats);
                changed = true;
            }
        }
    }
    changed
}

fn try_brute_remaining_descriptors<'a>(
    session: &mut luraph_deobf::deser::Stage2Session,
    lifted_factories: &'a HashMap<String, luraph_deobf::vm::LiftedVmFactory>,
    vm: &mut luraph_deobf::vm_exec::BootstrapVm<'a>,
    report: &luraph_deobf::vm_exec::UnpackReport,
    module: &mut luraph_deobf::ir::IrModule,
    native_pids: &mut Vec<usize>,
    stats: &mut CfgBuildStats,
    pristine: &PristineChunkSnapshot,
) -> bool {
    if env::var("LURAPH_NO_BRUTE").is_ok() {
        return false;
    }
    let missing = remaining_proto_descriptor_cids(
        session,
        lifted_factories,
        report.user_root_proto_id,
    );
    if missing.is_empty() {
        return false;
    }
    progress::emit_stage(
        80,
        &format!("Stage 4: Recovering {} remaining descriptors", missing.len()),
    );
    let dbg = env::var("LURAPH_DBG_MISSING").is_ok();
    let new_pids = brute_instantiate_raw_descriptors(session, lifted_factories, pristine, Some(vm));
    if dbg {
        eprintln!(
            "[DBG BRUTE] raw_missing_start={} new_pids={}",
            missing.len(),
            new_pids.len()
        );
    }
    if new_pids.is_empty() {
        return false;
    }
    let hints = FallbackHints {
        jump_regs: HashMap::new(),
        dyn_keys: vm.observed_dyn_keys.clone(),
    };
    progress::emit_stage(
        82,
        &format!("Stage 4: Lifting {} brute-recovered prototypes", new_pids.len()),
    );
    let (extra_mod, extra_native, extra_stats) = build_extra_module_cfg_with_hints(
        session,
        lifted_factories,
        Some((vm, report)),
        &new_pids,
        Some(&hints),
    );
    if dbg {
        eprintln!(
            "[DBG BRUTE] extra_funcs={} extra_native={} extra_blocks={} extra_ops={} extra_errs={}",
            extra_mod.funcs.len(),
            extra_native.len(),
            extra_stats.total_blocks,
            extra_stats.total_instrs,
            extra_stats.smc_errors.len()
        );
    }
    if extra_mod.funcs.is_empty() {
        return false;
    }
    module.funcs.extend(extra_mod.funcs);
    native_pids.extend(extra_native);
    stats.merge_from(&extra_stats);
    true
}

fn builtin_profile_game_id(fname: &str, bytes: &[u8]) -> Option<u64> {
    if fnv1a64(bytes) == 0xb10581bae875dd57 || fname.to_ascii_lowercase().contains("falsehub") {
        Some(6_931_042_565) // Volleyball Legends (FalseHub payload)
    } else {
        None
    }
}

fn process_one(idx: usize, path: &Path, cli: &CliArgs, is_dir_mode: bool) -> FileResult {
    let t0 = Instant::now();
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());

    let mut res = FileResult {
        idx,
        fname: fname.clone(),
        outcome: FileOutcome::ParseOrIoError,
        reparse_ok: false,
        reparse_err: None,
        diag: String::new(),
        cfg_stats: CfgBuildStats::default(),
        native_lifted: 0,
        emitted_bytes: 0,
        elapsed_ms: 0.0,
        stdout_payload: None,
    };

    let raw_bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            res.diag = format!("read error: {}", e);
            res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return res;
        }
    };
    let smc_handler_bytes = match cli.smc_handler {
        Some(ref hp) => match fs::read(hp) {
            Ok(hb) => Some(hb),
            Err(e) => {
                res.diag = format!("smc handler read error: {}", e);
                res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return res;
            }
        },
        None => None,
    };
    let bytes = if smc_handler_bytes.is_some()
        || raw_bytes
            .windows(10)
            .take(200_000)
            .any(|w| w == b"local smc=")
    {
        match luraph_deobf::smc_patch::patch_junkie_smc(&raw_bytes, smc_handler_bytes.as_deref()) {
            Ok(patched) if patched.had_smc => patched.patched_source,
            Ok(_) => raw_bytes,
            Err(e) if smc_handler_bytes.is_some() => {
                res.diag = format!("SMC patch error: {}", e);
                res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return res;
            }
            Err(_) => raw_bytes,
        }
    } else {
        raw_bytes
    };
    luraph_deobf::vm_exec::roblox_env::set_builtin_game_id(builtin_profile_game_id(&fname, &bytes));
    let allow_precheck = !cli.no_precheck && env::var("LURAPH_NO_PRECHECK").is_err();
    let eff_script_key = if allow_precheck {
        Some(
            cli.script_key
                .clone()
                .or_else(|| env::var("LURAPH_SCRIPT_KEY").ok())
                .unwrap_or_else(|| "KEYLESS".to_string()),
        )
    } else {
        None
    };
    luraph_deobf::vm_exec::roblox_env::set_precheck_config(allow_precheck, eff_script_key);
    progress::reset();
    progress::emit(2, "Parsing Luau source");

    let chunk = match parse_luau_with_recovery(&bytes) {
        Ok(c) => c,
        Err(e) => {
            res.diag = format!("Luau parse error: {}", e);
            res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return res;
        }
    };

    progress::emit(5, "Stage 1: Classifying & unpacking LZMA");
    let (stage2_chunk, ext_bc, stage2_bytes_opt, is_standalone) = match classify_and_unpack(&chunk) {
        Ok(SampleKind::Stage1Compressed {
            stage2_source,
            bytecode,
            ..
        }) => {
            progress::emit(9, "Stage 1: Parsing unpacked Stage-2 source");
            match luraph_deobf::luau::parse(&stage2_source) {
                Ok(mut c2) => {
                    normalize_stage2_chunk(&mut c2);
                    (c2, Some(bytecode), Some(stage2_source), false)
                }
                Err(e) => {
                    res.diag = format!("Stage-2 Luau parse error: {}", e);
                    res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    return res;
                }
            }
        }
        Ok(SampleKind::Stage2Uncompressed) => (chunk, None, Some(bytes.clone()), false),
        Ok(SampleKind::Stage2Standalone) => (chunk, None, Some(bytes.clone()), true),
        Ok(SampleKind::UnsupportedNonLuraph { reason }) => {
            res.outcome = FileOutcome::SkippedNonLuraph;
            res.diag = reason;
            res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return res;
        }
        Err(e) => {
            res.diag = format!("Stage-1 unpack error: {}", e);
            res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return res;
        }
    };

    if cli.dump_stage2 {
        if let Some(ref s2b) = stage2_bytes_opt {
            if cli.output.is_some() {
                let _ = write_optional_file(resolve_out_path(cli, path, is_dir_mode, "stage2.luau"), s2b);
            } else if !is_dir_mode {
                res.stdout_payload = Some(String::from_utf8_lossy(s2b).into_owned());
                res.outcome = FileOutcome::DeobfOk;
                res.reparse_ok = true;
                res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return res;
            }
        }
    }

    // Standalone Stage-2 VM (no embedded payload) -> emit static VM ISA report
    if is_standalone {
        let factories = extract_outer_setmetatable(&stage2_chunk)
            .map(|(fields, _)| {
                let (roles, vm_facs, _) = classify_outer_table(fields);
                analyze_all_vm_factories(&vm_facs, &roles)
            })
            .unwrap_or_default();
        let report = format_vm_isa_report(
            &fname,
            "Standalone Stage-2 Luraph VM without embedded bytecode payload",
            &factories,
        );
        res.emitted_bytes = report.len();
        match luraph_deobf::luau::parse(report.as_bytes()) {
            Ok(_) => res.reparse_ok = true,
            Err(e) => res.reparse_err = Some(format!("{}", e)),
        }
        if cli.output.is_some() {
            if let Err(e) = write_optional_file(
                resolve_out_path(cli, path, is_dir_mode, "isa.luau"),
                report.as_bytes(),
            ) {
                res.diag = e;
                res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return res;
            }
        } else if !is_dir_mode {
            res.stdout_payload = Some(report);
        }
        res.outcome = FileOutcome::StandaloneIsaReport;
        res.diag = format!("standalone VM ({} factories)", factories.len());
        res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        return res;
    }

    // Stage 2: Sandboxed Pure-Data Deserializer Seam
    progress::emit(12, "Stage 2: Deserializing Stage-2 payload");
    progress::set_stage2_active(true);
    let deser_res = deserialize_stage2(&stage2_chunk, ext_bc.as_deref());
    progress::set_stage2_active(false);
    let mut session = match deser_res {
        Ok(s) => s,
        Err(deser_err) => {
            // Corrupted payload on disk (e.g. pendonym_f0e93f5a750a7fee.luau): still emit static VM ISA report!
            let factories = extract_outer_setmetatable(&stage2_chunk)
                .map(|(fields, _)| {
                    let (roles, vm_facs, _) = classify_outer_table(fields);
                    analyze_all_vm_factories(&vm_facs, &roles)
                })
                .unwrap_or_default();
            let diag_msg = format!("Stage-2 payload corruption/failure: {}", deser_err);
            let report = format_vm_isa_report(&fname, &diag_msg, &factories);
            res.emitted_bytes = report.len();
            match luraph_deobf::luau::parse(report.as_bytes()) {
                Ok(_) => res.reparse_ok = true,
                Err(e) => res.reparse_err = Some(format!("{}", e)),
            }
            if cli.output.is_some() {
                let _ = write_optional_file(
                    resolve_out_path(cli, path, is_dir_mode, "isa.luau"),
                    report.as_bytes(),
                );
            } else if !is_dir_mode {
                res.stdout_payload = Some(report);
            }
            res.outcome = FileOutcome::CorruptedIsaReport;
            res.diag = diag_msg;
            res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return res;
        }
    };

    // Stage 3: AST-to-IR VM Handler Lifting
    progress::emit(26, "Stage 3: Lifting VM factories");
    let mut lifted_factories = analyze_all_vm_factories(&session.vm_factories, &session.outer_roles);
    let pristine_session = if !cli.no_unpack {
        progress::emit(30, "Stage 3: Resolving dynamic salts & dispatchers");
        resolve_unknown_dyn_salts_and_disps(&mut session, &mut lifted_factories);
        Some(session.deep_clone())
    } else {
        None
    };

    // Stage 2.5 + Stage 4: Static Chunk-1 Unpacking (strictly halting before Chunk-2 user entry)
    // followed by Key-Aware Multi-Dispatcher CFG & Static SMC Resolution
    let (mut ir_module, native_pids, cfg_stats) = if cli.no_unpack {
        progress::emit(64, "Stage 4: Building Chunk #1 CFG & SMC");
        build_module_cfg(&mut session, &lifted_factories)
    } else {
        progress::emit(34, "Stage 2.5: Unpacking Chunk #2 bootstrap");
        let unpack_outcome = match unpack_user_chunk_detailed(&mut session, &lifted_factories, false)
        {
            Ok(ok) => Ok(ok),
            Err((unpack_err, mut fallback_hints)) => {
                // If bootstrap failed because the script unconditionally calls an executor global
                // (e.g. `getgenv()`), retry once on a pristine Stage-2 session with executor globals enabled.
                let err_str = format!("{}", unpack_err);
                let retry_with_exec = (err_str.contains("attempt to call a nil value")
                    || err_str.contains("assertion failed")
                    || err_str.contains("G[identifyexecutor]"))
                    && (err_str.contains("G[getgenv]")
                        || err_str.contains("G[getrenv]")
                        || err_str.contains("G[identifyexecutor]")
                        || err_str.contains("G[clonefunction]")
                        || err_str.contains("G[newcclosure]")
                        || err_str.contains("G[getrawmetatable]")
                        || err_str.contains("G[islclosure]")
                        || err_str.contains("G[iscclosure]")
                        || err_str.contains("G[request]"));
                let mut final_err = err_str;
                let mut retry_res = None;
                if retry_with_exec {
                    let fresh_res = if let Some(ref p) = pristine_session {
                        Ok(p.deep_clone())
                    } else {
                        deserialize_stage2(&stage2_chunk, ext_bc.as_deref())
                    };
                    if let Ok(mut fresh) = fresh_res {
                        match unpack_user_chunk_detailed(&mut fresh, &lifted_factories, true) {
                            Ok(ok) => {
                                session = fresh;
                                retry_res = Some(ok);
                            }
                            Err((e2, hints2)) => {
                                final_err = format!("{}", e2);
                                fallback_hints.merge(hints2);
                            }
                        }
                    }
                }
                match retry_res {
                    Some(ok) => Ok(ok),
                    None => Err((final_err, fallback_hints)),
                }
            }
        };
        match unpack_outcome {
            Ok((mut vm, report)) => {
                progress::emit(63, "Stage 2.5: Chunk #2 unpacked");
                let pristine_chunk = snapshot_pristine_chunk(
                    &session,
                    &lifted_factories,
                    report.user_root_proto_id,
                );
                let main_snap = snapshot_proto_int_cols(
                    &session,
                    &lifted_factories,
                    report.user_root_proto_id,
                );
                let vm_hints = if vm
                    .observed_jump_regs
                    .keys()
                    .any(|&(p, _, _)| p == report.user_root_proto_id)
                {
                    Some(FallbackHints {
                        jump_regs: vm.observed_jump_regs.clone(),
                        dyn_keys: vm.observed_dyn_keys.clone(),
                    })
                } else {
                    None
                };
                let (mut module, mut npids, mut st) = if vm_hints.is_some() {
                    build_module_cfg_with_vm_and_hints(
                        &mut session,
                        &lifted_factories,
                        Some((&mut vm, &report)),
                        cli.keep_bootstrap,
                        vm_hints.as_ref(),
                    )
                } else {
                    build_module_cfg_with_vm(
                        &mut session,
                        &lifted_factories,
                        Some((&mut vm, &report)),
                        cli.keep_bootstrap,
                    )
                };
                if try_probe_extra_module(
                    &mut session,
                    &lifted_factories,
                    &mut vm,
                    &report,
                    &mut module,
                    &mut npids,
                    &mut st,
                    &main_snap,
                ) {
                    progress::emit(80, "Stage 4: Dynamically-probed prototypes lifted");
                }
                if let Some(ref pristine) = pristine_chunk {
                    if try_brute_remaining_descriptors(
                        &mut session,
                        &lifted_factories,
                        &mut vm,
                        &report,
                        &mut module,
                        &mut npids,
                        &mut st,
                        pristine,
                    ) {
                        progress::emit_stage(82, "Stage 4: Brute-seeded prototype descriptors lifted");
                    }
                }
                if env::var("LURAPH_DBG_MISSING").is_ok() {
                    let rem = remaining_proto_descriptor_cids(
                        &session,
                        &lifted_factories,
                        report.user_root_proto_id,
                    );
                    eprintln!("[DBG MISSING] count={} cids={:?}", rem.len(), rem);
                    let mut by_proto: HashMap<String, usize> = HashMap::new();
                    for e in &st.smc_errors {
                        let head = e.split(|c: char| c == ' ' || c == ':').next().unwrap_or("?").to_string();
                        *by_proto.entry(head).or_insert(0) += 1;
                    }
                    let mut items: Vec<(String, usize)> = by_proto.into_iter().collect();
                    items.sort_by(|a, b| b.1.cmp(&a.1));
                    eprintln!("[DBG SMCERR] total={} by={:?}", st.smc_errors.len(), items.iter().take(30).collect::<Vec<_>>());
                    for e in st.smc_errors.iter().take(30) { eprintln!("[DBG ERR] {}", e); }
                }
                (module, npids, st)
            }
            Err((final_err, fallback_hints)) => {
                // Restore pristine Stage-2 session before falling back to Chunk #1,
                // passing Stage-2.5's runtime-resolved JumpReg targets so CFG continues past Path2D!
                if let Some(p) = pristine_session {
                    session = p;
                } else if let Ok(fresh) = deserialize_stage2(&stage2_chunk, ext_bc.as_deref()) {
                    session = fresh;
                }
                let hints_ref = if fallback_hints.is_empty() {
                    None
                } else {
                    Some(&fallback_hints)
                };
                progress::emit(63, "Stage 4: Fallback to Chunk #1 CFG");
                let (m, np, mut st) =
                    build_module_cfg_with_hints(&mut session, &lifted_factories, hints_ref);
                st.unpack_note = Some(final_err);
                (m, np, st)
            }
        }
    };

    // Stage 5: Native / LPH_JIT CFF Unflattening
    progress::emit(83, "Stage 5: Lifting native JIT/CFF protos");
    let native_funcs = lift_native_protos(&session, &native_pids);
        res.native_lifted = native_funcs.len();
    ir_module.funcs.extend(native_funcs);

    if cli.dump_disasm {
        let disasm_txt = format_ir_module(&ir_module);
        if cli.output.is_some() {
            let _ = write_optional_file(
                resolve_out_path(cli, path, is_dir_mode, "disasm.txt"),
                disasm_txt.as_bytes(),
            );
        } else if !is_dir_mode {
            res.stdout_payload = Some(disasm_txt);
            res.outcome = FileOutcome::DeobfOk;
            res.reparse_ok = true;
            res.cfg_stats = cfg_stats;
            res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return res;
        }
    }

    // Stage 6: Optimization, Dominator Structuring & Precedence-Aware Luau Codegen
    let opts = CodegenOptions {
        keep_bootstrap: cli.keep_bootstrap,
        source_name: fname.clone(),
    };
    let emitted = emit_module_luau(&mut ir_module, &cfg_stats, &opts);

    if cli.dump_ir {
        let ir_txt = format_ir_module(&ir_module);
        if cli.output.is_some() {
            let _ = write_optional_file(
                resolve_out_path(cli, path, is_dir_mode, "ir.txt"),
                ir_txt.as_bytes(),
            );
        } else if !is_dir_mode {
            res.stdout_payload = Some(ir_txt);
            res.outcome = FileOutcome::DeobfOk;
            res.reparse_ok = true;
            res.cfg_stats = cfg_stats;
            res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return res;
        }
    }

    // Verify 100% Luau syntax validity via our own strict parser!
    progress::emit(98, "Verifying Luau syntax (reparse)");
    match luraph_deobf::luau::parse(emitted.as_bytes()) {
        Ok(_) => res.reparse_ok = true,
        Err(e) => res.reparse_err = Some(format!("{}", e)),
    }
    res.emitted_bytes = emitted.len();

    if cli.output.is_some() {
        if let Err(e) = write_optional_file(
            resolve_out_path(cli, path, is_dir_mode, "luau"),
            emitted.as_bytes(),
        ) {
            res.diag = e;
            res.cfg_stats = cfg_stats;
            res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return res;
        }
    } else if !is_dir_mode {
        res.stdout_payload = Some(emitted);
    }

    progress::emit(100, "Complete");
    res.outcome = FileOutcome::DeobfOk;
    res.cfg_stats = cfg_stats;
    res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    res
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {}", e);
            print_usage();
            std::process::exit(1);
        }
    };
    if cli.progress {
        progress::enable();
    }
    if cli.smc_patch {
        if !cli.input.is_file() {
            eprintln!("error: --smc-patch requires a single input file");
            std::process::exit(1);
        }
        let t0 = Instant::now();
        progress::emit(10, "Reading Junkie payload & handler");
        let payload_bytes = match fs::read(&cli.input) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error reading '{}': {}", cli.input.display(), e);
                std::process::exit(1);
            }
        };
        let handler_bytes = match cli.smc_handler {
            Some(ref hp) => match fs::read(hp) {
                Ok(b) => Some(b),
                Err(e) => {
                    eprintln!("error reading handler '{}': {}", hp.display(), e);
                    std::process::exit(1);
                }
            },
            None => None,
        };
        progress::emit(30, "Decoding & inlining SMC handlers");
        let patched = match luraph_deobf::smc_patch::patch_junkie_smc(
            &payload_bytes,
            handler_bytes.as_deref(),
        ) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("ERROR SMC_PATCH {}: {}", cli.input.display(), e);
                std::process::exit(1);
            }
        };
        progress::emit(90, "Writing SMC-patched Lua");
        if let Some(ref out_path) = cli.output {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    if let Err(e) = fs::create_dir_all(parent) {
                        eprintln!("error creating dir '{}': {}", parent.display(), e);
                        std::process::exit(1);
                    }
                }
            }
            if let Err(e) = fs::write(out_path, &patched.patched_source) {
                eprintln!("error writing '{}': {}", out_path.display(), e);
                std::process::exit(1);
            }
        } else {
            use std::io::Write as _;
            let mut stdout = std::io::stdout().lock();
            if let Err(e) = stdout.write_all(&patched.patched_source) {
                eprintln!("stdout write error: {}", e);
                std::process::exit(1);
            }
        }
        progress::emit(100, "Complete");
        if cli.stats {
            let fname = cli
                .input
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| cli.input.display().to_string());
            eprintln!(
                "SMC_PATCH {:<36} had_smc={} handlers={} calls={} aliases={} decoded_handler={} bytes={} reparse=OK {}ms",
                fname,
                if patched.had_smc { "Y" } else { "N" },
                patched.handler_count,
                patched.calls_patched,
                patched.aliases.len(),
                patched.decoded_handler_bytes,
                patched.patched_source.len(),
                t0.elapsed().as_millis()
            );
        }
        return;
    }
    let start = Instant::now();
    let is_dir_mode = cli.input.is_dir();
    let entries: Vec<PathBuf> = if is_dir_mode {
        let mut e: Vec<PathBuf> = match fs::read_dir(&cli.input) {
            Ok(rd) => rd
                .filter_map(|x| x.ok())
                .map(|x| x.path())
                .filter(|p| p.is_file())
                .collect(),
            Err(e) => {
                eprintln!("error reading directory '{}': {}", cli.input.display(), e);
                std::process::exit(1);
            }
        };
        e.sort();
        e
    } else {
        if !cli.input.is_file() {
            eprintln!("error: input '{}' does not exist", cli.input.display());
            std::process::exit(1);
        }
        vec![cli.input.clone()]
    };

    if is_dir_mode {
        if let Some(ref out_dir) = cli.output {
            if let Err(e) = fs::create_dir_all(out_dir) {
                eprintln!("error creating output dir '{}': {}", out_dir.display(), e);
                std::process::exit(1);
            }
        }
    }

    let threads = cli.jobs.min(entries.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let results_mu: Mutex<Vec<FileResult>> = Mutex::new(Vec::with_capacity(entries.len()));

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= entries.len() {
                    break;
                }
                let r = process_one(idx, &entries[idx], &cli, is_dir_mode);
                results_mu.lock().unwrap().push(r);
            });
        }
    });

    let mut results = results_mu.into_inner().unwrap();
    results.sort_by_key(|r| r.idx);

    let (mut n_deobf, mut n_unpacked, mut n_solo, mut n_corrupt, mut n_skip, mut n_err) =
        (0, 0, 0, 0, 0, 0);
    let (mut n_reparse_ok, mut n_reparse_fail) = (0, 0);
    let (mut tot_vm_protos, mut tot_nat_protos, mut tot_blocks, mut tot_ops, mut tot_unlifted) =
        (0, 0, 0, 0, 0);
    let (mut tot_xs, mut tot_dyn, mut tot_lz) = (0, 0, 0);

    for r in &results {
        if let Some(ref payload) = r.stdout_payload {
            print!("{}", payload);
        }
        match r.outcome {
            FileOutcome::DeobfOk => {
                n_deobf += 1;
                if r.cfg_stats.unpacked_chunk2 {
                    n_unpacked += 1;
                }
                if r.reparse_ok {
                    n_reparse_ok += 1;
                } else {
                    n_reparse_fail += 1;
                    eprintln!(
                        "REPARSE FAIL {}: {}",
                        r.fname,
                        r.reparse_err.as_deref().unwrap_or("unknown")
                    );
                }
            }
            FileOutcome::StandaloneIsaReport => {
                n_solo += 1;
                if r.reparse_ok {
                    n_reparse_ok += 1;
                } else {
                    n_reparse_fail += 1;
                }
            }
            FileOutcome::CorruptedIsaReport => {
                n_corrupt += 1;
                if r.reparse_ok {
                    n_reparse_ok += 1;
                } else {
                    n_reparse_fail += 1;
                }
            }
            FileOutcome::SkippedNonLuraph => n_skip += 1,
            FileOutcome::ParseOrIoError => {
                n_err += 1;
                eprintln!("ERROR {}: {}", r.fname, r.diag);
            }
        }
        tot_vm_protos += r.cfg_stats.vm_protos_lifted;
        tot_nat_protos += r.native_lifted;
        tot_blocks += r.cfg_stats.total_blocks;
        tot_ops += r.cfg_stats.total_instrs;
        tot_unlifted += r.cfg_stats.unlifted_instrs;
        tot_xs += r.cfg_stats.smc_xorshifts;
        tot_dyn += r.cfg_stats.smc_dyn_unpacks;
        tot_lz += r.cfg_stats.smc_lazy_xors;

        if cli.stats {
            match r.outcome {
                FileOutcome::DeobfOk => {
                    let pct = if r.cfg_stats.total_instrs + r.cfg_stats.unlifted_instrs > 0 {
                        (r.cfg_stats.total_instrs as f64
                            / (r.cfg_stats.total_instrs + r.cfg_stats.unlifted_instrs) as f64)
                            * 100.0
                    } else {
                        100.0
                    };
                    eprintln!(
                        "OK    {:40} c2={} vm={:2} jit={} bb={:4} ops={:5} ({:6.2}%) bytes={:6} reparse={} {:.0}ms",
                        r.fname,
                        if r.cfg_stats.unpacked_chunk2 { "Y" } else { "N" },
                        r.cfg_stats.vm_protos_lifted,
                        r.native_lifted,
                        r.cfg_stats.total_blocks,
                        r.cfg_stats.total_instrs,
                        pct,
                        r.emitted_bytes,
                        if r.reparse_ok { "OK" } else { "FAIL" },
                        r.elapsed_ms
                    );
                }
                FileOutcome::StandaloneIsaReport => {
                    eprintln!("ISA   {:40} {} reparse={} {:.0}ms", r.fname, r.diag, if r.reparse_ok { "OK" } else { "FAIL" }, r.elapsed_ms);
                }
                FileOutcome::CorruptedIsaReport => {
                    eprintln!("CORR  {:40} {} reparse={} {:.0}ms", r.fname, r.diag, if r.reparse_ok { "OK" } else { "FAIL" }, r.elapsed_ms);
                }
                FileOutcome::SkippedNonLuraph => {
                    eprintln!("SKIP  {:40} {} {:.0}ms", r.fname, r.diag, r.elapsed_ms);
                }
                FileOutcome::ParseOrIoError => {
                    eprintln!("ERR   {:40} {} {:.0}ms", r.fname, r.diag, r.elapsed_ms);
                }
            }
        }
    }

    if cli.stats || is_dir_mode {
        let lift_pct = if tot_ops + tot_unlifted > 0 {
            (tot_ops as f64 / (tot_ops + tot_unlifted) as f64) * 100.0
        } else {
            100.0
        };
        eprintln!(
            "Summary: total={} | deobf_ok={} (c2_unpacked={}) | standalone_isa={} | corrupted_isa={} | skipped_non_luraph={} | errors={} | reparse_ok={}/{} | protos={} vm + {} jit | bb={} | ops={} ({:.2}% lifted) | smc(xs={},dyn={},lz={}) | {:.1}ms ({} threads)",
            results.len(),
            n_deobf,
            n_unpacked,
            n_solo,
            n_corrupt,
            n_skip,
            n_err,
            n_reparse_ok,
            n_reparse_ok + n_reparse_fail,
            tot_vm_protos,
            tot_nat_protos,
            tot_blocks,
            tot_ops,
            lift_pct,
            tot_xs,
            tot_dyn,
            tot_lz,
            start.elapsed().as_secs_f64() * 1000.0,
            threads
        );
    }

    if n_err > 0 || n_reparse_fail > 0 {
        std::process::exit(1);
    }
}

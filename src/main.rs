use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use luraph_deobf::cff::lift_native_protos;
use luraph_deobf::cfg::{
    build_module_cfg, build_module_cfg_with_hints, build_module_cfg_with_vm, format_ir_module,
    CfgBuildStats,
};
use luraph_deobf::codegen::{emit_module_luau, format_vm_isa_report, CodegenOptions};
use luraph_deobf::deser::deserialize_stage2;
use luraph_deobf::deser::extract::classify_outer_table;
use luraph_deobf::progress;
use luraph_deobf::stage1::{
    classify_and_unpack, extract_outer_setmetatable, normalize_stage2_chunk,
    parse_luau_with_recovery, SampleKind,
};
use luraph_deobf::vm::analyze_all_vm_factories;
use luraph_deobf::vm_exec::{resolve_unknown_dyn_salts_and_disps, unpack_user_chunk_detailed};

struct CliArgs {
    input: PathBuf,
    output: Option<PathBuf>,
    dump_stage2: bool,
    dump_disasm: bool,
    dump_ir: bool,
    keep_bootstrap: bool,
    no_unpack: bool,
    jobs: usize,
    stats: bool,
    progress: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: luraph_deobf <input.lua|dir> [-o <out_file|out_dir>] [--dump-stage2] [--dump-disasm] [--dump-ir] [--keep-bootstrap] [--no-unpack] [--jobs N] [--stats] [--progress]"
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

    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            res.diag = format!("read error: {}", e);
            res.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return res;
        }
    };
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
        let mut p = session.deep_clone();
        resolve_unknown_dyn_salts_and_disps(&mut p, &mut lifted_factories);
        // Copy any resolved deferred outer-table builtins back into the active session too!
        session = p.deep_clone();
        Some(p)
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
        match unpack_user_chunk_detailed(&mut session, &lifted_factories, false) {
            Ok((mut vm, report)) => {
                progress::emit(63, "Stage 2.5: Chunk #2 unpacked");
                build_module_cfg_with_vm(
                    &mut session,
                    &lifted_factories,
                    Some((&mut vm, &report)),
                    cli.keep_bootstrap,
                )
            }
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
                let mut final_err = err_str.clone();
                let mut retry_ok = None;
                if retry_with_exec {
                    let fresh_res = if let Some(ref p) = pristine_session {
                        Ok(p.deep_clone())
                    } else {
                        deserialize_stage2(&stage2_chunk, ext_bc.as_deref())
                    };
                    if let Ok(mut fresh) = fresh_res {
                        match unpack_user_chunk_detailed(&mut fresh, &lifted_factories, true) {
                            Ok((mut vm, report)) => {
                                session = fresh;
                                retry_ok = Some(build_module_cfg_with_vm(
                                    &mut session,
                                    &lifted_factories,
                                    Some((&mut vm, &report)),
                                    cli.keep_bootstrap,
                                ));
                            }
                            Err((e2, hints2)) => {
                                final_err = format!("{}", e2);
                                fallback_hints.merge(hints2);
                            }
                        }
                    }
                }
                if let Some(res_tuple) = retry_ok {
                    res_tuple
                } else {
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
                    if !r.cfg_stats.smc_errors.is_empty() && env::var_os("LURAPH_VERBOSE_SMC").is_some() {
                        for se in r.cfg_stats.smc_errors.iter().take(3) {
                            eprintln!("      SMC_ERR: {}", se);
                        }
                    }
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

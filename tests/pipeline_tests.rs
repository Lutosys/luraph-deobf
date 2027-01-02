use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::rc::Rc;

use luraph_deobf::cfg::{
    apply_dynamic_unpack, apply_lazy_buf_xor, apply_xorshift29, build_module_cfg,
    build_module_cfg_with_hints, build_module_cfg_with_vm,
};
use luraph_deobf::vm_exec::{unpack_user_chunk, unpack_user_chunk_detailed, UnpackError};
use luraph_deobf::codegen::{emit_module_luau, CodegenOptions};
use luraph_deobf::deser::{deserialize_stage2, BuiltinId, EvalError, Evaluator, LuaTable, Val};
use luraph_deobf::stage1::consts_solver::test_support as consts_test;
use luraph_deobf::ir::{
    BasicBlock, CallArgs, CallRets, ConstVal, IrBinOp, IrCond, IrFunc, IrModule, IrOp, IrUnOp,
    IrVal, ReturnVals, Terminator, UpvalCaptureSpec,
};
use luraph_deobf::luau::ast::Stmt;
use luraph_deobf::luau::parse;
use luraph_deobf::stage1::{
    classify_and_unpack, extract_outer_setmetatable, infinite_vm_loop_body, normalize_stage2_chunk,
    parse_luau_with_recovery, SampleKind,
};
use luraph_deobf::structurer::{structure_func, CfgAnalysis};
use luraph_deobf::vm::{
    analyze_all_vm_factories, DynColPatch, DynSplitMode, DynValSrc, LiftedVmFactory, SeedSource,
    VarintScheme, VmHandlerSemantics,
};

#[test]
fn test_luau_lexer_parser_features() {
    let src = br#"
        -- Luau compound ops, if-expr, floor-div, generalized iteration, hex/bin/underscore nums
        local a = 0x1F_FF + 0b1010_0101
        a += 10
        a //= 3
        local b = if a > 5 then "hi\000world" elseif a == 5 then [==[raw]==] else 'single\x21\u{2603}'
        for k, v in pairs({ x = 1, [2] = b }) do
            if k == "x" then
                continue
            end
            break
        end
        return a, b
    "#;
    let chunk = parse(src).expect("strict Luau parse should succeed");
    assert!(!chunk.stmts.is_empty());
}

#[test]
fn test_stage1_lzma_real_sample() {
    let sample = Path::new("samples/luraph_v15.2/pendonym_50e4bbb233420f88.luau");
    if !sample.exists() {
        return;
    }
    let bytes = std::fs::read(sample).unwrap();
    let chunk = parse(&bytes).expect("sample should parse");
    let kind = classify_and_unpack(&chunk).expect("Stage-1 unpack should succeed");
    match kind {
        SampleKind::Stage1Compressed {
            stage2_source,
            bytecode,
            ..
        } => {
            assert!(stage2_source.len() > 10_000);
            assert!(bytecode.len() > 1_000);
            parse(&stage2_source).expect("unpacked Stage-2 Luau must parse cleanly");
        }
        other => panic!("expected Stage1Compressed, got {:?}", std::mem::discriminant(&other)),
    }
}

#[test]
fn test_deser_builtins_and_env_sentinel_halt() {
    let mut ev = Evaluator::new(100_000);
    // Test bit32 + buffer builtins
    let expr_chunk = parse(b"return bit32.bxor(0xFF00, 0x0FF0)").unwrap();
    if let luraph_deobf::luau::ast::Stmt::Return(vals) = &expr_chunk.stmts[0] {
        let v = ev.eval_expr_top(&vals[0]).unwrap();
        assert_eq!(v.as_i64(), Some(0xF0F0));
    }

    // Test EnvSentinel strictly halts on any global env access
    let env_chunk = parse(b"return getfenv().game").unwrap();
    if let luraph_deobf::luau::ast::Stmt::Return(vals) = &env_chunk.stmts[0] {
        let res = ev.eval_expr_top(&vals[0]);
        assert!(
            matches!(res, Err(EvalError::EnvAccessAttempt(_))),
            "expected EnvAccessAttempt, got {:?}",
            res
        );
    }
}

#[test]
fn test_smc_xorshift29_dynamic_unpack_lazy_xor() {
    // 1. Xorshift29 exact round-trip (applying twice with same seed restores original cols!)
    let orig: [Vec<i64>; 4] = [
        vec![0, 1, 10, 20, 30],
        vec![0, 3, 40, 50, 60],
        vec![0, 123456, 70, 80, 90],
        vec![0, 99, 100, 110, 120],
    ];
    let mut cols = orig.clone();
    let shifts = vec![(0, 0), (1, 7), (2, 14), (3, 21)];
    let (s, e) = apply_xorshift29(
        &mut cols,
        1,
        0,
        1,
        1,
        0,
        0,
        SeedSource::Col(2),
        &shifts,
        3,
        18,
        [None, None, None],
    )
    .unwrap();
    assert_eq!((s, e), (2, 5));
    assert_eq!(cols[3][1], 18); // self-patched to NOP
    assert_ne!(cols[0][2], orig[0][2]);
    // Re-apply with restored header -> exact inverse!
    cols[3][1] = 99;
    apply_xorshift29(
        &mut cols,
        1,
        0,
        1,
        1,
        0,
        0,
        SeedSource::Col(2),
        &shifts,
        3,
        18,
        [None, None, None],
    )
    .unwrap();
    for c in 0..4 {
        assert_eq!(&cols[c][2..5], &orig[c][2..5]);
    }

    // 2. DynamicOpUnpack exact bit check
    let mut dcols = [vec![0, 5], vec![0, 9], vec![0, (3 << 7) | 12], vec![0, 0]];
    let key: u32 = 0x1234_5678;
    let y = key ^ ((key >> 14) & 262_143) ^ ((key >> 28) & 15);
    let patches = vec![
        DynColPatch { target_col: 0, src: DynValSrc::OrigCol(0), const_xor: 11, shift: 0, salt_const_id: None },
        DynColPatch { target_col: 1, src: DynValSrc::OrigCol(1), const_xor: 22, shift: 7, salt_const_id: None },
        DynColPatch { target_col: 2, src: DynValSrc::SplitLo, const_xor: 33, shift: 14, salt_const_id: None },
        DynColPatch { target_col: 3, src: DynValSrc::SplitHi, const_xor: 44, shift: 21, salt_const_id: None },
    ];
    apply_dynamic_unpack(
        &mut dcols,
        1,
        0,
        2,
        DynSplitMode::ThreeWay16K2M,
        &patches,
        [Some(key), None, None],
    )
    .unwrap();
    assert_eq!(dcols[0][1], (5u32 ^ 11 ^ (y & 127)) as i64);
    assert_eq!(dcols[1][1], (9u32 ^ 22 ^ ((y >> 7) & 127)) as i64);
    assert_eq!(dcols[2][1], (12u32 ^ 33 ^ ((y >> 14) & 127)) as i64);
    assert_eq!(dcols[3][1], (3u32 ^ 44 ^ ((y >> 21) & 127)) as i64);

    // 3. LazyBufferXor exact decryption & double-decrypt idempotence guard
    let magic_xor: u32 = 150_603_127;
    let xor_key: u32 = 0x5A;
    let plain = b"HelloRoblox";
    let mut raw_buf = vec![0x01u8, plain.len() as u8]; // tag at 0, 1-byte varint len at 1
    for &b in plain {
        raw_buf.push(b ^ (xor_key as u8));
    }
    let off_tbl = Rc::new(RefCell::new(LuaTable::new(10)));
    off_tbl
        .borrow_mut()
        .raw_set(Val::Num(7.0), Val::Num((0u32 ^ magic_xor) as f64))
        .unwrap();
    let buf_rc = Rc::new(RefCell::new(raw_buf));
    let chunk_tbl = Rc::new(RefCell::new(LuaTable::new(20)));
    chunk_tbl
        .borrow_mut()
        .raw_set(Val::Num(5.0), Val::Table(off_tbl.clone()))
        .unwrap();
    chunk_tbl
        .borrow_mut()
        .raw_set(Val::Num(4.0), Val::Buf(30, buf_rc.clone()))
        .unwrap();

    let mut lcols = [vec![0, 7], vec![0, xor_key as i64], vec![0, 0], vec![0, 0]];
    let varint = VarintScheme {
        w2: [128, 1],
        w3: [128, 1, 16384],
        w4: [1, 16384, 128, 2097152],
    };
    let mut done_set = HashSet::new();
    apply_lazy_buf_xor(
        &mut lcols,
        1,
        Some(&chunk_tbl),
        0,
        SeedSource::Col(1),
        false,
        5,
        4,
        magic_xor,
        varint,
        &[(0, 1), (1, 2), (2, 3), (3, 18)],
        [None, None, None],
        &mut done_set,
    )
    .unwrap();
    assert_eq!(&buf_rc.borrow()[2..], plain);
    assert_eq!(off_tbl.borrow().raw_get_int(7).as_i64(), Some(0));
    assert_eq!(lcols[3][1], 18);

    // Second invocation MUST be a no-op on the buffer (never double-XOR!)
    lcols[0][1] = 7;
    lcols[1][1] = xor_key as i64;
    apply_lazy_buf_xor(
        &mut lcols,
        1,
        Some(&chunk_tbl),
        0,
        SeedSource::Col(1),
        false,
        5,
        4,
        magic_xor,
        varint,
        &[(0, 1), (1, 2), (2, 3), (3, 18)],
        [None, None, None],
        &mut done_set,
    )
    .unwrap();
    assert_eq!(&buf_rc.borrow()[2..], plain);
}

#[test]
fn test_dominators_and_structurer_control_flow_and_reparse() {
    // Build a synthetic IrFunc with: if/else diamond + while loop + irreducible 2-entry SCC!
    let blocks = vec![
        // bb0: entry -> CondJump(r1 > 0, bb1, bb2)
        BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![(1, IrOp::Move { dst: 1, src: IrVal::Const(ConstVal::Num(5.0)) })],
            term: Terminator::CondJump {
                cond: IrCond::Cmp {
                    op: IrBinOp::Gt,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Const(ConstVal::Num(0.0)),
                },
                then_bb: 1,
                else_bb: 2,
            },
        },
        // bb1: while header -> CondJump(r1 < 10, bb3, bb4)
        BasicBlock {
            id: 1,
            start_pc: 2,
            disp_id: 0,
            ops: vec![],
            term: Terminator::CondJump {
                cond: IrCond::Cmp {
                    op: IrBinOp::Lt,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Const(ConstVal::Num(10.0)),
                },
                then_bb: 3,
                else_bb: 4,
            },
        },
        // bb2: else branch -> Jump(bb4)
        BasicBlock {
            id: 2,
            start_pc: 3,
            disp_id: 0,
            ops: vec![(
                3,
                IrOp::Call {
                    func: IrVal::Const(ConstVal::Str(b"print".to_vec())),
                    args: CallArgs::Fixed(vec![IrVal::Const(ConstVal::Str(b"else".to_vec()))]),
                    rets: CallRets::None,
                },
            )],
            term: Terminator::Jump(4),
        },
        // bb3: loop body -> r1 = r1 + 1 -> Jump(bb1)
        BasicBlock {
            id: 3,
            start_pc: 4,
            disp_id: 0,
            ops: vec![(
                4,
                IrOp::BinOp {
                    dst: 1,
                    op: IrBinOp::Add,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Const(ConstVal::Num(1.0)),
                },
            )],
            term: Terminator::Jump(1),
        },
        // bb4: merge -> Return(r1)
        BasicBlock {
            id: 4,
            start_pc: 5,
            disp_id: 0,
            ops: vec![],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(1)])),
        },
    ];

    let func = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 1,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks,
        total_instrs_lifted: 5,
        unlifted_instrs: 0,
    };

    let dom = CfgAnalysis::compute(&func);
    assert!(dom.dominates(0, 4));
    assert!(dom.dominates(1, 3));
    assert!(dom.loops.contains_key(&1));
    assert_eq!(dom.ipdom[0], Some(4));
    assert!(dom.irreducible_sccs.is_empty());

    let sf = structure_func(&func, HashMap::new(), None);
    assert!(!sf.body.is_empty());

    // Test irreducible 2-entry SCC detection & valid Luau codegen
    let irred_blocks = vec![
        BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![],
            term: Terminator::CondJump {
                cond: IrCond::Truthy(IrVal::Reg(1)),
                then_bb: 1,
                else_bb: 2,
            },
        },
        BasicBlock {
            id: 1,
            start_pc: 2,
            disp_id: 0,
            ops: vec![(2, IrOp::Move { dst: 2, src: IrVal::Const(ConstVal::Num(1.0)) })],
            term: Terminator::CondJump {
                cond: IrCond::Truthy(IrVal::Reg(2)),
                then_bb: 2,
                else_bb: 3,
            },
        },
        BasicBlock {
            id: 2,
            start_pc: 3,
            disp_id: 0,
            ops: vec![(3, IrOp::Move { dst: 2, src: IrVal::Const(ConstVal::Num(2.0)) })],
            term: Terminator::CondJump {
                cond: IrCond::Truthy(IrVal::Reg(2)),
                then_bb: 1,
                else_bb: 3,
            },
        },
        BasicBlock {
            id: 3,
            start_pc: 4,
            disp_id: 0,
            ops: vec![],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(2)])),
        },
    ];
    let irred_func = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 1,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: irred_blocks,
        total_instrs_lifted: 4,
        unlifted_instrs: 0,
    };
    let idom = CfgAnalysis::compute(&irred_func);
    assert_eq!(idom.irreducible_sccs.len(), 1);

    let mut ir_mod = IrModule {
        root_proto_id: 0,
        funcs: vec![irred_func],
    };
    let emitted = emit_module_luau(
        &mut ir_mod,
        &Default::default(),
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "synthetic_irred.luau".into(),
        },
    );
    parse(emitted.as_bytes()).expect("emitted irreducible-SCC Luau must re-parse cleanly");
}

#[test]
fn test_structurer_linear_on_sequential_early_return_diamonds() {
    // Regression test for exponential 2^N blowup on sequential guard checks with early returns!
    // 32 sequential `if cond then if err then return nil end; r1 = i end` -> must stay linear!
    let mut blocks = Vec::new();
    let n_guards = 32usize;
    let ret_bb = n_guards * 3;
    for i in 0..n_guards {
        let base = i * 3;
        let next = if i + 1 < n_guards { (i + 1) * 3 } else { ret_bb + 1 };
        // base: if r1 == i then base+1 else next
        blocks.push(BasicBlock {
            id: base,
            start_pc: base + 1,
            disp_id: 0,
            ops: vec![],
            term: Terminator::CondJump {
                cond: IrCond::Cmp {
                    op: IrBinOp::Eq,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Const(ConstVal::Num(i as f64)),
                },
                then_bb: base + 1,
                else_bb: next,
            },
        });
        // base+1: if r2 then ret_bb else base+2
        blocks.push(BasicBlock {
            id: base + 1,
            start_pc: base + 2,
            disp_id: 0,
            ops: vec![],
            term: Terminator::CondJump {
                cond: IrCond::Truthy(IrVal::Reg(2)),
                then_bb: ret_bb,
                else_bb: base + 2,
            },
        });
        // base+2: r3 = i -> next
        blocks.push(BasicBlock {
            id: base + 2,
            start_pc: base + 3,
            disp_id: 0,
            ops: vec![(
                base + 3,
                IrOp::Move {
                    dst: 3,
                    src: IrVal::Const(ConstVal::Num(i as f64)),
                },
            )],
            term: Terminator::Jump(next),
        });
    }
    blocks.push(BasicBlock {
        id: ret_bb,
        start_pc: ret_bb + 1,
        disp_id: 0,
        ops: vec![],
        term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Const(ConstVal::Nil)])),
    });
    blocks.push(BasicBlock {
        id: ret_bb + 1,
        start_pc: ret_bb + 2,
        disp_id: 0,
        ops: vec![],
        term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(3)])),
    });

    let func = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 2,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks,
        total_instrs_lifted: n_guards * 3 + 2,
        unlifted_instrs: 0,
    };
    let mut ir_mod = IrModule {
        root_proto_id: 0,
        funcs: vec![func],
    };
    let emitted = emit_module_luau(
        &mut ir_mod,
        &Default::default(),
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "linear_guards.luau".into(),
        },
    );
    assert!(
        emitted.len() < 20_000,
        "emitted size {} exceeded linear bound!",
        emitted.len()
    );
    parse(emitted.as_bytes()).expect("emitted linear-guards Luau must re-parse cleanly");
}

#[test]
fn test_end_to_end_real_sample_reparse() {
    let sample = Path::new("samples/luraph_v15.2/0dc6c0f61cb0fac7.lua");
    if !sample.exists() {
        return;
    }
    let bytes = std::fs::read(sample).unwrap();
    let chunk = parse(&bytes).unwrap();
    let (s2_chunk, ext_bc) = match classify_and_unpack(&chunk).unwrap() {
        SampleKind::Stage1Compressed {
            stage2_source,
            bytecode,
            ..
        } => (parse(&stage2_source).unwrap(), Some(bytecode)),
        SampleKind::Stage2Uncompressed => (chunk, None),
        _ => panic!("unexpected sample kind"),
    };
    let mut sess = deserialize_stage2(&s2_chunk, ext_bc.as_deref()).unwrap();
    let lifted = analyze_all_vm_factories(&sess.vm_factories, &sess.outer_roles);
    let (mut ir_mod, nat_pids, stats) = build_module_cfg(&mut sess, &lifted);
    let nat_funcs = luraph_deobf::cff::lift_native_protos(&sess, &nat_pids);
    ir_mod.funcs.extend(nat_funcs);

    let emitted = emit_module_luau(
        &mut ir_mod,
        &stats,
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "0dc6c0f61cb0fac7.lua".into(),
        },
    );
    assert!(emitted.len() > 200);
    parse(emitted.as_bytes()).expect("emitted Luau for 0dc6c0f61cb0fac7.lua must re-parse cleanly");
}

#[test]
fn test_unicode_nfd_and_nfc_normalization() {
    use luraph_deobf::cfg::unicode_norm::{nfc_normalize, nfd_normalize};

    // Hangul syllable U+AC00 ('가') -> Jamo L+V NFD -> NFC round-trip
    let hangul = "가나다".as_bytes();
    let nfd = nfd_normalize(hangul).expect("valid UTF-8 Hangul NFD");
    assert_eq!(nfd.len(), 18, "3 Hangul LV syllables decompose to 6 3-byte Jamo");
    let nfc = nfc_normalize(&nfd).expect("valid UTF-8 Hangul NFC");
    assert_eq!(nfc.as_slice(), hangul);

    // Precomposed Latin 'é' (U+00E9) -> 'e' + U+0301 -> NFC round-trip
    let cafe = "café".as_bytes();
    let cafe_nfd = nfd_normalize(cafe).expect("valid UTF-8 Latin NFD");
    assert_eq!(cafe_nfd.as_slice(), "cafe\u{0301}".as_bytes());
    let cafe_nfc = nfc_normalize(&cafe_nfd).expect("valid UTF-8 Latin NFC");
    assert_eq!(cafe_nfc.as_slice(), cafe);
}

#[test]
fn test_ssa_liveness_dse_web_splitting_and_global_path() {
    // Reproduces the exact clutter pattern: dead overwrites, dead CFF branch, global loads,
    // and reused VM register r10 across disjoint StarterPlayer & ScreenGui live ranges!
    let blocks = vec![
        BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![
                // Dead overwrites that flow-insensitive DSE previously kept
                (1, IrOp::Move { dst: 9, src: IrVal::Const(ConstVal::Str(b"StarterPlayer".to_vec())) }),
                (2, IrOp::Move { dst: 9, src: IrVal::Const(ConstVal::Num(526069778.0)) }),
                // Dead CFF branch: `if r1 then r1 = 1 end; r1 = 0`
                (3, IrOp::BinOp {
                    dst: 1,
                    op: IrBinOp::Eq,
                    lhs: IrVal::Reg(100),
                    rhs: IrVal::Const(ConstVal::Num(42.0)),
                }),
            ],
            term: Terminator::CondJump {
                cond: IrCond::Truthy(IrVal::Reg(1)),
                then_bb: 1,
                else_bb: 2,
            },
        },
        BasicBlock {
            id: 1,
            start_pc: 4,
            disp_id: 0,
            ops: vec![(4, IrOp::Move { dst: 1, src: IrVal::Const(ConstVal::Num(1.0)) })],
            term: Terminator::Jump(2),
        },
        BasicBlock {
            id: 2,
            start_pc: 5,
            disp_id: 0,
            ops: vec![
                (5, IrOp::Move { dst: 1, src: IrVal::Const(ConstVal::Num(0.0)) }),
                // Lifetime 1 on r10: `game:GetService("StarterPlayer")` -> passed to print
                (6, IrOp::LoadGlobal { dst: 49, key: IrVal::Const(ConstVal::Str(b"game".to_vec())) }),
                (7, IrOp::MethodPrep {
                    dst_base: 20,
                    obj: IrVal::Reg(49),
                    method: IrVal::Const(ConstVal::Str(b"GetService".to_vec())),
                }),
                (8, IrOp::Call {
                    func: IrVal::Reg(20),
                    args: CallArgs::Fixed(vec![IrVal::Reg(21), IrVal::Const(ConstVal::Str(b"StarterPlayer".to_vec()))]),
                    rets: CallRets::Single(10),
                }),
                (9, IrOp::LoadGlobal { dst: 30, key: IrVal::Const(ConstVal::Str(b"print".to_vec())) }),
                (10, IrOp::Call {
                    func: IrVal::Reg(30),
                    args: CallArgs::Fixed(vec![IrVal::Reg(10)]),
                    rets: CallRets::None,
                }),
                // Lifetime 2 on SAME physical register r10: `Instance.new("ScreenGui")`
                (11, IrOp::LoadGlobal { dst: 40, key: IrVal::Const(ConstVal::Str(b"Instance".to_vec())) }),
                (12, IrOp::GetTable {
                    dst: 41,
                    tbl: IrVal::Reg(40),
                    key: IrVal::Const(ConstVal::Str(b"new".to_vec())),
                }),
                (13, IrOp::Call {
                    func: IrVal::Reg(41),
                    args: CallArgs::Fixed(vec![IrVal::Const(ConstVal::Str(b"ScreenGui".to_vec()))]),
                    rets: CallRets::Single(10),
                }),
                (14, IrOp::SetTable {
                    tbl: IrVal::Reg(10),
                    key: IrVal::Const(ConstVal::Str(b"Name".to_vec())),
                    val: IrVal::Const(ConstVal::Str(b"Hud".to_vec())),
                }),
            ],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(10)])),
        },
    ];
    let func = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 0,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks,
        total_instrs_lifted: 14,
        unlifted_instrs: 0,
    };
    let mut ir_mod = IrModule {
        root_proto_id: 0,
        funcs: vec![func],
    };
    let emitted = emit_module_luau(
        &mut ir_mod,
        &Default::default(),
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "ssa_web_test.luau".into(),
        },
    );
    assert!(!emitted.contains("526069778"), "dead overwrite must be eliminated:\n{}", emitted);
    assert!(!emitted.contains("if "), "dead CFF branch must collapse completely:\n{}", emitted);
    assert!(emitted.contains("local StarterPlayer = game:GetService(\"StarterPlayer\")"), "expected StarterPlayer:\n{}", emitted);
    assert!(emitted.contains("local screenGui = Instance.new(\"ScreenGui\")"), "expected split screenGui web:\n{}", emitted);
    parse(emitted.as_bytes()).expect("emitted SSA/web-split Luau must re-parse cleanly");
}

#[test]
fn test_roblox_api_dump_typing_and_event_callback_params() {
    // Verify Roblox Full API Dump lookups & cross-function event callback parameter naming!
    assert!(luraph_deobf::roblox_api::is_service("StarterPlayer"));
    assert_eq!(
        luraph_deobf::roblox_api::lookup_property_type("Players", "LocalPlayer"),
        Some("Player")
    );
    assert_eq!(
        luraph_deobf::roblox_api::lookup_method_return_type("DataModel", "GetService", Some("RunService")),
        Some("RunService".to_string())
    );
    let hb_params = luraph_deobf::roblox_api::lookup_event_params("RunService", "Heartbeat").unwrap();
    assert_eq!(hb_params[0].0, "deltaTime");

    // Synthetic module: main connects fn_1 to RunService.Heartbeat and fn_2 to UserInputService.InputBegan
    let main_fn = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 0,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![
                (1, IrOp::LoadGlobal { dst: 1, key: IrVal::Const(ConstVal::Str(b"game".to_vec())) }),
                (2, IrOp::MethodCall {
                    obj: IrVal::Reg(1),
                    method: "GetService".into(),
                    args: CallArgs::Fixed(vec![IrVal::Const(ConstVal::Str(b"RunService".to_vec()))]),
                    rets: CallRets::Single(2),
                }),
                (3, IrOp::GetTable {
                    dst: 3,
                    tbl: IrVal::Reg(2),
                    key: IrVal::Const(ConstVal::Str(b"Heartbeat".to_vec())),
                }),
                (4, IrOp::NewClosure { dst: 4, proto_id: 1, upvals: vec![] }),
                (5, IrOp::MethodCall {
                    obj: IrVal::Reg(3),
                    method: "Connect".into(),
                    args: CallArgs::Fixed(vec![IrVal::Reg(4)]),
                    rets: CallRets::None,
                }),
                (6, IrOp::MethodCall {
                    obj: IrVal::Reg(1),
                    method: "GetService".into(),
                    args: CallArgs::Fixed(vec![IrVal::Const(ConstVal::Str(b"UserInputService".to_vec()))]),
                    rets: CallRets::Single(5),
                }),
                (7, IrOp::GetTable {
                    dst: 6,
                    tbl: IrVal::Reg(5),
                    key: IrVal::Const(ConstVal::Str(b"InputBegan".to_vec())),
                }),
                (8, IrOp::NewClosure { dst: 7, proto_id: 2, upvals: vec![] }),
                (9, IrOp::MethodCall {
                    obj: IrVal::Reg(6),
                    method: "Connect".into(),
                    args: CallArgs::Fixed(vec![IrVal::Reg(7)]),
                    rets: CallRets::None,
                }),
            ],
            term: Terminator::Return(ReturnVals::Empty),
        }],
        total_instrs_lifted: 9,
        unlifted_instrs: 0,
    };

    let cb1 = IrFunc {
        proto_id: 1,
        name: "fn_1".into(),
        num_params: 1,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![(1, IrOp::VarargLoad { base_reg: 1, count: 1, pack_rest: false })],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(1)])),
        }],
        total_instrs_lifted: 1,
        unlifted_instrs: 0,
    };

    let cb2 = IrFunc {
        proto_id: 2,
        name: "fn_2".into(),
        num_params: 2,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![(1, IrOp::VarargLoad { base_reg: 1, count: 2, pack_rest: false })],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(1), IrVal::Reg(2)])),
        }],
        total_instrs_lifted: 1,
        unlifted_instrs: 0,
    };

    let mut ir_mod = IrModule {
        root_proto_id: 0,
        funcs: vec![main_fn, cb1, cb2],
    };
    let emitted = emit_module_luau(
        &mut ir_mod,
        &Default::default(),
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "roblox_event_cb.luau".into(),
        },
    );
    assert!(emitted.contains("local function fn(deltaTime)"), "expected deltaTime param:\n{}", emitted);
    assert!(emitted.contains("local function fn2(input, gameProcessedEvent)"), "expected InputBegan params:\n{}", emitted);
    parse(emitted.as_bytes()).expect("emitted Roblox event callback Luau must re-parse cleanly");
}

#[test]
fn test_guard_clause_flattening_and_scoped_locals() {
    // 6 nested early-return guards must flatten to <= 2 indent levels (zero staircase!)
    let mut blocks = Vec::new();
    let n = 6usize;
    for i in 0..n {
        let check_bb = i * 2;
        let ret_bb = i * 2 + 1;
        let next_bb = (i + 1) * 2;
        blocks.push(BasicBlock {
            id: check_bb,
            start_pc: check_bb + 1,
            disp_id: 0,
            ops: vec![],
            term: Terminator::CondJump {
                cond: IrCond::Cmp {
                    op: IrBinOp::Eq,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Const(ConstVal::Num(i as f64)),
                },
                then_bb: ret_bb,
                else_bb: next_bb,
            },
        });
        blocks.push(BasicBlock {
            id: ret_bb,
            start_pc: ret_bb + 1,
            disp_id: 0,
            ops: vec![],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Const(ConstVal::Num((i * 10) as f64))])),
        });
    }
    blocks.push(BasicBlock {
        id: n * 2,
        start_pc: n * 2 + 1,
        disp_id: 0,
        ops: vec![(
            n * 2 + 1,
            IrOp::BinOp {
                dst: 2,
                op: IrBinOp::Add,
                lhs: IrVal::Reg(1),
                rhs: IrVal::Const(ConstVal::Num(1.0)),
            },
        )],
        term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(2)])),
    });

    let func = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 1,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks,
        total_instrs_lifted: n * 2 + 1,
        unlifted_instrs: 0,
    };
    let mut ir_mod = IrModule {
        root_proto_id: 0,
        funcs: vec![func],
    };
    let emitted = emit_module_luau(
        &mut ir_mod,
        &Default::default(),
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "flat_guards.luau".into(),
        },
    );
    let max_indent = emitted
        .lines()
        .map(|l| l.len() - l.trim_start_matches('\t').len())
        .max()
        .unwrap_or(0);
    assert!(
        max_indent <= 2,
        "expected flat guard clauses (indent <= 2), got {}:\n{}",
        max_indent,
        emitted
    );
    parse(emitted.as_bytes()).expect("emitted flat guards Luau must re-parse cleanly");
}

fn deobf_chunk2_sample(rel_path: &str) -> Option<(String, luraph_deobf::cfg::CfgBuildStats, usize)> {
    let sample = Path::new(rel_path);
    if !sample.exists() {
        return None;
    }
    let bytes = std::fs::read(sample).unwrap();
    let chunk = parse(&bytes).expect("sample should parse");
    let (stage2_chunk, ext_bc) = match classify_and_unpack(&chunk).expect("Stage-1 unpack") {
        SampleKind::Stage1Compressed {
            stage2_source,
            bytecode,
            ..
        } => (parse(&stage2_source).expect("Stage-2 parse"), Some(bytecode)),
        SampleKind::Stage2Uncompressed => (chunk, None),
        other => panic!("unexpected sample kind for {}: {:?}", rel_path, other),
    };
    let mut session =
        deserialize_stage2(&stage2_chunk, ext_bc.as_deref()).expect("Stage-2 deserialize");
    let factories = analyze_all_vm_factories(&session.vm_factories, &session.outer_roles);
    let (mut vm, report) =
        unpack_user_chunk(&mut session, &factories).expect("Stage-2.5 Chunk-2 unpack");
    let (mut ir_mod, _native_pids, stats) =
        build_module_cfg_with_vm(&mut session, &factories, Some((&mut vm, &report)), false);
    let vm_protos = ir_mod.funcs.len();
    let emitted = emit_module_luau(
        &mut ir_mod,
        &stats,
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: sample.file_name().unwrap().to_string_lossy().into_owned(),
        },
    );
    parse(emitted.as_bytes()).expect("emitted Chunk-2 Luau must re-parse cleanly");
    Some((emitted, stats, vm_protos))
}

#[test]
fn test_stage25_chunk2_unpacking_and_readability_regression() {
    // 1. Hello-world two-layer sample: clean Chunk-2 unpack, zero anti-tamper leakage
    if let Some((out, stats, _)) = deobf_chunk2_sample("samples/luraph_v15.2/4258027803b6727b.lua") {
        assert!(stats.unpacked_chunk2, "42580278 must unpack Chunk #2");
        assert!(out.contains("hi luwaph!"), "expected user string:\n{}", out);
        assert!(!out.contains("Path2D"), "bootstrap anti-tamper leaked:\n{}", out);
        assert!(!out.contains("nfdnormalize"), "bootstrap anti-tamper leaked:\n{}", out);
    }

    // 2. Two-proto xorshift/default-handler sample: 100% ops lifted, zero unlifted stubs
    if let Some((out, stats, vm_protos)) =
        deobf_chunk2_sample("samples/luraph_v15.2/5569e537fd1553ef.lua")
    {
        assert!(stats.unpacked_chunk2, "5569e537 must unpack Chunk #2");
        assert_eq!(vm_protos, 2);
        assert_eq!(stats.unlifted_instrs, 0, "5569e537 must lift 100% of ops");
        assert!(out.contains("Hello, "), "expected Hello concat:\n{}", out);
        assert!(out.contains("bit32.bxor"), "expected bit32.bxor:\n{}", out);
        assert!(out.contains("\"World\""), "expected World arg:\n{}", out);
        assert!(!out.contains("unlifted VM op"), "unexpected unlifted comment:\n{}", out);
    }

    // 3. Loader URL sample
    if let Some((out, stats, _)) =
        deobf_chunk2_sample("samples/luraph_v15.2/pendonym_5f9d9be3795f48f6.luau")
    {
        assert!(stats.unpacked_chunk2, "pendonym_5f9d must unpack Chunk #2");
        assert!(
            out.contains("https://loader.sportsclub.fun/loader.luau"),
            "expected loader URL:\n{}",
            out
        );
        assert!(
            out.contains("local chunk = loadstring("),
            "expected reconstructed `local chunk = loadstring(...)`:\n{}",
            out
        );
    }

    // 4. Interprocedural key-weaving sample (Sirius Pro)
    if let Some((out, stats, vm_protos)) =
        deobf_chunk2_sample("samples/luraph_v15.2/0dc6c0f61cb0fac7.lua")
    {
        assert!(stats.unpacked_chunk2, "0dc6c0f6 must unpack Chunk #2");
        assert!(
            vm_protos >= 250,
            "expected >= 250 VM protos via key-weaving, got {}",
            vm_protos
        );
        assert_eq!(stats.unlifted_instrs, 0, "0dc6c0f6 must lift 100% of ops");
        assert!(!out.contains("unlifted VM op"), "unexpected unlifted comment in 0dc6c0f6");
        assert!(out.contains("SiriusESP"), "expected SiriusESP:\n{}", out);
        assert!(out.contains("General"), "expected General:\n{}", out);
    }

    // 5. Large Roblox script (Speakerman TD): clean for-loops & zero internal role leaks
    if let Some((out, stats, vm_protos)) =
        deobf_chunk2_sample("samples/luraph_v15.2/pendonym_47e225d8a91b8a8b.luau")
    {
        assert!(stats.unpacked_chunk2, "pendonym_47e2 must unpack Chunk #2");
        assert!(vm_protos >= 90, "expected >= 90 VM protos, got {}", vm_protos);
        assert_eq!(stats.unlifted_instrs, 0, "pendonym_47e2 must lift 100% of ops");
        assert!(!out.contains("unlifted VM op"), "unexpected unlifted comment in pendonym_47e2");
        assert!(
            !out.contains("missing key"),
            "expected zero missing-key dynamic unpack errors on pendonym_47e2"
        );
        assert!(
            !out.contains("for v4, v5 in v4, v5, v6 do"),
            "expected normalized ForGen loop without duplicate-step artifact"
        );
        assert!(out.contains("[Speakerman TD]"), "expected script tag");
        assert!(out.contains("in pairs("), "expected fused generic for-in pairs()");
        assert!(out.contains(":gmatch(\"[^/]+\")"), "expected fused gmatch loop");
        assert!(!out.contains("_LPH_OPEN_UV"), "internal OpenUpvals leaked into output");
        assert!(!out.contains("_LPH_VARARG_UV"), "internal VarargUpvals leaked into output");
        // Reconstructor-style naming/formatting: `local function fn`, tab-indented blocks,
        // semantic locals (`localPlayer`) and no legacy `fn_45` proto labels.
        assert!(
            out.contains("local function fn("),
            "expected reconstructed `local function fn(...)`:\n{}",
            out
        );
        assert!(
            out.contains("\tif not localPlayer then"),
            "expected tab-indented semantic block:\n{}",
            out
        );
        assert!(
            !out.contains("fn_45 = function"),
            "legacy `fn_45` proto name should be renamed:\n{}",
            out
        );
    }

    // 6. Remote key-gated Junkie loader: passes Luraph + Junkie anti-tamper, reports exact remote URL,
    //    and lifts fallback Chunk #1 with 0 unlifted VM ops
    let junkie = Path::new("samples/luraph_v15.2/pendonym_65bac7b0bf5ea22a.luau");
    if junkie.exists() {
        let bytes = std::fs::read(junkie).unwrap();
        let chunk = parse(&bytes).expect("junkie sample should parse");
        let (stage2_chunk, ext_bc) = match classify_and_unpack(&chunk).expect("Stage-1 unpack") {
            SampleKind::Stage1Compressed {
                stage2_source,
                bytecode,
                ..
            } => (parse(&stage2_source).expect("Stage-2 parse"), Some(bytecode)),
            _ => panic!("expected Stage1Compressed"),
        };
        let mut session =
            deserialize_stage2(&stage2_chunk, ext_bc.as_deref()).expect("Stage-2 deserialize");
        let factories = analyze_all_vm_factories(&session.vm_factories, &session.outer_roles);
        let hints = match unpack_user_chunk_detailed(&mut session, &factories, true) {
            Err((UnpackError::RemoteLoader { endpoint, .. }, hints)) => {
                assert!(
                    endpoint.contains("https://api.jnkie.com/api/v1/luascripts/precheck/"),
                    "unexpected endpoint: {}",
                    endpoint
                );
                assert!(!hints.jump_regs.is_empty(), "expected observed JumpReg hints");
                hints
            }
            other => panic!("expected UnpackError::RemoteLoader, got {:?}", other.map(|_| ())),
        };
        let mut fresh =
            deserialize_stage2(&stage2_chunk, ext_bc.as_deref()).expect("Stage-2 re-deserialize");
        let (mut ir_mod, nat_pids, stats) =
            build_module_cfg_with_hints(&mut fresh, &factories, Some(&hints));
        assert!(!stats.unpacked_chunk2, "pendonym_65bac must stay fallback Chunk #1");
        assert_eq!(stats.unlifted_instrs, 0, "pendonym_65bac fallback must lift 100% of ops");
        ir_mod
            .funcs
            .extend(luraph_deobf::cff::lift_native_protos(&fresh, &nat_pids));
        let emitted = emit_module_luau(
            &mut ir_mod,
            &stats,
            &CodegenOptions {
                keep_bootstrap: false,
                source_name: "pendonym_65bac7b0bf5ea22a.luau".into(),
            },
        );
        assert!(!emitted.contains("unlifted VM op"), "unexpected unlifted comment in 65bac");
        parse(emitted.as_bytes()).expect("emitted fallback Luau for 65bac must re-parse cleanly");
    }
}

fn eval_emitted_luau_num(emitted: &str) -> f64 {
    let wrapped = format!("return (function()\n{}\nend)()", emitted);
    let chunk = parse(wrapped.as_bytes()).expect("wrapped emitted Luau must parse");
    let expr = match chunk.stmts.first() {
        Some(luraph_deobf::luau::ast::Stmt::Return(vs)) => vs.first().expect("return expr"),
        other => panic!("expected Return stmt, got {:?}", other),
    };
    let mut ev = Evaluator::new(100_000);
    match ev.eval_expr_top(expr).expect("emitted Luau must execute cleanly") {
        Val::Num(n) => n,
        other => panic!("expected numeric return value, got {:?}\nCode:\n{}", other, emitted),
    }
}

#[test]
fn test_closure_upvalue_lexical_binding_and_execution() {
    // 3-level nested closure chain:
    // main: r1 = 10 (mutable OpenReg), r2 = 5 (CopyReg), child = closure(1, [OpenReg(1), CopyReg(2)])
    //       r4 = child(); return r1 + r4  -> expects 15 + 115 = 130
    // child: r1 = 100 (shadows parent r1 -> must be alpha-renamed!),
    //        gc = closure(2, [ParentUpval(1), ParentUpval(2)]), r3 = gc(); return r1 + r3 -> 115
    // grandchild: uv1 = uv1 + uv2; return uv1 -> mutates main's r1 to 15 and returns 15
    let main_fn = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 0,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![
                (1, IrOp::Move { dst: 1, src: IrVal::Const(ConstVal::Num(10.0)) }),
                (2, IrOp::Move { dst: 2, src: IrVal::Const(ConstVal::Num(5.0)) }),
                (3, IrOp::NewClosure {
                    dst: 3,
                    proto_id: 1,
                    upvals: vec![UpvalCaptureSpec::OpenReg(1), UpvalCaptureSpec::CopyReg(2)],
                }),
                (4, IrOp::Call {
                    func: IrVal::Reg(3),
                    args: CallArgs::Fixed(vec![]),
                    rets: CallRets::Single(4),
                }),
                (5, IrOp::BinOp { dst: 5, op: IrBinOp::Add, lhs: IrVal::Reg(1), rhs: IrVal::Reg(4) }),
            ],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(5)])),
        }],
        total_instrs_lifted: 5,
        unlifted_instrs: 0,
    };

    let child_fn = IrFunc {
        proto_id: 1,
        name: "fn_1".into(),
        num_params: 0,
        is_vararg: false,
        num_upvals: 2,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![
                (1, IrOp::Move { dst: 1, src: IrVal::Const(ConstVal::Num(100.0)) }),
                (2, IrOp::NewClosure {
                    dst: 2,
                    proto_id: 2,
                    upvals: vec![
                        UpvalCaptureSpec::ParentUpval(1),
                        UpvalCaptureSpec::ParentUpval(2),
                    ],
                }),
                (3, IrOp::Call {
                    func: IrVal::Reg(2),
                    args: CallArgs::Fixed(vec![]),
                    rets: CallRets::Single(3),
                }),
                (4, IrOp::BinOp { dst: 4, op: IrBinOp::Add, lhs: IrVal::Reg(1), rhs: IrVal::Reg(3) }),
            ],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(4)])),
        }],
        total_instrs_lifted: 4,
        unlifted_instrs: 0,
    };

    let grandchild_fn = IrFunc {
        proto_id: 2,
        name: "fn_2".into(),
        num_params: 0,
        is_vararg: false,
        num_upvals: 2,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![
                (1, IrOp::GetUpval { dst: 1, idx: 1, is_cell: true }),
                (2, IrOp::GetUpval { dst: 2, idx: 2, is_cell: false }),
                (3, IrOp::BinOp { dst: 3, op: IrBinOp::Add, lhs: IrVal::Reg(1), rhs: IrVal::Reg(2) }),
                (4, IrOp::SetUpval { idx: 1, is_cell: true, val: IrVal::Reg(3) }),
                (5, IrOp::GetUpval { dst: 4, idx: 1, is_cell: true }),
            ],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(4)])),
        }],
        total_instrs_lifted: 5,
        unlifted_instrs: 0,
    };

    let mut ir_mod = IrModule {
        root_proto_id: 0,
        funcs: vec![main_fn, child_fn, grandchild_fn],
    };
    let emitted = emit_module_luau(
        &mut ir_mod,
        &Default::default(),
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "closure_upval_exec.luau".into(),
        },
    );
    assert!(
        !emitted.contains("local uv"),
        "bound nested closures must not declare uninitialized `local uv`:\n{}",
        emitted
    );
    assert_eq!(eval_emitted_luau_num(&emitted), 130.0, "emitted Luau:\n{}", emitted);
}

#[test]
fn test_nan_sound_relational_inversion() {
    // Branch 1: `if not (arg1 < 5) then return 1 end` — arg1 may be NaN, so MUST NOT become `arg1 >= 5`!
    // Branch 2: `if not (#arg2 < 5) then return 2 end` — `#arg2` is non-NaN numeric, MAY become `#arg2 >= 5`.
    // Branch 3: `if not (arg1 == 5) then return 3 end` — `==` <-> `~=` is NaN-sound, MAY become `arg1 ~= 5`.
    let func = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 2,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![
            BasicBlock {
                id: 0,
                start_pc: 1,
                disp_id: 0,
                ops: vec![(1, IrOp::VarargLoad { base_reg: 1, count: 2, pack_rest: false })],
                term: Terminator::CondJump {
                    cond: IrCond::Cmp {
                        op: IrBinOp::Lt,
                        lhs: IrVal::Reg(1),
                        rhs: IrVal::Const(ConstVal::Num(5.0)),
                    },
                    then_bb: 2,
                    else_bb: 1,
                },
            },
            BasicBlock {
                id: 1,
                start_pc: 2,
                disp_id: 0,
                ops: vec![],
                term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Const(ConstVal::Num(1.0))])),
            },
            BasicBlock {
                id: 2,
                start_pc: 3,
                disp_id: 0,
                ops: vec![(3, IrOp::UnOp { dst: 3, op: IrUnOp::Len, val: IrVal::Reg(2) })],
                term: Terminator::CondJump {
                    cond: IrCond::Cmp {
                        op: IrBinOp::Lt,
                        lhs: IrVal::Reg(3),
                        rhs: IrVal::Const(ConstVal::Num(5.0)),
                    },
                    then_bb: 4,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 3,
                start_pc: 4,
                disp_id: 0,
                ops: vec![],
                term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Const(ConstVal::Num(2.0))])),
            },
            BasicBlock {
                id: 4,
                start_pc: 5,
                disp_id: 0,
                ops: vec![],
                term: Terminator::CondJump {
                    cond: IrCond::Cmp {
                        op: IrBinOp::Eq,
                        lhs: IrVal::Reg(1),
                        rhs: IrVal::Const(ConstVal::Num(5.0)),
                    },
                    then_bb: 6,
                    else_bb: 5,
                },
            },
            BasicBlock {
                id: 5,
                start_pc: 6,
                disp_id: 0,
                ops: vec![],
                term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Const(ConstVal::Num(3.0))])),
            },
            BasicBlock {
                id: 6,
                start_pc: 7,
                disp_id: 0,
                ops: vec![
                    (7, IrOp::LoadGlobal { dst: 4, key: IrVal::Const(ConstVal::Str(b"print".to_vec())) }),
                    (8, IrOp::Call {
                        func: IrVal::Reg(4),
                        args: CallArgs::Fixed(vec![IrVal::Reg(1)]),
                        rets: CallRets::None,
                    }),
                ],
                term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Const(ConstVal::Num(4.0))])),
            },
        ],
        total_instrs_lifted: 4,
        unlifted_instrs: 0,
    };

    let mut ir_mod = IrModule {
        root_proto_id: 0,
        funcs: vec![func],
    };
    let emitted = emit_module_luau(
        &mut ir_mod,
        &Default::default(),
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "nan_sound.luau".into(),
        },
    );
    parse(emitted.as_bytes()).expect("NaN-sound emitted Luau must parse");
    assert!(
        !emitted.contains("arg1 >= 5"),
        "unconstrained `not (arg1 < 5)` must not invert to NaN-unsound `arg1 >= 5`:\n{}",
        emitted
    );
    assert!(
        emitted.contains("not (arg1 < 5)"),
        "expected NaN-safe `not (arg1 < 5)`:\n{}",
        emitted
    );
    assert!(
        emitted.contains("#arg2 >= 5"),
        "provably non-NaN `#arg2` should still simplify to `#arg2 >= 5`:\n{}",
        emitted
    );
    assert!(
        emitted.contains("arg1 ~= 5"),
        "NaN-sound `not (arg1 == 5)` should simplify to `arg1 ~= 5`:\n{}",
        emitted
    );
}

#[test]
fn test_forgen_duplicate_step_with_intermediate_block() {
    // bb0: Call pairs(arg1) -> [4,5,6]; ForGenPrep(4); Jump(bb1)
    // bb1: empty forwarding block -> Jump(bb2)
    // bb2: canonical ForGenStep(4, [4, 5], body=bb3, exit=bb5)
    // bb3: body print(4, 5); Jump(bb4)
    // bb4: duplicate ForGenStep(4, [4, 5], body=bb3, exit=bb5)
    // bb5: ForPop; Return
    let func = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 1,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![
            BasicBlock {
                id: 0,
                start_pc: 1,
                disp_id: 0,
                ops: vec![
                    (1, IrOp::VarargLoad { base_reg: 1, count: 1, pack_rest: false }),
                    (2, IrOp::LoadGlobal { dst: 3, key: IrVal::Const(ConstVal::Str(b"pairs".to_vec())) }),
                    (3, IrOp::Call {
                        func: IrVal::Reg(3),
                        args: CallArgs::Fixed(vec![IrVal::Reg(1)]),
                        rets: CallRets::Range { base: 4, count: 3 },
                    }),
                    (4, IrOp::ForGenPrep { base_reg: 4, var_count: 2 }),
                ],
                term: Terminator::Jump(1),
            },
            BasicBlock {
                id: 1,
                start_pc: 5,
                disp_id: 0,
                ops: vec![],
                term: Terminator::Jump(2),
            },
            BasicBlock {
                id: 2,
                start_pc: 6,
                disp_id: 0,
                ops: vec![],
                term: Terminator::ForGenStep {
                    base_reg: 4,
                    var_regs: vec![4, 5],
                    body_bb: 3,
                    exit_bb: 5,
                },
            },
            BasicBlock {
                id: 3,
                start_pc: 7,
                disp_id: 0,
                ops: vec![
                    (7, IrOp::LoadGlobal { dst: 8, key: IrVal::Const(ConstVal::Str(b"print".to_vec())) }),
                    (8, IrOp::Call {
                        func: IrVal::Reg(8),
                        args: CallArgs::Fixed(vec![IrVal::Reg(4), IrVal::Reg(5)]),
                        rets: CallRets::None,
                    }),
                ],
                term: Terminator::Jump(4),
            },
            BasicBlock {
                id: 4,
                start_pc: 9,
                disp_id: 0,
                ops: vec![],
                term: Terminator::ForGenStep {
                    base_reg: 4,
                    var_regs: vec![4, 5],
                    body_bb: 3,
                    exit_bb: 5,
                },
            },
            BasicBlock {
                id: 5,
                start_pc: 10,
                disp_id: 0,
                ops: vec![(10, IrOp::ForPop)],
                term: Terminator::Return(ReturnVals::Empty),
            },
        ],
        total_instrs_lifted: 7,
        unlifted_instrs: 0,
    };

    let mut ir_mod = IrModule {
        root_proto_id: 0,
        funcs: vec![func],
    };
    let emitted = emit_module_luau(
        &mut ir_mod,
        &Default::default(),
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "forgen_dup.luau".into(),
        },
    );
    parse(emitted.as_bytes()).expect("ForGen emitted Luau must parse");
    assert!(
        emitted.contains("for k, value in pairs(list) do"),
        "expected fused `for k, value in pairs(list) do`:\n{}",
        emitted
    );
    let for_count = emitted.matches("for ").count();
    assert_eq!(
        for_count, 1,
        "expected exactly 1 for-loop (no duplicate empty nested loop):\n{}",
        emitted
    );
}

#[test]
fn test_exact_1based_upval_mutation_does_not_taint_adjacent_slot() {
    // main captures [OpenReg(1), OpenReg(2)]; child mutates ONLY slot 2 (SetUpval { idx: 2 }).
    // Slot 1 (r1 = 42) must remain read-only so `r1 + 1` folds to `43` cleanly!
    let main_fn = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 0,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![
                (1, IrOp::Move { dst: 1, src: IrVal::Const(ConstVal::Num(42.0)) }),
                (2, IrOp::Move { dst: 2, src: IrVal::Const(ConstVal::Num(10.0)) }),
                (3, IrOp::NewClosure {
                    dst: 3,
                    proto_id: 1,
                    upvals: vec![UpvalCaptureSpec::OpenReg(1), UpvalCaptureSpec::OpenReg(2)],
                }),
                (4, IrOp::Call {
                    func: IrVal::Reg(3),
                    args: CallArgs::Fixed(vec![]),
                    rets: CallRets::None,
                }),
                (5, IrOp::BinOp {
                    dst: 4,
                    op: IrBinOp::Add,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Const(ConstVal::Num(1.0)),
                }),
            ],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(4)])),
        }],
        total_instrs_lifted: 5,
        unlifted_instrs: 0,
    };

    let child_fn = IrFunc {
        proto_id: 1,
        name: "fn_1".into(),
        num_params: 0,
        is_vararg: false,
        num_upvals: 2,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![
                (1, IrOp::SetUpval { idx: 2, is_cell: true, val: IrVal::Const(ConstVal::Num(99.0)) }),
                (2, IrOp::GetUpval { dst: 1, idx: 1, is_cell: true }),
            ],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(1)])),
        }],
        total_instrs_lifted: 2,
        unlifted_instrs: 0,
    };

    let mut ir_mod = IrModule {
        root_proto_id: 0,
        funcs: vec![main_fn, child_fn],
    };
    let emitted = emit_module_luau(
        &mut ir_mod,
        &Default::default(),
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "upval_slot1_const.luau".into(),
        },
    );
    assert!(
        emitted.contains("return 43"),
        "read-only slot-1 upval must not be falsely tainted by slot-2 SetUpval (expected `return 43`):\n{}",
        emitted
    );
    assert_eq!(eval_emitted_luau_num(&emitted), 43.0, "emitted Luau:\n{}", emitted);
}

#[test]
fn test_zero_unlifted_and_path2d_lifter_regressions() {
    let cases: &[(&str, usize)] = &[
        // Previously unlifted c2=Y samples (CFG / key-prop / opaque-predicate fixes)
        ("samples/luraph_v15.2/1081092dd6e8c28f.lua", 200),
        ("samples/luraph_v15.2/pendonym_d7639b0ef554e878.luau", 1),
        ("samples/luraph_v15.2/813e5e2cb8807e98.lua", 1),
        ("samples/luraph_v15.2/pendonym_adfa32708f8a511a.luau", 20),
        // Newly unpacked Path2D + ForGen / fused LoadGlobal+NewClosure lifter fixes
        ("samples/luraph_v15.2/bde0c0e312f47bbc.lua", 1),
        ("samples/luraph_v15.2/pendonym_7b0599e4cdbf2b93.luau", 1),
        ("samples/luraph_v15.2/pendonym_b193231933db4657.luau", 1),
        ("samples/luraph_v15.2/pendonym_ae90e6fd66d1eafb.luau", 1),
    ];

    for &(rel_path, min_vm_protos) in cases {
        if let Some((out, stats, vm_protos)) = deobf_chunk2_sample(rel_path) {
            assert!(stats.unpacked_chunk2, "{} must unpack Chunk #2", rel_path);
            assert!(
                vm_protos >= min_vm_protos,
                "{}: expected >= {} VM protos, got {}",
                rel_path,
                min_vm_protos,
                vm_protos
            );
            assert_eq!(
                stats.unlifted_instrs, 0,
                "{}: expected 0 unlifted ops, got {}",
                rel_path, stats.unlifted_instrs
            );
            assert!(
                !out.contains("unlifted VM op"),
                "{}: unexpected unlifted VM op comment",
                rel_path
            );
        }
    }
}

#[test]
fn test_stage1_stray_prefix_recovery_and_statement_outer_table() {
    // 1. Invalid leading `setmetatable({` immediately followed by a statement-style outer table
    //    (the exact layout of fetched_6.lua). parse_luau_with_recovery must strip the stray prefix,
    //    parse the remaining statements, and normalize them into canonical `return setmetatable(...)`.
    let stray = b"setmetatable({ local T = {}; T.a = 1; T.b = 2; T.c = 3; T.d = 4; local z = setmetatable(T, {}); local f = z.entry; local r = f(z); return r(...)";
    assert!(parse(stray).is_err(), "raw stray-prefix source must not parse directly");
    let recovered = parse_luau_with_recovery(stray).expect("recovery parse must succeed");
    let (fields, entry) = extract_outer_setmetatable(&recovered)
        .expect("recovered chunk must expose outer setmetatable");
    assert_eq!(entry, "entry");
    assert_eq!(fields.len(), 4);

    // 2. normalize_stage2_chunk directly on a valid statement-style outer table
    //    (both plain `local T = {}` and with a leading `local Npg = setmetatable;` alias).
    let stmt_style = br#"local T = {}; T.a = 1; T.b = 2; T.c = 3; T.d = 4; local z = setmetatable(T, {}); local f = z.run; local r = f(z); return r(...)"#;
    let mut chunk = parse(stmt_style).expect("statement-style source must parse");
    assert!(extract_outer_setmetatable(&chunk).is_none());
    assert!(normalize_stage2_chunk(&mut chunk), "normalization must rewrite the chunk");
    let (_, entry2) = extract_outer_setmetatable(&chunk).expect("normalized outer table");
    assert_eq!(entry2, "run");
    // Normalizing twice is a no-op (already canonical).
    assert!(!normalize_stage2_chunk(&mut chunk));

    let aliased_stmt = br#"local Npg = setmetatable; local UPE = {}; UPE.a = 1; UPE.b = 2; UPE.c = 3; UPE.d = 4; local z = Npg(UPE, {}); local f = z.Y0; local r = f(z); return r(...)"#;
    let mut chunk_alias = parse(aliased_stmt).expect("aliased statement-style source must parse");
    assert!(normalize_stage2_chunk(&mut chunk_alias), "aliased statement-style chunk must normalize");
    let (fields_alias, entry_alias) =
        extract_outer_setmetatable(&chunk_alias).expect("normalized aliased outer table");
    assert_eq!(entry_alias, "Y0");
    assert_eq!(fields_alias.len(), 4);

    // 3. Also exercise the real fetched_6.lua layout when the user file is present.
    if let Ok(bytes) = std::fs::read(r"C:\Users\Nick\Downloads\fetched_6.lua") {
        let chunk = parse_luau_with_recovery(&bytes).expect("fetched_6.lua recovery parse");
        assert!(extract_outer_setmetatable(&chunk).is_some());
    }
}

#[test]
fn test_infinite_vm_loop_body_while_true_and_repeat_until_false() {
    let chunk = parse(
        b"while true do local a = 1 end repeat local b = 2 until false for i = 1, 3 do end while x do end repeat until x",
    )
    .expect("loop forms must parse");
    assert_eq!(chunk.stmts.len(), 5);
    assert_eq!(
        infinite_vm_loop_body(&chunk.stmts[0]).map(|b| b.len()),
        Some(1),
        "while true do ... end must be recognized"
    );
    assert_eq!(
        infinite_vm_loop_body(&chunk.stmts[1]).map(|b| b.len()),
        Some(1),
        "repeat ... until false must be recognized"
    );
    assert!(infinite_vm_loop_body(&chunk.stmts[2]).is_none(), "numeric for is not an infinite loop");
    assert!(infinite_vm_loop_body(&chunk.stmts[3]).is_none(), "while x is not an infinite loop");
    assert!(infinite_vm_loop_body(&chunk.stmts[4]).is_none(), "repeat until x is not an infinite loop");
    // Nested body statements are returned verbatim.
    match infinite_vm_loop_body(&chunk.stmts[1]) {
        Some(body) => assert!(matches!(body.first(), Some(Stmt::Local { .. }))),
        None => panic!("expected repeat-until-false body"),
    }
}

#[test]
fn test_consts_solver_jit_upval_unpack_with_skipped_indices() {
    // Middle unknown sandwiched between known indices `..., 2, consts[75], 4, ...` -> 3
    let solved = consts_test::jit_upval_unpack(
        r#"
local function jit(m, a)
  return function(uv, b)
    local a1 = uv[1]
    local a2 = uv[2]
    local a3 = uv[consts[75]]
    local a4 = uv[4]
    local a5 = uv[5]
    local a6 = uv[6]
    local a7 = uv[8]
    return function() return a1 end
  end
end
"#,
    );
    assert_eq!(solved, vec![(75, 3)]);

    // Leading unknown before `uv[2]` with a later skipped index (`..., 2, 4`) -> 1
    let solved_lead = consts_test::jit_upval_unpack(
        r#"
local function jit(m)
  return function(uv)
    local a = uv[consts[10]]
    local b = uv[2]
    local c = uv[4]
    return function() return a end
  end
end
"#,
    );
    assert_eq!(solved_lead, vec![(10, 1)]);
}

#[test]
fn test_consts_solver_bst_bounds_and_eq_hi_convention() {
    // 4-leaf balanced dispatch tree over [10, 13]. Known root `<= 11` with 2 leaves on the left
    // pins root_lo = 10; the right subtree `op == consts[77]` is a 2-leaf subtree -> `hi` = 13.
    let solved = consts_test::bst_bounds(
        r#"
local function helper(op)
  if op <= 11 then
    if op <= 10 then
      return 1
    else
      return 2
    end
  else
    if op == consts[77] then
      return 3
    else
      return 4
    end
  end
end
"#,
        "op",
    );
    assert_eq!(solved, vec![(77, 13)]);

    // `~= hi` and `<` thresholds: range [0,3] built from `op < 2` root with 2 leaves each side;
    // left child `op < 1` -> threshold 1, right child `op <= consts[88]` -> threshold 2.
    let solved2 = consts_test::bst_bounds(
        r#"
local function helper2(op)
  if op < 2 then
    if op < 1 then
      return 1
    else
      return 2
    end
  else
    if op <= consts[88] then
      return 3
    else
      return 4
    end
  end
end
"#,
        "op",
    );
    // root_lo = k - lt = 2 - 2 = 0, hi = 3; right subtree [2,3] with Le bound -> k = lo+lt-1 = 2
    assert_eq!(solved2, vec![(88, 2)]);
}

#[test]
fn test_consts_solver_cff_shadowed_bst_and_two_hop_split_varint_finish() {
    // Shadowing `local p` inside the leaf makes the inner `if 128 <= p` data, not a state split.
    // Without shadow awareness the leaf count inflates and the threshold consts[10] stays unsolved.
    let (var, lo, hi, solved) = consts_test::cff_helper_range(
        r#"
local function helper(p, a, b)
  if p <= consts[10] then
    local p = a + 1
    if 128 <= p then
      return 1
    else
      return 2
    end
  elseif p <= 2 then
    return 3
  else
    return 4
  end
end
"#,
    )
    .expect("CFF helper range must be derived despite shadowed local p");
    assert_eq!(var, "p");
    assert_eq!((lo, hi), (1, 3));
    assert_eq!(solved, vec![(10, 1)]);

    // 2-hop split varint finish graph:
    //   VarintByte(depth=2, lt=consts[61], ge=176) where 176 returns continuation 207,
    //   unique 3-byte VarintFinish with continuation 207 is state 44 -> consts[61] = 44.
    let solved2 = consts_test::cff_two_hop_split_varint_finish();
    assert_eq!(solved2, vec![(61, 44)]);
}

#[test]
fn test_consts_solver_varint_pos_unpack_and_upval_cell_rules() {
    let builtins = [
        (BuiltinId::BufferReadu8, 10),
        (BuiltinId::BufferReadu32, 49),
        (BuiltinId::BufferWriteu8, 11),
        (BuiltinId::BufferWriteu32, 94),
        (BuiltinId::Bit32Bxor, 32),
        (BuiltinId::TableUnpack, 3),
        (BuiltinId::Unpack, 4),
    ];
    let solved = consts_test::solve_vm_factory(
        r#"
local function vm(m)
  local R8 = m[10]
  local U = m[3]
  local W = m[4]
  return function(uv)
    return function(...)
      local a = R8(B, P + 3)
      local d = R8(B, P + consts[33])
      local t = U(Q, C + consts[70], C + y)
      local u = W(Q, C + consts[71], C + y)
      C[6] = C
      C[4] = Z[i]
      C[5] = 4
      local e = C[consts[80]][C[5]]
      local f = C[6][C[consts[81]]]
      local g = {[6] = Z, [4] = C[r + consts[82]], [consts[83]] = 1}
      return d, P + consts[34], t, u, e, f, g
    end
  end
end
"#,
        &builtins,
    );
    // 4-byte varint: readu8 offset `P + consts[33]` -> 3; return cursor advance `P + consts[34]` -> 4
    assert!(solved.contains(&(33, 3)), "expected consts[33]=3, got {:?}", solved);
    assert!(solved.contains(&(34, 4)), "expected consts[34]=4, got {:?}", solved);
    // table.unpack / unpack lower bound `C + consts[k]` -> 1
    assert!(solved.contains(&(70, 1)), "expected consts[70]=1, got {:?}", solved);
    assert!(solved.contains(&(71, 1)), "expected consts[71]=1, got {:?}", solved);
    // upval-cell slots learned from triplet (6=storage, 4=closed, 5=index)
    assert!(solved.contains(&(80, 6)), "expected consts[80]=6, got {:?}", solved);
    assert!(solved.contains(&(81, 5)), "expected consts[81]=5, got {:?}", solved);
    assert!(solved.contains(&(82, 3)), "expected consts[82]=3, got {:?}", solved);
    assert!(solved.contains(&(83, 5)), "expected consts[83]=5, got {:?}", solved);
}

#[test]
fn test_vm_dispatch_nan_guard_and_do_unwrap() {
    let chunk = parse(b"if op ~= op then x = 1 end").expect("parse nan guard");
    let Stmt::If { cond, .. } = &chunk.stmts[0] else {
        panic!("expected if stmt");
    };
    assert!(luraph_deobf::vm::dispatch::is_nan_op_guard(cond, "op"));
    assert!(!luraph_deobf::vm::dispatch::is_nan_op_guard(cond, "other"));
    let eq_chunk = parse(b"if op == 1 then x = 1 end").expect("parse normal guard");
    let Stmt::If { cond: cond2, .. } = &eq_chunk.stmts[0] else {
        panic!("expected if stmt");
    };
    assert!(!luraph_deobf::vm::dispatch::is_nan_op_guard(cond2, "op"));

    // Full dispatcher extraction through a leading NaN guard and a `do ... end` wrapper.
    let info = luraph_deobf::vm::dispatch::test_extract_dispatcher_from_src(
        r#"
while true do
  local op = g[pc]
  if op ~= op then
    x = 99
  else
    do
      if op <= 1 then
        if op == 0 then
          x = 10
        else
          x = 20
        end
      else
        if op == 2 then
          x = 30
        else
          x = 40
        end
      end
    end
  end
  pc = pc + 1
end
"#,
    )
    .expect("dispatcher source must extract");
    assert_eq!(info.op_col, 0);
    for op in 0..=3u32 {
        assert!(
            info.handlers.contains_key(&op),
            "missing handler for op {}; got {:?}",
            op,
            info.handlers.keys().collect::<Vec<_>>()
        );
    }
    // The extraction range is inclusive with `max_op + 2` padding, so op 4 is also covered.
    assert_eq!(info.handlers.len(), 5);
}

#[test]
fn test_two_column_stack_vm_dynamic_op_unpack_lifting() {
    let sem = luraph_deobf::vm::lifter::test_try_lift_dynamic_unpack_from_src(
        r#"
h, b = d(U, l(n(U, 14), 262143), l(n(U, 28), 15)), y[k]
O = b < 2097152 and 7 or 14
s, M = l(b, S(1, O) - 1), n(b, O)
y[k] = d(s, 53, l(h, 127))
g[k] = d(M, 3, l(n(h, 7), 127))
k -= 1
"#,
    )
    .expect("2-column Stack-VM DynamicOpUnpack handler must lift");
    let VmHandlerSemantics::DynamicOpUnpack {
        key_idx,
        key_init_disp,
        packed_col,
        split_mode,
        patches,
    } = sem
    else {
        panic!("expected DynamicOpUnpack semantics");
    };
    assert_eq!(key_idx, 0);
    assert!(!key_init_disp);
    assert_eq!(packed_col, 1);
    assert_eq!(split_mode, DynSplitMode::TwoWay2M);
    assert_eq!(patches.len(), 2, "2-column Stack VM has only 2 patches");
    let p_split_lo = patches
        .iter()
        .find(|p| p.target_col == 1)
        .expect("patch targeting y/k col 1");
    assert_eq!(p_split_lo.src, DynValSrc::SplitLo);
    assert_eq!(p_split_lo.const_xor, 53);
    assert_eq!(p_split_lo.shift, 0);
    assert!(p_split_lo.salt_const_id.is_none());
    let p_split_hi = patches
        .iter()
        .find(|p| p.target_col == 0)
        .expect("patch targeting g/k col 0");
    assert_eq!(p_split_hi.src, DynValSrc::SplitHi);
    assert_eq!(p_split_hi.const_xor, 3);
    assert_eq!(p_split_hi.shift, 7);
    assert!(p_split_hi.salt_const_id.is_none());
}

#[test]
fn test_score_decrypted_slice_anti_wipe_guard() {
    use luraph_deobf::vm::lifter::LiftedDispatcher;
    let mut handlers = HashMap::new();
    handlers.insert(5u32, VmHandlerSemantics::Nop);
    handlers.insert(6u32, VmHandlerSemantics::Nop);
    let mut dispatchers = HashMap::new();
    dispatchers.insert(
        0u32,
        LiftedDispatcher {
            disp_id: 0,
            op_col: 0,
            handlers,
            default_handler: None,
            nop_opcodes: [2u32].into_iter().collect(),
            fast_handlers: Vec::new(),
            stack_handlers: HashMap::new(),
            stack_default_handler: None,
        },
    );
    let factory = LiftedVmFactory {
        factory_key: "test".into(),
        roles: luraph_deobf::vm::roles::test_minimal_roles(),
        dispatchers,
        total_handlers: 3,
        lifted_handlers: 3,
        unlifted_samples: Vec::new(),
    };

    // Valid decrypted opcodes (handlers 5,6 + nop 2) score 3 each (=9) plus +1 per zero
    // operand cell (9 zero cells across cols[1..4]) = 18.
    let valid: [Vec<i64>; 4] = [vec![5, 6, 2], vec![0, 0, 0], vec![0, 0, 0], vec![0, 0, 0]];
    let valid_score = luraph_deobf::cfg::builder::test_score_decrypted_slice(&valid, 0, 3, &factory);
    assert_eq!(valid_score, 18, "valid decoded ops + zero operand columns must score 18");

    // Re-wiped/noise operand columns with the same opcodes score strictly lower than zero-dense
    // decrypted tuples (anti-wipe operand-zero density scoring).
    let noisy_ops: [Vec<i64>; 4] = [
        vec![5, 6, 2],
        vec![123_456, 654_321, 777_777],
        vec![987_654, 111_222, 333_444],
        vec![555_666, 888_999, 222_111],
    ];
    let noisy_score =
        luraph_deobf::cfg::builder::test_score_decrypted_slice(&noisy_ops, 0, 3, &factory);
    assert_eq!(noisy_score, 9, "non-zero noise operand columns must get 0 density bonus");
    assert!(
        valid_score > noisy_score,
        "zero-dense decrypted slice must outscore non-zero noise slice with identical opcodes"
    );

    // A wiped/undecrypted slice contains garbage opcodes (out of range / not handlers):
    // each op scores -6 (= -18) plus 0 density bonus for non-zero operands = -18.
    let wiped: [Vec<i64>; 4] = [
        vec![999_999, -1, 1_234_567],
        vec![11, 22, 33],
        vec![44, 55, 66],
        vec![77, 88, 99],
    ];
    let wiped_score = luraph_deobf::cfg::builder::test_score_decrypted_slice(&wiped, 0, 3, &factory);
    assert_eq!(wiped_score, -18, "garbage opcodes with non-zero operands must score -6 each");
    assert!(valid_score > wiped_score);

    // With a default handler, small unknown opcodes (<1024) score 1, huge values score -6,
    // and zero operand columns add +1 each (1 + 1 - 6 + 9 = 5).
    let mut dispatchers2 = HashMap::new();
    dispatchers2.insert(
        0u32,
        LiftedDispatcher {
            disp_id: 0,
            op_col: 0,
            handlers: HashMap::new(),
            default_handler: Some(VmHandlerSemantics::Nop),
            nop_opcodes: HashSet::new(),
            fast_handlers: Vec::new(),
            stack_handlers: HashMap::new(),
            stack_default_handler: None,
        },
    );
    let factory2 = LiftedVmFactory {
        factory_key: "test".into(),
        roles: luraph_deobf::vm::roles::test_minimal_roles(),
        dispatchers: dispatchers2,
        total_handlers: 0,
        lifted_handlers: 0,
        unlifted_samples: Vec::new(),
    };
    let mixed: [Vec<i64>; 4] = [vec![7, 700, 5000], vec![0, 0, 0], vec![0, 0, 0], vec![0, 0, 0]];
    let mixed_score = luraph_deobf::cfg::builder::test_score_decrypted_slice(&mixed, 0, 3, &factory2);
    assert_eq!(mixed_score, 1 + 1 - 6 + 9);
}

#[test]
fn test_dynamic_unpack_two_column_stack_vm_with_empty_cols_2_and_3() {
    // 2-column Stack-VM layout: cols[2] and cols[3] are completely empty vectors.
    // apply_dynamic_unpack must only touch patched columns and must not index OOB into cols[2]/[3].
    let key: u32 = 0x2A3B_4C5D;
    let y = key ^ ((key >> 14) & 262_143) ^ ((key >> 28) & 15);
    let packed: u32 = 0x0032_3456; // >= 2 MiB -> r = 14 in TwoWay2M
    let mut cols: [Vec<i64>; 4] = [vec![0, 0x100], vec![0, packed as i64], Vec::new(), Vec::new()];
    let patches = vec![
        DynColPatch {
            target_col: 0,
            src: DynValSrc::SplitLo,
            const_xor: 0x15,
            shift: 0,
            salt_const_id: None,
        },
        DynColPatch {
            target_col: 1,
            src: DynValSrc::SplitHi,
            const_xor: 0x2A,
            shift: 7,
            salt_const_id: None,
        },
    ];
    apply_dynamic_unpack(
        &mut cols,
        1,
        0,
        1,
        DynSplitMode::TwoWay2M,
        &patches,
        [Some(key), None, None],
    )
    .expect("2-column dynamic unpack must not fail on empty cols[2]/cols[3]");
    let split_lo = packed & ((1u32 << 14) - 1);
    let split_hi = packed >> 14;
    assert_eq!(cols[0][1], (split_lo ^ 0x15 ^ (y & 127)) as i64);
    assert_eq!(cols[1][1], (split_hi ^ 0x2A ^ ((y >> 7) & 127)) as i64);
    assert_eq!(cols[0][0], 0);
    assert!(cols[2].is_empty() && cols[3].is_empty());

    // Missing key must return a structured error (never panic / index OOB).
    let mut cols2: [Vec<i64>; 4] = [vec![0, 1], vec![0, 2], Vec::new(), Vec::new()];
    let patches2 = vec![DynColPatch {
        target_col: 0,
        src: DynValSrc::OrigCol(0),
        const_xor: 7,
        shift: 0,
        salt_const_id: None,
    }];
    let err = apply_dynamic_unpack(
        &mut cols2,
        1,
        0,
        1,
        DynSplitMode::TwoWay2M,
        &patches2,
        [None, None, None],
    );
    assert!(err.is_err(), "missing key must report an error");
    assert_eq!(cols2[0][1], 1, "columns must remain untouched on missing key");

    // Two-column layout where cols[2]/[3] are shorter than pc (not just empty) must also be safe.
    let mut cols3: [Vec<i64>; 4] = [vec![0, 5], vec![0, 9], vec![0], vec![0]];
    let patches3 = vec![
        DynColPatch {
            target_col: 0,
            src: DynValSrc::OrigCol(0),
            const_xor: 11,
            shift: 0,
            salt_const_id: None,
        },
        DynColPatch {
            target_col: 1,
            src: DynValSrc::OrigCol(1),
            const_xor: 22,
            shift: 7,
            salt_const_id: None,
        },
    ];
    apply_dynamic_unpack(
        &mut cols3,
        1,
        0,
        1,
        DynSplitMode::TwoWay2M,
        &patches3,
        [Some(key), None, None],
    )
    .expect("short cols[2]/cols[3] must not fail");
    assert_eq!(cols3[0][1], (5u32 ^ 11 ^ (y & 127)) as i64);
    assert_eq!(cols3[1][1], (9u32 ^ 22 ^ ((y >> 7) & 127)) as i64);
    assert_eq!(cols3[2].len(), 1);
    assert_eq!(cols3[3].len(), 1);
}

#[test]
fn test_stage2_session_deep_clone_isolation() {
    let sample = Path::new("samples/luraph_v15.2/4258027803b6727b.lua");
    if !sample.exists() {
        return;
    }
    let bytes = std::fs::read(sample).expect("read sample");
    let chunk = parse(&bytes).expect("sample parse");
    let (stage2_chunk, ext_bc) = match classify_and_unpack(&chunk).expect("Stage-1 unpack") {
        SampleKind::Stage1Compressed {
            stage2_source,
            bytecode,
            ..
        } => (parse(&stage2_source).expect("Stage-2 parse"), Some(bytecode)),
        SampleKind::Stage2Uncompressed => (chunk, None),
        other => panic!("unexpected sample kind: {:?}", other),
    };
    let base = deserialize_stage2(&stage2_chunk, ext_bc.as_deref()).expect("Stage-2 deserialize");
    let clone = base.deep_clone();

    // Mutating the clone's outer table must not leak into the pristine session.
    clone
        .outer_table
        .borrow_mut()
        .raw_set(Val::str_from(b"__deep_clone_probe"), Val::Num(12345.0))
        .expect("probe set");
    assert!(
        matches!(base.outer_table.borrow().raw_get_str(b"__deep_clone_probe"), Val::Nil),
        "outer-table mutation leaked into pristine session"
    );
    assert!(matches!(
        clone.outer_table.borrow().raw_get_str(b"__deep_clone_probe"),
        Val::Num(n) if n == 12345.0
    ));

    // Mutating a nested table value in the clone must not mutate the pristine nested table.
    let nested = {
        let ob = base.outer_table.borrow();
        ob.entries.iter().find_map(|(_, _, v)| match v {
            Val::Table(t) => Some(t.clone()),
            _ => None,
        })
    };
    if let Some(base_tbl) = nested {
        // Locate the same-named key in the clone's outer table so we touch the cloned copy.
        let key = {
            let ob = base.outer_table.borrow();
            ob.entries.iter().find_map(|(k, _, v)| match v {
                Val::Table(t) if Rc::ptr_eq(t, &base_tbl) => Some(k.clone()),
                _ => None,
            })
        };
        if let Some(k) = key {
            let cloned_val = clone.outer_table.borrow().raw_get(&k.to_val());
            if let Val::Table(clone_tbl) = cloned_val {
                assert!(
                    !Rc::ptr_eq(&clone_tbl, &base_tbl),
                    "deep_clone must allocate a distinct table for nested values"
                );
                clone_tbl
                    .borrow_mut()
                    .raw_set(Val::str_from(b"__nested_probe"), Val::Num(1.0))
                    .expect("nested probe set");
                assert!(
                    matches!(base_tbl.borrow().raw_get_str(b"__nested_probe"), Val::Nil),
                    "nested table mutation leaked into pristine session"
                );
            }
        }
    }
}


#[test]
fn test_stack_vm_shadow_key_multilayer_regression() {
    // Multi-layer Luraph v15.2 sample with factory-111 stack VM protos:
    // exercises 3-key shadow scope (local c / C alias / scoped f), keyed dynamic
    // unpack + xorshift layers, and SMC rollback when an alternate key state
    // yields an invalid negative stack-call frame.
    let path = r"C:\Users\Nick\Downloads\fetched (2).lua";
    if !Path::new(path).exists() {
        return;
    }
    if let Some((out, stats, vm_protos)) = deobf_chunk2_sample(path) {
        assert!(stats.unpacked_chunk2, "fetched (2) must unpack Chunk #2");
        assert_eq!(vm_protos, 42, "expected 42 lifted VM protos");
        assert_eq!(stats.unlifted_instrs, 0, "stack VM regression must lift 100%");
        assert!(!out.contains("unlifted VM op"), "unexpected unlifted op marker");
        assert!(out.contains("Secret Hint"), "expected recovered Secret Hint code");
        assert!(out.contains("player_count"), "expected recovered player_count payload");
        assert!(out.contains("X-Auth-Token"), "expected recovered HTTP request code");
    }
}

#[test]
fn test_dispatch_walk_shared_epilogue_vs_true_restore() {
    let info = luraph_deobf::vm::dispatch::test_extract_dispatcher_from_src(
        r#"
while true do
  local op = g[pc]
  if op < 2 then
    local d = pc
    if op == 0 then
      x = g[d]
    else
      x = 2
    end
    pc = d
  else
    if op ~= 3 then
      disp = j[sp]
      sp -= 1
      pc = g[pc] + 1
      break
    else
      n = j[sp]
      sp -= 1
    end
    pc = n
  end
  pc = pc + 1
end
"#,
    )
    .expect("dispatcher must extract");

    // Genuine save/restore (`local d = pc; ...; pc = d`) is peeled and `d` rewritten to `pc`.
    let h0 = info.handlers.get(&0).expect("missing op 0");
    assert_eq!(h0.stmts.len(), 1, "op 0 should have true restore peeled: {:?}", h0.stmts);
    let h1 = info.handlers.get(&1).expect("missing op 1");
    assert_eq!(h1.stmts.len(), 1, "op 1 should have true restore peeled: {:?}", h1.stmts);

    // Op 2 exits with `break`, so shared epilogue `pc = n` must NOT be appended.
    let h2 = info.handlers.get(&2).expect("missing op 2");
    assert!(
        matches!(h2.stmts.last(), Some(Stmt::Break)),
        "op 2 switch handler must end with Break, got {:?}",
        h2.stmts
    );

    // Op 3 does NOT break, so shared epilogue `pc = n` MUST be preserved (3-stmt pop-jump).
    let h3 = info.handlers.get(&3).expect("missing op 3");
    assert_eq!(
        h3.stmts.len(),
        3,
        "op 3 pop-jump must preserve trailing `pc = n`, got {:?}",
        h3.stmts
    );
    assert!(
        matches!(
            h3.stmts.last(),
            Some(Stmt::Assign { targets, values })
                if targets.len() == 1
                    && values.len() == 1
                    && targets[0].as_ident() == Some("pc")
                    && values[0].as_ident() == Some("n")
        ),
        "op 3 last stmt must be `pc = n`, got {:?}",
        h3.stmts.last()
    );
}

#[test]
fn test_roles_single_slot_close_upvals_and_lifter_patterns() {
    use luraph_deobf::deser::OuterEntryRole;
    use luraph_deobf::luau::ast::Expr;
    use luraph_deobf::vm::{analyze_vm_roles, lift_vm_factory, VmRole};

    // Synthetic register-VM factory where OpenUpvals (`z`) only appears in a single-slot
    // CloseUpvals handler (no full-close `for` loop), plus a `Repeat` `Assign` ToU32 handler
    // and a shifted conditional PC `IfExpr` handler.
    let src = br#"
return function(m, chunk, c0, c1, c2, c3, k0, entry_pc, init_disp)
  local alloc, env = m[1], m[2]
  return function(uv)
    return function(...)
      local R = alloc(16)
      local z
      local pc = entry_pc
      while true do
        local op = c0[pc]
        if op < 2 then
          if op == 0 then
            if z then
              local r = c1[pc]
              local cell = z[r]
              if cell then
                cell[4] = cell
                cell[5] = R[r]
                cell[6] = 5
                z[r] = nil
              end
            end
          else
            local a = R[c1[pc]]
            local x, t
            repeat
              t = a % 4294967296
              if t ~= t then
                x = 0
                break
              end
              x = t - t % 1
            until true
            R[c2[pc]] = x
          end
        else
          if op == 2 then
            pc = (if R[c1[pc]] then c2[pc + 1] - 1 else pc) + 1
          else
            return
          end
        end
        pc = pc + 1
      end
    end
  end
end
"#;
    let chunk = parse(src).expect("synthetic factory must parse");
    let Stmt::Return(vals) = &chunk.stmts[0] else {
        panic!("expected return");
    };
    let Expr::Func(fb) = &vals[0] else {
        panic!("expected function");
    };
    let mut outer_roles = HashMap::new();
    outer_roles.insert("1".to_string(), OuterEntryRole::Builtin(BuiltinId::TableCreate));
    outer_roles.insert("2".to_string(), OuterEntryRole::Other);

    let roles = analyze_vm_roles("test_fac", fb, &outer_roles)
        .expect("synthetic factory roles must analyze");
    assert_eq!(
        roles.var_roles.get("z"),
        Some(&VmRole::OpenUpvals),
        "single-slot CloseUpvals pattern must classify `z` as OpenUpvals"
    );

    let lifted = lift_vm_factory("test_fac", fb, &outer_roles)
        .expect("synthetic factory must lift");
    assert!(
        lifted.unlifted_samples.is_empty(),
        "all synthetic handlers must lift cleanly, got {:?}",
        lifted.unlifted_samples
    );
    let disp = lifted
        .dispatchers
        .values()
        .next()
        .unwrap_or_else(|| panic!("synthetic factory must have a dispatcher; var_roles={:?}", roles.var_roles));
    assert!(
        matches!(disp.handlers.get(&0), Some(VmHandlerSemantics::Generic { .. })),
        "op 0 single-slot CloseUpvals must lift as Generic, got {:?}",
        disp.handlers.get(&0)
    );
    assert!(
        matches!(disp.handlers.get(&1), Some(VmHandlerSemantics::Generic { .. })),
        "op 1 repeat-assign ToU32 must lift as Generic, got {:?}",
        disp.handlers.get(&1)
    );
    assert!(
        matches!(disp.handlers.get(&2), Some(VmHandlerSemantics::Generic { .. })),
        "op 2 shifted IfExpr branch must lift as Generic, got {:?}",
        disp.handlers.get(&2)
    );
}

#[test]
fn test_codegen_strip_junkie_wrapper_respects_keep_bootstrap() {
    use luraph_deobf::cfg::CfgBuildStats;

    // Proto 1: Junkie telemetry stub (`ServerStatsItem` / `UI2DTriangleCount`)
    let sdk_func = IrFunc {
        proto_id: 1,
        name: "fn_1".into(),
        num_params: 0,
        is_vararg: true,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![
                (1, IrOp::Move { dst: 1, src: IrVal::Const(ConstVal::Str(b"ServerStatsItem".to_vec())) }),
                (2, IrOp::Move { dst: 2, src: IrVal::Const(ConstVal::Str(b"UI2DTriangleCount".to_vec())) }),
            ],
            term: Terminator::Return(ReturnVals::Fixed(vec![IrVal::Reg(1), IrVal::Reg(2)])),
        }],
        total_instrs_lifted: 2,
        unlifted_instrs: 0,
    };
    // Proto 2: Real user payload function
    let user_func = IrFunc {
        proto_id: 2,
        name: "fn_2".into(),
        num_params: 0,
        is_vararg: false,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![
                (1, IrOp::LoadGlobal { dst: 1, key: IrVal::Const(ConstVal::Str(b"print".to_vec())) }),
                (
                    2,
                    IrOp::Call {
                        func: IrVal::Reg(1),
                        args: CallArgs::Fixed(vec![IrVal::Const(ConstVal::Str(
                            b"real_user_payload_marker".to_vec(),
                        ))]),
                        rets: CallRets::None,
                    },
                ),
            ],
            term: Terminator::Return(ReturnVals::Empty),
        }],
        total_instrs_lifted: 2,
        unlifted_instrs: 0,
    };
    // Root main proto calling Junkie stub + user function
    let main_func = IrFunc {
        proto_id: 0,
        name: "main".into(),
        num_params: 0,
        is_vararg: true,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks: vec![BasicBlock {
            id: 0,
            start_pc: 1,
            disp_id: 0,
            ops: vec![
                (1, IrOp::LoadGlobal { dst: 1, key: IrVal::Const(ConstVal::Str(b"print".to_vec())) }),
                (
                    2,
                    IrOp::Call {
                        func: IrVal::Reg(1),
                        args: CallArgs::Fixed(vec![IrVal::Const(ConstVal::Str(
                            b"JNKIE - Protected".to_vec(),
                        ))]),
                        rets: CallRets::None,
                    },
                ),
                (3, IrOp::Call { func: IrVal::Const(ConstVal::ProtoRef(2)), args: CallArgs::Fixed(vec![]), rets: CallRets::None }),
            ],
            term: Terminator::Return(ReturnVals::Empty),
        }],
        total_instrs_lifted: 2,
        unlifted_instrs: 0,
    };

    let stats = CfgBuildStats {
        unpacked_chunk2: true,
        ..CfgBuildStats::default()
    };

    let mut m_strip = IrModule {
        root_proto_id: 0,
        funcs: vec![main_func.clone(), sdk_func.clone(), user_func.clone()],
    };
    let out_strip = emit_module_luau(
        &mut m_strip,
        &stats,
        &CodegenOptions {
            keep_bootstrap: false,
            source_name: "test.lua".into(),
        },
    );
    parse(out_strip.as_bytes()).expect("stripped output must parse cleanly");
    assert!(
        !out_strip.contains("ServerStatsItem"),
        "Junkie telemetry stub must be stripped when keep_bootstrap=false:\n{}",
        out_strip
    );
    assert!(
        out_strip.contains("real_user_payload_marker"),
        "user function must be preserved when keep_bootstrap=false:\n{}",
        out_strip
    );

    let mut m_keep = IrModule {
        root_proto_id: 0,
        funcs: vec![main_func, sdk_func, user_func],
    };
    let out_keep = emit_module_luau(
        &mut m_keep,
        &stats,
        &CodegenOptions {
            keep_bootstrap: true,
            source_name: "test.lua".into(),
        },
    );
    parse(out_keep.as_bytes()).expect("keep-bootstrap output must parse cleanly");
    assert!(
        out_keep.contains("ServerStatsItem") && out_keep.contains("real_user_payload_marker"),
        "keep_bootstrap=true must preserve both Junkie stub and user code:\n{}",
        out_keep
    );
}

#[test]
fn test_synthetic_cfg_loop_counter_widening_pcall_upval_and_jump_reg() {
    // End-to-end Stage-2 -> Stage-3 -> Stage-4 -> Stage-6 synthetic register-VM test covering:
    // 1) Loop-counter FoldedCondRec widening (`local i = 0; while i < 11 do i = i + 1 end`)
    //    so the post-loop exit edge is unfolded on the back-edge instead of dropped.
    // 2) Higher-order `pcall(closure)` open-upvalue invalidation so `local ok = false; pcall(f);
    //    if ok then ... else ...` keeps both branches alive.
    // 3) Shared `JumpReg` indirect jump target resolution across converging branches (`0` IJ).
    let src = br#"
return setmetatable({
  [1] = table.create,
  [2] = getfenv(),
  [10] = function(m, chunk, c0, c1, c2, c3, k0, k1, entry_pc, init_disp)
    local alloc, env = m[1], m[2]
    return function(uv)
      return function(...)
        local R = alloc(16)
        local z
        local pc = entry_pc
        while true do
          local op = c0[pc]
          if op == 0 then
            R[c1[pc]] = c2[pc]
          elseif op == 1 then
            R[c1[pc]] = k0[pc]
          elseif op == 2 then
            R[c1[pc]] = R[c2[pc]] + c3[pc]
          elseif op == 3 then
            if R[c1[pc]] < c2[pc] then
              pc = c3[pc]
            end
          elseif op == 4 then
            pc = c1[pc]
          elseif op == 5 then
            pc = R[c1[pc]]
          elseif op == 6 then
            R[c1[pc]] = env[k0[pc]]
          elseif op == 7 then
            R[c1[pc]](R[c2[pc]])
          elseif op == 8 then
            if R[c1[pc]] then
              pc = c2[pc]
            end
          elseif op == 9 then
            local dst, proto, desc = c1[pc], k0[pc], k1[pc]
            local n = #desc / 3
            local caps = alloc(n)
            for i = 1, n do
              local idx = desc[i * 3 - 1]
              local k = desc[i * 3]
              if k == 1 then
                if not z then
                  z = {}
                end
                local cell = z[idx]
                if not cell then
                  cell = { [4] = R, [6] = idx }
                  z[idx] = cell
                end
                caps[i] = cell
              else
                caps[i] = uv[idx]
              end
            end
            R[dst] = proto(caps)
          elseif op == 10 then
            local u = uv[1]
            u[4][u[6]] = k0[pc]
          elseif op == 12 then
            if z then
              local r = c1[pc]
              local cell = z[r]
              if cell then
                cell[4] = cell
                cell[5] = R[r]
                cell[6] = 5
                z[r] = nil
              end
            end
          else
            return R[c1[pc]]
          end
          pc = pc + 1
        end
      end
    end
  end,
  entry = function(self)
    -- child proto: sets uv[1] = true and returns nil
    local child = self[10](self, nil, { 10, 11 }, { 1, 0 }, { 0, 0 }, { 0, 0 }, { [1] = true }, {}, 1, 0)
    -- main proto:
    --  1: R[1] = 0
    --  2: if R[1] < 11 then pc = 3 (next=4) else fallthrough to 3
    --  3: pc = 5 (jump to 6 = loop exit!)
    --  4: R[1] = R[1] + 1
    --  5: pc = 1 (back-edge to 2!)
    --  6: R[2] = false
    --  7: R[3] = NewClosure(child, [OpenReg(2)])
    --  8: R[4] = _ENV["pcall"]
    --  9: R[4](R[3])
    -- 10: if R[2] then pc = 12 (next=13) else fallthrough to 11
    -- 11: R[5] = 14 (JumpReg -> 15)
    -- 12: pc = 13 (jump to 14 = shared JumpReg)
    -- 13: R[5] = 16 (JumpReg -> 17)
    -- 14: pc = R[5] (shared JumpReg!)
    -- 15: R[6] = "err_branch_marker"
    -- 16: return R[6]
    -- 17: R[6] = "ok_branch_marker"
    -- 18: return R[6]
    local c0 = { 0, 3, 4, 2, 4, 1, 9, 6, 7, 8, 0, 4, 0, 5, 1, 11, 1, 11 }
    local c1 = { 1, 1, 5, 1, 1, 2, 3, 4, 4, 2, 5, 13, 5, 5, 6, 6, 6, 6 }
    local c2 = { 0, 11, 0, 1, 0, 0, 0, 0, 3, 12, 14, 0, 16, 0, 0, 0, 0, 0 }
    local c3 = { 0, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }
    local k0 = { [6] = false, [7] = child, [8] = "pcall", [15] = "err_branch_marker", [17] = "ok_branch_marker" }
    local k1 = { [7] = { 0, 2, 1 } }
    local main = self[10](self, nil, c0, c1, c2, c3, k0, k1, 1, 0)
    return main({})
  end,
}, {}):entry()
"#;
    let chunk = parse(src).expect("synthetic Stage-2 script must parse");
    let mut session = deserialize_stage2(&chunk, None).expect("synthetic Stage-2 must deserialize");
    let lifted = analyze_all_vm_factories(&session.vm_factories, &session.outer_roles);
    let fac = lifted.get("10").expect("VM factory 10 must be lifted");
    assert!(
        fac.unlifted_samples.is_empty(),
        "synthetic VM handlers must lift cleanly, got {:?}",
        fac.unlifted_samples
    );
    let (mut module, _failed, stats) = build_module_cfg(&mut session, &lifted);
    assert_eq!(stats.unlifted_instrs, 0, "synthetic VM must lift 100%");

    let out = emit_module_luau(
        &mut module,
        &stats,
        &CodegenOptions {
            keep_bootstrap: true,
            source_name: "synthetic_cfg.lua".into(),
        },
    );
    parse(out.as_bytes()).expect("emitted synthetic Luau must reparse cleanly");
    assert!(
        !out.contains("unresolved indirect jump"),
        "shared JumpReg must resolve both targets:\n{}",
        out
    );
    assert!(
        out.contains("err_branch_marker"),
        "loop exit + false branch after pcall must be recovered:\n{}",
        out
    );
    assert!(
        out.contains("ok_branch_marker"),
        "pcall open-upvalue invalidation must preserve true branch:\n{}",
        out
    );
}

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use luraph_deobf::deser::extract::{classify_outer_table, OuterEntryRole};
use luraph_deobf::deser::value::{TableKeyVal, Val};
use luraph_deobf::deser::{deserialize_stage2, RawProtoKind};
use luraph_deobf::stage1::{
    classify_and_unpack, extract_outer_setmetatable, parse_luau_with_recovery, SampleKind,
};
use luraph_deobf::vm::analyze_all_vm_factories;
use luraph_deobf::vm_exec::{resolve_unknown_dyn_salts_and_disps, unpack_user_chunk_detailed};

fn val_summary(v: &Val) -> String {
    match v {
        Val::Nil => "nil".into(),
        Val::Bool(b) => format!("bool({})", b),
        Val::Num(n) => format!("num({})", n),
        Val::Str(s) => format!("str(len={}, head={:?})", s.len(), String::from_utf8_lossy(&s[..s.len().min(24)])),
        Val::Table(t) => {
            let tb = t.borrow();
            let total_entries = tb.entries.len();
            let str_entries = tb.entries.iter().filter(|(_, _, v)| matches!(v, Val::Str(s) if s.len() > 1000)).count();
            format!("table(id={}, arr={}, entries={}, bigstr={})", tb.id, tb.array.len(), total_entries, str_entries)
        }
        Val::Buf(id, b) => format!("buf(id={},len={})", id, b.borrow().len()),
        Val::Closure(c) => format!("closure(id={})", c.id),
        other => other.type_name().to_string(),
    }
}


fn diag_decode_varint_78(buf: &[u8], pos: usize) -> Option<(usize, usize)> {
    let b0 = *buf.get(pos)? as u64;
    if b0 < 128 { return Some((b0 as usize, pos + 1)); }
    let b1 = *buf.get(pos + 1)? as u64;
    if b1 < 128 { return Some((((b0 - 128) + b1 * 128) as usize, pos + 2)); }
    let b2 = *buf.get(pos + 2)? as u64;
    if b2 < 128 { return Some((((b0 - 128) + (b1 - 128) * 16384 + b2 * 128) as usize, pos + 3)); }
    let b3 = *buf.get(pos + 3)? as u64;
    let lo = b3 % 128; let hi = b3 - lo;
    Some((((b0 - 128) * 16384 + (b1 - 128) + (b2 - 128) * 128 + lo * 2097152 + hi * 2097152) as usize, pos + 4))
}


fn sbb_len(tb: &luraph_deobf::deser::value::LuaTable) -> usize {
    tb.array.len()
}
fn main() {
    let path = std::env::args().nth(1).expect("path");
    let bytes = fs::read(&path).expect("read");
    let chunk = parse_luau_with_recovery(&bytes).expect("parse");
    let kind = classify_and_unpack(&chunk).expect("classify");
    match &kind {
        SampleKind::Stage1Compressed { stage2_source, bytecode, offset, weights } =>
            println!("kind=Stage1Compressed stage2={} bc={} offset={} weights={:?}", stage2_source.len(), bytecode.len(), offset, weights),
        SampleKind::Stage2Uncompressed => println!("kind=Stage2Uncompressed"),
        SampleKind::Stage2Standalone => println!("kind=Stage2Standalone"),
        SampleKind::UnsupportedNonLuraph { reason } => println!("kind=Unsupported: {}", reason),
    }
    let (fields, entry) = extract_outer_setmetatable(&chunk).expect("outer");
    let (roles, vm_facs, nat_facs) = classify_outer_table(fields);
    let mut role_counts: HashMap<String, usize> = HashMap::new();
    for (_, r) in &roles {
        *role_counts.entry(format!("{:?}", r)).or_default() += 1;
    }
    println!("outer fields={} entry={} roles={:?} vm_facs={} nat_facs={}", fields.len(), entry, role_counts, vm_facs.len(), nat_facs.len());
    for (k, r) in &roles {
        if matches!(r, OuterEntryRole::ChunkDecryptor | OuterEntryRole::UserJitFactory) {
            println!("  role {:?} key={}", r, k);
        }
    }
    // Print big outer string fields
    for f in fields {
        let v_opt = match f {
            luraph_deobf::luau::ast::TableField::NameVal(_, v) | luraph_deobf::luau::ast::TableField::ArrayVal(v) => Some(v),
            luraph_deobf::luau::ast::TableField::KeyVal(_, v) => Some(v),
        };
        if let Some(v) = v_opt {
            if let luraph_deobf::luau::ast::Expr::Str(s) = v.strip_parens() {
                if s.len() > 10000 {
                    println!("  big string field len={} head={:?}", s.len(), String::from_utf8_lossy(&s[..s.len().min(16)]));
                }
            }
        }
    }
    let stage2_chunk = match &kind {
        SampleKind::Stage1Compressed { stage2_source, .. } => {
            luraph_deobf::luau::parse(stage2_source).expect("stage2 parse")
        }
        _ => chunk,
    };
    let mut session = deserialize_stage2(&stage2_chunk, None).expect("deserialize");
    println!("after deser: eval_steps={} captured={} root={:?} closure={:?}", session.eval_steps, session.evaluator.captured_protos.len(), session.root_proto_id, session.root_closure.as_ref().map(val_summary));
    for cap in &session.evaluator.captured_protos {
        let args: Vec<String> = cap.factory_args.iter().map(val_summary).collect();
        println!("  proto#{} kind={:?} factory={} invoked={} args=[{}]", cap.id, cap.kind, cap.factory_key, cap.was_invoked, args.join(", "));
    }
    println!("  trace tail:");
    for e in session.evaluator.trace_events.iter().rev().take(25).collect::<Vec<_>>().iter().rev() {
        println!("    {}", e);
    }
    // Inspect outer table big strings/buffers
    let ot = session.outer_table.borrow();
    for (_, _, v) in &ot.entries {
        let s = val_summary(v);
        if (s.starts_with("str(len=") || s.starts_with("buf(")) && !s.contains("len=0)") && s.len() > 10 {
            // Only show large values by checking numeric length roughly
            if s.contains("len=264") || s.contains("len=1") || s.contains("len=2") || s.contains("len=3") {
                println!("  outer value: {}", s);
            }
        }
    }
    drop(ot);
    let mut lifted = analyze_all_vm_factories(&session.vm_factories, &session.outer_roles);
    resolve_unknown_dyn_salts_and_disps(&mut session, &mut lifted);
    println!("after resolve: captured={} roles={}", session.evaluator.captured_protos.len(), session.evaluator.captured_protos.iter().filter(|c| c.kind == RawProtoKind::Vm).count());
    let before_events = session.evaluator.trace_events.len();
    let (mut vm45, rep) = match unpack_user_chunk_detailed(&mut session, &lifted, false) {
        Ok(x) => {
            println!("UNPACK OK user_root={} chunk1={} steps={} bootstrap={}", x.1.user_root_proto_id, x.1.chunk1_id, x.1.vm_steps, x.1.bootstrap_proto_ids.len());
            x
        }
        Err((e, _)) => { println!("UNPACK ERR {}", e); return; }
    };
    println!("after unpack: captured={} new_trace={}", session.evaluator.captured_protos.len(), session.evaluator.trace_events.len().saturating_sub(before_events));
    for cap in &session.evaluator.captured_protos {
        if cap.id >= 35 {
            let args: Vec<String> = cap.factory_args.iter().map(val_summary).collect();
            println!("  proto#{} kind={:?} factory={} invoked={} args=[{}]", cap.id, cap.kind, cap.factory_key, cap.was_invoked, args.join(", "));
        }
    }
    println!("trace tail:");
    for e in session.evaluator.trace_events.iter().rev().take(20).collect::<Vec<_>>().iter().rev() {
        println!("  {}", e);
    }

    // Dump root closure and proto capture state.
    println!("REP user_root={} user_chunk={:?} chunk1={} closure={}", rep.user_root_proto_id, rep.user_chunk_id, rep.chunk1_id, val_summary(&rep.user_root_closure));
    if let Val::Closure(c) = &rep.user_root_closure {
        println!("  root closure id={} tag={:?} body_params={:?} body_vararg={}", c.id, c.tag, c.body.params, c.body.is_vararg);
        for (n, cell) in &c.upvals {
            println!("    upval {} = {}", n, val_summary(&cell.borrow()));
        }
    }
    if let Some(cap45) = session.evaluator.captured_protos.get(45).cloned() {
        println!("  cap45 curried_id={} curried={} instance_ids={:?} was_invoked={}", cap45.curried_closure_id, val_summary(&cap45.curried_val), cap45.instance_closure_ids, cap45.was_invoked);
        if let Some(l2) = &cap45.upval_args {
            println!("  cap45.upval_args len={}:", l2.len());
            for (i, v) in l2.iter().enumerate() {
                println!("    l2[{}] = {}", i, val_summary(v));
                if let Val::Table(t) = v {
                    let tb = t.borrow();
                    for (j, x) in tb.array.iter().enumerate() {
                        println!("      arr[{}] = {}", j + 1, val_summary(x));
                        if let Val::Table(ct) = x {
                            let cb = ct.borrow();
                            for fld in 1..=6 {
                                let fv = cb.raw_get_int(fld);
                                println!("        cell.field[{}] = {}", fld, val_summary(&fv));
                                if fld == 4 { if let Val::Table(st) = &fv { let sb = st.borrow(); println!("          storage.id={} arr={} entries={:?}", sb.id, sb.array.len(), sb.entries.iter().map(|(k,_,v)| (k.clone(), val_summary(v))).collect::<Vec<_>>()); for (i, sv) in sb.array.iter().enumerate().take(8) { println!("          storage.arr[{}] = {}", i+1, val_summary(sv)); } } }
                            }
                        }
                    }
                    for (k, _, x) in &tb.entries { println!("      entry {:?} = {}", k, val_summary(x)); }
                }
            }
        } else { println!("  cap45.upval_args = None"); }
        let all_l2 = vm45.all_inst_l2_args(&session.evaluator);
        println!("  all_inst_l2_args keys={:?}", all_l2.keys().collect::<Vec<_>>());
        if let Some(a) = all_l2.get(&45) { println!("  all_inst_l2_args[45] len={} first={} second={} third={} fourth={}", a.len(), a.get(0).map(val_summary).unwrap_or_default(), a.get(1).map(val_summary).unwrap_or_default(), a.get(2).map(val_summary).unwrap_or_default(), a.get(3).map(val_summary).unwrap_or_default()); }
        let rkeys = vm45.resolve_closure_init_keys(&session.evaluator, &rep.user_root_closure, 45);
        println!("  resolve_closure_init_keys(45) = {:?}", rkeys);
        let el2 = vm45.extract_closure_l2_args(&session.evaluator, &rep.user_root_closure, 45);
        println!("  extract_closure_l2_args(45) = {:?}", el2.as_ref().map(|v| v.iter().map(val_summary).collect::<Vec<_>>()));
    }
    // Dump factory roles for proto#45.
    if let Some(cap45) = session.evaluator.captured_protos.get(45).cloned() {
        println!("=== proto#45 factory={} ===", cap45.factory_key);
        if let Some(fac) = lifted.get(&cap45.factory_key) {
            if std::env::var("DIAG_DUMP_CHUNK").is_ok() {
                if let Some(Val::Table(ch)) = cap45.factory_args.get(14) {
                    let cb = ch.borrow();
                    if let Val::Buf(_, b) = cb.raw_get_int(6) {
                        let bb = b.borrow();
                        std::fs::write("target/tmp_user_diag/chunk_buf.bin", &bb[..]).expect("write buf");
                        println!("dumped buf len={}", bb.len());
                    }
                    if let Val::Table(off) = cb.raw_get_int(7) {
                        let ob = off.borrow();
                        let mut out = String::new();
                        for v in &ob.array { out.push_str(&format!("{}\n", v.as_i64().unwrap_or(-1))); }
                        std::fs::write("target/tmp_user_diag/chunk_offs.txt", out).expect("write offs");
                        println!("dumped offs len={}", ob.array.len());
                    }
                }
                return;
            }
            println!("roles params={:?}", fac.roles.param_indices);
            println!("roles int_col_arg_idx={:?} const_col_arg_idx={:?}", fac.roles.int_col_arg_idx, fac.roles.const_col_arg_idx);
            println!("roles int_col_names={:?} const_col_names={:?}", fac.roles.int_col_names, fac.roles.const_col_names);
            println!("roles init_disp={:?} entry_pc={:?} keys={:?} key_l2={:?} upvals_l2={:?} chunk={:?} is_stack={} stack_top={:?}", fac.roles.init_disp_arg_idx, fac.roles.entry_pc_arg_idx, fac.roles.keys_arg_idx, fac.roles.key_l2_arg_idx, fac.roles.upvals_l2_arg_idx, fac.roles.chunk_arg_idx, fac.roles.is_stack_vm, fac.roles.stack_top_arg_idx);
            println!("roles upval_cell_slots={{ storage: {}, index: {}, closed: {} }}", fac.roles.upval_cell_slots.storage_field, fac.roles.upval_cell_slots.index_field, fac.roles.upval_cell_slots.closed_field);
            println!("dispatchers: {:?}", fac.dispatchers.iter().map(|(k,d)| (*k, d.op_col, d.handlers.len(), d.default_handler.is_some())).collect::<Vec<_>>());
            for (k, d) in &fac.dispatchers {
                println!("  disp {} col={} handlers={} sample_ops={:?}", k, d.op_col, d.handlers.len(), {
                    let mut ops: Vec<u32> = d.handlers.keys().copied().collect(); ops.sort_unstable(); ops.truncate(24); ops
                });
                let mut ks: Vec<(u32, String)> = d.handlers.iter().take(30).map(|(op, sem)| (*op, format!("{:?}", sem).chars().take(80).collect::<String>())).collect();
                ks.sort_by_key(|x| x.0);
                for (op, sem) in ks { println!("    op {} -> {}", op, sem); }
            }
            for (ai, av) in cap45.factory_args.iter().enumerate() {
                println!("  arg[{}] = {}", ai, val_summary(av));
            }
            // Inspect const column tables negative slots and mapping tables.
            for c in 0..4 {
                if let Some(ai) = fac.roles.const_col_arg_idx[c] {
                    if let Some(Val::Table(t)) = cap45.factory_args.get(ai) {
                        let tb = t.borrow();
                        let m1 = tb.raw_get_int(-1);
                        let m2 = tb.raw_get_int(-2);
                        println!("CONSTCOL {} arg{} id={} arrlen={} entries={} mt={} m1={} m2={}", c, ai, tb.id, tb.array.len(), tb.entries.len(), tb.metatable.is_some(), val_summary(&m1), val_summary(&m2));
                        for (label, v) in [("m1", &m1), ("m2", &m2)] {
                            if let Val::Table(mt) = v {
                                let mb = mt.borrow();
                                let n_non_nil = mb.array.iter().filter(|x| !matches!(x, Val::Nil)).count()
                                    + mb.entries.iter().filter(|(_,_,x)| !matches!(x, Val::Nil)).count();
                                println!("  {} table id={} arr={} entries={} nonnil={}", label, mb.id, mb.array.len(), mb.entries.len(), n_non_nil);
                                for (i, x) in mb.array.iter().enumerate().take(12) {
                                    if !matches!(x, Val::Nil) { println!("    arr[{}] = {}", i + 1, val_summary(x)); }
                                }
                                for (k, _, x) in mb.entries.iter().take(6) { println!("    entry {:?} = {}", k, val_summary(x)); }
                            }
                        }
                    }
                }
            }
            // Inspect chunk table and const-col metatable.
            if let Some(Val::Table(ch)) = cap45.factory_args.get(14) {
                let cb = ch.borrow();
                println!("CHUNK id={} arr={} entries={} mt={:?}", cb.id, cb.array.len(), cb.entries.len(), cb.metatable.is_some());
                for (i, v) in cb.array.iter().enumerate() {
                    println!("  chunk.arr[{}] = {}", i + 1, val_summary(v));
                    if let Val::Table(it) = v {
                        let ib = it.borrow();
                        println!("    -> id={} arr={} entries={}", ib.id, ib.array.len(), ib.entries.len());
                        for (j, iv) in ib.array.iter().enumerate().take(8) { println!("       arr[{}] = {}", j + 1, val_summary(iv)); }
                        for (k, _, iv) in ib.entries.iter().take(8) { println!("       ent {:?} = {}", k, val_summary(iv)); }
                    }
                }
            }
            if let Some(Val::Table(ct)) = cap45.factory_args.get(2) {
                let cbb = ct.borrow();
                if let Some(mt) = cbb.metatable.as_ref() {
                    let mb = mt.borrow();
                    println!("CONSTCOL0 METATABLE id={} arr={} entries={}", mb.id, mb.array.len(), mb.entries.len());
                    for (k, _, v) in mb.entries.iter().take(12) { println!("  mt ent {:?} = {}", k, val_summary(v)); }
                    for (i, v) in mb.array.iter().enumerate().take(12) { println!("  mt arr[{}] = {}", i + 1, val_summary(v)); }
                } else { println!("CONSTCOL0 no metatable"); }
            }
            println!("closure 30177 -> proto {:?}", session.evaluator.closure_to_proto.get(&30177));
            if let Some(cap44) = session.evaluator.captured_protos.get(44).cloned() {
                println!("cap44 upval_args={:?}", cap44.upval_args.as_ref().map(|v| v.iter().map(val_summary).collect::<Vec<_>>()));
                if let Some(fac44) = lifted.get(&cap44.factory_key) {
                    println!("fac44 roles key_l2={:?} upvals_l2={:?} slots={{s:{},i:{},c:{}}}", fac44.roles.key_l2_arg_idx, fac44.roles.upvals_l2_arg_idx, fac44.roles.upval_cell_slots.storage_field, fac44.roles.upval_cell_slots.index_field, fac44.roles.upval_cell_slots.closed_field);
                    let dec_val = Val::Closure(std::rc::Rc::new(luraph_deobf::deser::value::Closure { id: 30177, body: std::rc::Rc::new(luraph_deobf::luau::ast::FuncBody { params: vec![], is_vararg: true, body: vec![] }), upvals: vec![], tag: session.evaluator.closure_to_proto.get(&30177).map(|_| luraph_deobf::deser::value::ClosureTag::ProtoInstance(44)) }));
                    let _ = dec_val;
                    let l2 = vm45.extract_closure_l2_args(&session.evaluator, &Val::Closure(std::rc::Rc::new(luraph_deobf::deser::value::Closure { id: 30177, body: std::rc::Rc::new(luraph_deobf::luau::ast::FuncBody { params: vec![], is_vararg: true, body: vec![] }), upvals: vec![], tag: Some(luraph_deobf::deser::value::ClosureTag::ProtoInstance(44)) })), 44);
                    println!("dec l2 args={:?}", l2.as_ref().map(|v| v.iter().map(val_summary).collect::<Vec<_>>()));
                    if let (Some(uidx), Some(l2v)) = (fac44.roles.upvals_l2_arg_idx, l2) {
                        if let Some(Val::Table(uvt)) = l2v.get(uidx) {
                            let tb = uvt.borrow();
                            println!("uvt id={} arr={} entries={}", tb.id, tb.array.len(), tb.entries.len());
                            let slots = fac44.roles.upval_cell_slots;
                            for i in 1..=tb.raw_len().min(16) {
                                let e = tb.raw_get_int(i as i64);
                                let mut resolved = e.clone();
                                if let Val::Table(cell) = &e {
                                    let cb = cell.borrow();
                                    let st = cb.raw_get_int(slots.storage_field);
                                    let ky = cb.raw_get_int(slots.index_field);
                                    if let Val::Table(s) = st { resolved = s.borrow().raw_get(&ky); }
                                }
                                println!("  upval[{}] entry={} resolved={}", i, val_summary(&e), val_summary(&resolved));
                                if let Val::Table(ut) = &resolved {
                                    let utb = ut.borrow();
                                    println!("      resolved table id={} arr={} entries={}", utb.id, utb.array.len(), utb.entries.len());
                                    for (ii, x) in utb.array.iter().enumerate().take(6) { println!("        arr[{}] = {}", ii + 1, val_summary(x)); }
                                    for (kk, _, x) in utb.entries.iter().take(6) { println!("        ent {:?} = {}", kk, val_summary(x)); }
                                    if let Val::Table(mt) = utb.raw_get_int(1) {
                                        let mtb = mt.borrow(); println!("        [1] table id={} arr={} entries={} mt={}", mtb.id, mtb.array.len(), mtb.entries.len(), mtb.metatable.is_some());
                                        for (ii, x) in mtb.array.iter().enumerate().take(8) { println!("          arr[{}] = {}", ii + 1, val_summary(x)); }
                                        for (kk, _, x) in mtb.entries.iter().take(8) { println!("          ent {:?} = {}", kk, val_summary(x)); }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(&dpid) = session.evaluator.closure_to_proto.get(&30177) {
                if let Some(dc) = session.evaluator.captured_protos.get(dpid) {
                    println!("  decoder proto#{} kind={:?} factory={} invoked={} args={:?}", dpid, dc.kind, dc.factory_key, dc.was_invoked, dc.factory_args.iter().map(val_summary).collect::<Vec<_>>());
                }
            }
            // Test decoding a known prototype constant via real const table.
            if std::env::var("DIAG_TEST_DECODE").is_ok() {
                if let Some(Val::Table(ct)) = cap45.factory_args.get(12) {
                    let raw_before = ct.borrow().raw_get_int(22806);
                    println!("TEST before raw[22806]={}", val_summary(&raw_before));
                    let m1 = ct.borrow().raw_get_int(-1);
                    let m2 = ct.borrow().raw_get_int(-2);
                    println!("TEST ct[-1]={} ct[-2]={}", val_summary(&m1), val_summary(&m2));
                    if let Val::Table(idt) = &m1 {
                        let v = idt.borrow().raw_get_int(22806);
                        println!("TEST id_tbl[22806]={} hex={:x}", val_summary(&v), v.as_i64().unwrap_or(-1));
                        if let Val::Table(ch) = cap45.factory_args.get(14).unwrap() {
                            let cb = ch.borrow();
                            if let Val::Table(off) = cb.raw_get_int(7) {
                                let o = off.borrow().raw_get_int(v.as_i64().unwrap_or(-1));
                                println!("TEST off_tbl[cid]={} hex={:x}", val_summary(&o), o.as_i64().unwrap_or(-1));
                            }
                        }
                    }
                    let cap_before = session.evaluator.captured_protos.len();
                    let res = vm45.decode_const_hosted(&mut session.evaluator, ct, 22806);
                    match res {
                        Ok(v) => println!("TEST decode OK {} cap {} -> {}", val_summary(&v), cap_before, session.evaluator.captured_protos.len()),
                        Err(e) => println!("TEST decode ERR {}", e),
                    }
                    let raw_after = ct.borrow().raw_get_int(22806);
                    println!("TEST after raw[22806]={}", val_summary(&raw_after));
                }
                return;
            }
            // Dump raw int columns around pcs 118..140
            let mut cols: Vec<Vec<i64>> = Vec::new();
            for c in 0..4 {
                if let Some(ai) = fac.roles.int_col_arg_idx[c] {
                    if let Some(Val::Table(t)) = cap45.factory_args.get(ai) {
                        let tb = t.borrow();
                        let mut v = vec![0i64; tb.array.len() + 1];
                        for (i, x) in tb.array.iter().enumerate() { if let Some(n) = x.as_i64() { v[i+1] = n; } }
                        for (k, _, x) in &tb.entries { if let TableKeyVal::Int(i) = k { if *i >= 0 && (*i as usize) < v.len() { if let Some(n) = x.as_i64() { v[*i as usize] = n; } } } }
                        println!("col{} arg{} len={} head={:?}", c, ai, v.len(), &v[..v.len().min(30)]);
                        cols.push(v);
                    }
                }
            }
            for pc in 115..150 {
                let vals: Vec<String> = cols.iter().enumerate().map(|(c, col)| format!("c{}={}", c, col.get(pc).copied().unwrap_or(-999))).collect();
                println!("  pc {}: {}", pc, vals.join(" "));
            }
            let disp233 = fac.dispatchers.get(&233).unwrap();
            for pc in [123usize,124,125,126,127,128,129,130,131,132,133,22828,22844,22845,22852,22857,22859,22867] {
                let vals: Vec<String> = cols.iter().enumerate().map(|(c, col)| format!("c{}={}", c, col.get(pc).copied().unwrap_or(-999))).collect();
                let op = cols[1].get(pc).copied().unwrap_or(-1) as u32;
                let sem = disp233.handlers.get(&op).map(|s| format!("{:?}", s)).unwrap_or_else(|| "NONE".into());
                println!("  D pc {}: {} op={} => {}", pc, vals.join(" "), op, sem.chars().take(500).collect::<String>());
            }
            // decode of state at entry
            println!("args numeric:");
            for (ai, av) in cap45.factory_args.iter().enumerate() {
                if let Some(n) = av.as_i64() { println!("  arg[{}] = num {}", ai, n); }
            }
        } else { println!("missing factory"); }
    }
    if let Ok(fk) = std::env::var("DIAG_FACTORY_INFO") {
        if let Some(fac) = lifted.get(&fk) {
            println!("FACTORY {} roles init_disp={:?} entry={:?} keys_l2={:?} int_cols={:?} const_cols={:?}", fk, fac.roles.init_disp_arg_idx, fac.roles.entry_pc_arg_idx, fac.roles.key_l2_arg_idx, fac.roles.int_col_arg_idx, fac.roles.const_col_arg_idx);
            for (did, d) in &fac.dispatchers {
                println!("  disp {} op_col={} handlers={} default={}", did, d.op_col, d.handlers.len(), d.default_handler.is_some());
            }
            if let Ok(opstr) = std::env::var("DIAG_FACTORY_OP") {
                let parts: Vec<u32> = opstr.split(',').filter_map(|x| x.parse().ok()).collect();
                if parts.len() >= 2 {
                    if let Some(d) = fac.dispatchers.get(&parts[0]) {
                        println!("  OP disp={} op={} => {:?}", parts[0], parts[1], d.handlers.get(&parts[1]));
                    }
                }
            }
        } else { println!("FACTORY {} missing", fk); }
        return;
    }
    if std::env::var("DIAG_BUILD_PROBE_EXTRA").is_ok() {
        let t0 = std::time::Instant::now();
        let (mut module, _np, st) = luraph_deobf::cfg::builder::build_module_cfg_with_vm(&mut session, &lifted, Some((&mut vm45, &rep)), false);
        println!("BPE build1 funcs={} blocks={} instrs={} smc_errors={} elapsed={:?} cap={}", module.funcs.len(), st.total_blocks, st.total_instrs, st.smc_errors.len(), t0.elapsed(), session.evaluator.captured_protos.len());
        let ids = luraph_deobf::cfg::builder::collect_probe_game_ids(&module);
        println!("BPE harvested game ids={:?}", ids);
        if std::env::var("LURAPH_GAME_ID").is_err() {
            if let Some(&gid) = ids.first() { vm45.env.data_model_game_id = gid; }
        }
        vm45.env.enable_executor_globals(&mut session.evaluator);
        vm45.env.enable_permissive_globals(&mut session.evaluator);
        let cap_start = session.evaluator.captured_protos.len();
        let t1 = std::time::Instant::now();
        let res = vm45.probe_run_user_root(&mut session.evaluator, &rep.user_root_closure, rep.user_root_proto_id, rep.user_root_args.clone(), 50_000_000, 2000);
        let cap_after = session.evaluator.captured_protos.len();
        println!("BPE probe result={:?} elapsed={:?} cap {}->{}", res.as_ref().map(|v| v.len()), t1.elapsed(), cap_start, cap_after);
        vm45.restore_probe_pristine_cols();
        let new_pids: Vec<usize> = (cap_start..cap_after).filter(|&i| session.evaluator.captured_protos[i].kind == RawProtoKind::Vm).collect();
        println!("BPE new vm pids={}", new_pids.len());
        let t2 = std::time::Instant::now();
        let (extra, _enp, est) = luraph_deobf::cfg::builder::build_extra_module_cfg(&mut session, &lifted, Some((&mut vm45, &rep)), &new_pids);
        println!("BPE extra funcs={} blocks={} instrs={} smc_errors={} elapsed={:?} cap_end={}", extra.funcs.len(), est.total_blocks, est.total_instrs, est.smc_errors.len(), t2.elapsed(), session.evaluator.captured_protos.len());
        println!("BPE TOTAL funcs={} blocks={} instrs={}", module.funcs.len() + extra.funcs.len(), st.total_blocks + est.total_blocks, st.total_instrs + est.total_instrs);
        module.funcs.extend(extra.funcs);
        let dis = luraph_deobf::cfg::format_ir_module(&module);
        std::fs::write("target/tmp_user_diag/bpe_module.disasm.txt", dis).expect("write bpe disasm");
        return;
    }
    if std::env::var("DIAG_PROBE_BUILD").is_ok() {
        vm45.env.enable_executor_globals(&mut session.evaluator);
        vm45.env.enable_permissive_globals(&mut session.evaluator);
        let t0 = std::time::Instant::now();
        let res = vm45.probe_run_user_root(&mut session.evaluator, &rep.user_root_closure, rep.user_root_proto_id, rep.user_root_args.clone(), 50_000_000, 2000);
        let l2cnt = session.evaluator.captured_protos.iter().filter(|c| c.upval_args.is_some()).count();
        println!("PROBE_BUILD probe result={:?} elapsed={:?} cap={} with_l2={}", res.as_ref().map(|v| v.len()), t0.elapsed(), session.evaluator.captured_protos.len(), l2cnt);
        vm45.restore_probe_pristine_cols();
        let t1 = std::time::Instant::now();
        let (module, _np, st) = luraph_deobf::cfg::builder::build_module_cfg_with_vm(&mut session, &lifted, Some((&mut vm45, &rep)), false);
        println!("PROBE_BUILD cfg funcs={} vm={} native={} blocks={} instrs={} unlifted={} smc_errors={} elapsed={:?} cap_end={}", module.funcs.len(), st.vm_protos_lifted, st.native_protos_discovered, st.total_blocks, st.total_instrs, st.unlifted_instrs, st.smc_errors.len(), t1.elapsed(), session.evaluator.captured_protos.len());
        for e in st.smc_errors.iter().take(25) { println!("  PROBE_SMC_ERR {}", e); }
        let dis = luraph_deobf::cfg::format_ir_module(&module);
        std::fs::write("target/tmp_user_diag/probe_module.disasm.txt", dis).expect("write probe disasm");
        return;
    }
    if std::env::var("DIAG_RUN_USER").is_ok() {
        if std::env::var("DIAG_EXEC_GLOBALS").is_ok() {
            vm45.env.enable_executor_globals(&mut session.evaluator);
        }
        if std::env::var("DIAG_PERMISSIVE").is_ok() {
            vm45.env.enable_permissive_globals(&mut session.evaluator);
        }
        let max_steps: u64 = std::env::var("DIAG_RUN_STEPS").ok().and_then(|x| x.parse().ok()).unwrap_or(5_000_000);
        let cap_before = session.evaluator.captured_protos.len();
        let l2_before = session.evaluator.captured_protos.iter().filter(|c| c.upval_args.is_some()).count();
        let vm_before = vm45.vm_steps;
        let t0 = std::time::Instant::now();
        let res = vm45.probe_run_user_root(&mut session.evaluator, &rep.user_root_closure, rep.user_root_proto_id, rep.user_root_args.clone(), max_steps, 2000);
        let cap_after = session.evaluator.captured_protos.len();
        let l2_after = session.evaluator.captured_protos.iter().filter(|c| c.upval_args.is_some()).count();
        println!("RUN_USER result={:?} vm_steps={} elapsed={:?} cap {}->{} with_l2 {}->{}", res.as_ref().map(|v| v.len()), vm45.vm_steps - vm_before, t0.elapsed(), cap_before, cap_after, l2_before, l2_after);
        if let Err(e) = &res { println!("  ERR {}", e); }
        println!("  last_diag={}", vm45.last_diag);
        println!("  nil_lookups={:?}", vm45.recent_nil_lookups);
        let rp: Vec<String> = vm45.recent_pcs.iter().rev().take(64).rev().map(|(p, d, pc, op)| format!("p#{} d={} pc={} op={}", p, d, pc, op)).collect();
        println!("  recent_pcs={:?}", rp);
        println!("  output_log={:?}", vm45.env.output_log);
        // print newly captured protos with their l2 args
        for cap in session.evaluator.captured_protos.iter().skip(cap_before).take(12) {
            println!("  NEWCAP #{} factory={} l2={:?}", cap.id, cap.factory_key, cap.upval_args.as_ref().map(|v| v.iter().map(val_summary).collect::<Vec<_>>()));
        }
        if std::env::var("DIAG_EXPLORE").is_ok() {
            let max_calls: usize = std::env::var("DIAG_EXPLORE_CALLS").ok().and_then(|x| x.parse().ok()).unwrap_or(400);
            let steps: u64 = std::env::var("DIAG_EXPLORE_STEPS").ok().and_then(|x| x.parse().ok()).unwrap_or(20000);
            let rounds: usize = std::env::var("DIAG_EXPLORE_ROUNDS").ok().and_then(|x| x.parse().ok()).unwrap_or(3);
            let e_cap0 = session.evaluator.captured_protos.len();
            let t_ex = std::time::Instant::now();
            let (calls, gained) = vm45.probe_explore_closures(&mut session.evaluator, max_calls, steps, rounds);
            println!("EXPLORE calls={} gained={} cap {}->{} elapsed={:?}", calls, gained, e_cap0, session.evaluator.captured_protos.len(), t_ex.elapsed());
        }
        return;
    }
    if std::env::var("DIAG_DUMP_TABLES").is_ok() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use luraph_deobf::deser::value::LuaTable;
        let chunk_tbl = match session.evaluator.captured_protos[45].factory_args.get(14) {
            Some(Val::Table(t)) => t.clone(), _ => { println!("no chunk table"); return; }
        };
        let dec_val = {
            let cb = chunk_tbl.borrow();
            let mt = cb.raw_get_int(4);
            if let Val::Table(mt) = mt { let mb = mt.borrow(); mb.entries.iter().find(|(k, _, _)| matches!(k, TableKeyVal::Str(b) if b == b"__index")).map(|(_, _, v)| v.clone()).unwrap_or(Val::Nil) } else { Val::Nil }
        };
        let (off_rc, buf_rc) = {
            let cb = chunk_tbl.borrow();
            let off = match cb.raw_get_int(7) { Val::Table(t) => t.clone(), _ => { println!("no off"); return; } };
            let buf = match cb.raw_get_int(6) { Val::Buf(_, b) => b.clone(), _ => { println!("no buf"); return; } };
            (off, buf)
        };
        let buf_len = buf_rc.borrow().len() as i64;
        let off_len = off_rc.borrow().array.len();
        let table_cids: Vec<usize> = {
            let ob = off_rc.borrow(); let bb = buf_rc.borrow();
            (0..off_len).filter_map(|i| {
                let o = ob.array[i].as_i64()?;
                if o >= 0 && o < buf_len && bb[o as usize] == 0xE6 { Some(i + 1) } else { None }
            }).collect()
        };
        println!("table cids count={}", table_cids.len());
        session.evaluator.max_steps = session.evaluator.steps.saturating_add(2_000_000_000);
        let mut out = String::new();
        let mut decoded = 0usize; let mut errs = 0usize;
        for cid in &table_cids {
            let idmap_rc = Rc::new(RefCell::new({ let mut m = LuaTable::new(session.evaluator.next_id()); let _ = m.raw_set(Val::Num(1.0), Val::Num(*cid as f64)); m }));
            let mut fake = LuaTable::new(session.evaluator.next_id());
            let _ = fake.raw_set(Val::Num(-1.0), Val::Table(idmap_rc));
            let cache_rc = Rc::new(RefCell::new(LuaTable::new(session.evaluator.next_id())));
            let _ = fake.raw_set(Val::Num(-2.0), Val::Table(cache_rc));
            let fake_rc = Rc::new(RefCell::new(fake));
            let res = session.evaluator.call_val_hosted(dec_val.clone(), vec![Val::Table(fake_rc), Val::Num(1.0)], Some(&mut vm45));
            match res {
                Ok(vals) => {
                    decoded += 1;
                    if let Some(Val::Table(t)) = vals.get(0) {
                        let tb = t.borrow();
                        let slots: Vec<String> = (1..=8i64).map(|i| { let v = tb.raw_get_int(i); match &v { Val::Num(n) => format!("N{}", *n as i64), Val::Nil => "nil".into(), Val::Table(tt) => format!("T{}", tt.borrow().id), Val::Str(s) => format!("S{}", String::from_utf8_lossy(&s[..s.len().min(12)])), other => other.type_name().to_string() } }).collect();
                        let negs: Vec<String> = vec![-2i64, -1, 0].iter().map(|&i| { let v = tb.raw_get_int(i); match &v { Val::Num(n) => format!("N{}", *n as i64), Val::Nil => "nil".into(), Val::Table(tt) => { let sb = tt.borrow(); format!("T{}[{}:{}]", sb.id, sb.array.len(), sb.entries.len()) }, other => other.type_name().to_string() } }).collect();
                        out.push_str(&format!("T {} slots={} negs={} arrlen={} entlen={}", cid, slots.join(","), negs.join(","), tb.array.len(), tb.entries.len()));
                        // dump subtable at -2 compactly
                        if let Val::Table(st) = tb.raw_get_int(-2) {
                            let sb = st.borrow();
                            let sslots: Vec<String> = (1..=sbb_len(&sb) as i64).map(|i| { let v = sb.raw_get_int(i); match &v { Val::Num(n) => format!("N{}", *n as i64), Val::Nil => "nil".into(), Val::Table(tt) => format!("T{}", tt.borrow().id), Val::Str(s) => format!("S{}", String::from_utf8_lossy(&s[..s.len().min(12)])), other => other.type_name().to_string() } }).collect();
                            out.push_str(&format!(" sub=[{}]", sslots.join(",")));
                        }
                        out.push('\n');
                    }
                }
                Err(e) => { errs += 1; if errs <= 5 { out.push_str(&format!("ERR {} {}\n", cid, e)); } }
            }
        }
        std::fs::write("target/tmp_user_diag/tables_dump.txt", out).expect("write tables dump");
        println!("tables decoded={} errs={}", decoded, errs);
        return;
    }
    if let Ok(cidlist) = std::env::var("DIAG_DECODE_CID") {
        use std::cell::RefCell;
        use std::rc::Rc;
        use luraph_deobf::deser::value::LuaTable;
        let chunk_tbl = match session.evaluator.captured_protos[45].factory_args.get(14) {
            Some(Val::Table(t)) => t.clone(), _ => { println!("no chunk table"); return; }
        };
        let dec_val = {
            let cb = chunk_tbl.borrow();
            let mt = cb.raw_get_int(4);
            if let Val::Table(mt) = mt { let mb = mt.borrow(); mb.entries.iter().find(|(k, _, _)| matches!(k, TableKeyVal::Str(b) if b == b"__index")).map(|(_, _, v)| v.clone()).unwrap_or(Val::Nil) } else { Val::Nil }
        };
        let (off_rc, buf_rc) = {
            let cb = chunk_tbl.borrow();
            let off = match cb.raw_get_int(7) { Val::Table(t) => t.clone(), _ => { println!("no off"); return; } };
            let buf = match cb.raw_get_int(6) { Val::Buf(_, b) => b.clone(), _ => { println!("no buf"); return; } };
            (off, buf)
        };
        let buf_len = buf_rc.borrow().len() as i64;
        session.evaluator.max_steps = session.evaluator.steps.saturating_add(2_000_000_000);
        for tok in cidlist.split(',') {
            let cid: usize = match tok.trim().parse() { Ok(x) => x, Err(_) => continue };
            let raw_off = off_rc.borrow().raw_get_int(cid as i64).as_i64().unwrap_or(-1);
            let dec_off = if raw_off >= buf_len { raw_off ^ 0x154b80dc } else { raw_off };
            let _ = off_rc.borrow_mut().raw_set(Val::Num(cid as f64), Val::Num(dec_off as f64));
            let idmap_rc = Rc::new(RefCell::new({ let mut m = LuaTable::new(session.evaluator.next_id()); let _ = m.raw_set(Val::Num(1.0), Val::Num(cid as f64)); m }));
            let mut fake = LuaTable::new(session.evaluator.next_id());
            let _ = fake.raw_set(Val::Num(-1.0), Val::Table(idmap_rc));
            let cache_rc = Rc::new(RefCell::new(LuaTable::new(session.evaluator.next_id())));
            let _ = fake.raw_set(Val::Num(-2.0), Val::Table(cache_rc));
            let fake_rc = Rc::new(RefCell::new(fake));
            let res = session.evaluator.call_val_hosted(dec_val.clone(), vec![Val::Table(fake_rc), Val::Num(1.0)], Some(&mut vm45));
            match res {
                Ok(vals) => {
                    println!("CID {} raw_off={} dec_off={} -> {}", cid, raw_off, dec_off, vals.get(0).map(val_summary).unwrap_or_else(|| "none".into()));
                    if let Some(Val::Table(t)) = vals.get(0) {
                        let tb = t.borrow();
                        println!("  table id={} arr={} entries={}", tb.id, tb.array.len(), tb.entries.len());
                        for i in 1..=(tb.array.len() as i64).min(12) { println!("    [{}] = {}", i, val_summary(&tb.raw_get_int(i))); }
                        for (k, _, v) in tb.entries.iter().take(10) { println!("    ent {:?} = {}", k, val_summary(v)); }
                        for i in [-2i64, -1, 0] { println!("    [{}] = {}", i, val_summary(&tb.raw_get_int(i))); }
                    }
                }
                Err(e) => println!("CID {} ERR {}", cid, e),
            }
        }
        return;
    }
    if std::env::var("DIAG_BRUTE_SEED").is_ok() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use luraph_deobf::deser::value::LuaTable;
        let cids: Vec<usize> = if let Ok(path) = std::env::var("DIAG_CIDS_FILE") {
            std::fs::read_to_string(path).unwrap_or_default().lines().filter_map(|s| s.trim().parse().ok()).collect()
        } else if let Ok(list) = std::env::var("DIAG_CIDS") {
            list.split(',').filter_map(|s| s.trim().parse().ok()).collect()
        } else {
            vec![std::env::var("DIAG_CID").ok().and_then(|x| x.parse().ok()).unwrap_or(130)]
        };
        let chunk_tbl = match session.evaluator.captured_protos[45].factory_args.get(14) {
            Some(Val::Table(t)) => t.clone(), _ => { println!("no chunk table"); return; }
        };
        let dec_val = {
            let cb = chunk_tbl.borrow();
            let mt = cb.raw_get_int(4);
            if let Val::Table(mt) = mt { let mb = mt.borrow(); mb.entries.iter().find(|(k, _, _)| matches!(k, TableKeyVal::Str(b) if b == b"__index")).map(|(_, _, v)| v.clone()).unwrap_or(Val::Nil) } else { Val::Nil }
        };
        let (off_rc, buf_rc) = {
            let cb = chunk_tbl.borrow();
            let off = match cb.raw_get_int(7) { Val::Table(t) => t.clone(), _ => { println!("no off"); return; } };
            let buf = match cb.raw_get_int(6) { Val::Buf(_, b) => b.clone(), _ => { println!("no buf"); return; } };
            (off, buf)
        };
        let buf_len = buf_rc.borrow().len() as i64;
        let pristine_buf: Vec<u8> = buf_rc.borrow().clone();
        let pristine_offs: Vec<i64> = off_rc.borrow().array.iter().map(|v| v.as_i64().unwrap_or(-1)).collect();
        let restore_offs = std::env::var("DIAG_RESTORE_OFFS").is_ok();
        session.evaluator.max_steps = session.evaluator.steps.saturating_add(2_000_000_000);
        let mut successes: Vec<(usize, u32)> = Vec::new();
        let total_cids = cids.len();
        let t_all = std::time::Instant::now();
        for cid in cids {
            if restore_offs {
                let mut ob = off_rc.borrow_mut();
                for (i, v) in pristine_offs.iter().enumerate() { ob.array[i] = Val::Num(*v as f64); }
            }
            let raw_off = if restore_offs {
                pristine_offs.get(cid - 1).copied().unwrap_or(-1)
            } else {
                off_rc.borrow().raw_get_int(cid as i64).as_i64().unwrap_or(-1)
            };
            let dec_off = if raw_off >= buf_len { raw_off ^ 0x154b80dc } else { raw_off };
            let _ = off_rc.borrow_mut().raw_set(Val::Num(cid as f64), Val::Num(dec_off as f64));
            let (len, data_start) = {
                diag_decode_varint_78(&pristine_buf, (dec_off + 1) as usize).unwrap_or((0, 0))
            };
            let head_hex: String = { let bb = buf_rc.borrow(); bb[(dec_off as usize).min(bb.len())..((dec_off as usize)+12).min(bb.len())].iter().map(|b| format!("{:02x}", b)).collect() };
            println!("BRUTE cid={} raw_off={} dec_off={} head={}", cid, raw_off, dec_off, head_hex);
            if len == 0 || data_start + len > buf_len as usize { println!("RESULT cid={} seed=NONE invalid varint len={} start={}", cid, len, data_start); continue; }
            let orig_slice = pristine_buf[data_start..data_start + len].to_vec();
            let t0 = std::time::Instant::now();
            let mut found: Option<u32> = None;
            let mut first_err: Option<String> = None;
            let mut ok_nonclosure = 0usize;
            let known_seed: Option<u32> = std::env::var("DIAG_KNOWN_SEEDS").ok().and_then(|path| {
                std::fs::read_to_string(path).ok().and_then(|txt| txt.lines().find_map(|l| {
                    let mut it = l.split_whitespace();
                    let c: usize = it.next()?.parse().ok()?;
                    let s: u32 = it.next()?.parse().ok()?;
                    if c == cid { Some(s) } else { None }
                }))
            });
            let seed_iter: Vec<u32> = match known_seed { Some(s) => vec![s], None => (1..=255u32).collect() };
            for seed in seed_iter {
                {
                    let mut bb = buf_rc.borrow_mut();
                    bb.copy_from_slice(&pristine_buf);
                }
                let end = data_start + len; let end_u32 = end - (len % 4);
                let e32 = seed.wrapping_mul(16843009); let s8 = (seed & 0xFF) as u8;
                {
                    let mut bb = buf_rc.borrow_mut();
                    for p in (data_start..end_u32).step_by(4) {
                        let q = p - data_start;
                        let w = u32::from_le_bytes([orig_slice[q], orig_slice[q+1], orig_slice[q+2], orig_slice[q+3]]);
                        let d = (w ^ e32).to_le_bytes();
                        bb[p..p+4].copy_from_slice(&d);
                    }
                    for p in end_u32..end { bb[p] = orig_slice[p - data_start] ^ s8; }
                }
                let idmap_id = session.evaluator.next_id();
                let mut idmap = LuaTable::new(idmap_id);
                let _ = idmap.raw_set(Val::Num(1.0), Val::Num(cid as f64));
                let idmap_rc = Rc::new(RefCell::new(idmap));
                let fake_id = session.evaluator.next_id();
                let mut fake = LuaTable::new(fake_id);
                let _ = fake.raw_set(Val::Num(-1.0), Val::Table(idmap_rc));
                let cache_rc = Rc::new(RefCell::new(LuaTable::new(session.evaluator.next_id())));
                let _ = fake.raw_set(Val::Num(-2.0), Val::Table(cache_rc.clone()));
                let fake_rc = Rc::new(RefCell::new(fake));
                let cap0 = session.evaluator.captured_protos.len();
                let res = session.evaluator.call_val_hosted(dec_val.clone(), vec![Val::Table(fake_rc), Val::Num(1.0)], Some(&mut vm45));
                match res {
                    Ok(vals) => {
                        if let Some(Val::Closure(_)) = vals.get(0) {
                            println!("RESULT cid={} seed={} proto_gain={} closure={} elapsed={:?}", cid, seed, session.evaluator.captured_protos.len() - cap0, val_summary(vals.get(0).unwrap()), t0.elapsed());
                            if std::env::var("DIAG_BRUTE_CACHE").is_ok() {
                                let cb = cache_rc.borrow();
                                println!("  CACHE arrlen={} entries={}", cb.array.len(), cb.entries.len());
                                for i in 1..=8i64 {
                                    let v = cb.raw_get_int(i);
                                    if !matches!(v, Val::Nil) {
                                        println!("    cache[{}] = {}", i, val_summary(&v));
                                        if let Val::Table(t) = v {
                                            let tb = t.borrow();
                                            let mut slots = Vec::new();
                                            for j in 1..=8i64 { slots.push(val_summary(&tb.raw_get_int(j))); }
                                            println!("      slots={:?} -2={}", slots, val_summary(&tb.raw_get_int(-2)));
                                        }
                                    }
                                }
                            }
                            if std::env::var("DIAG_DUMP_CAPTURE").is_ok() {
                                if let Some(cap) = session.evaluator.captured_protos.last() {
                                    println!("  CAP id={} kind={:?} factory={} invoked={} upval_args={:?}", cap.id, cap.kind, cap.factory_key, cap.was_invoked, cap.upval_args.as_ref().map(|v| v.iter().map(val_summary).collect::<Vec<_>>()));
                                }
                                if let Some(Val::Closure(c)) = vals.get(0) {
                                    println!("  CLOS id={} tag={:?} body_params={:?} upvals={}", c.id, c.tag, c.body.params, c.upvals.len());
                                }
                            }
                            found = Some(seed);
                            successes.push((cid, seed));
                            break;
                        } else {
                            ok_nonclosure += 1;
                            if first_err.is_none() { first_err = Some(format!("OkNonClosure({})", vals.get(0).map(val_summary).unwrap_or_else(|| "none".into()))); }
                        }
                    }
                    Err(e) => {
                        if first_err.is_none() { first_err = Some(format!("{}", e)); }
                    }
                }
            }
            if found.is_none() {
                println!("RESULT cid={} seed=NONE elapsed={:?} cap={} ok_nonclosure={} first_err={:?}", cid, t0.elapsed(), session.evaluator.captured_protos.len(), ok_nonclosure, first_err);
            }
        }
        let res_txt: String = successes.iter().map(|(c, s)| format!("{} {}\n", c, s)).collect();
        let _ = std::fs::write("target/tmp_user_diag/seed_results.txt", res_txt);
        println!("BRUTE ALL DONE successes={} of={} elapsed={:?} cap={}", successes.len(), total_cids, t_all.elapsed(), session.evaluator.captured_protos.len());
        return;
    }
    if std::env::var("DIAG_ENUM_CONSTS").is_ok() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use luraph_deobf::deser::value::LuaTable;
        // Locate lazy const decoder closure: chunk table (arg14 of proto#45) [4].__index
        let chunk_tbl = match session.evaluator.captured_protos[45].factory_args.get(14) {
            Some(Val::Table(t)) => t.clone(),
            _ => { println!("no chunk table"); return; }
        };
        let dec_val = {
            let cb = chunk_tbl.borrow();
            let mt = cb.raw_get_int(4);
            if let Val::Table(mt) = mt {
                let mb = mt.borrow();
                mb.entries.iter().find(|(k, _, _)| matches!(k, TableKeyVal::Str(b) if b == b"__index")).map(|(_, _, v)| v.clone()).unwrap_or(Val::Nil)
            } else { Val::Nil }
        };
        let Val::Closure(dec_clos) = &dec_val else { println!("no decoder closure: {}", val_summary(&dec_val)); return; };
        println!("decoder closure id={} proto={:?}", dec_clos.id, session.evaluator.closure_to_proto.get(&dec_clos.id));
        let off_len = {
            let cb = chunk_tbl.borrow();
            if let Val::Table(off) = cb.raw_get_int(7) { off.borrow().array.len() } else { 0 }
        };
        println!("offset table len={}", off_len);
        let start_cap = session.evaluator.captured_protos.len();
        session.evaluator.max_steps = session.evaluator.steps.saturating_add(2_000_000_000);
        let mut ok = 0usize; let mut errs = 0usize; let mut closures = 0usize; let mut types = std::collections::HashMap::<&'static str, usize>::new();
        let mut closure_consts: Vec<(usize, u16)> = Vec::new();
        let start_cid: usize = std::env::var("DIAG_ENUM_START").ok().and_then(|x| x.parse().ok()).unwrap_or(1);
        let end_cid: usize = std::env::var("DIAG_ENUM_END").ok().and_then(|x| x.parse().ok()).unwrap_or(off_len);
        let (off_tbl_rc, buf_rc) = {
            let cb = chunk_tbl.borrow();
            let off = match cb.raw_get_int(7) { Val::Table(t) => Some(t.clone()), _ => None };
            let buf = match cb.raw_get_int(6) { Val::Buf(_, b) => Some(b.clone()), _ => None };
            (off, buf)
        };
        for cid in start_cid..=end_cid {
            let idmap_id = session.evaluator.next_id();
            let mut idmap = LuaTable::new(idmap_id);
            let _ = idmap.raw_set(Val::Num(1.0), Val::Num(cid as f64));
            let idmap_rc = Rc::new(RefCell::new(idmap));
            let fake_id = session.evaluator.next_id();
            let mut fake = LuaTable::new(fake_id);
            let _ = fake.raw_set(Val::Num(-1.0), Val::Table(idmap_rc));
            let cache_id = session.evaluator.next_id();
            let cache_rc = Rc::new(RefCell::new(LuaTable::new(cache_id)));
            let _ = fake.raw_set(Val::Num(-2.0), Val::Table(cache_rc));
            let fake_rc = Rc::new(RefCell::new(fake));
            let mut offv = off_tbl_rc.as_ref().and_then(|t| { let v = t.borrow().raw_get_int(cid as i64); v.as_i64() });
            let buf_len = buf_rc.as_ref().map(|b| b.borrow().len()).unwrap_or(0);
            if let (Some(o), Some(ot)) = (offv, off_tbl_rc.as_ref()) {
                if o >= buf_len as i64 {
                    let dec = o ^ 0x154b80dc;
                    let _ = ot.borrow_mut().raw_set(Val::Num(cid as f64), Val::Num(dec as f64));
                    offv = Some(dec);
                }
            }
            let first_byte = match (offv, buf_rc.as_ref()) { (Some(o), Some(b)) => { let bb = b.borrow(); let oi = o as usize; if o >= 0 && oi < bb.len() { Some(bb[oi]) } else { None } }, _ => None };
            let res = session.evaluator.call_val_hosted(dec_val.clone(), vec![Val::Table(fake_rc), Val::Num(1.0)], Some(&mut vm45));
            match res {
                Ok(vals) => {
                    ok += 1;
                    let tn = vals.get(0).map(|v| v.type_name()).unwrap_or("none");
                    *types.entry(tn).or_insert(0) += 1;
                    if cid <= end_cid.min(start_cid + 40) || matches!(vals.get(0), Some(Val::Closure(_))) {
                        let vs: Vec<String> = vals.iter().take(3).map(val_summary).collect();
                        println!("  cid {} off={:?} b0={:?} -> {} {:?}", cid, offv, first_byte, tn, vs);
                    }
                    if let Some(Val::Closure(_)) = vals.get(0) {
                        closures += 1;
                        if closure_consts.len() < 40 { closure_consts.push((cid, vals.len() as u16)); }
                    }
                }
                Err(e) => {
                    errs += 1;
                    if errs <= 5 { println!("  cid {} ERR {}", cid, e); }
                }
            }
            if cid % 500 == 0 { println!("  ... cid {} ok={} errs={} cap={}", cid, ok, errs, session.evaluator.captured_protos.len()); }
        }
        println!("ENUM DONE ok={} errs={} closures={} cap_start={} cap_end={} types={:?}", ok, errs, closures, start_cap, session.evaluator.captured_protos.len(), types);
        println!("closure consts sample={:?}", closure_consts);
        return;
    }
    if std::env::var("DIAG_LIFT_DECODER").is_ok() {
        let saved = session.root_proto_id;
        session.root_proto_id = Some(44);
        let (module, _np, st) = luraph_deobf::cfg::builder::build_module_cfg(&mut session, &lifted);
        session.root_proto_id = saved;
        println!("decoder lift: funcs={} blocks={} instrs={}", module.funcs.len(), st.total_blocks, st.total_instrs);
        for e in st.smc_errors.iter().take(20) { println!("  DEC_ERR {}", e); }
        let dis = luraph_deobf::cfg::format_ir_module(&module);
        std::fs::write("target/tmp_user_diag/decoder.disasm.txt", dis).expect("write decoder disasm");
        return;
    }
    if std::env::var("DIAG_ONLY_CONST").is_ok() { return; }
    // Build cfg and report stats
    let (module, npids, st) = luraph_deobf::cfg::builder::build_module_cfg_with_vm(&mut session, &lifted, Some((&mut vm45, &rep)), false);
    println!("=== cfg without vm: funcs={} vm={} native={} blocks={} instrs={} unlifted={}", module.funcs.len(), st.vm_protos_lifted, st.native_protos_discovered, st.total_blocks, st.total_instrs, st.unlifted_instrs);
    println!("=== const stats: ok={} err={} timeout={} steps={} smc_errors={} smc_xs={} smc_dyn={} smc_lz={}", st.const_ok, st.const_err, st.const_timeout, st.const_eval_steps, st.smc_errors.len(), st.smc_xorshifts, st.smc_dyn_unpacks, st.smc_lazy_xors);
    for e in st.smc_errors.iter().take(40) { println!("  SMC_ERR {}", e); }
    for e in st.unlifted_details.iter().take(20) { println!("  UNLIFT {}", e); }
    let dis = luraph_deobf::cfg::format_ir_module(&module);
    std::fs::write("target/tmp_user_diag/diag_module.disasm.txt", dis).expect("write disasm");
    println!("module funcs={} captured={}", module.funcs.len(), session.evaluator.captured_protos.len());
}

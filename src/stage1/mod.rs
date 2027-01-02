pub mod consts_solver;
pub mod lzma;

pub use consts_solver::{resolve_hoisted_consts, ConstsSolveReport};

use std::collections::HashMap;

use crate::luau::ast::*;

#[derive(Debug)]
pub enum SampleKind {
    /// 2-stage compressed Luraph v15.2: unpacks statically to (Stage-2 source, bytecode).
    Stage1Compressed {
        stage2_source: Vec<u8>,
        bytecode: Vec<u8>,
        offset: u8,
        weights: [u64; 5],
    },
    /// 1-stage uncompressed Luraph v15.2: Stage-2 VM + embedded LPH payload directly in file.
    Stage2Uncompressed,
    /// Standalone Stage-2 VM expecting external bytecode buffer via `...`.
    Stage2Standalone,
    /// Non-Luraph file (e.g., spoofed v15.2 banner).
    UnsupportedNonLuraph { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TableKey {
    Str(String),
    Int(i64),
}

/// Matches an infinite VM dispatcher loop: either `while true do ... end` or `repeat ... until false`.
pub fn infinite_vm_loop_body(stmt: &Stmt) -> Option<&[Stmt]> {
    match stmt {
        Stmt::While { cond, body }
            if matches!(
                cond.strip_parens(),
                Expr::Bool(true) | Expr::Num(_) | Expr::Str(_)
            ) =>
        {
            Some(body.as_slice())
        }
        Stmt::Repeat { body, cond }
            if matches!(cond.strip_parens(), Expr::Bool(false) | Expr::Nil) =>
        {
            Some(body.as_slice())
        }
        _ => None,
    }
}

/// Parse Luau source, recovering from a malformed stray leading `setmetatable({` prefix
/// immediately preceding a statement-style Luraph outer table (`local T = {}; T[...] = ...`).
pub fn parse_luau_with_recovery(bytes: &[u8]) -> Result<Chunk, crate::luau::parser::ParseError> {
    match crate::luau::parse(bytes) {
        Ok(mut chunk) => {
            normalize_stage2_chunk(&mut chunk);
            if extract_outer_setmetatable(&chunk).is_none() {
                if let Some(unwrapped) = try_unwrap_loadstring_source(&chunk) {
                    chunk = unwrapped;
                }
            }
            let _ = resolve_hoisted_consts(&mut chunk);
            Ok(chunk)
        }
        Err(orig_err) => {
            if let Some(patched) = strip_stray_setmetatable_prefix(bytes) {
                if let Ok(mut chunk) = crate::luau::parse(&patched) {
                    if normalize_stage2_chunk(&mut chunk) {
                        let _ = resolve_hoisted_consts(&mut chunk);
                        return Ok(chunk);
                    }
                }
            }
            Err(orig_err)
        }
    }
}

/// Unwrap thin `local source = "<luraph>"; local fn = loadstring(source, ...); return fn()`
/// string wrappers around a valid Luraph v15.2 payload.
fn try_unwrap_loadstring_source(chunk: &Chunk) -> Option<Chunk> {
    if chunk.stmts.is_empty() || chunk.stmts.len() > 24 {
        return None;
    }
    let mut str_vars: HashMap<&str, &[u8]> = HashMap::new();
    let mut cand_slices: Vec<&[u8]> = Vec::new();
    for s in &chunk.stmts {
        if let Stmt::Local { names, values } = s {
            for (n, v) in names.iter().zip(values.iter()) {
                if let Expr::Str(b) = v.strip_parens() {
                    if b.len() > 1024 {
                        str_vars.insert(n.as_str(), b.as_slice());
                    }
                }
            }
        }
    }
    fn collect_loadstring_args<'a>(
        e: &'a Expr,
        str_vars: &HashMap<&str, &'a [u8]>,
        out: &mut Vec<&'a [u8]>,
    ) {
        match e.strip_parens() {
            Expr::Call { func, args } => {
                if matches!(func.as_ident(), Some("loadstring" | "load")) {
                    if let Some(a0) = args.first() {
                        match a0.strip_parens() {
                            Expr::Str(b) if b.len() > 1024 => out.push(b.as_slice()),
                            Expr::Ident(id) => {
                                if let Some(&b) = str_vars.get(id.as_str()) {
                                    out.push(b);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                collect_loadstring_args(func, str_vars, out);
                for a in args {
                    collect_loadstring_args(a, str_vars, out);
                }
            }
            Expr::MethodCall { base, args, .. } => {
                collect_loadstring_args(base, str_vars, out);
                for a in args {
                    collect_loadstring_args(a, str_vars, out);
                }
            }
            Expr::Paren(inner) | Expr::UnOp { expr: inner, .. } => {
                collect_loadstring_args(inner, str_vars, out);
            }
            Expr::BinOp { left, right, .. } => {
                collect_loadstring_args(left, str_vars, out);
                collect_loadstring_args(right, str_vars, out);
            }
            _ => {}
        }
    }
    for s in &chunk.stmts {
        match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                for v in values {
                    collect_loadstring_args(v, &str_vars, &mut cand_slices);
                }
            }
            Stmt::Call(e) => collect_loadstring_args(e, &str_vars, &mut cand_slices),
            _ => {}
        }
    }
    for inner_bytes in cand_slices {
        if let Ok(mut inner) = crate::luau::parse(inner_bytes) {
            normalize_stage2_chunk(&mut inner);
            if extract_outer_setmetatable(&inner).is_some() {
                return Some(inner);
            }
        }
    }
    None
}

fn strip_stray_setmetatable_prefix(bytes: &[u8]) -> Option<Vec<u8>> {
    // Skip leading UTF-8 BOM, whitespace, and single-line comments (`--...\n`).
    let mut i = 0usize;
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        i = 3;
    }
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        break;
    }
    let rest = &bytes[i..];
    if !rest.starts_with(b"setmetatable") {
        return None;
    }
    let mut j = i + b"setmetatable".len();
    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
        j += 1;
    }
    if j >= bytes.len() || bytes[j] != b'(' {
        return None;
    }
    j += 1;
    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
        j += 1;
    }
    if j >= bytes.len() || bytes[j] != b'{' {
        return None;
    }
    j += 1;
    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
        j += 1;
    }
    // Only strip when immediately followed by `local <ident>` (statement-style outer table).
    if !bytes[j..].starts_with(b"local") {
        return None;
    }
    let after_local = j + 5;
    if after_local >= bytes.len() || !bytes[after_local].is_ascii_whitespace() {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() - (j - i));
    out.extend_from_slice(&bytes[..i]);
    out.extend_from_slice(&bytes[j..]);
    Some(out)
}

/// Helper to consume either `local X = <expr>` (1 stmt) or split `local X; X = <expr>` (2 stmts).
fn match_local_or_split_init<'a>(stmts: &'a [Stmt], pos: usize) -> Option<(&'a str, &'a Expr, usize)> {
    match stmts.get(pos)? {
        Stmt::Local { names, values } if names.len() == 1 && values.len() == 1 => {
            Some((names[0].as_str(), &values[0], 1))
        }
        Stmt::Local { names, values } if names.len() == 1 && values.is_empty() => {
            if let Some(Stmt::Assign { targets, values: avals }) = stmts.get(pos + 1) {
                if targets.len() == 1
                    && avals.len() == 1
                    && targets[0].as_ident() == Some(names[0].as_str())
                {
                    return Some((names[0].as_str(), &avals[0], 2));
                }
            }
            None
        }
        _ => None,
    }
}

/// Normalize statement-style Luraph outer-table chunks of the form:
///   `local T = {}; T[k] = v; ...; local z = <mt_fn>(T, {}); local f = z.<entry>; local r = f(z); return r(...)`
/// (including split `local A; A = setmetatable; local T; T = {}; ...; local r; r = z:M();` and
/// indexed calls `local r = z["M"](z);` or `return <mt_fn>(T, {}):<entry>()(...)`)
/// into the canonical `return setmetatable({...}, {}):<entry>()(...)` AST so downstream stages
/// treat both layouts uniformly.
pub fn normalize_stage2_chunk(chunk: &mut Chunk) -> bool {
    if extract_outer_setmetatable(chunk).is_some() {
        return false;
    }
    if chunk.stmts.len() < 3 {
        return false;
    }
    // Skip optional leading helper alias declarations such as `local Npg = setmetatable;`
    // or split `local Npg; Npg = setmetatable;`.
    let mut start_idx = 0usize;
    let mut alias_steps = 0usize;
    while start_idx < chunk.stmts.len() && alias_steps < 8 {
        let Some((_, val, step)) = match_local_or_split_init(&chunk.stmts, start_idx) else {
            return false;
        };
        match val.strip_parens() {
            Expr::Table(_) => break,
            Expr::Ident(_) | Expr::Field { .. } => {
                start_idx += step;
                alias_steps += 1;
            }
            _ => return false,
        }
    }
    let Some((tname_ref, tbl_expr, tbl_step)) = match_local_or_split_init(&chunk.stmts, start_idx)
    else {
        return false;
    };
    let Expr::Table(init_fields) = tbl_expr.strip_parens() else {
        return false;
    };
    let tname = tname_ref.to_string();
    let mut fields = init_fields.clone();
    let mut idx = start_idx + tbl_step;
    if idx >= chunk.stmts.len() {
        return false;
    }

    while idx < chunk.stmts.len() {
        match &chunk.stmts[idx] {
            Stmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
                match targets[0].strip_parens() {
                    Expr::Index { base, key } if base.as_ident() == Some(tname.as_str()) => {
                        fields.push(TableField::KeyVal((**key).clone(), values[0].clone()));
                        idx += 1;
                    }
                    Expr::Field { base, field } if base.as_ident() == Some(tname.as_str()) => {
                        fields.push(TableField::NameVal(field.clone(), values[0].clone()));
                        idx += 1;
                    }
                    _ => break,
                }
            }
            _ => break,
        }
    }

    if fields.len() < 4 || idx >= chunk.stmts.len() {
        return false;
    }

    // Track tail locals: `local z = <fn>(T, {})`, `local f = z.<M>`, `local r = f(z)`,
    // `local r = z:M()`, or `local r = z["M"](z)` (including split `local x; x = ...`).
    let mut mt_var: Option<String> = None;
    let mut method_var: Option<(String, String)> = None;
    let mut root_var: Option<(String, String)> = None;

    let is_mt_wrap = |e: &Expr| -> bool {
        if let Expr::Call { func, args } = e.strip_parens() {
            func.as_ident().is_some()
                && args.len() == 2
                && args[0].as_ident() == Some(tname.as_str())
                && matches!(args[1].strip_parens(), Expr::Table(fs) if fs.is_empty())
        } else {
            false
        }
    };

    let extract_direct_method_call = |rhs: &Expr, mv: &str| -> Option<String> {
        match rhs.strip_parens() {
            Expr::MethodCall { base, method, args }
                if base.as_ident() == Some(mv) && args.is_empty() =>
            {
                Some(method.clone())
            }
            Expr::Call { func, args } if args.len() == 1 && args[0].as_ident() == Some(mv) => {
                match func.strip_parens() {
                    Expr::Field { base, field } if base.as_ident() == Some(mv) => {
                        Some(field.clone())
                    }
                    Expr::Index { base, key } if base.as_ident() == Some(mv) => {
                        if let Expr::Str(s) = key.strip_parens() {
                            Some(String::from_utf8_lossy(s).into_owned())
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    };

    let tail_end = chunk.stmts.len() - 1;
    let mut tpos = idx;
    while tpos < tail_end {
        let Some((lhs, rhs_raw, step)) = match_local_or_split_init(&chunk.stmts, tpos) else {
            return false;
        };
        if tpos + step > tail_end {
            return false;
        }
        let rhs = rhs_raw.strip_parens();
        tpos += step;
        if mt_var.is_none() && is_mt_wrap(rhs) {
            mt_var = Some(lhs.to_string());
            continue;
        }
        if let Some(ref mv) = mt_var {
            if let Expr::Field { base, field } = rhs {
                if base.as_ident() == Some(mv.as_str()) {
                    method_var = Some((lhs.to_string(), field.clone()));
                    continue;
                }
            }
            if let Expr::Index { base, key } = rhs {
                if base.as_ident() == Some(mv.as_str()) {
                    if let Expr::Str(s) = key.strip_parens() {
                        method_var =
                            Some((lhs.to_string(), String::from_utf8_lossy(s).into_owned()));
                        continue;
                    }
                }
            }
            if let Some(mname) = extract_direct_method_call(rhs, mv) {
                root_var = Some((lhs.to_string(), mname));
                continue;
            }
            if let Some((ref fvar, ref mname)) = method_var {
                if let Expr::Call { func, args } = rhs {
                    if func.as_ident() == Some(fvar.as_str())
                        && args.len() == 1
                        && args[0].as_ident() == Some(mv.as_str())
                    {
                        root_var = Some((lhs.to_string(), mname.clone()));
                        continue;
                    }
                }
            }
        }
        return false;
    }

    let Some(Stmt::Return(ret_exprs)) = chunk.stmts.last() else {
        return false;
    };
    if ret_exprs.len() != 1 {
        return false;
    }
    let ret = ret_exprs[0].strip_parens();
    let entry_method: String = match ret {
        Expr::Call { func, .. } => {
            let f = func.strip_parens();
            if let Some(mv) = mt_var.as_deref() {
                if let Some(mname) = extract_direct_method_call(f, mv) {
                    mname
                } else {
                    match f {
                        Expr::Ident(id) => {
                            if let Some((ref rv, ref mname)) = root_var {
                                if id == rv {
                                    mname.clone()
                                } else {
                                    return false;
                                }
                            } else {
                                return false;
                            }
                        }
                        Expr::Call { func: f2, args: a2 } => {
                            if let Some((ref fv, ref mname)) = method_var {
                                if f2.as_ident() == Some(fv.as_str())
                                    && a2.len() == 1
                                    && a2[0].as_ident() == Some(mv)
                                {
                                    mname.clone()
                                } else {
                                    return false;
                                }
                            } else {
                                return false;
                            }
                        }
                        Expr::MethodCall { base, method, .. } => {
                            let base_s = base.strip_parens();
                            if is_mt_wrap(base_s) || base_s.as_ident() == Some(mv) {
                                method.clone()
                            } else {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
            } else if let Expr::MethodCall { base, method, .. } = f {
                if is_mt_wrap(base.strip_parens()) {
                    method.clone()
                } else {
                    return false;
                }
            } else {
                return false;
            }
        }
        Expr::MethodCall { base, method, .. } => {
            let base_s = base.strip_parens();
            if is_mt_wrap(base_s)
                || mt_var.as_deref().is_some_and(|mv| base_s.as_ident() == Some(mv))
            {
                method.clone()
            } else {
                return false;
            }
        }
        _ => return false,
    };

    let canonical = Stmt::Return(vec![Expr::Call {
        func: Box::new(Expr::MethodCall {
            base: Box::new(Expr::Call {
                func: Box::new(Expr::Ident("setmetatable".to_string())),
                args: vec![Expr::Table(fields), Expr::Table(Vec::new())],
            }),
            method: entry_method,
            args: Vec::new(),
        }),
        args: vec![Expr::Vararg],
    }]);
    chunk.stmts = vec![canonical];
    true
}

pub fn extract_outer_setmetatable<'a>(
    chunk: &'a Chunk,
) -> Option<(&'a [TableField], &'a str)> {
    // Expect: return setmetatable({...}, {}):<entry>(...)[(...)]
    let ret = match chunk.stmts.last()? {
        Stmt::Return(exprs) if exprs.len() == 1 => &exprs[0],
        _ => return None,
    };

    // Unwrap outer call: `setmetatable({...}, {}):K()(...)` or `setmetatable({...}, {}):mT(...)`
    let mcall = match ret {
        Expr::Call { func, .. } => match func.strip_parens() {
            Expr::MethodCall { base, method, .. } => (base.strip_parens(), method.as_str()),
            _ => return None,
        },
        Expr::MethodCall { base, method, .. } => (base.strip_parens(), method.as_str()),
        _ => return None,
    };

    let (base, entry_method) = mcall;
    if let Expr::Call { func, args } = base {
        if func.as_ident() == Some("setmetatable") && !args.is_empty() {
            if let Expr::Table(fields) = args[0].strip_parens() {
                return Some((fields.as_slice(), entry_method));
            }
        }
    }
    None
}

pub fn classify_and_unpack(chunk: &Chunk) -> Result<SampleKind, String> {
    let Some((fields, entry_method)) = extract_outer_setmetatable(chunk) else {
        return Ok(SampleKind::UnsupportedNonLuraph {
            reason: "top-level is not `return setmetatable({...}, {}):<entry>(...)`".into(),
        });
    };

    let mut lph_strings: Vec<(String, &[u8])> = Vec::new();
    let mut dict_tables: Vec<(String, HashMap<u8, Vec<u8>>)> = Vec::new();
    let mut entry_func: Option<&FuncBody> = None;
    let mut has_lzma_func = false;
    let mut has_vm_factory = false;

    for field in fields {
        let (key, val) = match field {
            TableField::NameVal(k, v) => (TableKey::Str(k.clone()), v),
            TableField::KeyVal(k, v) => {
                if let Some(n) = k.as_i64() {
                    (TableKey::Int(n), v)
                } else if let Expr::Str(s) = k.strip_parens() {
                    (TableKey::Str(String::from_utf8_lossy(s).into_owned()), v)
                } else {
                    continue;
                }
            }
            TableField::ArrayVal(_) => continue,
        };

        if let TableKey::Str(ref name) = key {
            if name == entry_method {
                if let Expr::Func(fb) = val.strip_parens() {
                    entry_func = Some(fb);
                }
            }
        }

        match val.strip_parens() {
            Expr::Str(bytes) if bytes.starts_with(b"LPH") && bytes.len() > 32 => {
                if let TableKey::Str(name) = key {
                    lph_strings.push((name, bytes.as_slice()));
                }
            }
            Expr::Table(subfields) => {
                if let Some(dict) = try_extract_b85_dict(subfields) {
                    if let TableKey::Str(name) = key {
                        dict_tables.push((name, dict));
                    }
                }
            }
            Expr::Func(fb) => {
                if is_lzma_decoder_func(fb) {
                    has_lzma_func = true;
                }
                if is_vm_factory_func(fb) {
                    has_vm_factory = true;
                }
            }
            _ => {}
        }
    }

    if has_lzma_func && lph_strings.len() == 2 {
        let entry_fb = entry_func
            .ok_or_else(|| format!("Stage-1 entry method '{}' not found", entry_method))?;
        let (_, dict) = dict_tables
            .first()
            .ok_or_else(|| "Stage-1 substitution dictionary table not found".to_string())?;
        return unpack_stage1(entry_fb, &lph_strings, dict);
    }

    if has_vm_factory {
        if lph_strings.is_empty() {
            return Ok(SampleKind::Stage2Standalone);
        } else {
            return Ok(SampleKind::Stage2Uncompressed);
        }
    }

    Ok(SampleKind::UnsupportedNonLuraph {
        reason: format!(
            "outer setmetatable lacks Luraph v15.2 Stage-1 LZMA or Stage-2 VM (lph={}, lzma={}, vm={})",
            lph_strings.len(),
            has_lzma_func,
            has_vm_factory
        ),
    })
}

fn try_extract_b85_dict(fields: &[TableField]) -> Option<HashMap<u8, Vec<u8>>> {
    if fields.len() < 4 || fields.len() > 32 {
        return None;
    }
    let mut map = HashMap::new();
    for f in fields {
        let (kbyte, vbytes) = match f {
            TableField::NameVal(k, v) if k.len() == 1 => {
                if let Expr::Str(vs) = v.strip_parens() {
                    (k.as_bytes()[0], vs.clone())
                } else {
                    return None;
                }
            }
            TableField::KeyVal(k, v) => {
                if let (Expr::Str(ks), Expr::Str(vs)) = (k.strip_parens(), v.strip_parens()) {
                    if ks.len() == 1 {
                        (ks[0], vs.clone())
                    } else {
                        return None;
                    }
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        if vbytes.len() != 5 {
            return None;
        }
        map.insert(kbyte, vbytes);
    }
    if map.len() >= 4 {
        Some(map)
    } else {
        None
    }
}

fn is_lzma_decoder_func(fb: &FuncBody) -> bool {
    // Luraph Stage-1 LZMA decoder always has 3 params (self, buf, out_len) and constants 16777215 and 767
    if fb.params.len() != 3 {
        return false;
    }
    let mut has_top_mask = false;
    let mut has_767 = false;
    visit_stmts_nums(&fb.body, &mut |n| {
        if n == 16777215.0 {
            has_top_mask = true;
        } else if n == 767.0 {
            has_767 = true;
        }
    });
    has_top_mask && has_767
}

fn is_vm_factory_func(fb: &FuncBody) -> bool {
    if fb.params.len() < 10 {
        return false;
    }
    // Look for nested function returning function containing `while true do`
    let mut found = false;
    for stmt in &fb.body {
        check_vm_while_true(stmt, &mut found);
        if found {
            return true;
        }
    }
    false
}

fn check_vm_while_true(stmt: &Stmt, found: &mut bool) {
    if *found {
        return;
    }
    if infinite_vm_loop_body(stmt).is_some() {
        *found = true;
        return;
    }
    match stmt {
        Stmt::LocalFunc { body, .. } | Stmt::FuncDecl { body, .. } => {
            for s in &body.body {
                check_vm_while_true(s, found);
            }
        }
        Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
            for e in values {
                check_vm_expr(e, found);
            }
        }
        Stmt::Call(e) => check_vm_expr(e, found),
        Stmt::If {
            then_body,
            elseifs,
            else_body,
            ..
        } => {
            for s in then_body {
                check_vm_while_true(s, found);
            }
            for (_, b) in elseifs {
                for s in b {
                    check_vm_while_true(s, found);
                }
            }
            if let Some(eb) = else_body {
                for s in eb {
                    check_vm_while_true(s, found);
                }
            }
        }
        Stmt::Do(b) | Stmt::Repeat { body: b, .. } => {
            for s in b {
                check_vm_while_true(s, found);
            }
        }
        _ => {}
    }
}

fn check_vm_expr(expr: &Expr, found: &mut bool) {
    if *found {
        return;
    }
    match expr {
        Expr::Func(fb) => {
            for s in &fb.body {
                check_vm_while_true(s, found);
            }
        }
        Expr::Call { func, args } => {
            check_vm_expr(func, found);
            for a in args {
                check_vm_expr(a, found);
            }
        }
        Expr::Paren(e) => check_vm_expr(e, found),
        _ => {}
    }
}

fn visit_stmts_nums(stmts: &[Stmt], cb: &mut impl FnMut(f64)) {
    for s in stmts {
        match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } | Stmt::Return(values) => {
                for e in values {
                    visit_expr_nums(e, cb);
                }
            }
            Stmt::CompoundAssign { target, value, .. } => {
                visit_expr_nums(target, cb);
                visit_expr_nums(value, cb);
            }
            Stmt::LocalFunc { body, .. } | Stmt::FuncDecl { body, .. } => {
                visit_stmts_nums(&body.body, cb);
            }
            Stmt::Call(e) => visit_expr_nums(e, cb),
            Stmt::Do(b) => visit_stmts_nums(b, cb),
            Stmt::While { cond, body } | Stmt::Repeat { body, cond } => {
                visit_expr_nums(cond, cb);
                visit_stmts_nums(body, cb);
            }
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                visit_expr_nums(cond, cb);
                visit_stmts_nums(then_body, cb);
                for (c, b) in elseifs {
                    visit_expr_nums(c, cb);
                    visit_stmts_nums(b, cb);
                }
                if let Some(eb) = else_body {
                    visit_stmts_nums(eb, cb);
                }
            }
            Stmt::ForNum {
                start,
                end,
                step,
                body,
                ..
            } => {
                visit_expr_nums(start, cb);
                visit_expr_nums(end, cb);
                if let Some(st) = step {
                    visit_expr_nums(st, cb);
                }
                visit_stmts_nums(body, cb);
            }
            Stmt::ForGen { iters, body, .. } => {
                for e in iters {
                    visit_expr_nums(e, cb);
                }
                visit_stmts_nums(body, cb);
            }
            Stmt::Break | Stmt::Continue => {}
        }
    }
}

fn visit_expr_nums(e: &Expr, cb: &mut impl FnMut(f64)) {
    match e {
        Expr::Num(n) => cb(*n),
        Expr::BinOp { left, right, .. } => {
            visit_expr_nums(left, cb);
            visit_expr_nums(right, cb);
        }
        Expr::UnOp { expr, .. } | Expr::Paren(expr) => visit_expr_nums(expr, cb),
        Expr::Index { base, key } => {
            visit_expr_nums(base, cb);
            visit_expr_nums(key, cb);
        }
        Expr::Field { base, .. } => visit_expr_nums(base, cb),
        Expr::Call { func, args } => {
            visit_expr_nums(func, cb);
            for a in args {
                visit_expr_nums(a, cb);
            }
        }
        Expr::MethodCall { base, args, .. } => {
            visit_expr_nums(base, cb);
            for a in args {
                visit_expr_nums(a, cb);
            }
        }
        Expr::Table(fields) => {
            for f in fields {
                match f {
                    TableField::KeyVal(k, v) => {
                        visit_expr_nums(k, cb);
                        visit_expr_nums(v, cb);
                    }
                    TableField::NameVal(_, v) | TableField::ArrayVal(v) => visit_expr_nums(v, cb),
                }
            }
        }
        Expr::Func(fb) => visit_stmts_nums(&fb.body, cb),
        Expr::IfExpr {
            cond,
            then_expr,
            elseifs,
            else_expr,
        } => {
            visit_expr_nums(cond, cb);
            visit_expr_nums(then_expr, cb);
            for (c, t) in elseifs {
                visit_expr_nums(c, cb);
                visit_expr_nums(t, cb);
            }
            visit_expr_nums(else_expr, cb);
        }
        _ => {}
    }
}

fn unpack_stage1(
    entry_fb: &FuncBody,
    lph_strings: &[(String, &[u8])],
    dict: &HashMap<u8, Vec<u8>>,
) -> Result<SampleKind, String> {
    // 1. Collect all leaf blocks inside the Stage-1 CFF dispatcher while-loop
    let mut leaves: Vec<&[Stmt]> = Vec::new();
    collect_leaf_blocks(&entry_fb.body, &mut leaves);

    // 2. Extract Base85 (offset, [w0, w1, w2, w3, w4]) from the byte-split & accumulate leaves
    let (offset, weights) = extract_b85_params(&leaves)?;

    // 3. Extract the two LZMA uncompressed sizes from the `l(q, buf, SIZE)` calls in the decompress leaf
    let sizes = extract_lzma_sizes(&leaves)?;
    if sizes.len() != 2 {
        return Err(format!("expected 2 LZMA output sizes, found {:?}", sizes));
    }

    // 4. Extract `string.sub` start index (typically 5, 1-indexed -> skip 4 bytes)
    let sub_start = extract_sub_start(&leaves).unwrap_or(5);
    let skip_bytes = sub_start.saturating_sub(1);

    // 5. Decode both LPH strings via dict expansion + Base85
    let mut decoded_raw: Vec<(&str, Vec<u8>)> = Vec::with_capacity(2);
    for (name, raw) in lph_strings {
        if raw.len() < skip_bytes {
            return Err(format!("LPH payload '{}' too short", name));
        }
        let expanded = expand_dict(&raw[skip_bytes..], dict);
        let b85 = decode_b85_words(&expanded, offset, weights)?;
        decoded_raw.push((name.as_str(), b85));
    }

    // 6. Match the 2 decoded streams against the 2 LZMA sizes.
    //    First try (0->size[0], 1->size[1]) and (0->size[1], 1->size[0]), checking which one
    //    cleanly decompresses BOTH streams AND yields valid Luau for Stage-2!
    let attempts = [
        (0usize, sizes[0], 1usize, sizes[1]),
        (0usize, sizes[1], 1usize, sizes[0]),
    ];

    for (i1, s1, i2, s2) in attempts {
        if let (Ok(d1), Ok(d2)) = (
            lzma::lzma_decompress(&decoded_raw[i1].1, s1),
            lzma::lzma_decompress(&decoded_raw[i2].1, s2),
        ) {
            if looks_like_stage2_luau(&d1) {
                return Ok(SampleKind::Stage1Compressed {
                    stage2_source: d1,
                    bytecode: d2,
                    offset,
                    weights,
                });
            }
            if looks_like_stage2_luau(&d2) {
                return Ok(SampleKind::Stage1Compressed {
                    stage2_source: d2,
                    bytecode: d1,
                    offset,
                    weights,
                });
            }
        }
    }

    Err(format!(
        "Stage-1 LZMA decompression failed (offset={}, weights={:?}, sizes={:?})",
        offset, weights, sizes
    ))
}

fn looks_like_stage2_luau(bytes: &[u8]) -> bool {
    let trimmed = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map(|i| &bytes[i..])
        .unwrap_or(bytes);
    trimmed.starts_with(b"return setmetatable(")
        || trimmed.starts_with(b"--")
        || trimmed.starts_with(b"return ")
}

fn collect_leaf_blocks<'a>(stmts: &'a [Stmt], out: &mut Vec<&'a [Stmt]>) {
    for s in stmts {
        match s {
            Stmt::While { body, .. } => collect_leaf_blocks(body, out),
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                if is_state_cmp(cond) {
                    collect_or_push(then_body, out);
                    for (_, b) in elseifs {
                        collect_or_push(b, out);
                    }
                    if let Some(eb) = else_body {
                        collect_or_push(eb, out);
                    }
                }
            }
            _ => {}
        }
    }
}

fn collect_or_push<'a>(body: &'a [Stmt], out: &mut Vec<&'a [Stmt]>) {
    if body.iter().any(|s| matches!(s, Stmt::If { cond, .. } if is_state_cmp(cond))) {
        collect_leaf_blocks(body, out);
    } else {
        out.push(body);
    }
}

fn is_state_cmp(e: &Expr) -> bool {
    matches!(
        e.strip_parens(),
        Expr::BinOp {
            op: BinOp::Le | BinOp::Lt | BinOp::Ge | BinOp::Gt | BinOp::Eq | BinOp::Ne,
            left,
            right,
        } if (left.as_ident().is_some() && right.as_i64().is_some())
            || (right.as_ident().is_some() && left.as_i64().is_some())
    )
}

fn extract_b85_params(leaves: &[&[Stmt]]) -> Result<(u8, [u64; 5]), String> {
    // Identify a byte-split leaf:
    //   local b0 = X % 256
    //   local q1 = (X - b0) / 256
    //   local b1 = q1 % 256
    //   q1 = (q1 - b1) / 256
    //   local b2 = q1 % 256
    //   q1 = (q1 - b2) / 256   (or directly `(q1 - b2)/256` inside final assign)
    //   R, <dst1>, <dst2>, <dst3>, <dst_b0_term>, <dst_off> = <next_state>, b1, b2, b3, (b0 - off)*w0, off
    // And an accumulate leaf containing `* 52200625`:
    //   local h = <b0_term> + (<v1> - <off>)*w1 + (<v2> - <off>)*w2 + (<v3> - <off>)*w3 + (<b4> - <off>)*w4

    let mut split_info: Option<(HashMap<String, usize>, u8, u64)> = None;
    for leaf in leaves {
        if let Some(info) = try_parse_split_leaf(leaf) {
            split_info = Some(info);
            break;
        }
    }

    let (reg_to_byte_idx, offset, w0) =
        split_info.ok_or_else(|| "could not find Base85 byte-split leaf in Stage-1".to_string())?;

    for leaf in leaves {
        if let Some(weights) = try_parse_accum_leaf(leaf, &reg_to_byte_idx, w0) {
            return Ok((offset, weights));
        }
    }

    Err("could not find Base85 accumulate leaf in Stage-1".to_string())
}

fn try_parse_split_leaf(leaf: &[Stmt]) -> Option<(HashMap<String, usize>, u8, u64)> {
    // Count how many `% 256` appear; a split leaf has 3 of them
    let mut mod256_vars: Vec<String> = Vec::new();
    let mut div_var: Option<String> = None;
    for s in leaf {
        match s {
            Stmt::Local { names, values } if names.len() == 1 && values.len() == 1 => {
                if is_mod_256(&values[0]) {
                    mod256_vars.push(names[0].clone());
                } else if is_div_256(&values[0]) {
                    div_var = Some(names[0].clone());
                }
            }
            Stmt::Assign { targets, values } if targets.len() == 1 && values.len() == 1 => {
                if is_div_256(&values[0]) {
                    if let Some(name) = targets[0].as_ident() {
                        div_var = Some(name.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    if mod256_vars.len() != 3 {
        return None;
    }
    let b0_var = &mod256_vars[0];
    let b1_var = &mod256_vars[1];
    let b2_var = &mod256_vars[2];
    let b3_var = div_var.as_deref();

    // Last statement is the multi-assign transitioning to the accumulate state
    let Stmt::Assign { targets, values } = leaf.last()? else {
        return None;
    };
    if targets.len() != values.len() || targets.len() < 5 {
        return None;
    }

    let mut reg_to_byte_idx = HashMap::new();
    let mut offset: Option<u8> = None;
    let mut w0: Option<u64> = None;

    for (t, v) in targets.iter().zip(values.iter()) {
        let Some(tname) = t.as_ident() else {
            continue;
        };
        if let Some(vname) = v.as_ident() {
            if vname == b1_var {
                reg_to_byte_idx.insert(tname.to_string(), 1);
            } else if vname == b2_var {
                reg_to_byte_idx.insert(tname.to_string(), 2);
            } else if Some(vname) == b3_var {
                reg_to_byte_idx.insert(tname.to_string(), 3);
            }
        } else if is_div_256(v) {
            reg_to_byte_idx.insert(tname.to_string(), 3);
        } else if let Some((var, off, w)) = extract_weighted_diff(v) {
            if var == b0_var {
                if let Some(off_u8) = off {
                    offset = Some(off_u8);
                }
                w0 = Some(w);
                reg_to_byte_idx.insert(tname.to_string(), 0);
            }
        } else if let Some(n) = v.as_i64() {
            if (30..=45).contains(&n) && offset.is_none() {
                offset = Some(n as u8);
            }
        }
    }

    let off = offset?;
    let weight0 = w0?;
    if reg_to_byte_idx.values().filter(|&&idx| idx >= 1 && idx <= 3).count() == 3 {
        Some((reg_to_byte_idx, off, weight0))
    } else {
        None
    }
}

fn try_parse_accum_leaf(
    leaf: &[Stmt],
    reg_to_byte_idx: &HashMap<String, usize>,
    w0: u64,
) -> Option<[u64; 5]> {
    // Find any sum expression with at least 4 weighted-diff terms (b1..b4),
    // whether assigned to a local/var or passed directly as a buffer.writeu32 call argument.
    for s in leaf {
        let values: &[Expr] = match s {
            Stmt::Local { values, .. } | Stmt::Assign { values, .. } => values.as_slice(),
            Stmt::Call(expr) => match expr.strip_parens() {
                Expr::Call { args, .. } | Expr::MethodCall { args, .. } => args.as_slice(),
                _ => continue,
            },
            _ => continue,
        };
        for sum_expr in values {
            let mut terms = Vec::new();
            flatten_adds(sum_expr, &mut terms);
            if terms.len() < 5 {
                continue;
            }
            let mut weights = [0u64; 5];
            weights[0] = w0;
            let mut assigned = [false; 5];
            assigned[0] = true;
            let mut unassigned_w: Option<u64> = None;
            let mut diff_count = 0usize;

            for term in terms {
                if let Some((var, _off, w)) = extract_weighted_diff(term) {
                    diff_count += 1;
                    if let Some(&byte_idx) = reg_to_byte_idx.get(var) {
                        if byte_idx >= 1 && byte_idx <= 3 {
                            weights[byte_idx] = w;
                            assigned[byte_idx] = true;
                        }
                    } else {
                        unassigned_w = Some(w);
                    }
                }
            }
            if diff_count != 4 {
                continue;
            }
            if let Some(w4) = unassigned_w {
                weights[4] = w4;
                assigned[4] = true;
            }
            if assigned.iter().all(|&a| a) {
                let mut sorted = weights;
                sorted.sort_unstable();
                if sorted == [1, 85, 7225, 614125, 52200625] {
                    return Some(weights);
                }
            }
        }
    }
    None
}

fn flatten_adds<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e.strip_parens() {
        Expr::BinOp {
            op: BinOp::Add,
            left,
            right,
        } => {
            flatten_adds(left, out);
            flatten_adds(right, out);
        }
        other => out.push(other),
    }
}

/// Matches `(var - off) * weight` or `weight * (var - off)` where `off` is either a literal or a register.
fn extract_weighted_diff(e: &Expr) -> Option<(&str, Option<u8>, u64)> {
    let Expr::BinOp {
        op: BinOp::Mul,
        left,
        right,
    } = e.strip_parens()
    else {
        return None;
    };
    let (diff_expr, weight) = if let Some(w) = right.as_i64() {
        (left.strip_parens(), w as u64)
    } else if let Some(w) = left.as_i64() {
        (right.strip_parens(), w as u64)
    } else {
        return None;
    };
    if !matches!(weight, 1 | 85 | 7225 | 614125 | 52200625) {
        return None;
    }
    let Expr::BinOp {
        op: BinOp::Sub,
        left: d_l,
        right: d_r,
    } = diff_expr
    else {
        return None;
    };
    let var = d_l.as_ident()?;
    let off = d_r.as_i64().and_then(|n| u8::try_from(n).ok());
    Some((var, off, weight))
}

fn is_mod_256(e: &Expr) -> bool {
    matches!(
        e.strip_parens(),
        Expr::BinOp { op: BinOp::Mod, right, .. } if right.as_i64() == Some(256)
    )
}

fn is_div_256(e: &Expr) -> bool {
    matches!(
        e.strip_parens(),
        Expr::BinOp { op: BinOp::Div, right, .. } if right.as_i64() == Some(256)
    )
}

fn extract_lzma_sizes(leaves: &[&[Stmt]]) -> Result<Vec<usize>, String> {
    // Look for a leaf containing two calls `fn(self, buf, SIZE)` where SIZE is a positive integer > 16
    // alongside `"Luraph"` string literal (the pcall(loadstring, g, "Luraph", nil) leaf)
    for leaf in leaves {
        let mut has_luraph = false;
        let mut sizes = Vec::new();
        for s in *leaf {
            if let Stmt::Local { values, .. } | Stmt::Assign { values, .. } = s {
                for v in values {
                    collect_luraph_and_lzma_calls(v, &mut has_luraph, &mut sizes);
                }
            }
        }
        if has_luraph && sizes.len() == 2 {
            return Ok(sizes);
        }
    }
    Err("could not locate LZMA output sizes in Stage-1".into())
}

fn collect_luraph_and_lzma_calls(e: &Expr, has_luraph: &mut bool, sizes: &mut Vec<usize>) {
    match e.strip_parens() {
        Expr::Str(s) if s == b"Luraph" => *has_luraph = true,
        Expr::Call { func: _, args } => {
            if args.len() == 3 {
                if let Some(sz) = args[2].as_i64() {
                    if sz > 16 && args[0].as_ident().is_some() && args[1].as_ident().is_some() {
                        sizes.push(sz as usize);
                    }
                }
            }
            for a in args {
                collect_luraph_and_lzma_calls(a, has_luraph, sizes);
            }
        }
        _ => {}
    }
}

fn extract_sub_start(leaves: &[&[Stmt]]) -> Option<usize> {
    for leaf in leaves {
        for s in *leaf {
            if let Stmt::Local { values, .. } | Stmt::Assign { values, .. } = s {
                for v in values {
                    if let Some(n) = find_sub_arg(v) {
                        return Some(n);
                    }
                }
            }
        }
    }
    None
}

fn find_sub_arg(e: &Expr) -> Option<usize> {
    match e.strip_parens() {
        Expr::Call { args, .. } => {
            if args.len() == 3 {
                // gsub(sub(s, 5), pat, dict)
                if let Expr::Call { args: sub_args, .. } = args[0].strip_parens() {
                    if sub_args.len() == 2 {
                        if let Some(n) = sub_args[1].as_i64() {
                            if (1..=16).contains(&n) {
                                return Some(n as usize);
                            }
                        }
                    }
                }
            }
            for a in args {
                if let Some(n) = find_sub_arg(a) {
                    return Some(n);
                }
            }
            None
        }
        _ => None,
    }
}

pub fn expand_dict(input: &[u8], dict: &HashMap<u8, Vec<u8>>) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() * 2);
    for &b in input {
        if let Some(rep) = dict.get(&b) {
            out.extend_from_slice(rep);
        } else {
            out.push(b);
        }
    }
    out
}

pub fn decode_b85_words(expanded: &[u8], offset: u8, weights: [u64; 5]) -> Result<Vec<u8>, String> {
    if expanded.len() % 5 != 0 {
        return Err(format!(
            "Base85 expanded length {} is not divisible by 5",
            expanded.len()
        ));
    }
    let blocks = expanded.len() / 5;
    let mut out = Vec::with_capacity(blocks * 4);
    let off = offset as i64;
    for chunk in expanded.chunks_exact(5) {
        let mut acc: i64 = 0;
        for i in 0..5 {
            acc += (chunk[i] as i64 - off) * (weights[i] as i64);
        }
        let word = acc as u32;
        out.extend_from_slice(&word.to_le_bytes());
    }
    Ok(out)
}

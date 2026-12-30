//! Semantic "reconstructor-style" naming pass for codegen output.
//!
//! Transforms auto-generated register names (`v12`, `arg1`, `fn_43`, `jit_79`) into readable
//! names inferred from usage, approximating a hand-reconstructed Luau script:
//!   - `"..."` -> `str`, numbers -> `n`, booleans -> `flag`, tables -> `tbl`
//!   - `Color3.*` -> `color`, `UDim*` -> `udim*`, `Vector2/3` -> `vec2/3`, `Instance.new("Frame")` -> `Frame`
//!   - `game:GetService("HttpService")` -> `HttpService`, `game:GetService("Players").LocalPlayer` -> `localPlayer`
//!   - field reads (`item.pill`, `Enum.FontWeight.Regular`) -> `pill`, `regular`
//!   - wrapper-call string args (`fn5(..., "Encrypted connection", ...)`) -> `encryptedConnection`
//!   - functions -> `fn`, `fn2`, ...; loop vars -> `i`/`k`/`_` + `item`/`value`; params -> `arg`/`arg2`/...
//!   - param usage from table fields (`BackgroundColor3 = arg5` -> `backgroundColor3`),
//!     `Instance.new(className)` -> `className`, `pairs(list)` -> `list`, `obj.Parent = parent` -> `parent`
//!   - `getgenv()` -> `genv`, `gethui()` -> `hui`, `coroutine.running()` -> `thread`, `os.clock()` -> `now`

use std::collections::{HashMap, HashSet};

use crate::deser::ProtoId;
use crate::ir::IrBinOp;
use crate::opt::typing::sanitize_semantic_ident;
use crate::opt::{is_valid_luau_ident, OutCapture, OutExpr, OutLhs, OutStmt};
use crate::structurer::StructuredFunc;

/// Rename hoisted helper functions and all auto-generated local/parameter names across the
/// module. Must be called after `StructuredFunc` bodies are built and `hoisted_pids` computed,
/// before emission.
pub(crate) fn apply_reconstructor_names(
    root: &mut Option<StructuredFunc>,
    sf_by_pid: &mut HashMap<ProtoId, StructuredFunc>,
    hoisted_pids: &[ProtoId],
) {
    // 1) Hoisted helper functions become `fn`, `fn2`, ... (like a reconstructed script).
    let mut global_fn_used: HashSet<String> = HashSet::new();
    let mut global_fn_counter: usize = 1;
    let mut proto_new_names: HashMap<ProtoId, String> = HashMap::new();
    for &pid in hoisted_pids {
        let name = next_global_fn_name(&mut global_fn_used, &mut global_fn_counter);
        proto_new_names.insert(pid, name);
    }
    if let Some(r) = root.as_mut() {
        rewrite_proto_refs_stmts(&mut r.body, &proto_new_names);
    }
    for sf in sf_by_pid.values_mut() {
        rewrite_proto_refs_stmts(&mut sf.body, &proto_new_names);
    }
    for (&pid, new_name) in &proto_new_names {
        if let Some(sf) = sf_by_pid.get_mut(&pid) {
            sf.name = new_name.clone();
        }
    }

    // 2) Semantically rename locals & params in every function (root + hoisted + inline closures).
    let mut fn_alloc = FnNameAlloc {
        used: global_fn_used,
        counter: global_fn_counter,
    };
    if let Some(r) = root.as_mut() {
        rename_function_vars(r, true, &mut fn_alloc);
    }
    let mut pids: Vec<ProtoId> = sf_by_pid.keys().copied().collect();
    pids.sort_unstable();
    for pid in pids {
        if let Some(sf) = sf_by_pid.get_mut(&pid) {
            rename_function_vars(sf, false, &mut fn_alloc);
        }
    }
}

struct FnNameAlloc {
    used: HashSet<String>,
    counter: usize,
}

fn next_global_fn_name(used: &mut HashSet<String>, counter: &mut usize) -> String {
    loop {
        let cand = if *counter == 1 {
            "fn".to_string()
        } else {
            format!("fn{}", *counter)
        };
        *counter += 1;
        if used.insert(cand.clone()) {
            return cand;
        }
    }
}

// ---------------------------------------------------------------------------
// Proto reference rewriting
// ---------------------------------------------------------------------------

fn rewrite_proto_refs_stmts(stmts: &mut [OutStmt], map: &HashMap<ProtoId, String>) {
    for s in stmts {
        match s {
            OutStmt::LocalDecl(_) | OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
            OutStmt::LocalAssign { values, .. } | OutStmt::Return(values) => {
                for v in values {
                    rewrite_proto_refs_expr(v, map);
                }
            }
            OutStmt::Assign { targets, values } => {
                for t in targets {
                    if let OutLhs::Index(b, k) = t {
                        rewrite_proto_refs_expr(b, map);
                        rewrite_proto_refs_expr(k, map);
                    }
                }
                for v in values {
                    rewrite_proto_refs_expr(v, map);
                }
            }
            OutStmt::ExprCall(e) => rewrite_proto_refs_expr(e, map),
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                rewrite_proto_refs_expr(cond, map);
                rewrite_proto_refs_stmts(then_body, map);
                for (ec, eb) in elseifs {
                    rewrite_proto_refs_expr(ec, map);
                    rewrite_proto_refs_stmts(eb, map);
                }
                rewrite_proto_refs_stmts(else_body, map);
            }
            OutStmt::While { cond, body } | OutStmt::Repeat { body, cond } => {
                rewrite_proto_refs_expr(cond, map);
                rewrite_proto_refs_stmts(body, map);
            }
            OutStmt::ForNum {
                start,
                limit,
                step,
                body,
                ..
            } => {
                rewrite_proto_refs_expr(start, map);
                rewrite_proto_refs_expr(limit, map);
                rewrite_proto_refs_expr(step, map);
                rewrite_proto_refs_stmts(body, map);
            }
            OutStmt::ForGen { iters, body, .. } => {
                for it in iters {
                    rewrite_proto_refs_expr(it, map);
                }
                rewrite_proto_refs_stmts(body, map);
            }
            OutStmt::Irreducible { cases, .. } => {
                for (_, cb) in cases {
                    rewrite_proto_refs_stmts(cb, map);
                }
            }
        }
    }
}

fn rewrite_proto_refs_expr(e: &mut OutExpr, map: &HashMap<ProtoId, String>) {
    match e {
        OutExpr::FnRef(pid, name) => {
            if let Some(n) = map.get(pid) {
                *name = n.clone();
            }
        }
        OutExpr::Closure {
            proto_id,
            fallback_name,
            captures,
        } => {
            if let Some(n) = map.get(proto_id) {
                *fallback_name = n.clone();
            }
            for c in captures {
                if let OutCapture::VarargRegs(ns) = c {
                    for n in ns {
                        if let Some(nn) = map.get(&usize::MAX) {
                            *n = nn.clone();
                        }
                    }
                }
            }
        }
        OutExpr::BinOp { lhs, rhs, .. } => {
            rewrite_proto_refs_expr(lhs, map);
            rewrite_proto_refs_expr(rhs, map);
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => rewrite_proto_refs_expr(val, map),
        OutExpr::Index { base, key } => {
            rewrite_proto_refs_expr(base, map);
            rewrite_proto_refs_expr(key, map);
        }
        OutExpr::Call { func, args } => {
            rewrite_proto_refs_expr(func, map);
            for a in args {
                rewrite_proto_refs_expr(a, map);
            }
        }
        OutExpr::MethodCall { obj, args, .. } => {
            rewrite_proto_refs_expr(obj, map);
            for a in args {
                rewrite_proto_refs_expr(a, map);
            }
        }
        OutExpr::Table(fs) => {
            for (k, v) in fs {
                if let Some(ke) = k {
                    rewrite_proto_refs_expr(ke, map);
                }
                rewrite_proto_refs_expr(v, map);
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Per-function semantic naming
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ParamHints {
    candidates: HashMap<String, Vec<(u8, String)>>,
}

impl ParamHints {
    fn add(&mut self, param: &str, prio: u8, cand: String) {
        self.candidates
            .entry(param.to_string())
            .or_default()
            .push((prio, cand));
    }

    fn best_for(&self, param: &str) -> Option<String> {
        let list = self.candidates.get(param)?;
        let mut counts: HashMap<&str, (u8, usize, usize)> = HashMap::new();
        for (idx, (prio, cand)) in list.iter().enumerate() {
            let e = counts.entry(cand.as_str()).or_insert((0, 0, idx));
            if *prio > e.0 {
                e.0 = *prio;
            }
            e.1 += 1;
            if idx < e.2 {
                e.2 = idx;
            }
        }
        counts
            .into_iter()
            .max_by(|a, b| {
                a.1 .0
                    .cmp(&b.1 .0)
                    .then_with(|| a.1 .1.cmp(&b.1 .1))
                    // earlier occurrence wins ties
                    .then_with(|| b.1 .2.cmp(&a.1 .2))
            })
            .map(|(name, _)| name.to_string())
    }
}

#[derive(Clone)]
enum VarHint {
    Base(String),
    ClosureFn,
}

fn is_auto_var(name: &str) -> bool {
    let fn_id = name
        .strip_prefix("fn_")
        .or_else(|| name.strip_prefix("jit_"))
        .map_or(false, |r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()));
    if fn_id {
        return true;
    }
    // Strip optional collision suffix `_<digits>` produced by inline-closure alpha-renaming.
    let core = match name.rfind('_') {
        Some(pos)
            if pos > 0
                && name[pos + 1..].bytes().all(|b| b.is_ascii_digit())
                && pos + 1 < name.len() =>
        {
            &name[..pos]
        }
        _ => name,
    };
    if core == "v" || core == "arg" {
        return true;
    }
    let v_digits = core
        .strip_prefix('v')
        .map_or(false, |r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()));
    if v_digits {
        return true;
    }
    let arg_digits = core
        .strip_prefix("arg")
        .map_or(false, |r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()));
    if arg_digits {
        return true;
    }
    false
}

fn is_internal_name(name: &str) -> bool {
    name.starts_with('_')
        || name == "uv" 
        || (name.starts_with("uv") && name[2..].bytes().all(|b| b.is_ascii_digit()))
}

fn lower_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => c.to_ascii_lowercase().to_string() + chars.as_str(),
        None => String::new(),
    }
}

fn upper_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => c.to_ascii_uppercase().to_string() + chars.as_str(),
        None => String::new(),
    }
}

fn sanitize_ident(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() || s.len() > 36 {
        return None;
    }
    if let Some(clean) = sanitize_semantic_ident(s) {
        if is_valid_luau_ident(&clean) {
            return Some(clean);
        }
    }
    None
}

fn field_ident(raw: &str) -> Option<String> {
    if raw.is_empty() || raw.len() > 36 {
        return None;
    }
    let lower = lower_first(raw);
    sanitize_ident(&lower)
}

fn title_to_ident(bytes: &[u8]) -> Option<String> {
    let s = std::str::from_utf8(bytes).ok()?.trim();
    if s.is_empty() || s.len() > 64 || s.contains("://") || s.to_ascii_lowercase().starts_with("rbxasset") {
        return None;
    }
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    // First word must start with an ascii letter (skip strings like "0%" or "123").
    while words.first().is_some_and(|w| !w.as_bytes()[0].is_ascii_alphabetic()) {
        words.remove(0);
    }
    if words.is_empty() {
        return None;
    }
    let mut out = lower_first(&words[0]);
    for w in words.iter().skip(1).take(4) {
        out.push_str(&upper_first(w));
    }
    sanitize_ident(&out)
}

fn string_arg_ident(bytes: &[u8]) -> Option<String> {
    let s = std::str::from_utf8(bytes).ok()?.trim();
    if s.is_empty() {
        return None;
    }
    if crate::roblox_api::is_class(s) && is_valid_luau_ident(s) {
        return Some(s.to_string());
    }
    title_to_ident(bytes)
}

fn callee_path(e: &OutExpr) -> Option<String> {
    match e {
        OutExpr::Global(n) | OutExpr::Var(n) => Some(n.clone()),
        OutExpr::GlobalPath(parts) => Some(parts.join(".")),
        OutExpr::Builtin(b) => Some(b.luau_name().to_string()),
        OutExpr::Index { base, key } => {
            if let OutExpr::Str(bs) = key.as_ref() {
                let base_path = callee_path(base)?;
                return Some(format!("{}.{}", base_path, String::from_utf8_lossy(bs)));
            }
            None
        }
        _ => None,
    }
}


fn infer_call_base(func: &OutExpr, args: &[OutExpr]) -> Option<String> {
    let path = callee_path(func).unwrap_or_default();
    let last = path.rsplit('.').next().unwrap_or("").to_string();
    let first_global = path.split('.').next().unwrap_or("");

    // Builtins / global functions.
    match last.as_str() {
        "getgenv" => return Some("genv".into()),
        "getrenv" => return Some("renv".into()),
        "gethui" => return Some("hui".into()),
        "getfenv" => return Some("env".into()),
        "identifyexecutor" => return Some("executor".into()),
        "tostring" => return Some("str".into()),
        "tonumber" => return Some("n".into()),
        "loadstring" => return Some("chunk".into()),
        "new" if path == "Instance.new" => {
            if let Some(OutExpr::Str(bs)) = args.first() {
                if let Some(s) = string_arg_ident(bs) {
                    if crate::roblox_api::is_class(s.as_str()) {
                        return Some(s);
                    }
                }
            }
            return Some("instance".into());
        }
        "new" | "fromRGB" | "fromHSV" | "fromHex" | "fromName" => match first_global {
            "Color3" | "BrickColor" => return Some("color".into()),
            "UDim" => return Some("udim".into()),
            "UDim2" => return Some("udim2".into()),
            "Vector2" => return Some("vec2".into()),
            "Vector3" | "Vector" => return Some("vec3".into()),
            "Rect" => return Some("rect".into()),
            "CFrame" => return Some("cframe".into()),
            "Font" => return Some("font".into()),
            "NumberSequence" | "ColorSequence" => return Some("sequence".into()),
            "NumberSequenceKeypoint" => return Some("keypoint".into()),
            "TweenInfo" => return Some("tweenInfo".into()),
            "Random" => return Some("random".into()),
            "Ray" => return Some("ray".into()),
            "Region3" => return Some("region".into()),
            "NumberRange" => return Some("range".into()),
            _ => {}
        },
        "fromOffset" | "fromScale" if first_global == "UDim2" => return Some("udim2".into()),
        "Angles" | "lookAt" | "fromEulerAnglesXYZ" | "fromEulerAnglesYXZ" | "fromOrientation"
            if first_global == "CFrame" =>
        {
            return Some("cframe".into());
        }
        "clock" | "time" | "tick" => return Some("now".into()),
        "pack" if first_global == "table" => return Some("packed".into()),
        "create" | "clone" if first_global == "table" => return Some("tbl".into()),
        "setmetatable" => return Some("tbl".into()),
        "create" | "wrap" | "running" if first_global == "coroutine" => return Some("thread".into()),
        "format" | "sub" | "gsub" | "match" | "lower" | "upper" | "rep" | "char" | "reverse"
            if first_global == "string" =>
        {
            return Some("str".into());
        }
        "floor" | "ceil" | "abs" | "min" | "max" | "clamp" | "random" if first_global == "math" => {
            return Some("n".into());
        }
        "type" | "typeof" => return Some("typeName".into()),
        _ => {}
    }

    // Wrapper calls: derive from a class-name or title-like string argument
    // (e.g. `fn2("Frame", {...}, parent)` -> `Frame`, `fn5(..., "Loading", ...)` -> `loading`).
    if matches!(func, OutExpr::Var(_) | OutExpr::Global(_) | OutExpr::GlobalPath(_)) {
        for a in args {
            if let OutExpr::Str(bs) = a {
                if let Some(s) = string_arg_ident(bs) {
                    if crate::roblox_api::is_class(s.as_str()) || !is_plain_builtin_name(&path) {
                        // Prefer class names; accept title-derived names too.
                        if let Some(clean) = sanitize_ident(&s) {
                            return Some(clean);
                        }
                    }
                }
            }
        }
    }
    None
}

fn is_plain_builtin_name(path: &str) -> bool {
    matches!(
        path,
        "print"
            | "warn"
            | "error"
            | "assert"
            | "pcall"
            | "xpcall"
            | "require"
            | "select"
            | "next"
            | "pairs"
            | "ipairs"
            | "rawget"
            | "rawset"
            | "rawequal"
            | "rawlen"
            | "getmetatable"
            | "unpack"
    )
}

fn infer_method_base(obj: &OutExpr, method: &str, args: &[OutExpr]) -> Option<String> {
    let obj_path = callee_path(obj).unwrap_or_default();
    if method == "GetService" || method == "getService" {
        if let Some(OutExpr::Str(bs)) = args.first() {
            if let Ok(s) = std::str::from_utf8(bs) {
                if is_valid_luau_ident(s) {
                    return Some(s.to_string());
                }
            }
        }
        return None;
    }
    if obj_path.starts_with("coroutine") {
        return match method {
            "running" | "create" | "wrap" | "isyieldable" => Some("thread".into()),
            _ => None,
        };
    }
    if obj_path.starts_with("os") {
        return match method {
            "clock" | "time" | "date" => Some("now".into()),
            _ => None,
        };
    }
    if obj_path.starts_with("string") || matches!(obj, OutExpr::Str(_)) {
        return Some("str".into());
    }
    if obj_path.starts_with("math") {
        return Some("n".into());
    }
    if obj_path.starts_with("table") {
        return Some("tbl".into());
    }
    match method {
        "FindFirstChild" | "FindFirstChildOfClass" | "FindFirstChildWhichIsA" | "WaitForChild" => {
            Some("child".into())
        }
        "FindFirstAncestor" | "FindFirstAncestorOfClass" => Some("ancestor".into()),
        "GetChildren" => Some("children".into()),
        "GetDescendants" => Some("descendants".into()),
        "Clone" => Some("clone".into()),
        _ => {
            if let Some(rest) = method.strip_prefix("Get") {
                if !rest.is_empty() && rest.as_bytes()[0].is_ascii_uppercase() {
                    if let Some(clean) = field_ident(rest) {
                        return Some(clean);
                    }
                }
            }
            None
        }
    }
}

fn infer_expr_base(e: &OutExpr) -> Option<String> {
    match e {
        OutExpr::Str(_) => Some("str".into()),
        OutExpr::Num(_) => Some("n".into()),
        OutExpr::Bool(_) => Some("flag".into()),
        OutExpr::Table(_) => Some("tbl".into()),
        OutExpr::Roblox(r) => Some(
            match r {
                crate::deser::RobloxConst::Vector2(..) => "vec2",
                crate::deser::RobloxConst::Vector3(..) | crate::deser::RobloxConst::Vector(..) => "vec3",
                crate::deser::RobloxConst::Color3(..) => "color",
                crate::deser::RobloxConst::UDim(..) => "udim",
                crate::deser::RobloxConst::UDim2(..) => "udim2",
                crate::deser::RobloxConst::Rect(..) => "rect",
                crate::deser::RobloxConst::CFrame(..) => "cframe",
            }
            .to_string(),
        ),
        OutExpr::Call { func, args } => infer_call_base(func, args),
        OutExpr::MethodCall { obj, method, args } => infer_method_base(obj, method, args),
        OutExpr::Index { key, .. } => {
            if let OutExpr::Str(bs) = key.as_ref() {
                if let Ok(s) = std::str::from_utf8(bs) {
                    if is_valid_luau_ident(s) {
                        return field_ident(s);
                    }
                }
            }
            None
        }
        OutExpr::GlobalPath(parts) => {
            if parts.len() >= 2 {
                let last = parts.last()?;
                let first = parts.first()?;
                if first == "Enum" || last.as_bytes().first().is_some_and(|b| b.is_ascii_uppercase()) {
                    return field_ident(last);
                }
            }
            None
        }
        OutExpr::UnOp { op, .. } => match op {
            crate::ir::IrUnOp::Not => Some("flag".into()),
            crate::ir::IrUnOp::Len => Some("length".into()),
            _ => Some("n".into()),
        },
        OutExpr::BinOp { op, lhs, rhs } => infer_binop_base(*op, lhs, rhs),
        _ => None,
    }
}



fn infer_binop_base(op: IrBinOp, _lhs: &OutExpr, _rhs: &OutExpr) -> Option<String> {
    match op {
        IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
            Some("flag".into())
        }
        IrBinOp::Concat => Some("str".into()),
        _ => Some("n".into()),
    }
}

fn is_closure_expr(e: &OutExpr) -> bool {
    matches!(e, OutExpr::Closure { .. })
}

fn is_pcall_like(e: &OutExpr) -> bool {
    if let OutExpr::Call { func, .. } = e {
        let p = callee_path(func).unwrap_or_default();
        let last = p.rsplit('.').next().unwrap_or("");
        return last == "pcall" || last == "xpcall";
    }
    false
}

fn infer_assign_bases(names: &[String], values: &[OutExpr]) -> Vec<Option<String>> {
    let mut out = vec![None; names.len()];
    if names.is_empty() || values.is_empty() {
        return out;
    }
    if values.len() == 1 {
        let v = &values[0];
        if is_pcall_like(v) && names.len() >= 2 {
            out[0] = Some("ok".into());
            out[1] = Some("result".into());
            for s in out.iter_mut().skip(2) {
                *s = Some("result".into());
            }
            return out;
        }
        if let Some(base) = infer_expr_base(v) {
            for s in out.iter_mut() {
                *s = Some(base.clone());
            }
        }
        return out;
    }
    for (i, v) in values.iter().enumerate() {
        if i < out.len() {
            out[i] = infer_expr_base(v);
        }
    }
    out
}

/// Collect field/property-key hints for function parameters from body usages.
fn scan_param_hints_stmts(stmts: &[OutStmt], params: &HashSet<String>, hints: &mut ParamHints) {
    for s in stmts {
        match s {
            OutStmt::LocalDecl(_) | OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
            OutStmt::LocalAssign { values, .. } | OutStmt::Return(values) => {
                for v in values {
                    scan_param_hints_expr(v, params, hints);
                }
            }
            OutStmt::Assign { targets, values } => {
                for (ti, t) in targets.iter().enumerate() {
                    match t {
                        OutLhs::Index(base, key) => {
                            scan_param_hints_expr(base, params, hints);
                            scan_param_hints_expr(key, params, hints);
                            if let (OutExpr::Str(bs), Some(OutExpr::Var(v))) =
                                (key, values.get(ti))
                            {
                                if params.contains(v) {
                                    if let Ok(k) = std::str::from_utf8(bs) {
                                        if let Some(c) = field_ident(k) {
                                            hints.add(v, 3, c);
                                        }
                                    }
                                }
                            }
                        }
                        OutLhs::Var(_) => {
                            if let Some(OutExpr::Var(v)) = values.get(ti) {
                                if params.contains(v) {}
                            }
                        }
                        _ => {}
                    }
                }
                for (ti, t) in targets.iter().enumerate() {
                    if let OutLhs::Var(_) = t {
                        if let Some(v) = values.get(ti) {
                            scan_param_hints_expr(v, params, hints);
                        }
                    }
                }
                // Also scan all values not already handled (extra values)
                for v in values.iter().skip(targets.len()) {
                    scan_param_hints_expr(v, params, hints);
                }
            }
            OutStmt::ExprCall(e) => scan_param_hints_expr(e, params, hints),
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                scan_param_hints_expr(cond, params, hints);
                scan_param_hints_stmts(then_body, params, hints);
                for (ec, eb) in elseifs {
                    scan_param_hints_expr(ec, params, hints);
                    scan_param_hints_stmts(eb, params, hints);
                }
                scan_param_hints_stmts(else_body, params, hints);
            }
            OutStmt::While { cond, body } | OutStmt::Repeat { body, cond } => {
                scan_param_hints_expr(cond, params, hints);
                scan_param_hints_stmts(body, params, hints);
            }
            OutStmt::ForNum {
                start,
                limit,
                step,
                body,
                ..
            } => {
                scan_param_hints_expr(start, params, hints);
                scan_param_hints_expr(limit, params, hints);
                scan_param_hints_expr(step, params, hints);
                scan_param_hints_stmts(body, params, hints);
            }
            OutStmt::ForGen { iters, body, .. } => {
                for it in iters {
                    scan_param_hints_expr(it, params, hints);
                }
                scan_param_hints_stmts(body, params, hints);
            }
            OutStmt::Irreducible { cases, .. } => {
                for (_, cb) in cases {
                    scan_param_hints_stmts(cb, params, hints);
                }
            }
        }
    }
}

fn scan_param_hints_expr(e: &OutExpr, params: &HashSet<String>, hints: &mut ParamHints) {
    match e {
        OutExpr::Table(fields) => {
            for (k, v) in fields {
                if let (Some(OutExpr::Str(bs)), OutExpr::Var(p)) = (k, v) {
                    if params.contains(p) {
                        if let Ok(key) = std::str::from_utf8(bs) {
                            if let Some(c) = field_ident(key) {
                                hints.add(p, 3, c);
                            }
                        }
                    }
                }
                if let Some(ke) = k {
                    scan_param_hints_expr(ke, params, hints);
                }
                scan_param_hints_expr(v, params, hints);
            }
        }
        OutExpr::Call { func, args } => {
            let path = callee_path(func).unwrap_or_default();
            if path == "Instance.new" {
                if let Some(OutExpr::Var(p)) = args.first() {
                    if params.contains(p) {
                        hints.add(p, 2, "className".into());
                    }
                }
            }
            let last = path.rsplit('.').next().unwrap_or("");
            if matches!(last, "pairs" | "ipairs" | "next" | "gmatch") {
                if let Some(OutExpr::Var(p)) = args.first() {
                    if params.contains(p) {
                        hints.add(p, 2, "list".into());
                    }
                }
            }
            for a in args {
                scan_param_hints_expr(a, params, hints);
            }
        }
        OutExpr::MethodCall { args, .. } => {
            for a in args {
                scan_param_hints_expr(a, params, hints);
            }
        }
        OutExpr::BinOp { lhs, rhs, .. } => {
            scan_param_hints_expr(lhs, params, hints);
            scan_param_hints_expr(rhs, params, hints);
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => scan_param_hints_expr(val, params, hints),
        OutExpr::Index { base, key } => {
            scan_param_hints_expr(base, params, hints);
            scan_param_hints_expr(key, params, hints);
        }
        _ => {}
    }
}

fn count_var_uses_stmts(stmts: &[OutStmt], name: &str) -> usize {
    let mut n = 0usize;
    for s in stmts {
        match s {
            OutStmt::LocalDecl(_) | OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
            OutStmt::LocalAssign { values, .. } | OutStmt::Return(values) => {
                for v in values {
                    n += count_var_uses_expr(v, name);
                }
            }
            OutStmt::Assign { targets, values } => {
                for t in targets {
                    match t {
                        OutLhs::Var(v) if v == name => n += 1,
                        OutLhs::Index(b, k) => {
                            n += count_var_uses_expr(b, name) + count_var_uses_expr(k, name);
                        }
                        _ => {}
                    }
                }
                for v in values {
                    n += count_var_uses_expr(v, name);
                }
            }
            OutStmt::ExprCall(e) => n += count_var_uses_expr(e, name),
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                n += count_var_uses_expr(cond, name);
                n += count_var_uses_stmts(then_body, name);
                for (ec, eb) in elseifs {
                    n += count_var_uses_expr(ec, name);
                    n += count_var_uses_stmts(eb, name);
                }
                n += count_var_uses_stmts(else_body, name);
            }
            OutStmt::While { cond, body } | OutStmt::Repeat { body, cond } => {
                n += count_var_uses_expr(cond, name);
                n += count_var_uses_stmts(body, name);
            }
            OutStmt::ForNum {
                start,
                limit,
                step,
                body,
                ..
            } => {
                n += count_var_uses_expr(start, name);
                n += count_var_uses_expr(limit, name);
                n += count_var_uses_expr(step, name);
                n += count_var_uses_stmts(body, name);
            }
            OutStmt::ForGen { iters, body, .. } => {
                for it in iters {
                    n += count_var_uses_expr(it, name);
                }
                n += count_var_uses_stmts(body, name);
            }
            OutStmt::Irreducible { cases, .. } => {
                for (_, cb) in cases {
                    n += count_var_uses_stmts(cb, name);
                }
            }
        }
    }
    n
}

fn count_var_uses_expr(e: &OutExpr, name: &str) -> usize {
    match e {
        OutExpr::Var(n) if n == name => 1,
        OutExpr::Closure { captures, .. } => captures
            .iter()
            .map(|c| match c {
                OutCapture::Var(n) if n == name => 1,
                OutCapture::VarargRegs(ns) => ns.iter().filter(|n| *n == name).count(),
                _ => 0,
            })
            .sum(),
        OutExpr::BinOp { lhs, rhs, .. } => {
            count_var_uses_expr(lhs, name) + count_var_uses_expr(rhs, name)
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => count_var_uses_expr(val, name),
        OutExpr::Index { base, key } => {
            count_var_uses_expr(base, name) + count_var_uses_expr(key, name)
        }
        OutExpr::Call { func, args } => {
            count_var_uses_expr(func, name)
                + args.iter().map(|a| count_var_uses_expr(a, name)).sum::<usize>()
        }
        OutExpr::MethodCall { obj, args, .. } => {
            count_var_uses_expr(obj, name)
                + args.iter().map(|a| count_var_uses_expr(a, name)).sum::<usize>()
        }
        OutExpr::Table(fs) => fs
            .iter()
            .map(|(k, v)| {
                k.as_ref().map_or(0, |ke| count_var_uses_expr(ke, name))
                    + count_var_uses_expr(v, name)
            })
            .sum(),
        _ => 0,
    }
}

fn collect_global_refs_expr(e: &OutExpr, out: &mut HashSet<String>) {
    match e {
        OutExpr::Global(n) => {
            out.insert(n.clone());
        }
        OutExpr::GlobalPath(parts) => {
            if let Some(first) = parts.first() {
                out.insert(first.clone());
            }
        }
        OutExpr::Builtin(b) => {
            out.insert(b.luau_name().split('.').next().unwrap_or("").to_string());
        }
        OutExpr::Closure { captures, .. } => {
            for c in captures {
                if let OutCapture::Var(n) = c {
                    if let Some(first) = n.split('.').next() {
                        out.insert(first.to_string());
                    }
                }
            }
        }
        OutExpr::BinOp { lhs, rhs, .. } => {
            collect_global_refs_expr(lhs, out);
            collect_global_refs_expr(rhs, out);
        }
        OutExpr::UnOp { val, .. }
        | OutExpr::UnpackPack(val)
        | OutExpr::UnpackSlice(val, _) => collect_global_refs_expr(val, out),
        OutExpr::Index { base, key } => {
            collect_global_refs_expr(base, out);
            collect_global_refs_expr(key, out);
        }
        OutExpr::Call { func, args } => {
            collect_global_refs_expr(func, out);
            for a in args {
                collect_global_refs_expr(a, out);
            }
        }
        OutExpr::MethodCall { obj, args, .. } => {
            collect_global_refs_expr(obj, out);
            for a in args {
                collect_global_refs_expr(a, out);
            }
        }
        OutExpr::Table(fs) => {
            for (k, v) in fs {
                if let Some(ke) = k {
                    collect_global_refs_expr(ke, out);
                }
                collect_global_refs_expr(v, out);
            }
        }
        _ => {}
    }
}

fn collect_global_refs_stmts(stmts: &[OutStmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            OutStmt::LocalDecl(_) | OutStmt::Break | OutStmt::Continue | OutStmt::Comment(_) => {}
            OutStmt::LocalAssign { values, .. } | OutStmt::Return(values) => {
                for v in values {
                    collect_global_refs_expr(v, out);
                }
            }
            OutStmt::Assign { targets, values } => {
                for t in targets {
                    if let OutLhs::Index(b, k) = t {
                        collect_global_refs_expr(b, out);
                        collect_global_refs_expr(k, out);
                    }
                }
                for v in values {
                    collect_global_refs_expr(v, out);
                }
            }
            OutStmt::ExprCall(e) => collect_global_refs_expr(e, out),
            OutStmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                collect_global_refs_expr(cond, out);
                collect_global_refs_stmts(then_body, out);
                for (ec, eb) in elseifs {
                    collect_global_refs_expr(ec, out);
                    collect_global_refs_stmts(eb, out);
                }
                collect_global_refs_stmts(else_body, out);
            }
            OutStmt::While { cond, body } | OutStmt::Repeat { body, cond } => {
                collect_global_refs_expr(cond, out);
                collect_global_refs_stmts(body, out);
            }
            OutStmt::ForNum {
                start,
                limit,
                step,
                body,
                ..
            } => {
                collect_global_refs_expr(start, out);
                collect_global_refs_expr(limit, out);
                collect_global_refs_expr(step, out);
                collect_global_refs_stmts(body, out);
            }
            OutStmt::ForGen { iters, body, .. } => {
                for it in iters {
                    collect_global_refs_expr(it, out);
                }
                collect_global_refs_stmts(body, out);
            }
            OutStmt::Irreducible { cases, .. } => {
                for (_, cb) in cases {
                    collect_global_refs_stmts(cb, out);
                }
            }
        }
    }
}

fn loop_iter_kind(iters: &[OutExpr]) -> &'static str {
    let Some(first) = iters.first() else {
        return "generic";
    };
    if let OutExpr::Call { func, .. } = first {
        let path = callee_path(func).unwrap_or_default();
        let last = path.rsplit('.').next().unwrap_or("");
        if last == "ipairs" {
            return "ipairs";
        }
        if last == "pairs" || last == "next" {
            return "pairs";
        }
    }
    if let OutExpr::MethodCall { method, .. } = first {
        if method == "gmatch" || method == "match" || method == "gsub" {
            return "gmatch";
        }
    }
    "generic"
}

fn alloc_unique(base: &str, used: &mut HashSet<String>) -> String {
    if is_valid_luau_ident(base) && !used.contains(base) {
        used.insert(base.to_string());
        return base.to_string();
    }
    for i in 2..100_000usize {
        let cand = format!("{}{}", base, i);
        if is_valid_luau_ident(&cand) && !used.contains(&cand) {
            used.insert(cand.clone());
            return cand;
        }
    }
    // Extremely unlikely fallback
    let mut i = 1usize;
    loop {
        let cand = format!("{}_{}", base, i);
        if used.insert(cand.clone()) {
            return cand;
        }
        i += 1;
    }
}



fn rename_function_vars(sf: &mut StructuredFunc, is_root: bool, fn_alloc: &mut FnNameAlloc) {
    // -------- Pass 1: gather declared names, initializer hints, loop hints ----------
    let param_set: HashSet<String> = sf.params.iter().cloned().collect();
    let mut decl_order: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut hints: HashMap<String, VarHint> = HashMap::new();
    let mut loop_base: HashMap<String, String> = HashMap::new();

    {
        let mut ph = ParamHints::default();
        scan_param_hints_stmts(&sf.body, &param_set, &mut ph);
        for p in &sf.params {
            if is_auto_var(p) {
                if let Some(h) = ph.best_for(p) {
                    hints.insert(p.clone(), VarHint::Base(h));
                }
            }
        }
    }

    struct Walker<'a> {
        decl_order: &'a mut Vec<String>,
        seen: &'a mut HashSet<String>,
        hints: &'a mut HashMap<String, VarHint>,
        loop_base: &'a mut HashMap<String, String>,
        whole_body: &'a [OutStmt],
    }

    impl<'a> Walker<'a> {
        fn add_decl(&mut self, name: &str) {
            if self.seen.insert(name.to_string()) {
                self.decl_order.push(name.to_string());
            }
        }

        fn set_hint(&mut self, name: &str, hint: VarHint, overwrite: bool) {
            if overwrite || !self.hints.contains_key(name) {
                self.hints.insert(name.to_string(), hint);
            }
        }

        fn walk_stmts(&mut self, stmts: &[OutStmt]) {
            for s in stmts {
                match s {
                    OutStmt::LocalDecl(names) => {
                        for n in names {
                            self.add_decl(n);
                        }
                    }
                    OutStmt::LocalAssign { names, values } => {
                        let bases = infer_assign_bases(names, values);
                        for (i, n) in names.iter().enumerate() {
                            self.add_decl(n);
                            let is_closure = values.len() == 1
                                && names.len() == 1
                                && is_closure_expr(&values[0]);
                            if is_closure {
                                self.set_hint(n, VarHint::ClosureFn, true);
                            } else if let Some(Some(b)) = bases.get(i) {
                                self.set_hint(n, VarHint::Base(b.clone()), true);
                            }
                        }
                    }
                    OutStmt::Assign { targets, values } => {
                        if targets.len() == values.len() {
                            for (t, v) in targets.iter().zip(values.iter()) {
                                if let OutLhs::Var(n) = t {
                                    if is_closure_expr(v) {
                                        self.set_hint(n, VarHint::ClosureFn, false);
                                    } else if let Some(b) = infer_expr_base(v) {
                                        self.set_hint(n, VarHint::Base(b), false);
                                    }
                                }
                            }
                        } else if let (Some(OutLhs::Var(n)), Some(v)) =
                            (targets.first(), values.first())
                        {
                            if let Some(b) = infer_expr_base(v) {
                                self.set_hint(n, VarHint::Base(b), false);
                            }
                        }
                    }
                    OutStmt::If {
                        then_body,
                        elseifs,
                        else_body,
                        ..
                    } => {
                        self.walk_stmts(then_body);
                        for (_, eb) in elseifs {
                            self.walk_stmts(eb);
                        }
                        self.walk_stmts(else_body);
                    }
                    OutStmt::While { body, .. } | OutStmt::Repeat { body, .. } => {
                        self.walk_stmts(body);
                    }
                    OutStmt::ForNum {
                        var,
                        start,
                        limit,
                        step,
                        body,
                    } => {
                        self.add_decl(var);
                        let total = count_var_uses_stmts(self.whole_body, var);
                        let body_uses = count_var_uses_stmts(body, var);
                        let iter_uses = count_var_uses_expr(start, var)
                            + count_var_uses_expr(limit, var)
                            + count_var_uses_expr(step, var);
                        if total == 0 {
                            self.loop_base.insert(var.clone(), "_".to_string());
                        } else if total == body_uses && iter_uses == 0 {
                            self.loop_base
                                .entry(var.clone())
                                .or_insert_with(|| "i".to_string());
                        }
                        self.walk_stmts(body);
                    }
                    OutStmt::ForGen { vars, iters, body } => {
                        let kind = loop_iter_kind(iters);
                        let used: Vec<bool> = vars
                            .iter()
                            .map(|v| count_var_uses_stmts(body, v) > 0)
                            .collect();
                        for (i, v) in vars.iter().enumerate() {
                            self.add_decl(v);
                            let total = count_var_uses_stmts(self.whole_body, v);
                            let body_uses = count_var_uses_stmts(body, v);
                            let iter_uses: usize = iters
                                .iter()
                                .map(|it| count_var_uses_expr(it, v))
                                .sum();
                            if total == 0 {
                                self.loop_base.insert(v.clone(), "_".to_string());
                                continue;
                            }
                            // Only treat as a readable loop variable when this VM register is not
                            // also used as a general temporary elsewhere in the function.
                            if total != body_uses || iter_uses != 0 {
                                continue;
                            }
                            let base: &str = match (i, kind) {
                                (0, "ipairs") => {
                                    if used[i] { "i" } else { "_" }
                                }
                                (0, "pairs") => {
                                    if used[i] { "k" } else { "_" }
                                }
                                (0, "gmatch") => {
                                    if used[i] { "match" } else { "_" }
                                }
                                (0, "generic") => {
                                    if used[i] {
                                        if vars.len() == 1 { "item" } else { "k" }
                                    } else {
                                        "_"
                                    }
                                }
                                (1, "ipairs") => {
                                    if used[i] { "item" } else { "_" }
                                }
                                (1, _) => {
                                    if used[i] { "value" } else { "_" }
                                }
                                _ => {
                                    if used[i] { "extra" } else { "_" }
                                }
                            };
                            self.loop_base
                                .entry(v.clone())
                                .or_insert_with(|| base.to_string());
                        }
                        self.walk_stmts(body);
                    }
                    OutStmt::Irreducible { state_var, cases, .. } => {
                        self.add_decl(state_var);
                        self.loop_base
                            .entry(state_var.clone())
                            .or_insert_with(|| "state".to_string());
                        for (_, cb) in cases {
                            self.walk_stmts(cb);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut walker = Walker {
        decl_order: &mut decl_order,
        seen: &mut seen,
        hints: &mut hints,
        loop_base: &mut loop_base,
        whole_body: &sf.body,
    };
    for p in &sf.params {
        walker.add_decl(p);
    }
    walker.walk_stmts(&sf.body);

    // -------- Pass 2: allocate final names in declaration order ----------
    // Reserve identifiers referenced as globals inside this function + reserved Luau globals,
    // plus every non-auto name (kept verbatim) and all loop-variable names.
    let mut used: HashSet<String> = HashSet::new();
    for g in RESERVED_GLOBALS {
        used.insert((*g).to_string());
    }
    collect_global_refs_stmts(&sf.body, &mut used);
    for n in &fn_alloc.used {
        used.insert(n.clone());
    }
    for name in decl_order.iter() {
        if !is_auto_var(name) || is_internal_name(name) {
            used.insert(name.clone());
        }
    }

    let mut rename_map: HashMap<String, String> = HashMap::new();
    for name in &decl_order {
        if !is_auto_var(name) || is_internal_name(name) {
            continue;
        }
        if let Some(lbase) = loop_base.get(name) {
            // A loop control register may also be used as a temporary elsewhere in the function
            // (VM registers are function-wide), so the map must stay injective. Only use the
            // discard name `_` when the old name is truly unreferenced in the whole function.
            let total_refs = count_var_uses_stmts(&sf.body, name);
            let new_name = if lbase == "_" {
                if total_refs == 0 {
                    "_".to_string()
                } else {
                    alloc_unique("value", &mut used)
                }
            } else {
                alloc_unique(lbase, &mut used)
            };
            if new_name != *name {
                rename_map.insert(name.clone(), new_name);
            }
            continue;
        }
        let is_param = param_set.contains(name);
        let new_name: String = if let Some(hint) = hints.get(name) {
            match hint {
                VarHint::ClosureFn => {
                    let nn = next_global_fn_name(&mut fn_alloc.used, &mut fn_alloc.counter);
                    used.insert(nn.clone());
                    nn
                }
                VarHint::Base(b) => alloc_unique(b, &mut used),
            }
        } else if is_param {
            if is_root {
                // Keep legacy `arg1..N` names for synthetic root-level test functions.
                alloc_unique(name, &mut used)
            } else {
                alloc_unique("arg", &mut used)
            }
        } else {
            alloc_unique("v", &mut used)
        };
        if new_name != *name {
            rename_map.insert(name.clone(), new_name);
        }
    }

    if rename_map.is_empty() {
        return;
    }

    for p in &mut sf.params {
        if let Some(nn) = rename_map.get(p) {
            *p = nn.clone();
        }
    }
    for l in &mut sf.locals {
        if let Some(nn) = rename_map.get(l) {
            *l = nn.clone();
        }
    }
    crate::codegen::rename_stmt_list_vars(&mut sf.body, &rename_map);
}

const RESERVED_GLOBALS: &[&str] = &[
    "game",
    "workspace",
    "script",
    "shared",
    "_G",
    "_ENV",
    "Enum",
    "Instance",
    "UDim",
    "UDim2",
    "Vector2",
    "Vector3",
    "CFrame",
    "Color3",
    "BrickColor",
    "TweenInfo",
    "Ray",
    "Rect",
    "Region3",
    "NumberRange",
    "NumberSequence",
    "NumberSequenceKeypoint",
    "ColorSequence",
    "Font",
    "Random",
    "task",
    "os",
    "math",
    "string",
    "table",
    "coroutine",
    "bit32",
    "buffer",
    "utf8",
    "debug",
    "pcall",
    "xpcall",
    "error",
    "assert",
    "tostring",
    "tonumber",
    "pairs",
    "ipairs",
    "next",
    "select",
    "setmetatable",
    "getmetatable",
    "rawget",
    "rawset",
    "rawequal",
    "rawlen",
    "getgenv",
    "getrenv",
    "gethui",
    "getfenv",
    "setfenv",
    "identifyexecutor",
    "tick",
    "time",
    "typeof",
    "type",
    "print",
    "warn",
    "require",
    "loadstring",
    "unpack",
    "vector",
    "delay",
    "spawn",
    "wait",
];

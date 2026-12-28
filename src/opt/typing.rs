use std::collections::{HashMap, HashSet};

use crate::deser::{BuiltinId, ProtoId};
use crate::ir::{CallArgs, CallRets, ConstVal, IrFunc, IrModule, IrOp, IrVal};
use crate::opt::{find_param_base, is_valid_luau_ident, MAX_REG_RANGE};
use crate::roblox_api;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemType {
    RobloxClass(String),
    RobloxValue(String),
    RobloxEvent { owner: String, event: String },
    RobloxEnum(String),
    Buffer,
    Thread,
    Bool,
    Number,
    String,
    Table,
    Func(Option<ProtoId>),
}

#[derive(Debug, Clone, Default)]
pub struct FuncSemInfo {
    /// Semantic base-name suggestions per virtual register (before deduplication).
    pub reg_hints: HashMap<u32, String>,
    /// Inferred Roblox/Luau types per register (useful for diagnostics & downstream passes).
    pub reg_types: HashMap<u32, SemType>,
    /// Resolved parameter names for this function (from Roblox event signatures or `arg1..N`).
    pub param_names: Vec<String>,
}

/// Run two-pass module-wide Roblox Full-API-Dump semantic type inference & variable naming:
/// - Pass 1 infers types inside every function and collects `<typed_obj>.<Event>:Connect(fn_K)`
///   callback parameter hints from the Roblox Full API Dump.
/// - Pass 2 seeds event callbacks with their resolved parameter names & Roblox classes
///   (e.g., `player: Player`, `input: InputObject`, `otherPart: BasePart`, `deltaTime: number`)
///   so property/method lookups inside callbacks cascade cleanly.
pub fn infer_module_semantics(module: &IrModule) -> HashMap<ProtoId, FuncSemInfo> {
    let mut event_param_hints: HashMap<ProtoId, Vec<(String, String)>> = HashMap::new();
    let mut first_pass: HashMap<ProtoId, FuncSemInfo> = HashMap::new();

    for f in &module.funcs {
        let (info, cbs) = infer_func_semantics(f, None);
        for (pid, params) in cbs {
            event_param_hints.entry(pid).or_insert(params);
        }
        first_pass.insert(f.proto_id, info);
    }

    // Pass 2: re-infer any function that received event callback parameter hints
    for f in &module.funcs {
        if let Some(hints) = event_param_hints.get(&f.proto_id) {
            let (info, _) = infer_func_semantics(f, Some(hints.as_slice()));
            first_pass.insert(f.proto_id, info);
        }
    }

    first_pass
}

pub fn infer_func_semantics(
    func: &IrFunc,
    incoming_params: Option<&[(String, String)]>,
) -> (FuncSemInfo, Vec<(ProtoId, Vec<(String, String)>)>) {
    let mut reg_types: HashMap<u32, SemType> = HashMap::new();
    let mut reg_hints: HashMap<u32, String> = HashMap::new();
    let mut callbacks: Vec<(ProtoId, Vec<(String, String)>)> = Vec::new();

    let param_base = find_param_base(func);
    let nparams = func.num_params.min(MAX_REG_RANGE) as usize;
    let mut param_names: Vec<String> = Vec::with_capacity(nparams);
    let mut used_param_names: HashSet<String> = HashSet::new();

    for i in 0..nparams {
        let r = param_base.saturating_add(i as u32);
        let (pname, ptype) = if let Some(hints) = incoming_params {
            if let Some((hn, ht)) = hints.get(i) {
                let clean = sanitize_semantic_ident(hn).unwrap_or_else(|| format!("arg{}", i + 1));
                let ty = sem_type_from_roblox_name(ht);
                (clean, ty)
            } else {
                (format!("arg{}", i + 1), None)
            }
        } else {
            (format!("arg{}", i + 1), None)
        };
        let unique = make_unique_param(&pname, &mut used_param_names);
        param_names.push(unique);
        if let Some(ty) = ptype {
            reg_types.insert(r, ty);
        }
    }

    // Two forward passes over blocks in ID order (already RPO-compacted by simplify_cfg)
    for pass in 0..2 {
        for bb in &func.blocks {
            for (_, op) in &bb.ops {
                infer_op(
                    op,
                    &mut reg_types,
                    &mut reg_hints,
                    if pass == 1 { Some(&mut callbacks) } else { None },
                );
            }
        }
    }

    (
        FuncSemInfo {
            reg_hints,
            reg_types,
            param_names,
        },
        callbacks,
    )
}

fn infer_op(
    op: &IrOp,
    types: &mut HashMap<u32, SemType>,
    hints: &mut HashMap<u32, String>,
    mut callbacks: Option<&mut Vec<(ProtoId, Vec<(String, String)>)>>,
) {
    match op {
        IrOp::Move { dst, src } => {
            if let Some(ty) = type_of_val(src, types) {
                types.insert(*dst, ty.clone());
                if !hints.contains_key(dst) {
                    if let IrVal::Reg(sr) = src {
                        if let Some(h) = hints.get(sr).cloned() {
                            hints.insert(*dst, h);
                        }
                    } else if let Some(h) = hint_for_type(&ty, false) {
                        hints.insert(*dst, h);
                    }
                }
            }
        }
        IrOp::LoadGlobal { dst, key } => {
            if let Some(s) = extract_str(key) {
                if let Some(ty) = type_of_global_name(s) {
                    types.insert(*dst, ty);
                }
            }
        }
        IrOp::GetTable { dst, tbl, key } => {
            let Some(prop) = extract_str(key) else {
                return;
            };
            if let Some(tbl_ty) = type_of_val(tbl, types) {
                match tbl_ty {
                    SemType::RobloxClass(cls) => {
                        if roblox_api::is_event(&cls, prop) {
                            types.insert(
                                *dst,
                                SemType::RobloxEvent {
                                    owner: cls,
                                    event: prop.to_string(),
                                },
                            );
                            if !hints.contains_key(dst) {
                                if let Some(h) = sanitize_semantic_ident(&roblox_api::to_camel_case(prop)) {
                                    hints.insert(*dst, h);
                                }
                            }
                            return;
                        }
                        if let Some(prop_ty_name) = roblox_api::lookup_property_type(&cls, prop) {
                            if let Some(st) = sem_type_from_roblox_name(prop_ty_name) {
                                types.insert(*dst, st);
                            }
                            if !hints.contains_key(dst) && prop.len() >= 2 {
                                if let Some(h) = sanitize_semantic_ident(&roblox_api::to_camel_case(prop)) {
                                    hints.insert(*dst, h);
                                }
                            }
                            return;
                        }
                        // Fallback: child accessed directly by service/class name (e.g. `game.Players`, `character.Humanoid`)
                        if roblox_api::is_class(prop) {
                            let is_svc = roblox_api::is_service(prop);
                            types.insert(*dst, SemType::RobloxClass(prop.to_string()));
                            if !hints.contains_key(dst) {
                                let sugg = roblox_api::suggest_var_name_for_class(prop, is_svc);
                                if let Some(h) = sanitize_semantic_ident(&sugg) {
                                    hints.insert(*dst, h);
                                }
                            }
                        }
                    }
                    SemType::RobloxValue(vty) => {
                        if !hints.contains_key(dst) && prop.len() >= 3 {
                            if let Some(h) = sanitize_semantic_ident(&roblox_api::to_camel_case(prop)) {
                                hints.insert(*dst, h);
                            }
                        }
                        let _ = vty;
                    }
                    _ => {}
                }
            }
        }
        IrOp::MethodCall {
            obj,
            method,
            args,
            rets,
        } => {
            let arg0 = first_arg(args);
            let arg0_str = arg0.and_then(extract_str);

            // Detect `<Event>:Connect(fn_K)` / `:Once(fn_K)` / `:ConnectParallel(fn_K)`!
            if matches!(method.as_str(), "Connect" | "Once" | "ConnectParallel" | "connect") {
                if let Some(SemType::RobloxEvent { owner, event }) = type_of_val(obj, types) {
                    if let (Some(cbs), Some(a0)) = (callbacks.as_deref_mut(), arg0) {
                        if let Some(pid) = extract_proto_id(a0, types) {
                            if let Some(eparams) = roblox_api::lookup_event_params(&owner, &event) {
                                if !eparams.is_empty() {
                                    let owned: Vec<(String, String)> = eparams
                                        .iter()
                                        .map(|&(pn, pt)| (pn.to_string(), pt.to_string()))
                                        .collect();
                                    cbs.push((pid, owned));
                                }
                            }
                        }
                    }
                    if let Some(dr) = first_ret_reg(rets) {
                        types.insert(dr, SemType::RobloxValue("RBXScriptConnection".into()));
                        hints.entry(dr).or_insert_with(|| "conn".into());
                    }
                    return;
                }
            }

            let Some(dr) = first_ret_reg(rets) else {
                return;
            };

            // Well-known Roblox method idioms even when receiver type wasn't statically known
            if matches!(method.as_str(), "GetService" | "FindService") {
                if let Some(svc) = arg0_str {
                    if roblox_api::is_class(svc) || is_valid_luau_ident(svc) {
                        types.insert(dr, SemType::RobloxClass(svc.to_string()));
                        let sugg = roblox_api::suggest_var_name_for_class(svc, true);
                        if let Some(h) = sanitize_semantic_ident(&sugg) {
                            hints.insert(dr, h);
                        }
                        return;
                    }
                }
            }

            if matches!(
                method.as_str(),
                "FindFirstChild"
                    | "WaitForChild"
                    | "FindFirstChildOfClass"
                    | "FindFirstChildWhichIsA"
                    | "FindFirstAncestorOfClass"
                    | "FindFirstAncestorWhichIsA"
            ) {
                if let Some(name) = arg0_str {
                    if roblox_api::is_class(name) {
                        types.insert(dr, SemType::RobloxClass(name.to_string()));
                    } else {
                        types.insert(dr, SemType::RobloxClass("Instance".into()));
                    }
                    if !hints.contains_key(&dr) && is_valid_luau_ident(name) {
                        let sugg = roblox_api::to_camel_case(name);
                        if let Some(h) = sanitize_semantic_ident(&sugg) {
                            hints.insert(dr, h);
                        }
                    }
                    return;
                }
            }

            // Full Roblox API Dump method return type lookup with superclass inheritance!
            if let Some(SemType::RobloxClass(cls)) = type_of_val(obj, types) {
                if let Some(ret_ty_name) =
                    roblox_api::lookup_method_return_type(&cls, method, arg0_str)
                {
                    let clean_ty = ret_ty_name.trim_end_matches('?');
                    if let Some(st) = sem_type_from_roblox_name(clean_ty) {
                        types.insert(dr, st.clone());
                        if !hints.contains_key(&dr) {
                            if let Some(h) = hint_for_method_return(method, &st) {
                                hints.insert(dr, h);
                            }
                        }
                        return;
                    }
                }
            }

            // Generic method return name hints (e.g. `:GetChildren()`, `:GetLength()`, `:Clone()`, `:JSONDecode()`)
            if !hints.contains_key(&dr) {
                if let Some(h) = hint_for_generic_method(method) {
                    hints.insert(dr, h.to_string());
                }
            }
        }
        IrOp::Call { func, args, rets } => {
            let arg0_str = first_arg(args).and_then(extract_str);

            // Check `GlobalPath` constructor / stdlib calls
            if let IrVal::Const(ConstVal::GlobalPath(path)) = func {
                match path.as_slice() {
                    [a, b] if a == "Instance" && (b == "new" || b == "fromExisting") => {
                        if let Some(dr) = first_ret_reg(rets) {
                            if let Some(cls) = arg0_str {
                                types.insert(dr, SemType::RobloxClass(cls.to_string()));
                                let sugg = roblox_api::suggest_var_name_for_class(cls, false);
                                if let Some(h) = sanitize_semantic_ident(&sugg) {
                                    hints.insert(dr, h);
                                }
                            } else {
                                types.insert(dr, SemType::RobloxClass("Instance".into()));
                                hints.entry(dr).or_insert_with(|| "inst".into());
                            }
                        }
                    }
                    [a, _] if is_roblox_value_ctor(a) => {
                        if let Some(dr) = first_ret_reg(rets) {
                            types.insert(dr, SemType::RobloxValue(a.clone()));
                            if !hints.contains_key(&dr) {
                                if let Some(h) = hint_for_roblox_value(a) {
                                    hints.insert(dr, h.to_string());
                                }
                            }
                        }
                    }
                    [a] if a == "pcall" || a == "xpcall" => {
                        apply_pcall_ret_hints(rets, types, hints);
                    }
                    [a] if a == "type" || a == "typeof" => {
                        if let Some(dr) = first_ret_reg(rets) {
                            types.insert(dr, SemType::String);
                            hints.entry(dr).or_insert_with(|| "typeName".into());
                        }
                    }
                    [a] if a == "getmetatable" => {
                        if let Some(dr) = first_ret_reg(rets) {
                            types.insert(dr, SemType::Table);
                            hints.entry(dr).or_insert_with(|| "mt".into());
                        }
                    }
                    [a, b] if a == "buffer" && (b == "create" || b == "fromstring") => {
                        if let Some(dr) = first_ret_reg(rets) {
                            types.insert(dr, SemType::Buffer);
                            hints.entry(dr).or_insert_with(|| "buf".into());
                        }
                    }
                    [a, b] if (a == "coroutine" && b == "create") || (a == "task" && b == "spawn") => {
                        if let Some(dr) = first_ret_reg(rets) {
                            types.insert(dr, SemType::Thread);
                            hints.entry(dr).or_insert_with(|| "thread".into());
                        }
                    }
                    [a, b] if a == "utf8" && (b == "nfdnormalize" || b == "nfcnormalize") => {
                        if let Some(dr) = first_ret_reg(rets) {
                            types.insert(dr, SemType::String);
                            hints.entry(dr).or_insert_with(|| "normalized".into());
                        }
                    }
                    _ => {}
                }
            } else if let IrVal::Const(ConstVal::Builtin(bid)) = func {
                apply_builtin_ret_hints(*bid, rets, types, hints);
            }
        }
        IrOp::BuiltinCall {
            dst: Some(dr),
            builtin,
            ..
        } => {
            apply_builtin_ret_hints(*builtin, &CallRets::Single(*dr), types, hints);
        }
        IrOp::NewClosure { dst, proto_id, .. } => {
            types.insert(*dst, SemType::Func(Some(*proto_id)));
        }
        IrOp::NewTable { dst } => {
            types.insert(*dst, SemType::Table);
        }
        _ => {}
    }
}

fn type_of_val(v: &IrVal, types: &HashMap<u32, SemType>) -> Option<SemType> {
    match v {
        IrVal::Reg(r) => types.get(r).cloned(),
        IrVal::Const(ConstVal::GlobalPath(parts)) => {
            if parts.len() == 1 {
                type_of_global_name(&parts[0])
            } else if parts.len() == 2 && parts[0] == "Enum" {
                Some(SemType::RobloxEnum(parts[1].clone()))
            } else {
                None
            }
        }
        IrVal::Const(ConstVal::ProtoRef(pid)) => Some(SemType::Func(Some(*pid))),
        IrVal::Const(ConstVal::Bool(_)) => Some(SemType::Bool),
        IrVal::Const(ConstVal::Num(_)) => Some(SemType::Number),
        IrVal::Const(ConstVal::Str(_)) => Some(SemType::String),
        _ => None,
    }
}

fn type_of_global_name(name: &str) -> Option<SemType> {
    match name {
        "game" => Some(SemType::RobloxClass("DataModel".into())),
        "workspace" => Some(SemType::RobloxClass("Workspace".into())),
        "script" => Some(SemType::RobloxClass("LuaSourceContainer".into())),
        _ => None,
    }
}

fn sem_type_from_roblox_name(name: &str) -> Option<SemType> {
    let clean = name.trim_end_matches('?');
    if roblox_api::is_class(clean) {
        return Some(SemType::RobloxClass(clean.to_string()));
    }
    if roblox_api::is_enum(clean) {
        return Some(SemType::RobloxEnum(clean.to_string()));
    }
    match clean {
        "bool" => Some(SemType::Bool),
        "int" | "int64" | "float" | "double" => Some(SemType::Number),
        "string" | "Content" | "ContentId" | "ProtectedString" => Some(SemType::String),
        "buffer" => Some(SemType::Buffer),
        "Array" | "Dictionary" | "Map" | "Instances" | "Objects" => Some(SemType::Table),
        "UDim"
        | "UDim2"
        | "Vector2"
        | "Vector3"
        | "CFrame"
        | "CoordinateFrame"
        | "Color3"
        | "BrickColor"
        | "TweenInfo"
        | "Ray"
        | "Rect"
        | "Region3"
        | "NumberRange"
        | "Path2DControlPoint"
        | "RaycastResult"
        | "RBXScriptConnection"
        | "RBXScriptSignal"
        | "DateTime"
        | "Font" => Some(SemType::RobloxValue(clean.to_string())),
        _ => None,
    }
}

fn is_roblox_value_ctor(s: &str) -> bool {
    matches!(
        s,
        "UDim"
            | "UDim2"
            | "Vector2"
            | "Vector3"
            | "CFrame"
            | "Color3"
            | "BrickColor"
            | "TweenInfo"
            | "Ray"
            | "Rect"
            | "Region3"
            | "NumberRange"
            | "NumberSequence"
            | "ColorSequence"
            | "Path2DControlPoint"
            | "PathWaypoint"
            | "RaycastParams"
            | "OverlapParams"
            | "Font"
            | "DateTime"
            | "Random"
            | "PhysicalProperties"
    )
}

fn hint_for_roblox_value(vty: &str) -> Option<&'static str> {
    Some(match vty {
        "UDim" => "udim",
        "UDim2" => "udim2",
        "Vector2" => "vec2",
        "Vector3" => "vec3",
        "CFrame" | "CoordinateFrame" => "cf",
        "Color3" => "color",
        "BrickColor" => "brickColor",
        "TweenInfo" => "tweenInfo",
        "Ray" => "ray",
        "Rect" => "rect",
        "Region3" => "region",
        "NumberRange" => "numRange",
        "Path2DControlPoint" => "controlPoint",
        "RaycastParams" => "raycastParams",
        "OverlapParams" => "overlapParams",
        "RaycastResult" => "rayResult",
        "RBXScriptConnection" => "conn",
        "RBXScriptSignal" => "signal",
        "DateTime" => "dateTime",
        "Font" => "font",
        _ => return None,
    })
}

fn hint_for_type(ty: &SemType, is_svc: bool) -> Option<String> {
    match ty {
        SemType::RobloxClass(cls) => {
            if cls == "Instance" || cls == "Object" {
                return None;
            }
            sanitize_semantic_ident(&roblox_api::suggest_var_name_for_class(cls, is_svc))
        }
        SemType::RobloxValue(v) => hint_for_roblox_value(v).map(|s| s.to_string()),
        SemType::Buffer => Some("buf".into()),
        SemType::Thread => Some("thread".into()),
        _ => None,
    }
}

fn hint_for_method_return(method: &str, st: &SemType) -> Option<String> {
    if let Some(g) = hint_for_generic_method(method) {
        return Some(g.to_string());
    }
    hint_for_type(st, false)
}

fn hint_for_generic_method(method: &str) -> Option<&'static str> {
    Some(match method {
        "GetChildren" => "children",
        "GetDescendants" => "descendants",
        "GetPlayers" => "players",
        "GetMouse" => "mouse",
        "GetLength" => "length",
        "GetPivot" => "pivot",
        "GetBoundingBox" => "bounds",
        "GetPropertyChangedSignal" => "propSignal",
        "GetAttribute" => "attr",
        "GetAttributes" => "attrs",
        "GetTagged" => "tagged",
        "GetTags" => "tags",
        "JSONDecode" => "decoded",
        "JSONEncode" => "encoded",
        "HttpGet" | "GetAsync" => "response",
        "Create" => "created",
        "Clone" => "cloned",
        "Raycast" => "rayResult",
        "IsA" => "isMatch",
        "IsKeyDown" => "isKeyDown",
        _ => return None,
    })
}

fn apply_pcall_ret_hints(
    rets: &CallRets,
    types: &mut HashMap<u32, SemType>,
    hints: &mut HashMap<u32, String>,
) {
    match rets {
        CallRets::Single(r0) => {
            types.insert(*r0, SemType::Bool);
            hints.entry(*r0).or_insert_with(|| "ok".into());
        }
        CallRets::Multi(rs) => {
            if let Some(&r0) = rs.first() {
                types.insert(r0, SemType::Bool);
                hints.entry(r0).or_insert_with(|| "ok".into());
            }
            if let Some(&r1) = rs.get(1) {
                hints.entry(r1).or_insert_with(|| "result".into());
            }
        }
        _ => {}
    }
}

fn apply_builtin_ret_hints(
    bid: BuiltinId,
    rets: &CallRets,
    types: &mut HashMap<u32, SemType>,
    hints: &mut HashMap<u32, String>,
) {
    match bid {
        BuiltinId::Pcall | BuiltinId::Xpcall => apply_pcall_ret_hints(rets, types, hints),
        BuiltinId::Type | BuiltinId::Typeof => {
            if let Some(dr) = first_ret_reg(rets) {
                types.insert(dr, SemType::String);
                hints.entry(dr).or_insert_with(|| "typeName".into());
            }
        }
        BuiltinId::Getmetatable => {
            if let Some(dr) = first_ret_reg(rets) {
                types.insert(dr, SemType::Table);
                hints.entry(dr).or_insert_with(|| "mt".into());
            }
        }
        BuiltinId::BufferCreate | BuiltinId::BufferFromstring => {
            if let Some(dr) = first_ret_reg(rets) {
                types.insert(dr, SemType::Buffer);
                hints.entry(dr).or_insert_with(|| "buf".into());
            }
        }
        BuiltinId::CoroutineCreate => {
            if let Some(dr) = first_ret_reg(rets) {
                types.insert(dr, SemType::Thread);
                hints.entry(dr).or_insert_with(|| "thread".into());
            }
        }
        BuiltinId::Vector2New => {
            if let Some(dr) = first_ret_reg(rets) {
                types.insert(dr, SemType::RobloxValue("Vector2".into()));
                hints.entry(dr).or_insert_with(|| "vec2".into());
            }
        }
        BuiltinId::Vector3New | BuiltinId::VectorCreate => {
            if let Some(dr) = first_ret_reg(rets) {
                types.insert(dr, SemType::RobloxValue("Vector3".into()));
                hints.entry(dr).or_insert_with(|| "vec3".into());
            }
        }
        BuiltinId::UDim2New => {
            if let Some(dr) = first_ret_reg(rets) {
                types.insert(dr, SemType::RobloxValue("UDim2".into()));
                hints.entry(dr).or_insert_with(|| "udim2".into());
            }
        }
        BuiltinId::CFrameNew => {
            if let Some(dr) = first_ret_reg(rets) {
                types.insert(dr, SemType::RobloxValue("CFrame".into()));
                hints.entry(dr).or_insert_with(|| "cf".into());
            }
        }
        BuiltinId::Color3New | BuiltinId::Color3FromRgb | BuiltinId::Color3FromHsv => {
            if let Some(dr) = first_ret_reg(rets) {
                types.insert(dr, SemType::RobloxValue("Color3".into()));
                hints.entry(dr).or_insert_with(|| "color".into());
            }
        }
        _ => {}
    }
}

fn first_arg(args: &CallArgs) -> Option<&IrVal> {
    match args {
        CallArgs::Fixed(vs) => vs.first(),
        CallArgs::RangeWithPack { fixed, .. } => fixed.first(),
        _ => None,
    }
}

fn first_ret_reg(rets: &CallRets) -> Option<u32> {
    match rets {
        CallRets::Single(r) => Some(*r),
        CallRets::Multi(rs) => rs.first().copied(),
        CallRets::Range { base, count } if *count >= 1 => Some(*base),
        _ => None,
    }
}

fn extract_str(v: &IrVal) -> Option<&str> {
    if let IrVal::Const(ConstVal::Str(bs)) = v {
        std::str::from_utf8(bs).ok()
    } else {
        None
    }
}

fn extract_proto_id(v: &IrVal, types: &HashMap<u32, SemType>) -> Option<ProtoId> {
    match v {
        IrVal::Const(ConstVal::ProtoRef(pid)) => Some(*pid),
        IrVal::Reg(r) => match types.get(r) {
            Some(SemType::Func(Some(pid))) => Some(*pid),
            _ => None,
        },
        _ => None,
    }
}

/// Ensure a semantic variable name is a valid Luau identifier and never shadows standard
/// Roblox/Luau globals or libraries (so `string.format` or `game:GetService` stays unshadowed!).
pub fn is_reserved_global_name(s: &str) -> bool {
    matches!(
        s,
        "game"
            | "workspace"
            | "script"
            | "shared"
            | "_G"
            | "_ENV"
            | "_VERSION"
            | "Enum"
            | "Instance"
            | "UDim"
            | "UDim2"
            | "Vector2"
            | "Vector3"
            | "CFrame"
            | "Color3"
            | "BrickColor"
            | "TweenInfo"
            | "Ray"
            | "Rect"
            | "Region3"
            | "NumberRange"
            | "NumberSequence"
            | "ColorSequence"
            | "Path2DControlPoint"
            | "PathWaypoint"
            | "RaycastParams"
            | "OverlapParams"
            | "Font"
            | "DateTime"
            | "Random"
            | "task"
            | "string"
            | "table"
            | "math"
            | "bit32"
            | "buffer"
            | "utf8"
            | "coroutine"
            | "os"
            | "debug"
            | "type"
            | "typeof"
            | "tonumber"
            | "tostring"
            | "pcall"
            | "xpcall"
            | "select"
            | "pairs"
            | "ipairs"
            | "next"
            | "rawget"
            | "rawset"
            | "rawequal"
            | "rawlen"
            | "getmetatable"
            | "setmetatable"
            | "assert"
            | "error"
            | "print"
            | "warn"
            | "require"
            | "unpack"
            | "getfenv"
            | "setfenv"
            | "tick"
            | "time"
            | "wait"
            | "spawn"
            | "delay"
            | "loadstring"
    )
}

pub fn sanitize_semantic_ident(raw: &str) -> Option<String> {
    if raw.is_empty() || raw.len() > 36 {
        return None;
    }
    let clean = match raw {
        "string" => "str".to_string(),
        "table" => "tbl".to_string(),
        "buffer" => "buf".to_string(),
        "type" => "typeName".to_string(),
        "next" => "nextVal".to_string(),
        "error" => "err".to_string(),
        "script" => "scriptInst".to_string(),
        "workspace" => "workspaceInst".to_string(),
        "game" => "gameInst".to_string(),
        "math" => "mathVal".to_string(),
        "task" => "taskVal".to_string(),
        "print" => "printVal".to_string(),
        "pairs" => "pairsVal".to_string(),
        "select" => "selectVal".to_string(),
        "time" => "timeVal".to_string(),
        "wait" => "waitVal".to_string(),
        "delay" => "delayVal".to_string(),
        "spawn" => "spawnVal".to_string(),
        other if is_reserved_global_name(other) => format!("{}Val", other),
        other => other.to_string(),
    };
    if is_valid_luau_ident(&clean) {
        Some(clean)
    } else {
        None
    }
}

fn make_unique_param(base: &str, used: &mut HashSet<String>) -> String {
    if used.insert(base.to_string()) {
        return base.to_string();
    }
    for i in 2..1000 {
        let cand = format!("{}_{}", base, i);
        if used.insert(cand.clone()) {
            return cand;
        }
    }
    format!("{}_p", base)
}

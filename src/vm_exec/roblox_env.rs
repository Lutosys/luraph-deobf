use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

thread_local! {
    static BUILTIN_GAME_ID: Cell<u64> = Cell::new(0);
}

/// Sets a built-in game profile's DataModel.GameId for subsequent Stage-2.5 environments
/// on the current worker thread (keeps parallel corpus jobs isolated).
pub fn set_builtin_game_id(id: Option<u64>) {
    BUILTIN_GAME_ID.with(|cell| cell.set(id.unwrap_or(0)));
}

fn resolve_data_model_place_id() -> u64 {
    std::env::var("LURAPH_PLACE_ID").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn resolve_data_model_game_id() -> u64 {
    if let Ok(raw) = std::env::var("LURAPH_GAME_ID") {
        if let Ok(v) = raw.parse::<u64>() {
            return v;
        }
    }
    BUILTIN_GAME_ID.with(|cell| cell.get())
}

use crate::cfg::unicode_norm::{nfc_normalize, nfd_normalize};
use crate::deser::builtins::{arg_num, arg_str, arg_table};
use crate::deser::{BuiltinId, EvalError, Evaluator, LuaTable, RobloxConst, Val};
use crate::luau::ast::BinOp;

#[derive(Debug, Clone, Copy)]
pub enum HostFnKind {
    // debug.*
    DebugInfo,
    DebugTraceback,
    // utf8.*
    Utf8NfcNormalize,
    Utf8NfdNormalize,
    Utf8Char,
    Utf8Codepoint,
    Utf8Len,
    Utf8Offset,
    Utf8Codes,
    Utf8CodesIter,
    Utf8Graphemes,
    Utf8GraphemesIter(u64),
    StringGmatchIter(u64),
    // task.*
    TaskSpawn,
    TaskDefer,
    TaskDelay,
    TaskCancel,
    TaskWait,
    Print,
    Warn,
    // Executor globals (enabled only on automatic retry when a script requires them)
    Getgenv,
    Getrenv,
    Clonefunction,
    ClonedFn(u64),
    Getrawmetatable,
    Setrawmetatable,
    Setreadonly,
    Isreadonly,
    IdentifyExecutor,
    DebugGetinfo,
    Islclosure,
    Iscclosure,
    HttpRequest,
    // Instance / game / Path2D
    InstanceNew,
    GameGetService,
    GameFindService,
    InstanceDestroy,
    InstanceGetChildren,
    InstanceIsA,
    InstanceGetFullName,
    InstanceIsDescendantOf,
    InstanceIsAncestorOf,
    InstanceFindFirstChild,
    InstanceFindFirstChildOfClass,
    InstanceFindFirstChildWhichIsA,
    InstanceGetDescendants,
    InstanceClone,
    InstanceAddTag,
    InstanceRemoveTag,
    InstanceHasTag,
    InstanceGetTags,
    InstanceSetAttribute,
    InstanceGetAttribute,
    InstanceGetAttributes,
    InstanceWaitForChild,
    InstanceQueryDescendants,
    InstanceFindFirstAncestor,
    InstanceFindFirstAncestorOfClass,
    InstanceFindFirstAncestorWhichIsA,
    InstanceClearAllChildren,
    InstanceGetPropertyChangedSignal,
    InstanceGetAttributeChangedSignal,
    InstanceGetStyledPropertyChangedSignal,
    InstanceGetDebugId,
    CollectionGetTagged,
    SignalConnect,
    SignalOnce,
    SignalWait,
    ConnectionDisconnect,
    RunServiceIsStudio,
    RunServiceIsServer,
    RunServiceIsClient,
    Path2DSetControlPoints,
    Path2DGetControlPoints,
    Path2DGetControlPoint,
    Path2DUpdateControlPoint,
    Path2DInsertControlPoint,
    Path2DRemoveControlPoint,
    Path2DGetMaxControlPoints,
    Path2DGetSegmentCount,
    Path2DGetLength,
    Path2DGetPositionOnCurve,
    Path2DGetPositionOnCurveArcLength,
    Path2DGetTangentOnCurve,
    Path2DGetTangentOnCurveArcLength,
    Path2DGetBoundingRect,
    Path2DControlPointNew,
    // Vector3 / Vector2 / UDim2 / CFrame / Random / Enum
    Vector3FromAxis,
    Vector3FromNormalId,
    Vec3Method(&'static str),
    Vec2Method(&'static str),
    UDim2Method(&'static str),
    CFrameCtor(&'static str),
    CFrameMethod(&'static str),
    RandomNew,
    RandomMethod(&'static str),
    EnumFromValue,
    EnumFromName,
    EnumGetEnumItems,
    EnumItemIsA,
    MathExtra(&'static str),
    StdStub(&'static str),
    // Generic Roblox Instance method stub preserving canonical method name & `self` check
    GenericMethod(&'static str),
    // Generic no-op / identity stub for harmless method calls on mocks
    NoopMethod,
    /// Probe-mode permissive object: indexing/calling it returns itself.
    ProbeProxy,
}

#[derive(Debug, Clone, Copy)]
pub struct Path2DCP {
    pub pos: (f64, f64, f64, f64),
    pub lt: (f64, f64, f64, f64),
    pub rt: (f64, f64, f64, f64),
}

#[derive(Debug, Clone)]
pub struct MockInstance {
    pub class_name: String,
    pub name: String,
    pub parent: Option<u64>,
    pub size: (f64, f64, f64, f64),
    pub position: (f64, f64, f64, f64),
    pub control_points: Vec<Path2DCP>,
    pub children: Vec<u64>,
    pub tags: Vec<String>,
    pub attributes: Vec<(String, Val)>,
    pub destroyed: bool,
}

pub struct RobloxEnv {
    pub env_table: Rc<RefCell<LuaTable>>,
    pub host_fns: HashMap<u64, HostFnKind>,
    pub instances: HashMap<u64, MockInstance>,
    pub instance_vals: HashMap<u64, Val>,
    pub services: HashMap<String, Val>,
    pub game_id: u64,
    pub data_model_game_id: u64,
    pub data_model_place_id: u64,
    pub game_val: Val,
    pub workspace_val: Val,
    pub enum_root_id: u64,
    pub enum_types: HashMap<u64, String>,
    pub enum_type_vals: HashMap<String, Val>,
    pub enum_items: HashMap<u64, (String, String, i64)>,
    pub enum_item_vals: HashMap<(String, String), Val>,
    pub path2d_cps: HashMap<u64, Path2DCP>,
    pub random_states: HashMap<u64, u64>,
    pub cframes: HashMap<u64, [f64; 12]>,
    pub grapheme_iters: HashMap<u64, (Vec<u8>, usize, usize)>,
    pub gmatch_iters: HashMap<u64, (Vec<u8>, Vec<u8>, usize)>,
    pub signals: HashMap<u64, (u64, String)>,
    pub connections: HashMap<u64, bool>,
    // Cached method HostFn values so `obj.Method == obj.Method` and identity is stable!
    pub method_cache: HashMap<(&'static str, &'static str), Val>,
    /// Captured `print(...)` / `warn(...)` messages emitted during bootstrap
    pub output_log: Vec<String>,
    pub probe_proxy_val: Option<Val>,
    /// Separate `getrenv()` table & cloned-function targets for executor-targeted scripts
    pub renv_table: Option<Rc<RefCell<LuaTable>>>,
    pub cloned_fns: HashMap<u64, Val>,
}

impl RobloxEnv {
    pub fn new(ev: &mut Evaluator) -> Self {
        let env_id = ev.next_id();
        let env_table = Rc::new(RefCell::new(LuaTable::new(env_id)));

        let game_id = ev.next_id();
        let game_tbl = Rc::new(RefCell::new(LuaTable::new(game_id)));
        let _ = game_tbl.borrow_mut().raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(b"Ugc".to_vec()));
        let _ = game_tbl.borrow_mut().raw_set(Val::str_from(b"ClassName".to_vec()), Val::str_from(b"DataModel".to_vec()));
        let game_val = Val::Userdata(game_id, "Instance", game_tbl);

        let ws_id = ev.next_id();
        let ws_tbl = Rc::new(RefCell::new(LuaTable::new(ws_id)));
        let _ = ws_tbl.borrow_mut().raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(b"Workspace".to_vec()));
        let _ = ws_tbl.borrow_mut().raw_set(Val::str_from(b"ClassName".to_vec()), Val::str_from(b"Workspace".to_vec()));
        let workspace_val = Val::Userdata(ws_id, "Instance", ws_tbl);

        let enum_root_id = ev.next_id();

        let mut env = Self {
            env_table,
            host_fns: HashMap::new(),
            instances: HashMap::new(),
            instance_vals: HashMap::new(),
            services: HashMap::new(),
            game_id,
            data_model_game_id: resolve_data_model_game_id(),
            data_model_place_id: resolve_data_model_place_id(),
            game_val: game_val.clone(),
            workspace_val: workspace_val.clone(),
            enum_root_id,
            enum_types: HashMap::new(),
            enum_type_vals: HashMap::new(),
            enum_items: HashMap::new(),
            enum_item_vals: HashMap::new(),
            path2d_cps: HashMap::new(),
            random_states: HashMap::new(),
            cframes: HashMap::new(),
            grapheme_iters: HashMap::new(),
            gmatch_iters: HashMap::new(),
            signals: HashMap::new(),
            connections: HashMap::new(),
            method_cache: HashMap::new(),
            output_log: Vec::new(),
            probe_proxy_val: None,
            renv_table: None,
            cloned_fns: HashMap::new(),
        };

        env.instances.insert(
            game_id,
            MockInstance {
                class_name: "DataModel".into(),
                name: "Ugc".into(),
                parent: None,
                size: (0.0, 0.0, 0.0, 0.0),
                position: (0.0, 0.0, 0.0, 0.0),
                control_points: Vec::new(),
                children: vec![ws_id],
                tags: Vec::new(),
                attributes: Vec::new(),
                destroyed: false,
            },
        );
        env.instances.insert(
            ws_id,
            MockInstance {
                class_name: "Workspace".into(),
                name: "Workspace".into(),
                parent: Some(game_id),
                size: (0.0, 0.0, 0.0, 0.0),
                position: (0.0, 0.0, 0.0, 0.0),
                control_points: Vec::new(),
                children: Vec::new(),
                tags: Vec::new(),
                attributes: Vec::new(),
                destroyed: false,
            },
        );

        env.instance_vals.insert(game_id, game_val);
        env.instance_vals.insert(ws_id, workspace_val);

        env.populate_globals(ev);
        env
    }

    pub fn alloc_host_fn(&mut self, ev: &mut Evaluator, name: &'static str, kind: HostFnKind) -> Val {
        let id = ev.next_id();
        self.host_fns.insert(id, kind);
        Val::HostFn(id, name)
    }

    pub fn cached_method(
        &mut self,
        ev: &mut Evaluator,
        owner: &'static str,
        name: &'static str,
        kind: HostFnKind,
    ) -> Val {
        if let Some(v) = self.method_cache.get(&(owner, name)) {
            return v.clone();
        }
        let v = self.alloc_host_fn(ev, name, kind);
        self.method_cache.insert((owner, name), v.clone());
        v
    }

    fn set_global(&self, name: &str, val: Val) {
        let _ = self
            .env_table
            .borrow_mut()
            .raw_set(Val::str_from(name.as_bytes().to_vec()), val);
    }

    fn populate_globals(&mut self, ev: &mut Evaluator) {
        // 1. Standard Luau globals (matching Evaluator)
        let std_fns = [
            "pcall", "xpcall", "error", "assert", "type", "typeof", "tonumber", "tostring",
            "select", "next", "pairs", "ipairs", "unpack", "rawget", "rawset", "rawequal",
            "rawlen", "getmetatable", "setmetatable", "getfenv", "setfenv", "loadstring",
            "newproxy",
        ];
        for name in std_fns {
            if let Some(bid) = BuiltinId::from_name(name) {
                self.set_global(name, Val::Builtin(bid));
            }
        }
        self.set_global("_VERSION", Val::str_from(b"Luau".to_vec()));
        self.set_global("_G", Val::Table(self.env_table.clone()));
        self.set_global("shared", ev.new_table_val());
        let f_print = self.alloc_host_fn(ev, "print", HostFnKind::Print);
        let f_warn = self.alloc_host_fn(ev, "warn", HostFnKind::Warn);
        let f_tick = self.alloc_host_fn(ev, "tick", HostFnKind::StdStub("clock"));
        let f_wait = self.alloc_host_fn(ev, "wait", HostFnKind::TaskWait);
        self.set_global("print", f_print);
        self.set_global("warn", f_warn);
        self.set_global("tick", f_tick);
        self.set_global("wait", f_wait);

        // 2. Standard Luau library tables (NO metatable!)
        let std_libs: &[(&str, &[&str])] = &[
            (
                "buffer",
                &[
                    "create", "fromstring", "tostring", "len", "readi8", "readu8", "readi16",
                    "readu16", "readi32", "readu32", "readf32", "readf64", "writei8", "writeu8",
                    "writei16", "writeu16", "writei32", "writeu32", "writef32", "writef64",
                    "readstring", "writestring", "copy", "fill", "readbits", "writebits",
                ],
            ),
            (
                "bit32",
                &[
                    "bxor", "band", "bor", "bnot", "lshift", "rshift", "arshift", "lrotate",
                    "rrotate", "extract", "replace", "btest", "countlz", "countrz", "byteswap",
                ],
            ),
            (
                "table",
                &[
                    "create", "move", "pack", "unpack", "concat", "insert", "remove", "clear",
                    "clone", "find", "sort", "maxn", "getn",
                ],
            ),
            (
                "string",
                &[
                    "byte", "char", "sub", "gsub", "match", "gmatch", "find", "rep", "format",
                    "pack", "unpack", "packsize", "len", "lower", "upper", "reverse", "split",
                ],
            ),
            (
                "math",
                &[
                    "floor", "ceil", "abs", "min", "max", "sqrt", "pow", "fmod", "modf", "ldexp",
                    "frexp", "log", "exp", "sin", "cos", "tan", "clamp", "round", "sign",
                ],
            ),
            (
                "coroutine",
                &[
                    "create", "wrap", "resume", "yield", "status", "close", "isyieldable",
                    "running",
                ],
            ),
            ("vector", &["create"]),
            ("Vector2", &["new"]),
            ("Color3", &["new", "fromRGB", "fromHSV"]),
            ("UDim", &["new"]),
            ("UDim2", &["new"]),
            ("Rect", &["new"]),
        ];

        for &(lib_name, methods) in std_libs {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            for &m in methods {
                let full = format!("{}.{}", lib_name, m);
                if let Some(bid) = BuiltinId::from_name(&full) {
                    let _ = tbl.raw_set(Val::str_from(m.as_bytes().to_vec()), Val::Builtin(bid));
                }
            }
            if lib_name == "math" {
                let extra_math: &[&'static str] = &[
                    "acos", "asin", "atan", "atan2", "cosh", "deg", "log10", "rad", "sinh",
                    "tanh", "random", "randomseed", "noise", "map", "lerp", "isnan", "isinf",
                    "isfinite",
                ];
                for &m in extra_math {
                    let f = self.alloc_host_fn(ev, m, HostFnKind::MathExtra(m));
                    let _ = tbl.raw_set(Val::str_from(m.as_bytes().to_vec()), f);
                }
                let _ = tbl.raw_set(Val::str_from(b"huge".to_vec()), Val::Num(f64::INFINITY));
                let _ = tbl.raw_set(Val::str_from(b"pi".to_vec()), Val::Num(std::f64::consts::PI));
            } else if lib_name == "table" {
                for &m in &["foreach", "foreachi", "freeze", "isfrozen"] {
                    let f = self.alloc_host_fn(ev, m, HostFnKind::StdStub(m));
                    let _ = tbl.raw_set(Val::str_from(m.as_bytes().to_vec()), f);
                }
            } else if lib_name == "vector" {
                for &m in &[
                    "abs", "angle", "ceil", "clamp", "cross", "dot", "floor", "lerp",
                    "magnitude", "max", "min", "normalize", "sign",
                ] {
                    let f = self.alloc_host_fn(ev, m, HostFnKind::StdStub(m));
                    let _ = tbl.raw_set(Val::str_from(m.as_bytes().to_vec()), f);
                }
                let _ = tbl.raw_set(
                    Val::str_from(b"zero".to_vec()),
                    Val::Roblox(RobloxConst::Vector(0.0, 0.0, 0.0)),
                );
                let _ = tbl.raw_set(
                    Val::str_from(b"one".to_vec()),
                    Val::Roblox(RobloxConst::Vector(1.0, 1.0, 1.0)),
                );
            }
            self.set_global(lib_name, Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // os library
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            for &m in &["clock", "date", "difftime", "time"] {
                let f = self.alloc_host_fn(ev, m, HostFnKind::StdStub(m));
                let _ = tbl.raw_set(Val::str_from(m.as_bytes().to_vec()), f);
            }
            self.set_global("os", Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // 3. Vector3 library (plain table, NO metatable, passes fn_7!)
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let _ = tbl.raw_set(Val::str_from(b"new".to_vec()), Val::Builtin(BuiltinId::Vector3New));
            let f_axis = self.alloc_host_fn(ev, "FromAxis", HostFnKind::Vector3FromAxis);
            let f_norm = self.alloc_host_fn(ev, "FromNormalId", HostFnKind::Vector3FromNormalId);
            let _ = tbl.raw_set(Val::str_from(b"FromAxis".to_vec()), f_axis);
            let _ = tbl.raw_set(Val::str_from(b"FromNormalId".to_vec()), f_norm);
            let _ = tbl.raw_set(Val::str_from(b"zero".to_vec()), Val::Roblox(RobloxConst::Vector3(0.0, 0.0, 0.0)));
            let _ = tbl.raw_set(Val::str_from(b"one".to_vec()), Val::Roblox(RobloxConst::Vector3(1.0, 1.0, 1.0)));
            let _ = tbl.raw_set(Val::str_from(b"xAxis".to_vec()), Val::Roblox(RobloxConst::Vector3(1.0, 0.0, 0.0)));
            let _ = tbl.raw_set(Val::str_from(b"yAxis".to_vec()), Val::Roblox(RobloxConst::Vector3(0.0, 1.0, 0.0)));
            let _ = tbl.raw_set(Val::str_from(b"zAxis".to_vec()), Val::Roblox(RobloxConst::Vector3(0.0, 0.0, 1.0)));
            self.set_global("Vector3", Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // 4. CFrame library (plain table, NO metatable!)
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let ctors = [
                "new",
                "Angles",
                "fromEulerAnglesXYZ",
                "fromEulerAnglesYXZ",
                "fromEulerAngles",
                "fromOrientation",
                "fromAxisAngle",
                "fromRotationBetweenVectors",
                "fromMatrix",
                "lookAt",
                "lookAlong",
            ];
            for &name in &ctors {
                let f = self.alloc_host_fn(ev, name, HostFnKind::CFrameCtor(name));
                let _ = tbl.raw_set(Val::str_from(name.as_bytes().to_vec()), f);
            }
            let ident = self.new_cframe(ev, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
            let _ = tbl.raw_set(Val::str_from(b"identity".to_vec()), ident);
            self.set_global("CFrame", Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // 5. Random library (plain table, NO metatable!)
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let f = self.alloc_host_fn(ev, "new", HostFnKind::RandomNew);
            let _ = tbl.raw_set(Val::str_from(b"new".to_vec()), f);
            self.set_global("Random", Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // 6. Instance & Path2DControlPoint libraries (plain tables, NO metatable!)
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let f = self.alloc_host_fn(ev, "new", HostFnKind::InstanceNew);
            let _ = tbl.raw_set(Val::str_from(b"new".to_vec()), f);
            self.set_global("Instance", Val::Table(Rc::new(RefCell::new(tbl))));
        }
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let f = self.alloc_host_fn(ev, "new", HostFnKind::Path2DControlPointNew);
            let _ = tbl.raw_set(Val::str_from(b"new".to_vec()), f);
            self.set_global("Path2DControlPoint", Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // 7. debug library
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let f_info = self.alloc_host_fn(ev, "info", HostFnKind::DebugInfo);
            let f_tb = self.alloc_host_fn(ev, "traceback", HostFnKind::DebugTraceback);
            let _ = tbl.raw_set(Val::str_from(b"info".to_vec()), f_info);
            let _ = tbl.raw_set(Val::str_from(b"traceback".to_vec()), f_tb);
            for &m in &[
                "profilebegin",
                "profileend",
                "setmemorycategory",
                "resetmemorycategory",
                "getmemorycategory",
                "dumpcodesize",
                "dumpheap",
                "dumprefs",
                "loadmodule",
            ] {
                let f = self.alloc_host_fn(ev, m, HostFnKind::StdStub(m));
                let _ = tbl.raw_set(Val::str_from(m.as_bytes().to_vec()), f);
            }
            self.set_global("debug", Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // 8. utf8 library (ALL standard Luau keys so fn_9 FNV-1a table check passes 100%!)
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let entries: &[(&'static str, HostFnKind)] = &[
                ("nfcnormalize", HostFnKind::Utf8NfcNormalize),
                ("nfdnormalize", HostFnKind::Utf8NfdNormalize),
                ("char", HostFnKind::Utf8Char),
                ("codepoint", HostFnKind::Utf8Codepoint),
                ("len", HostFnKind::Utf8Len),
                ("offset", HostFnKind::Utf8Offset),
                ("codes", HostFnKind::Utf8Codes),
                ("graphemes", HostFnKind::Utf8Graphemes),
            ];
            for &(name, kind) in entries {
                let f = self.alloc_host_fn(ev, name, kind);
                let _ = tbl.raw_set(Val::str_from(name.as_bytes().to_vec()), f);
            }
            let _ = tbl.raw_set(
                Val::str_from(b"charpattern".to_vec()),
                Val::str_from(b"[\x00-\x7F\xC2-\xF4][\x80-\xBF]*".to_vec()),
            );
            self.set_global("utf8", Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // 9. task library
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let entries: &[(&'static str, HostFnKind)] = &[
                ("spawn", HostFnKind::TaskSpawn),
                ("defer", HostFnKind::TaskDefer),
                ("delay", HostFnKind::TaskDelay),
                ("cancel", HostFnKind::TaskCancel),
                ("wait", HostFnKind::TaskWait),
                ("synchronize", HostFnKind::StdStub("synchronize")),
                ("desynchronize", HostFnKind::StdStub("desynchronize")),
            ];
            for &(name, kind) in entries {
                let f = self.alloc_host_fn(ev, name, kind);
                let _ = tbl.raw_set(Val::str_from(name.as_bytes().to_vec()), f);
            }
            self.set_global("task", Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // 10. Enum root userdata + game + workspace
        let enum_tbl = Rc::new(RefCell::new(LuaTable::new(self.enum_root_id)));
        self.set_global("Enum", Val::Userdata(self.enum_root_id, "Enums", enum_tbl));
        self.set_global("game", self.game_val.clone());
        self.set_global("workspace", self.workspace_val.clone());
    }

    /// Populate Roblox executor globals (`getgenv`, `clonefunction`, `getrawmetatable`,
    /// `setrawmetatable`, `islclosure`, `iscclosure`, `request`/`http_request`) for scripts
    /// compiled for executor environments that unconditionally call `getgenv()` during bootstrap.
    /// Enable permissive probing: missing globals resolve to a callable/indexable proxy object
    /// so a script can run past unknown Roblox APIs while its closure structure is discovered.
    pub fn enable_permissive_globals(&mut self, ev: &mut Evaluator) {
        let pid = ev.next_id();
        let proxy = Rc::new(RefCell::new(LuaTable::new(pid)));
        let mt_id = ev.next_id();
        let mut mt = LuaTable::new(mt_id);
        let f_idx = self.alloc_host_fn(ev, "__probe_index", HostFnKind::ProbeProxy);
        let f_call = self.alloc_host_fn(ev, "__probe_call", HostFnKind::ProbeProxy);
        let _ = mt.raw_set(Val::str_from(b"__index".to_vec()), f_idx);
        let _ = mt.raw_set(Val::str_from(b"__call".to_vec()), f_call);
        proxy.borrow_mut().metatable = Some(Rc::new(RefCell::new(mt)));
        let proxy_val = Val::Table(proxy);
        self.probe_proxy_val = Some(proxy_val);
        let emt_id = ev.next_id();
        let mut emt = LuaTable::new(emt_id);
        let f_env = self.alloc_host_fn(ev, "__probe_global", HostFnKind::ProbeProxy);
        let _ = emt.raw_set(Val::str_from(b"__index".to_vec()), f_env);
        self.env_table.borrow_mut().metatable = Some(Rc::new(RefCell::new(emt)));
    }

    pub fn enable_executor_globals(&mut self, ev: &mut Evaluator) {
        let renv_id = ev.next_id();
        let renv = Rc::new(RefCell::new(LuaTable::new(renv_id)));
        {
            let eb = self.env_table.borrow();
            let mut rb = renv.borrow_mut();
            for (_, k, v) in &eb.entries {
                if !matches!(v, Val::Nil) {
                    let _ = rb.raw_set(k.clone(), v.clone());
                }
            }
        }
        self.renv_table = Some(renv);

        let f_gg = self.alloc_host_fn(ev, "getgenv", HostFnKind::Getgenv);
        let f_gr = self.alloc_host_fn(ev, "getrenv", HostFnKind::Getrenv);
        let f_cf = self.alloc_host_fn(ev, "clonefunction", HostFnKind::Clonefunction);
        let f_grm = self.alloc_host_fn(ev, "getrawmetatable", HostFnKind::Getrawmetatable);
        let f_srm = self.alloc_host_fn(ev, "setrawmetatable", HostFnKind::Setrawmetatable);
        let f_sro = self.alloc_host_fn(ev, "setreadonly", HostFnKind::Setreadonly);
        let f_iro = self.alloc_host_fn(ev, "isreadonly", HostFnKind::Isreadonly);
        let f_id = self.alloc_host_fn(ev, "identifyexecutor", HostFnKind::IdentifyExecutor);
        let f_isl = self.alloc_host_fn(ev, "islclosure", HostFnKind::Islclosure);
        let f_isc = self.alloc_host_fn(ev, "iscclosure", HostFnKind::Iscclosure);
        let f_req = self.alloc_host_fn(ev, "request", HostFnKind::HttpRequest);
        let f_gi = self.alloc_host_fn(ev, "getinfo", HostFnKind::DebugGetinfo);
        self.set_global("getgenv", f_gg);
        self.set_global("getrenv", f_gr);
        self.set_global("clonefunction", f_cf.clone());
        self.set_global("newcclosure", f_cf);
        self.set_global("getrawmetatable", f_grm);
        self.set_global("setrawmetatable", f_srm);
        self.set_global("setreadonly", f_sro);
        self.set_global("isreadonly", f_iro);
        self.set_global("identifyexecutor", f_id.clone());
        self.set_global("getexecutorname", f_id);
        self.set_global("islclosure", f_isl);
        self.set_global("iscclosure", f_isc);
        self.set_global("request", f_req.clone());
        self.set_global("http_request", f_req);

        // Also expose `debug.getinfo` on the `debug` table when executor globals are enabled
        if let Val::Table(dbg_tbl) = self.env_table.borrow().raw_get_str(b"debug") {
            let _ = dbg_tbl
                .borrow_mut()
                .raw_set(Val::str_from(b"getinfo".to_vec()), f_gi);
        }
    }

    pub fn new_cframe(&mut self, ev: &mut Evaluator, mat: [f64; 12]) -> Val {
        let id = ev.next_id();
        self.cframes.insert(id, mat);
        Val::Userdata(id, "CFrame", Rc::new(RefCell::new(LuaTable::new(id))))
    }

    pub fn get_or_create_enum_type(&mut self, ev: &mut Evaluator, enum_name: &str) -> Val {
        if let Some(v) = self.enum_type_vals.get(enum_name) {
            return v.clone();
        }
        let id = ev.next_id();
        self.enum_types.insert(id, enum_name.to_string());
        let val = Val::Userdata(id, "Enum", Rc::new(RefCell::new(LuaTable::new(id))));
        self.enum_type_vals.insert(enum_name.to_string(), val.clone());
        val
    }

    pub fn get_or_create_enum_item(
        &mut self,
        ev: &mut Evaluator,
        enum_name: &str,
        item_name: &str,
        value: i64,
    ) -> Val {
        let key = (enum_name.to_string(), item_name.to_string());
        if let Some(v) = self.enum_item_vals.get(&key) {
            return v.clone();
        }
        let id = ev.next_id();
        self.enum_items
            .insert(id, (enum_name.to_string(), item_name.to_string(), value));
        let val = Val::Userdata(id, "EnumItem", Rc::new(RefCell::new(LuaTable::new(id))));
        self.enum_item_vals.insert(key, val.clone());
        val
    }

    pub fn get_or_create_service(&mut self, ev: &mut Evaluator, svc_name: &str) -> Val {
        if let Some(v) = self.services.get(svc_name) {
            return v.clone();
        }
        let id = ev.next_id();
        let display_name = match svc_name {
            "RunService" => "Run Service",
            _ => svc_name,
        };
        let tbl = Rc::new(RefCell::new(LuaTable::new(id)));
        let _ = tbl
            .borrow_mut()
            .raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(display_name.as_bytes().to_vec()));
        let _ = tbl
            .borrow_mut()
            .raw_set(Val::str_from(b"ClassName".to_vec()), Val::str_from(svc_name.as_bytes().to_vec()));
        let val = Val::Userdata(id, "Instance", tbl);
        self.instances.insert(
            id,
            MockInstance {
                class_name: svc_name.to_string(),
                name: display_name.to_string(),
                parent: Some(self.game_id),
                size: (0.0, 0.0, 0.0, 0.0),
                position: (0.0, 0.0, 0.0, 0.0),
                control_points: Vec::new(),
                children: Vec::new(),
                tags: Vec::new(),
                attributes: Vec::new(),
                destroyed: false,
            },
        );
        if let Some(g) = self.instances.get_mut(&self.game_id) {
            g.children.push(id);
        }
        self.services.insert(svc_name.to_string(), val.clone());
        self.instance_vals.insert(id, val.clone());
        val
    }

    fn inst_val(&self, id: u64) -> Val {
        if let Some(v) = self.instance_vals.get(&id) {
            return v.clone();
        }
        Val::Userdata(id, "Instance", Rc::new(RefCell::new(LuaTable::new(id))))
    }

    fn is_a_class(&self, id: u64, target: &str) -> bool {
        let Some(inst) = self.instances.get(&id) else {
            return false;
        };
        let mut cur = inst.class_name.as_str();
        for _ in 0..16 {
            if cur == target {
                return true;
            }
            if let Some(sup) = crate::roblox_api::superclass_of(cur) {
                cur = sup;
            } else {
                break;
            }
        }
        false
    }

    fn collect_descendants(&self, id: u64) -> Vec<u64> {
        let mut out = Vec::new();
        let mut queue = std::collections::VecDeque::new();
        if let Some(inst) = self.instances.get(&id) {
            for &c in &inst.children {
                queue.push_back(c);
            }
        }
        while let Some(cid) = queue.pop_front() {
            out.push(cid);
            if let Some(ch) = self.instances.get(&cid) {
                for &gc in &ch.children {
                    queue.push_back(gc);
                }
            }
        }
        out
    }

    fn matches_simple_selector(&self, id: u64, sel: &str) -> bool {
        let sel = sel.trim();
        if sel.is_empty() || sel == "*" {
            return true;
        }
        let Some(inst) = self.instances.get(&id) else {
            return false;
        };
        // Split chained compound parts like `Folder.myTag#myName`
        let bytes = sel.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let kind = bytes[i];
            if kind == b'.' || kind == b'#' {
                i += 1;
                let start = i;
                while i < bytes.len() && !matches!(bytes[i], b'.' | b'#' | b'[') {
                    i += 1;
                }
                let tok = &sel[start..i];
                if kind == b'.' {
                    if !inst.tags.iter().any(|t| t == tok) {
                        return false;
                    }
                } else if inst.name != tok {
                    return false;
                }
            } else if kind == b'[' {
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b']' {
                    i += 1;
                }
                let inner = &sel[start..i];
                if i < bytes.len() {
                    i += 1;
                }
                if let Some((k, v)) = inner.split_once('=') {
                    let k = k.trim();
                    let v = v.trim().trim_matches('"').trim_matches('\'');
                    let matched = match k {
                        "Name" => inst.name == v,
                        "ClassName" => inst.class_name == v,
                        _ => inst.attributes.iter().any(|(ak, av)| {
                            ak == k
                                && match av {
                                    Val::Str(b) => String::from_utf8_lossy(b) == v,
                                    Val::Bool(b) => (if *b { "true" } else { "false" }) == v,
                                    Val::Num(n) => n.to_string() == v,
                                    _ => false,
                                }
                        }),
                    };
                    if !matched {
                        return false;
                    }
                } else {
                    let k = inner.trim();
                    if !inst.attributes.iter().any(|(ak, _)| ak == k) {
                        return false;
                    }
                }
            } else {
                let start = i;
                while i < bytes.len() && !matches!(bytes[i], b'.' | b'#' | b'[') {
                    i += 1;
                }
                let cls = &sel[start..i];
                if !self.is_a_class(id, cls) {
                    return false;
                }
            }
        }
        true
    }

    pub fn index_userdata(
        &mut self,
        ev: &mut Evaluator,
        id: u64,
        ty: &'static str,
        tbl: Rc<RefCell<LuaTable>>,
        key: Val,
    ) -> Result<Val, EvalError> {
        let kbytes = match &key {
            Val::Str(s) => s.as_slice(),
            _ => return Ok(tbl.borrow().raw_get(&key)),
        };
        let kstr = String::from_utf8_lossy(kbytes);

        match ty {
            "Enums" => Ok(self.get_or_create_enum_type(ev, &kstr)),
            "Enum" => {
                match kstr.as_ref() {
                    "FromValue" => Ok(self.cached_method(ev, "Enum", "FromValue", HostFnKind::EnumFromValue)),
                    "FromName" => Ok(self.cached_method(ev, "Enum", "FromName", HostFnKind::EnumFromName)),
                    "GetEnumItems" => Ok(self.cached_method(ev, "Enum", "GetEnumItems", HostFnKind::EnumGetEnumItems)),
                    _ => {
                        let ename = self.enum_types.get(&id).cloned().unwrap_or_default();
                        let val = lookup_enum_value(&ename, &kstr).unwrap_or(0);
                        Ok(self.get_or_create_enum_item(ev, &ename, &kstr, val))
                    }
                }
            }
            "EnumItem" => {
                if let Some((ename, iname, iv)) = self.enum_items.get(&id).cloned() {
                    match kstr.as_ref() {
                        "Name" => Ok(Val::str_from(iname.into_bytes())),
                        "Value" => Ok(Val::Num(iv as f64)),
                        "EnumType" => Ok(self.get_or_create_enum_type(ev, &ename)),
                        "IsA" => Ok(self.cached_method(ev, "EnumItem", "IsA", HostFnKind::EnumItemIsA)),
                        _ => Err(EvalError::Runtime(format!(
                            "[string \"luraph\"]:1: {} is not a valid member of EnumItem",
                            kstr
                        ))),
                    }
                } else {
                    Ok(Val::Nil)
                }
            }
            "Instance" => {
                match kstr.as_ref() {
                    "GetService" => {
                        Ok(self.cached_method(ev, "Instance", "GetService", HostFnKind::GameGetService))
                    }
                    "FindService" => {
                        Ok(self.cached_method(ev, "Instance", "FindService", HostFnKind::GameFindService))
                    }
                    "Destroy" => {
                        Ok(self.cached_method(ev, "Instance", "Destroy", HostFnKind::InstanceDestroy))
                    }
                    "GetChildren" => {
                        Ok(self.cached_method(ev, "Instance", "GetChildren", HostFnKind::InstanceGetChildren))
                    }
                    "IsA" => {
                        Ok(self.cached_method(ev, "Instance", "IsA", HostFnKind::InstanceIsA))
                    }
                    "GetFullName" => {
                        Ok(self.cached_method(ev, "Instance", "GetFullName", HostFnKind::InstanceGetFullName))
                    }
                    "IsDescendantOf" => {
                        Ok(self.cached_method(ev, "Instance", "IsDescendantOf", HostFnKind::InstanceIsDescendantOf))
                    }
                    "IsAncestorOf" => {
                        Ok(self.cached_method(ev, "Instance", "IsAncestorOf", HostFnKind::InstanceIsAncestorOf))
                    }
                    "FindFirstChild" => {
                        Ok(self.cached_method(ev, "Instance", "FindFirstChild", HostFnKind::InstanceFindFirstChild))
                    }
                    "FindFirstChildOfClass" => {
                        Ok(self.cached_method(ev, "Instance", "FindFirstChildOfClass", HostFnKind::InstanceFindFirstChildOfClass))
                    }
                    "FindFirstChildWhichIsA" => {
                        Ok(self.cached_method(ev, "Instance", "FindFirstChildWhichIsA", HostFnKind::InstanceFindFirstChildWhichIsA))
                    }
                    "GetDescendants" => {
                        Ok(self.cached_method(ev, "Instance", "GetDescendants", HostFnKind::InstanceGetDescendants))
                    }
                    "Clone" => {
                        Ok(self.cached_method(ev, "Instance", "Clone", HostFnKind::InstanceClone))
                    }
                    "AddTag" => {
                        Ok(self.cached_method(ev, "Instance", "AddTag", HostFnKind::InstanceAddTag))
                    }
                    "RemoveTag" => {
                        Ok(self.cached_method(ev, "Instance", "RemoveTag", HostFnKind::InstanceRemoveTag))
                    }
                    "HasTag" => {
                        Ok(self.cached_method(ev, "Instance", "HasTag", HostFnKind::InstanceHasTag))
                    }
                    "GetTags" => {
                        Ok(self.cached_method(ev, "Instance", "GetTags", HostFnKind::InstanceGetTags))
                    }
                    "SetAttribute" => {
                        Ok(self.cached_method(ev, "Instance", "SetAttribute", HostFnKind::InstanceSetAttribute))
                    }
                    "GetAttribute" => {
                        Ok(self.cached_method(ev, "Instance", "GetAttribute", HostFnKind::InstanceGetAttribute))
                    }
                    "GetAttributes" => {
                        Ok(self.cached_method(ev, "Instance", "GetAttributes", HostFnKind::InstanceGetAttributes))
                    }
                    "WaitForChild" => {
                        Ok(self.cached_method(ev, "Instance", "WaitForChild", HostFnKind::InstanceWaitForChild))
                    }
                    "QueryDescendants" => {
                        Ok(self.cached_method(ev, "Instance", "QueryDescendants", HostFnKind::InstanceQueryDescendants))
                    }
                    "FindFirstAncestor" => {
                        Ok(self.cached_method(ev, "Instance", "FindFirstAncestor", HostFnKind::InstanceFindFirstAncestor))
                    }
                    "FindFirstAncestorOfClass" => {
                        Ok(self.cached_method(ev, "Instance", "FindFirstAncestorOfClass", HostFnKind::InstanceFindFirstAncestorOfClass))
                    }
                    "FindFirstAncestorWhichIsA" => {
                        Ok(self.cached_method(ev, "Instance", "FindFirstAncestorWhichIsA", HostFnKind::InstanceFindFirstAncestorWhichIsA))
                    }
                    "ClearAllChildren" => {
                        Ok(self.cached_method(ev, "Instance", "ClearAllChildren", HostFnKind::InstanceClearAllChildren))
                    }
                    "GetPropertyChangedSignal" => {
                        Ok(self.cached_method(ev, "Instance", "GetPropertyChangedSignal", HostFnKind::InstanceGetPropertyChangedSignal))
                    }
                    "GetAttributeChangedSignal" => {
                        Ok(self.cached_method(ev, "Instance", "GetAttributeChangedSignal", HostFnKind::InstanceGetAttributeChangedSignal))
                    }
                    "GetDebugId" => {
                        Ok(self.cached_method(ev, "Instance", "GetDebugId", HostFnKind::InstanceGetDebugId))
                    }
                    "ResetPropertyToDefault" => {
                        Ok(self.cached_method(ev, "Instance", "ResetPropertyToDefault", HostFnKind::GenericMethod("ResetPropertyToDefault")))
                    }
                    "IsPropertyModified" => {
                        Ok(self.cached_method(ev, "Instance", "IsPropertyModified", HostFnKind::GenericMethod("IsPropertyModified")))
                    }
                    "FindFirstDescendant" => {
                        Ok(self.cached_method(ev, "Instance", "FindFirstDescendant", HostFnKind::GenericMethod("FindFirstDescendant")))
                    }
                    "GetActor" => {
                        Ok(self.cached_method(ev, "Instance", "GetActor", HostFnKind::GenericMethod("GetActor")))
                    }
                    "GetStyled" => {
                        Ok(self.cached_method(ev, "Instance", "GetStyled", HostFnKind::GenericMethod("GetStyled")))
                    }
                    "GetStyledPropertyChangedSignal" => {
                        Ok(self.cached_method(ev, "Instance", "GetStyledPropertyChangedSignal", HostFnKind::InstanceGetStyledPropertyChangedSignal))
                    }
                    "Remove" | "remove" => {
                        Ok(self.cached_method(ev, "Instance", "Destroy", HostFnKind::InstanceDestroy))
                    }
                    "children" | "getChildren" => {
                        Ok(self.cached_method(ev, "Instance", "GetChildren", HostFnKind::InstanceGetChildren))
                    }
                    "clone" => {
                        Ok(self.cached_method(ev, "Instance", "Clone", HostFnKind::InstanceClone))
                    }
                    "destroy" => {
                        Ok(self.cached_method(ev, "Instance", "Destroy", HostFnKind::InstanceDestroy))
                    }
                    "findFirstChild" => {
                        Ok(self.cached_method(ev, "Instance", "FindFirstChild", HostFnKind::InstanceFindFirstChild))
                    }
                    "isDescendantOf" => {
                        Ok(self.cached_method(ev, "Instance", "IsDescendantOf", HostFnKind::InstanceIsDescendantOf))
                    }
                    "GetTagged" => {
                        Ok(self.cached_method(ev, "CollectionService", "GetTagged", HostFnKind::CollectionGetTagged))
                    }
                    "IsStudio" => {
                        Ok(self.cached_method(ev, "RunService", "IsStudio", HostFnKind::RunServiceIsStudio))
                    }
                    "IsServer" => {
                        Ok(self.cached_method(ev, "RunService", "IsServer", HostFnKind::RunServiceIsServer))
                    }
                    "IsClient" => {
                        Ok(self.cached_method(ev, "RunService", "IsClient", HostFnKind::RunServiceIsClient))
                    }
                    "SetControlPoints" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "SetControlPoints",
                        HostFnKind::Path2DSetControlPoints,
                    )),
                    "GetControlPoints" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "GetControlPoints",
                        HostFnKind::Path2DGetControlPoints,
                    )),
                    "GetControlPoint" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "GetControlPoint",
                        HostFnKind::Path2DGetControlPoint,
                    )),
                    "UpdateControlPoint" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "UpdateControlPoint",
                        HostFnKind::Path2DUpdateControlPoint,
                    )),
                    "InsertControlPoint" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "InsertControlPoint",
                        HostFnKind::Path2DInsertControlPoint,
                    )),
                    "RemoveControlPoint" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "RemoveControlPoint",
                        HostFnKind::Path2DRemoveControlPoint,
                    )),
                    "GetMaxControlPoints" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "GetMaxControlPoints",
                        HostFnKind::Path2DGetMaxControlPoints,
                    )),
                    "GetSegmentCount" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "GetSegmentCount",
                        HostFnKind::Path2DGetSegmentCount,
                    )),
                    "GetLength" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "GetLength",
                        HostFnKind::Path2DGetLength,
                    )),
                    "GetPositionOnCurve" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "GetPositionOnCurve",
                        HostFnKind::Path2DGetPositionOnCurve,
                    )),
                    "GetPositionOnCurveArcLength" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "GetPositionOnCurveArcLength",
                        HostFnKind::Path2DGetPositionOnCurveArcLength,
                    )),
                    "GetTangentOnCurve" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "GetTangentOnCurve",
                        HostFnKind::Path2DGetTangentOnCurve,
                    )),
                    "GetTangentOnCurveArcLength" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "GetTangentOnCurveArcLength",
                        HostFnKind::Path2DGetTangentOnCurveArcLength,
                    )),
                    "GetBoundingRect" => Ok(self.cached_method(
                        ev,
                        "Path2D",
                        "GetBoundingRect",
                        HostFnKind::Path2DGetBoundingRect,
                    )),
                    "Parent" => {
                        let p = self.instances.get(&id).and_then(|i| i.parent);
                        match p {
                            Some(pid) => Ok(self.inst_val(pid)),
                            None => Ok(Val::Nil),
                        }
                    }
                    "Name" => {
                        let n = self
                            .instances
                            .get(&id)
                            .map(|i| i.name.clone())
                            .unwrap_or_default();
                        Ok(Val::str_from(n.into_bytes()))
                    }
                    "ClassName" => {
                        let n = self
                            .instances
                            .get(&id)
                            .map(|i| i.class_name.clone())
                            .unwrap_or_default();
                        Ok(Val::str_from(n.into_bytes()))
                    }
                    "Size" => {
                        let s = self
                            .instances
                            .get(&id)
                            .map(|i| i.size)
                            .unwrap_or((0.0, 0.0, 0.0, 0.0));
                        Ok(Val::Roblox(RobloxConst::UDim2(s.0, s.1, s.2, s.3)))
                    }
                    "Position" => {
                        let s = self
                            .instances
                            .get(&id)
                            .map(|i| i.position)
                            .unwrap_or((0.0, 0.0, 0.0, 0.0));
                        Ok(Val::Roblox(RobloxConst::UDim2(s.0, s.1, s.2, s.3)))
                    }
                    _ => {
                        let v = tbl.borrow().raw_get(&key);
                        if !matches!(v, Val::Nil) {
                            Ok(v)
                        } else if id == self.game_id && crate::roblox_api::is_service(&kstr) {
                            Ok(self.get_or_create_service(ev, &kstr))
                        } else {
                            let (cls, name, child_match) = self
                                .instances
                                .get(&id)
                                .map(|i| {
                                    let cm = i.children.iter().copied().find(|cid| {
                                        self.instances.get(cid).map(|c| c.name.as_str()) == Some(kstr.as_ref())
                                    });
                                    (i.class_name.clone(), i.name.clone(), cm)
                                })
                                .unwrap_or_default();
                            if crate::roblox_api::is_event(&cls, &kstr) {
                                // Roblox allocates a fresh RBXScriptSignal userdata per property access,
                                // so `rawequal(s1, s2)` is false while `s1 == s2` is true via __eq!
                                let sid = ev.next_id();
                                self.signals.insert(sid, (id, kstr.into_owned()));
                                let stbl = Rc::new(RefCell::new(LuaTable::new(sid)));
                                let sig_name = format!("Signal {}", self.signals[&sid].1);
                                let _ = stbl
                                    .borrow_mut()
                                    .raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(sig_name.into_bytes()));
                                Ok(Val::Userdata(sid, "RBXScriptSignal", stbl))
                            } else if let Some(cid) = child_match {
                                Ok(self.inst_val(cid))
                            } else if let Some(static_name) = crate::roblox_api::lookup_method_static_name(&cls, &kstr) {
                                Ok(self.cached_method(ev, "Instance", static_name, HostFnKind::GenericMethod(static_name)))
                            } else if let Some(pty) = crate::roblox_api::lookup_property_type(&cls, &kstr) {
                                if cls == "DataModel" && kstr.as_ref() == "GameId" {
                                    return Ok(Val::Num(self.data_model_game_id as f64));
                                }
                                if cls == "DataModel" && kstr.as_ref() == "PlaceId" {
                                    return Ok(Val::Num(self.data_model_place_id as f64));
                                }
                                match pty {
                                    "bool" => Ok(Val::Bool(kstr.as_ref() == "Archivable")),
                                    "int" | "float" | "double" | "int64" => Ok(Val::Num(0.0)),
                                    "string" => Ok(Val::str_from(Vec::new())),
                                    _ => Ok(self.probe_proxy_val.clone().unwrap_or(Val::Nil)),
                                }
                            } else if let Some(p) = self.probe_proxy_val.clone() {
                                Ok(p)
                            } else {
                                Err(EvalError::Runtime(format!(
                                    "[string \"luraph\"]:1: {} is not a valid member of {} \"{}\"",
                                    kstr, cls, name
                                )))
                            }
                        }
                    }
                }
            }
            "RBXScriptSignal" => match kstr.as_ref() {
                "Connect" => Ok(self.alloc_host_fn(ev, "Connect", HostFnKind::SignalConnect)),
                "ConnectParallel" => Ok(self.alloc_host_fn(ev, "ConnectParallel", HostFnKind::SignalConnect)),
                "Once" => Ok(self.alloc_host_fn(ev, "Once", HostFnKind::SignalOnce)),
                "Wait" => Ok(self.alloc_host_fn(ev, "Wait", HostFnKind::SignalWait)),
                _ => Ok(Val::Nil),
            },
            "RBXScriptConnection" => match kstr.as_ref() {
                "Connected" => Ok(Val::Bool(self.connections.get(&id).copied().unwrap_or(false))),
                "Disconnect" => Ok(self.alloc_host_fn(ev, "Disconnect", HostFnKind::ConnectionDisconnect)),
                _ => Ok(Val::Nil),
            },
            "Random" => {
                let m: &'static str = match kstr.as_ref() {
                    "NextNumber" => "NextNumber",
                    "NextInteger" => "NextInteger",
                    "NextUnitVector" => "NextUnitVector",
                    "Shuffle" => "Shuffle",
                    "Clone" => "Clone",
                    _ => return Ok(Val::Nil),
                };
                Ok(self.cached_method(ev, "Random", m, HostFnKind::RandomMethod(m)))
            }
            "CFrame" => {
                let mat = self
                    .cframes
                    .get(&id)
                    .copied()
                    .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
                match kstr.as_ref() {
                    "Position" | "p" => Ok(Val::Roblox(RobloxConst::Vector3(mat[0], mat[1], mat[2]))),
                    "X" => Ok(Val::Num(mat[0])),
                    "Y" => Ok(Val::Num(mat[1])),
                    "Z" => Ok(Val::Num(mat[2])),
                    "LookVector" => Ok(Val::Roblox(RobloxConst::Vector3(-mat[5], -mat[8], -mat[11]))),
                    "RightVector" => Ok(Val::Roblox(RobloxConst::Vector3(mat[3], mat[6], mat[9]))),
                    "UpVector" => Ok(Val::Roblox(RobloxConst::Vector3(mat[4], mat[7], mat[10]))),
                    _ => {
                        let m: &'static str = match kstr.as_ref() {
                            "Inverse" => "Inverse",
                            "Orthonormalize" => "Orthonormalize",
                            "Lerp" => "Lerp",
                            "ToWorldSpace" => "ToWorldSpace",
                            "ToObjectSpace" => "ToObjectSpace",
                            "ToEulerAnglesXYZ" => "ToEulerAnglesXYZ",
                            "ToEulerAnglesYXZ" => "ToEulerAnglesYXZ",
                            "PointToWorldSpace" => "PointToWorldSpace",
                            "PointToObjectSpace" => "PointToObjectSpace",
                            "VectorToWorldSpace" => "VectorToWorldSpace",
                            "VectorToObjectSpace" => "VectorToObjectSpace",
                            "ToEulerAngles" => "ToEulerAngles",
                            "GetComponents" => "GetComponents",
                            "ToOrientation" => "ToOrientation",
                            "ToAxisAngle" => "ToAxisAngle",
                            "FuzzyEq" => "FuzzyEq",
                            "AngleBetween" => "AngleBetween",
                            _ => "noop",
                        };
                        Ok(self.cached_method(ev, "CFrame", m, HostFnKind::CFrameMethod(m)))
                    }
                }
            }
            "Path2DControlPoint" => {
                if let Some(cp) = self.path2d_cps.get(&id).copied() {
                    match kstr.as_ref() {
                        "Position" => Ok(Val::Roblox(RobloxConst::UDim2(cp.pos.0, cp.pos.1, cp.pos.2, cp.pos.3))),
                        "LeftTangent" => Ok(Val::Roblox(RobloxConst::UDim2(cp.lt.0, cp.lt.1, cp.lt.2, cp.lt.3))),
                        "RightTangent" => Ok(Val::Roblox(RobloxConst::UDim2(cp.rt.0, cp.rt.1, cp.rt.2, cp.rt.3))),
                        _ => Ok(Val::Nil),
                    }
                } else {
                    Ok(Val::Nil)
                }
            }
            _ => Ok(tbl.borrow().raw_get(&key)),
        }
    }

    pub fn newindex_userdata(
        &mut self,
        id: u64,
        ty: &'static str,
        tbl: Rc<RefCell<LuaTable>>,
        key: Val,
        val: Val,
    ) -> Result<(), EvalError> {
        if ty == "Instance" {
            if let Val::Str(ref bs) = key {
                let kstr = String::from_utf8_lossy(bs);
                match bs.as_slice() {
                    b"Parent" => {
                        if self.instances.get(&id).map(|i| i.destroyed).unwrap_or(false) || id == self.game_id {
                            return Err(EvalError::Runtime(
                                "[string \"luraph\"]:1: The Parent property is locked".into(),
                            ));
                        }
                        let new_pid = match &val {
                            Val::Userdata(pid, "Instance", _) => Some(*pid),
                            Val::Nil => None,
                            _ => {
                                return Err(EvalError::Runtime(
                                    "[string \"luraph\"]:1: invalid argument (Instance expected)".into(),
                                ))
                            }
                        };
                        if let Some(pid) = new_pid {
                            if pid == id || self.collect_descendants(id).contains(&pid) {
                                return Err(EvalError::Runtime(
                                    "[string \"luraph\"]:1: Attempt to set Instance as its own parent".into(),
                                ));
                            }
                        }
                        let old_pid = self.instances.get(&id).and_then(|i| i.parent);
                        if old_pid != new_pid {
                            if let Some(op) = old_pid {
                                if let Some(oinst) = self.instances.get_mut(&op) {
                                    oinst.children.retain(|&c| c != id);
                                }
                            }
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.parent = new_pid;
                            }
                            if let Some(pid) = new_pid {
                                if let Some(pinst) = self.instances.get_mut(&pid) {
                                    if !pinst.children.contains(&id) {
                                        pinst.children.push(id);
                                    }
                                }
                            }
                        }
                        return Ok(());
                    }
                    b"ClassName" => {
                        return Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: Unable to assign property ClassName. Property is read only".into(),
                        ));
                    }
                    b"Size" => {
                        if let Val::Roblox(RobloxConst::UDim2(a, b, c, d)) = val {
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.size = (a, b, c, d);
                            }
                        }
                        return Ok(());
                    }
                    b"Position" => {
                        if let Val::Roblox(RobloxConst::UDim2(a, b, c, d)) = val {
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.position = (a, b, c, d);
                            }
                        }
                        return Ok(());
                    }
                    b"Name" => {
                        if let Val::Str(ref s) = val {
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.name = String::from_utf8_lossy(s).into_owned();
                            }
                        }
                    }
                    _ => {
                        let cls = self
                            .instances
                            .get(&id)
                            .map(|i| i.class_name.clone())
                            .unwrap_or_default();
                        if crate::roblox_api::lookup_property_type(&cls, &kstr).is_none() {
                            return Err(EvalError::Runtime(format!(
                                "[string \"luraph\"]:1: {} is not a valid member of {}",
                                kstr, cls
                            )));
                        }
                    }
                }
            }
        }
        tbl.borrow_mut().raw_set(key, val).map_err(EvalError::Runtime)
    }

    pub fn index_roblox(
        &mut self,
        ev: &mut Evaluator,
        r: &RobloxConst,
        key: Val,
    ) -> Result<Val, EvalError> {
        let Val::Str(ref bs) = key else {
            return Ok(Val::Nil);
        };
        let k = String::from_utf8_lossy(bs);
        match r {
            RobloxConst::Vector3(x, y, z) | RobloxConst::Vector(x, y, z) => match k.as_ref() {
                "X" | "x" => Ok(Val::Num(*x)),
                "Y" | "y" => Ok(Val::Num(*y)),
                "Z" | "z" => Ok(Val::Num(*z)),
                "Magnitude" => Ok(Val::Num((x * x + y * y + z * z).sqrt())),
                "Unit" => {
                    let m = (x * x + y * y + z * z).sqrt();
                    if m == 0.0 {
                        Ok(Val::Roblox(RobloxConst::Vector3(0.0, 0.0, 0.0)))
                    } else {
                        Ok(Val::Roblox(RobloxConst::Vector3(x / m, y / m, z / m)))
                    }
                }
                _ => {
                    let m: &'static str = match k.as_ref() {
                        "Abs" => "Abs",
                        "Ceil" => "Ceil",
                        "Floor" => "Floor",
                        "Sign" => "Sign",
                        "Dot" => "Dot",
                        "Cross" => "Cross",
                        "Angle" => "Angle",
                        "FuzzyEq" => "FuzzyEq",
                        "Lerp" => "Lerp",
                        "Max" => "Max",
                        "Min" => "Min",
                        _ => return Ok(Val::Nil),
                    };
                    Ok(self.cached_method(ev, "Vector3", m, HostFnKind::Vec3Method(m)))
                }
            },
            RobloxConst::Vector2(x, y) => match k.as_ref() {
                "X" | "x" => Ok(Val::Num(*x)),
                "Y" | "y" => Ok(Val::Num(*y)),
                "Magnitude" => Ok(Val::Num(x.hypot(*y))),
                "Unit" => {
                    let m = x.hypot(*y);
                    if m == 0.0 {
                        Ok(Val::Roblox(RobloxConst::Vector2(0.0, 0.0)))
                    } else {
                        Ok(Val::Roblox(RobloxConst::Vector2(x / m, y / m)))
                    }
                }
                _ => {
                    let m: &'static str = match k.as_ref() {
                        "Abs" => "Abs",
                        "Ceil" => "Ceil",
                        "Floor" => "Floor",
                        "Sign" => "Sign",
                        "Dot" => "Dot",
                        "Cross" => "Cross",
                        "Angle" => "Angle",
                        "FuzzyEq" => "FuzzyEq",
                        "Lerp" => "Lerp",
                        "Max" => "Max",
                        "Min" => "Min",
                        _ => return Ok(Val::Nil),
                    };
                    Ok(self.cached_method(ev, "Vector2", m, HostFnKind::Vec2Method(m)))
                }
            },
            RobloxConst::UDim2(xs, xo, ys, yo) => match k.as_ref() {
                "X" => Ok(Val::Roblox(RobloxConst::UDim(*xs, *xo))),
                "Y" => Ok(Val::Roblox(RobloxConst::UDim(*ys, *yo))),
                "Width" => Ok(Val::Roblox(RobloxConst::UDim(*xs, *xo))),
                "Height" => Ok(Val::Roblox(RobloxConst::UDim(*ys, *yo))),
                "Lerp" => Ok(self.cached_method(ev, "UDim2", "Lerp", HostFnKind::UDim2Method("Lerp"))),
                _ => Ok(Val::Nil),
            },
            RobloxConst::UDim(s, o) => match k.as_ref() {
                "Scale" => Ok(Val::Num(*s)),
                "Offset" => Ok(Val::Num(*o)),
                _ => Ok(Val::Nil),
            },
            RobloxConst::Color3(cr, cg, cb) => match k.as_ref() {
                "R" => Ok(Val::Num(*cr)),
                "G" => Ok(Val::Num(*cg)),
                "B" => Ok(Val::Num(*cb)),
                _ => Ok(Val::Nil),
            },
            _ => Ok(Val::Nil),
        }
    }

    pub fn binop_roblox(
        &mut self,
        ev: &mut Evaluator,
        op: BinOp,
        l: &Val,
        r: &Val,
    ) -> Option<Result<Val, EvalError>> {
        if matches!(op, BinOp::Eq | BinOp::Ne) {
            let eq = match (l, r) {
                (Val::Roblox(a), Val::Roblox(b)) => a == b,
                (Val::Userdata(a, "RBXScriptSignal", _), Val::Userdata(b, "RBXScriptSignal", _)) => {
                    a == b || (self.signals.get(a).is_some() && self.signals.get(a) == self.signals.get(b))
                }
                (Val::Userdata(a, "CFrame", _), Val::Userdata(b, "CFrame", _)) => {
                    a == b || (self.cframes.get(a).is_some() && self.cframes.get(a) == self.cframes.get(b))
                }
                (Val::Userdata(a, _, _), Val::Userdata(b, _, _)) => a == b,
                _ => false,
            };
            return Some(Ok(Val::Bool(if op == BinOp::Eq { eq } else { !eq })));
        }
        let as_v3 = |v: &Val| match v {
            Val::Roblox(RobloxConst::Vector3(x, y, z))
            | Val::Roblox(RobloxConst::Vector(x, y, z)) => Some((*x, *y, *z)),
            _ => None,
        };
        // Vector3 / native vector ops
        if let (Some((ax, ay, az)), Some((bx, by, bz))) = (as_v3(l), as_v3(r)) {
            let res = match op {
                BinOp::Add => RobloxConst::Vector3(ax + bx, ay + by, az + bz),
                BinOp::Sub => RobloxConst::Vector3(ax - bx, ay - by, az - bz),
                BinOp::Mul => RobloxConst::Vector3(ax * bx, ay * by, az * bz),
                BinOp::Div => RobloxConst::Vector3(ax / bx, ay / by, az / bz),
                BinOp::FloorDiv => {
                    RobloxConst::Vector3((ax / bx).floor(), (ay / by).floor(), (az / bz).floor())
                }
                _ => return None,
            };
            return Some(Ok(Val::Roblox(res)));
        }
        if let (Some((x, y, z)), Some(s)) = (as_v3(l), r.as_num()) {
            let res = match op {
                BinOp::Mul => RobloxConst::Vector3(x * s, y * s, z * s),
                BinOp::Div => RobloxConst::Vector3(x / s, y / s, z / s),
                BinOp::FloorDiv => {
                    RobloxConst::Vector3((x / s).floor(), (y / s).floor(), (z / s).floor())
                }
                _ => return None,
            };
            return Some(Ok(Val::Roblox(res)));
        }
        if let (Some(s), Some((x, y, z))) = (l.as_num(), as_v3(r)) {
            let res = match op {
                BinOp::Mul => RobloxConst::Vector3(x * s, y * s, z * s),
                BinOp::Div => RobloxConst::Vector3(s / x, s / y, s / z),
                BinOp::FloorDiv => {
                    RobloxConst::Vector3((s / x).floor(), (s / y).floor(), (s / z).floor())
                }
                _ => return None,
            };
            return Some(Ok(Val::Roblox(res)));
        }
        // Vector2 ops
        if let (
            Val::Roblox(RobloxConst::Vector2(ax, ay)),
            Val::Roblox(RobloxConst::Vector2(bx, by)),
        ) = (l, r)
        {
            let res = match op {
                BinOp::Add => RobloxConst::Vector2(ax + bx, ay + by),
                BinOp::Sub => RobloxConst::Vector2(ax - bx, ay - by),
                BinOp::Mul => RobloxConst::Vector2(ax * bx, ay * by),
                BinOp::Div => RobloxConst::Vector2(ax / bx, ay / by),
                BinOp::FloorDiv => RobloxConst::Vector2((ax / bx).floor(), (ay / by).floor()),
                _ => return None,
            };
            return Some(Ok(Val::Roblox(res)));
        }
        if let (Val::Roblox(RobloxConst::Vector2(x, y)), Some(s)) = (l, r.as_num()) {
            let res = match op {
                BinOp::Mul => RobloxConst::Vector2(x * s, y * s),
                BinOp::Div => RobloxConst::Vector2(x / s, y / s),
                BinOp::FloorDiv => RobloxConst::Vector2((x / s).floor(), (y / s).floor()),
                _ => return None,
            };
            return Some(Ok(Val::Roblox(res)));
        }
        if let (Some(s), Val::Roblox(RobloxConst::Vector2(x, y))) = (l.as_num(), r) {
            let res = match op {
                BinOp::Mul => RobloxConst::Vector2(x * s, y * s),
                BinOp::Div => RobloxConst::Vector2(s / x, s / y),
                _ => return None,
            };
            return Some(Ok(Val::Roblox(res)));
        }
        // UDim ops
        if let (
            Val::Roblox(RobloxConst::UDim(as_, ao)),
            Val::Roblox(RobloxConst::UDim(bs, bo)),
        ) = (l, r)
        {
            let res = match op {
                BinOp::Add => RobloxConst::UDim(as_ + bs, ao + bo),
                BinOp::Sub => RobloxConst::UDim(as_ - bs, ao - bo),
                _ => return None,
            };
            return Some(Ok(Val::Roblox(res)));
        }
        // UDim2 ops
        if let (
            Val::Roblox(RobloxConst::UDim2(a1, a2, a3, a4)),
            Val::Roblox(RobloxConst::UDim2(b1, b2, b3, b4)),
        ) = (l, r)
        {
            let res = match op {
                BinOp::Add => RobloxConst::UDim2(a1 + b1, a2 + b2, a3 + b3, a4 + b4),
                BinOp::Sub => RobloxConst::UDim2(a1 - b1, a2 - b2, a3 - b3, a4 - b4),
                _ => return None,
            };
            return Some(Ok(Val::Roblox(res)));
        }
        // CFrame ops (* CFrame, * Vector3, + Vector3, - Vector3)
        if let Val::Userdata(cid, "CFrame", _) = l {
            let a = self
                .cframes
                .get(cid)
                .copied()
                .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
            if let Val::Userdata(bid, "CFrame", _) = r {
                if op == BinOp::Mul {
                    let b = self
                        .cframes
                        .get(bid)
                        .copied()
                        .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
                    let mut m = [0.0f64; 12];
                    m[0] = a[3] * b[0] + a[4] * b[1] + a[5] * b[2] + a[0];
                    m[1] = a[6] * b[0] + a[7] * b[1] + a[8] * b[2] + a[1];
                    m[2] = a[9] * b[0] + a[10] * b[1] + a[11] * b[2] + a[2];
                    for row in 0..3 {
                        for col in 0..3 {
                            m[3 + row * 3 + col] = a[3 + row * 3] * b[3 + col]
                                + a[3 + row * 3 + 1] * b[6 + col]
                                + a[3 + row * 3 + 2] * b[9 + col];
                        }
                    }
                    return Some(Ok(self.new_cframe(ev, m)));
                }
            }
            if let Some((vx, vy, vz)) = as_v3(r) {
                match op {
                    BinOp::Mul => {
                        let x = a[3] * vx + a[4] * vy + a[5] * vz + a[0];
                        let y = a[6] * vx + a[7] * vy + a[8] * vz + a[1];
                        let z = a[9] * vx + a[10] * vy + a[11] * vz + a[2];
                        return Some(Ok(Val::Roblox(RobloxConst::Vector3(x, y, z))));
                    }
                    BinOp::Add => {
                        let mut m = a;
                        m[0] += vx;
                        m[1] += vy;
                        m[2] += vz;
                        return Some(Ok(self.new_cframe(ev, m)));
                    }
                    BinOp::Sub => {
                        let mut m = a;
                        m[0] -= vx;
                        m[1] -= vy;
                        m[2] -= vz;
                        return Some(Ok(self.new_cframe(ev, m)));
                    }
                    _ => {}
                }
            }
        }
        None
    }

    pub fn call_pure_host_fn(
        &mut self,
        ev: &mut Evaluator,
        kind: HostFnKind,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        match kind {
            HostFnKind::Utf8NfcNormalize => {
                let s = arg_str(&args, 0, "utf8.nfcnormalize")?;
                let out = nfc_normalize(&s).ok_or_else(|| {
                    EvalError::Runtime("[string \"luraph\"]:1: invalid UTF-8 string".into())
                })?;
                Ok(vec![Val::str_from(out)])
            }
            HostFnKind::Utf8NfdNormalize => {
                let s = arg_str(&args, 0, "utf8.nfdnormalize")?;
                let out = nfd_normalize(&s).ok_or_else(|| {
                    EvalError::Runtime("[string \"luraph\"]:1: invalid UTF-8 string".into())
                })?;
                Ok(vec![Val::str_from(out)])
            }
            HostFnKind::Utf8Char => {
                let mut out = Vec::new();
                for (i, _) in args.iter().enumerate() {
                    let cp = arg_num(&args, i, "utf8.char")? as u32;
                    let ch = char::from_u32(cp).ok_or_else(|| {
                        EvalError::Runtime("[string \"luraph\"]:1: invalid codepoint".into())
                    })?;
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                Ok(vec![Val::str_from(out)])
            }
            HostFnKind::Utf8Codepoint => {
                let s = arg_str(&args, 0, "utf8.codepoint")?;
                let len = s.len() as i64;
                let norm = |p: i64| if p < 0 { len + p + 1 } else { p };
                let i = norm(args.get(1).and_then(|v| v.as_num()).unwrap_or(1.0) as i64).max(1) as usize;
                let j = norm(args.get(2).and_then(|v| v.as_num()).map(|n| n as i64).unwrap_or(i as i64))
                    .min(len) as usize;
                if i > j || i > s.len() {
                    return Ok(Vec::new());
                }
                let st = std::str::from_utf8(&s[i - 1..j]).unwrap_or("");
                Ok(st.chars().map(|c| Val::Num((c as u32) as f64)).collect())
            }
            HostFnKind::Utf8Len => {
                let s = arg_str(&args, 0, "utf8.len")?;
                match std::str::from_utf8(&s) {
                    Ok(st) => Ok(vec![Val::Num(st.chars().count() as f64)]),
                    Err(_) => Ok(vec![Val::Nil, Val::Num(1.0)]),
                }
            }
            HostFnKind::Utf8Offset => {
                let s = arg_str(&args, 0, "utf8.offset")?;
                let n = arg_num(&args, 1, "utf8.offset")? as i64;
                let default_i = if n >= 0 { 1 } else { s.len() as i64 + 1 };
                let mut i = args
                    .get(2)
                    .and_then(|v| v.as_num())
                    .map(|v| v as i64)
                    .unwrap_or(default_i);
                if i < 0 {
                    i += s.len() as i64 + 1;
                }
                let idx = (i - 1).clamp(0, s.len() as i64) as usize;
                if n == 0 {
                    let mut p = idx;
                    while p > 0 && (s[p] & 0xC0) == 0x80 {
                        p -= 1;
                    }
                    return Ok(vec![Val::Num((p + 1) as f64)]);
                }
                if n > 0 {
                    let mut p = idx;
                    let mut rem = n - 1;
                    while rem > 0 {
                        if p >= s.len() {
                            return Ok(vec![Val::Nil]);
                        }
                        p += 1;
                        while p < s.len() && (s[p] & 0xC0) == 0x80 {
                            p += 1;
                        }
                        rem -= 1;
                    }
                    Ok(vec![Val::Num((p + 1) as f64)])
                } else {
                    let mut p = idx;
                    let mut rem = -n;
                    while rem > 0 {
                        if p == 0 {
                            return Ok(vec![Val::Nil]);
                        }
                        p -= 1;
                        while p > 0 && (s[p] & 0xC0) == 0x80 {
                            p -= 1;
                        }
                        rem -= 1;
                    }
                    Ok(vec![Val::Num((p + 1) as f64)])
                }
            }
            HostFnKind::Utf8Codes => {
                let s = arg_str(&args, 0, "utf8.codes")?;
                let iter = self.cached_method(ev, "utf8", "codes_iter", HostFnKind::Utf8CodesIter);
                Ok(vec![iter, Val::str_from(s), Val::Num(0.0)])
            }
            HostFnKind::Utf8CodesIter => {
                let s = arg_str(&args, 0, "utf8.codes")?;
                let pos = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0) as usize;
                let next_pos = if pos == 0 {
                    0
                } else {
                    let mut p = pos;
                    while p < s.len() && (s[p] & 0xC0) == 0x80 {
                        p += 1;
                    }
                    p
                };
                if next_pos >= s.len() {
                    return Ok(vec![Val::Nil]);
                }
                let st = std::str::from_utf8(&s[next_pos..]).unwrap_or("");
                if let Some(ch) = st.chars().next() {
                    Ok(vec![
                        Val::Num((next_pos + 1) as f64),
                        Val::Num((ch as u32) as f64),
                    ])
                } else {
                    Ok(vec![Val::Nil])
                }
            }
            HostFnKind::Utf8Graphemes => {
                let s = arg_str(&args, 0, "utf8.graphemes")?;
                let len = s.len() as i64;
                let norm = |p: i64| if p < 0 { len + p + 1 } else { p };
                let start = norm(args.get(1).and_then(|v| v.as_num()).unwrap_or(1.0) as i64)
                    .clamp(1, len + 1) as usize;
                let end = norm(args.get(2).and_then(|v| v.as_num()).map(|n| n as i64).unwrap_or(len))
                    .clamp(0, len) as usize;
                let iter_id = ev.next_id();
                self.grapheme_iters.insert(iter_id, (s, start, end));
                let iter_fn = self.alloc_host_fn(ev, "graphemes_iter", HostFnKind::Utf8GraphemesIter(iter_id));
                Ok(vec![iter_fn])
            }
            HostFnKind::Utf8GraphemesIter(iter_id) => {
                if let Some((s, pos, end)) = self.grapheme_iters.get_mut(&iter_id) {
                    if *pos > *end || *pos > s.len() {
                        return Ok(vec![Val::Nil]);
                    }
                    let start = *pos;
                    let rem = std::str::from_utf8(&s[start - 1..(*end).min(s.len())]).unwrap_or("");
                    if let Some(ch) = rem.chars().next() {
                        let clen = ch.len_utf8();
                        let g_end = start + clen - 1;
                        *pos = g_end + 1;
                        return Ok(vec![Val::Num(start as f64), Val::Num(g_end as f64)]);
                    }
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::Print | HostFnKind::Warn => {
                let tag = if matches!(kind, HostFnKind::Warn) { "warn" } else { "print" };
                let parts: Vec<String> = args
                    .iter()
                    .map(|v| match v {
                        Val::Str(b) => String::from_utf8_lossy(b).into_owned(),
                        Val::Num(n) => format!("{}", n),
                        Val::Bool(b) => b.to_string(),
                        Val::Nil => "nil".to_string(),
                        other => format!("<{}>", other.type_name()),
                    })
                    .collect();
                if self.output_log.len() < 16 {
                    self.output_log.push(format!("{}({})", tag, parts.join(" ")));
                }
                Ok(vec![])
            }
            HostFnKind::Getgenv => Ok(vec![Val::Table(self.env_table.clone())]),
            HostFnKind::Getrenv => {
                let tbl = self
                    .renv_table
                    .clone()
                    .unwrap_or_else(|| self.env_table.clone());
                Ok(vec![Val::Table(tbl)])
            }
            HostFnKind::Clonefunction => {
                let Some(orig) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: missing argument #1 to 'clonefunction'".into(),
                    ));
                };
                if !matches!(
                    orig,
                    Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _)
                ) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'clonefunction' (function expected)".into(),
                    ));
                }
                let cid = ev.next_id();
                let fn_name = match &orig {
                    Val::HostFn(_, n) => *n,
                    _ => "",
                };
                self.cloned_fns.insert(cid, orig);
                let wrapper = self.alloc_host_fn(ev, fn_name, HostFnKind::ClonedFn(cid));
                Ok(vec![wrapper])
            }
            HostFnKind::Getrawmetatable => match args.first() {
                Some(Val::Table(t)) => Ok(vec![t
                    .borrow()
                    .metatable
                    .as_ref()
                    .map(|m| Val::Table(m.clone()))
                    .unwrap_or(Val::Nil)]),
                Some(Val::Userdata(_, ty, t)) => {
                    if let Some(m) = t.borrow().metatable.as_ref() {
                        return Ok(vec![Val::Table(m.clone())]);
                    }
                    let mt_id = ev.next_id();
                    let mut mt = LuaTable::new(mt_id);
                    let f_idx = self.alloc_host_fn(ev, "__index", HostFnKind::NoopMethod);
                    let f_nidx = self.alloc_host_fn(ev, "__newindex", HostFnKind::NoopMethod);
                    let f_nc = self.alloc_host_fn(ev, "__namecall", HostFnKind::NoopMethod);
                    let f_ts = self.alloc_host_fn(ev, "__tostring", HostFnKind::NoopMethod);
                    let _ = mt.raw_set(Val::str_from(b"__index".to_vec()), f_idx);
                    let _ = mt.raw_set(Val::str_from(b"__newindex".to_vec()), f_nidx);
                    let _ = mt.raw_set(Val::str_from(b"__namecall".to_vec()), f_nc);
                    let _ = mt.raw_set(Val::str_from(b"__tostring".to_vec()), f_ts);
                    let _ = mt.raw_set(
                        Val::str_from(b"__metatable".to_vec()),
                        Val::str_from(b"The metatable is locked".to_vec()),
                    );
                    let _ = mt.raw_set(
                        Val::str_from(b"__type".to_vec()),
                        Val::str_from(ty.as_bytes().to_vec()),
                    );
                    let mt_rc = Rc::new(RefCell::new(mt));
                    t.borrow_mut().metatable = Some(mt_rc.clone());
                    Ok(vec![Val::Table(mt_rc)])
                }
                _ => Ok(vec![Val::Nil]),
            },
            HostFnKind::Setrawmetatable => {
                if let Some(Val::Table(t)) = args.first() {
                    let mt = match args.get(1) {
                        Some(Val::Table(m)) => Some(m.clone()),
                        _ => None,
                    };
                    t.borrow_mut().metatable = mt;
                    Ok(vec![Val::Table(t.clone())])
                } else {
                    Ok(vec![args.first().cloned().unwrap_or(Val::Nil)])
                }
            }
            HostFnKind::Setreadonly => Ok(vec![]),
            HostFnKind::Isreadonly => Ok(vec![Val::Bool(false)]),
            HostFnKind::IdentifyExecutor => Ok(vec![
                Val::str_from(b"Wave".to_vec()),
                Val::str_from(b"1.0".to_vec()),
            ]),
            HostFnKind::Islclosure => {
                let target = match args.first() {
                    Some(Val::HostFn(hid, _)) => match self.host_fns.get(hid) {
                        Some(HostFnKind::ClonedFn(cid)) => self.cloned_fns.get(cid),
                        _ => args.first(),
                    },
                    other => other,
                };
                let is_lua = matches!(target, Some(Val::Closure(_)));
                Ok(vec![Val::Bool(is_lua)])
            }
            HostFnKind::Iscclosure => {
                let target = match args.first() {
                    Some(Val::HostFn(hid, _)) => match self.host_fns.get(hid) {
                        Some(HostFnKind::ClonedFn(cid)) => self.cloned_fns.get(cid),
                        _ => args.first(),
                    },
                    other => other,
                };
                let is_c = matches!(target, Some(Val::Builtin(_) | Val::HostFn(_, _)));
                Ok(vec![Val::Bool(is_c)])
            }
            HostFnKind::ClonedFn(_) | HostFnKind::DebugGetinfo => {
                Err(EvalError::Runtime("unrouted host fn".into()))
            }
            HostFnKind::HttpRequest => {
                let mut method = "GET".to_string();
                let mut url = "<unknown>".to_string();
                if let Some(Val::Table(t)) = args.first() {
                    let tb = t.borrow();
                    if let Val::Str(u) = tb.raw_get_str(b"Url") {
                        url = String::from_utf8_lossy(&u).into_owned();
                    } else if let Val::Str(u) = tb.raw_get_str(b"url") {
                        url = String::from_utf8_lossy(&u).into_owned();
                    }
                    if let Val::Str(m) = tb.raw_get_str(b"Method") {
                        method = String::from_utf8_lossy(&m).into_owned();
                    } else if let Val::Str(m) = tb.raw_get_str(b"method") {
                        method = String::from_utf8_lossy(&m).into_owned();
                    }
                }
                Err(EvalError::Runtime(format!(
                    "remote HTTP request blocked ({} {})",
                    method, url
                )))
            }
            HostFnKind::InstanceNew => {
                let cls_bytes = arg_str(&args, 0, "Instance.new")?;
                let cls = String::from_utf8_lossy(&cls_bytes).into_owned();
                let parent_id = match args.get(1) {
                    Some(Val::Userdata(pid, "Instance", _)) => Some(*pid),
                    _ => None,
                };
                let id = ev.next_id();
                let tbl = Rc::new(RefCell::new(LuaTable::new(id)));
                let _ = tbl
                    .borrow_mut()
                    .raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(cls.as_bytes().to_vec()));
                let _ = tbl
                    .borrow_mut()
                    .raw_set(Val::str_from(b"ClassName".to_vec()), Val::str_from(cls.as_bytes().to_vec()));
                self.instances.insert(
                    id,
                    MockInstance {
                        class_name: cls.clone(),
                        name: cls,
                        parent: parent_id,
                        size: (0.0, 0.0, 0.0, 0.0),
                        position: (0.0, 0.0, 0.0, 0.0),
                        control_points: Vec::new(),
                        children: Vec::new(),
                        tags: Vec::new(),
                        attributes: Vec::new(),
                        destroyed: false,
                    },
                );
                if let Some(pid) = parent_id {
                    if let Some(pinst) = self.instances.get_mut(&pid) {
                        if !pinst.children.contains(&id) {
                            pinst.children.push(id);
                        }
                    }
                }
                let val = Val::Userdata(id, "Instance", tbl);
                self.instance_vals.insert(id, val.clone());
                Ok(vec![val])
            }
            HostFnKind::GameGetService | HostFnKind::GameFindService => {
                let mname = if matches!(kind, HostFnKind::GameGetService) {
                    "GetService"
                } else {
                    "FindService"
                };
                if !matches!(args.first(), Some(Val::Userdata(_, "Instance", _))) {
                    return Err(EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function {}",
                        mname
                    )));
                }
                let svc_bytes = arg_str(&args, 1, mname)?;
                let svc = String::from_utf8_lossy(&svc_bytes).into_owned();
                Ok(vec![self.get_or_create_service(ev, &svc)])
            }
            HostFnKind::InstanceDestroy => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function Destroy".into(),
                    ));
                };
                let old_p = self.instances.get(id).and_then(|i| i.parent);
                if let Some(op) = old_p {
                    if let Some(pinst) = self.instances.get_mut(&op) {
                        pinst.children.retain(|&c| c != *id);
                    }
                }
                let desc = self.collect_descendants(*id);
                if let Some(inst) = self.instances.get_mut(id) {
                    inst.parent = None;
                    inst.children.clear();
                    inst.destroyed = true;
                }
                for cid in desc {
                    if let Some(c) = self.instances.get_mut(&cid) {
                        c.parent = None;
                        c.children.clear();
                        c.destroyed = true;
                    }
                }
                Ok(Vec::new())
            }
            HostFnKind::InstanceGetChildren => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetChildren".into(),
                    ));
                };
                let out_id = ev.next_id();
                let mut out = LuaTable::new(out_id);
                let cids = self
                    .instances
                    .get(id)
                    .map(|i| i.children.clone())
                    .unwrap_or_default();
                for (idx, cid) in cids.into_iter().enumerate() {
                    let cval = self.inst_val(cid);
                    let _ = out.raw_set(Val::Num((idx + 1) as f64), cval);
                }
                Ok(vec![Val::Table(Rc::new(RefCell::new(out)))])
            }
            HostFnKind::InstanceIsA => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function IsA".into(),
                    ));
                };
                let target_bytes = arg_str(&args, 1, "IsA")?;
                let target = String::from_utf8_lossy(&target_bytes);
                let mut ok = false;
                if let Some(inst) = self.instances.get(id) {
                    let mut cur = inst.class_name.as_str();
                    for _ in 0..16 {
                        if cur == target.as_ref() {
                            ok = true;
                            break;
                        }
                        if let Some(sup) = crate::roblox_api::superclass_of(cur) {
                            cur = sup;
                        } else {
                            break;
                        }
                    }
                }
                Ok(vec![Val::Bool(ok)])
            }
            HostFnKind::InstanceGetFullName => {
                let Some(Val::Userdata(mut cur, "Instance", _)) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetFullName".into(),
                    ));
                };
                let mut parts = Vec::new();
                for _ in 0..32 {
                    if let Some(inst) = self.instances.get(&cur) {
                        parts.push(inst.name.clone());
                        if let Some(pid) = inst.parent {
                            if pid == self.game_id {
                                break;
                            }
                            cur = pid;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                parts.reverse();
                Ok(vec![Val::str_from(parts.join(".").into_bytes())])
            }
            HostFnKind::InstanceIsDescendantOf => {
                let Some(Val::Userdata(mut cur, "Instance", _)) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function IsDescendantOf".into(),
                    ));
                };
                let mut ok = false;
                if let Some(Val::Userdata(anc, "Instance", _)) = args.get(1) {
                    for _ in 0..32 {
                        let Some(pid) = self.instances.get(&cur).and_then(|i| i.parent) else {
                            break;
                        };
                        if pid == *anc {
                            ok = true;
                            break;
                        }
                        cur = pid;
                    }
                }
                Ok(vec![Val::Bool(ok)])
            }
            HostFnKind::InstanceIsAncestorOf => {
                let Some(Val::Userdata(anc, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function IsAncestorOf".into(),
                    ));
                };
                let mut ok = false;
                if let Some(Val::Userdata(mut cur, "Instance", _)) = args.get(1).cloned() {
                    for _ in 0..32 {
                        let Some(pid) = self.instances.get(&cur).and_then(|i| i.parent) else {
                            break;
                        };
                        if pid == *anc {
                            ok = true;
                            break;
                        }
                        cur = pid;
                    }
                }
                Ok(vec![Val::Bool(ok)])
            }
            HostFnKind::InstanceFindFirstChild => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function FindFirstChild".into(),
                    ));
                };
                let name_bytes = arg_str(&args, 1, "FindFirstChild")?;
                let name = String::from_utf8_lossy(&name_bytes);
                let recursive = args.get(2).map(|v| v.is_truthy()).unwrap_or(false);
                if *id == self.game_id && crate::roblox_api::is_service(&name) {
                    return Ok(vec![self.get_or_create_service(ev, &name)]);
                }
                let pool: Vec<u64> = if recursive {
                    self.collect_descendants(*id)
                } else {
                    self.instances.get(id).map(|i| i.children.clone()).unwrap_or_default()
                };
                let found = pool
                    .into_iter()
                    .find(|cid| self.instances.get(cid).map(|c| c.name.as_str()) == Some(name.as_ref()));
                if let Some(cid) = found {
                    return Ok(vec![self.inst_val(cid)]);
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::InstanceFindFirstChildOfClass => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function FindFirstChildOfClass".into(),
                    ));
                };
                let cls_bytes = arg_str(&args, 1, "FindFirstChildOfClass")?;
                let cls = String::from_utf8_lossy(&cls_bytes);
                if *id == self.game_id && crate::roblox_api::is_service(&cls) {
                    return Ok(vec![self.get_or_create_service(ev, &cls)]);
                }
                let found = self.instances.get(id).and_then(|i| {
                    i.children
                        .iter()
                        .copied()
                        .find(|cid| self.instances.get(cid).map(|c| c.class_name.as_str()) == Some(cls.as_ref()))
                });
                if let Some(cid) = found {
                    return Ok(vec![self.inst_val(cid)]);
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::InstanceFindFirstChildWhichIsA => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function FindFirstChildWhichIsA".into(),
                    ));
                };
                let cls_bytes = arg_str(&args, 1, "FindFirstChildWhichIsA")?;
                let cls = String::from_utf8_lossy(&cls_bytes);
                let recursive = args.get(2).map(|v| v.is_truthy()).unwrap_or(false);
                if *id == self.game_id && crate::roblox_api::is_service(&cls) {
                    return Ok(vec![self.get_or_create_service(ev, &cls)]);
                }
                let pool: Vec<u64> = if recursive {
                    self.collect_descendants(*id)
                } else {
                    self.instances.get(id).map(|i| i.children.clone()).unwrap_or_default()
                };
                let found = pool.into_iter().find(|&cid| self.is_a_class(cid, &cls));
                if let Some(cid) = found {
                    return Ok(vec![self.inst_val(cid)]);
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::InstanceGetDescendants => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetDescendants".into(),
                    ));
                };
                let out_id = ev.next_id();
                let mut out = LuaTable::new(out_id);
                let desc = self.collect_descendants(*id);
                for (idx, cid) in desc.into_iter().enumerate() {
                    let _ = out.raw_set(Val::Num((idx + 1) as f64), self.inst_val(cid));
                }
                Ok(vec![Val::Table(Rc::new(RefCell::new(out)))])
            }
            HostFnKind::InstanceClone => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function Clone".into(),
                    ));
                };
                if let Some(mut inst) = self.instances.get(id).cloned() {
                    let nid = ev.next_id();
                    let ntbl = Rc::new(RefCell::new(LuaTable::new(nid)));
                    let _ = ntbl
                        .borrow_mut()
                        .raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(inst.name.as_bytes().to_vec()));
                    let _ = ntbl
                        .borrow_mut()
                        .raw_set(Val::str_from(b"ClassName".to_vec()), Val::str_from(inst.class_name.as_bytes().to_vec()));
                    inst.parent = None;
                    inst.children.clear();
                    self.instances.insert(nid, inst);
                    let val = Val::Userdata(nid, "Instance", ntbl);
                    self.instance_vals.insert(nid, val.clone());
                    return Ok(vec![val]);
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::InstanceWaitForChild => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function WaitForChild".into(),
                    ));
                };
                let name_bytes = arg_str(&args, 1, "WaitForChild")?;
                let name = String::from_utf8_lossy(&name_bytes);
                if *id == self.game_id && crate::roblox_api::is_service(&name) {
                    return Ok(vec![self.get_or_create_service(ev, &name)]);
                }
                let found = self.instances.get(id).and_then(|i| {
                    i.children
                        .iter()
                        .copied()
                        .find(|cid| self.instances.get(cid).map(|c| c.name.as_str()) == Some(name.as_ref()))
                });
                if let Some(cid) = found {
                    return Ok(vec![self.inst_val(cid)]);
                }
                if args.get(2).and_then(|v| v.as_num()).is_some() {
                    return Ok(vec![Val::Nil]);
                }
                Err(EvalError::Yield(Vec::new()))
            }
            HostFnKind::InstanceQueryDescendants => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function QueryDescendants".into(),
                    ));
                };
                let sel_bytes = arg_str(&args, 1, "QueryDescendants")?;
                let sel_str = String::from_utf8_lossy(&sel_bytes);
                let out_id = ev.next_id();
                let mut out = LuaTable::new(out_id);
                let desc = self.collect_descendants(*id);
                let mut matched_ids = Vec::new();
                for sub in sel_str.split(',') {
                    let sub = sub.trim();
                    if sub.is_empty() {
                        continue;
                    }
                    // Handle simple `>` direct-child or whitespace descendant chains
                    let direct_only = sub.starts_with('>');
                    let cleaned = sub.trim_start_matches('>').trim();
                    let parts: Vec<&str> = cleaned.split('>').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
                    let last = parts.last().copied().unwrap_or(cleaned);
                    let candidates: Vec<u64> = if direct_only && parts.len() == 1 {
                        self.instances.get(id).map(|i| i.children.clone()).unwrap_or_default()
                    } else {
                        desc.clone()
                    };
                    for cid in candidates {
                        if self.matches_simple_selector(cid, last) && !matched_ids.contains(&cid) {
                            matched_ids.push(cid);
                        }
                    }
                }
                for (i, cid) in matched_ids.into_iter().enumerate() {
                    let _ = out.raw_set(Val::Num((i + 1) as f64), self.inst_val(cid));
                }
                Ok(vec![Val::Table(Rc::new(RefCell::new(out)))])
            }
            HostFnKind::InstanceFindFirstAncestor => {
                let Some(Val::Userdata(mut cur, "Instance", _)) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function FindFirstAncestor".into(),
                    ));
                };
                let nb = arg_str(&args, 1, "FindFirstAncestor")?;
                let name = String::from_utf8_lossy(&nb);
                for _ in 0..32 {
                    let Some(pid) = self.instances.get(&cur).and_then(|i| i.parent) else { break };
                    if self.instances.get(&pid).map(|i| i.name.as_str()) == Some(name.as_ref()) {
                        return Ok(vec![self.inst_val(pid)]);
                    }
                    cur = pid;
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::InstanceFindFirstAncestorOfClass => {
                let Some(Val::Userdata(mut cur, "Instance", _)) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function FindFirstAncestorOfClass".into(),
                    ));
                };
                let cb = arg_str(&args, 1, "FindFirstAncestorOfClass")?;
                let cls = String::from_utf8_lossy(&cb);
                for _ in 0..32 {
                    let Some(pid) = self.instances.get(&cur).and_then(|i| i.parent) else { break };
                    if self.instances.get(&pid).map(|i| i.class_name.as_str()) == Some(cls.as_ref()) {
                        return Ok(vec![self.inst_val(pid)]);
                    }
                    cur = pid;
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::InstanceFindFirstAncestorWhichIsA => {
                let Some(Val::Userdata(mut cur, "Instance", _)) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function FindFirstAncestorWhichIsA".into(),
                    ));
                };
                let cb = arg_str(&args, 1, "FindFirstAncestorWhichIsA")?;
                let cls = String::from_utf8_lossy(&cb);
                for _ in 0..32 {
                    let Some(pid) = self.instances.get(&cur).and_then(|i| i.parent) else { break };
                    if self.is_a_class(pid, &cls) {
                        return Ok(vec![self.inst_val(pid)]);
                    }
                    cur = pid;
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::InstanceClearAllChildren => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function ClearAllChildren".into(),
                    ));
                };
                let cids = self
                    .instances
                    .get_mut(id)
                    .map(|i| std::mem::take(&mut i.children))
                    .unwrap_or_default();
                for cid in cids {
                    if let Some(c) = self.instances.get_mut(&cid) {
                        c.parent = None;
                    }
                }
                Ok(Vec::new())
            }
            HostFnKind::InstanceGetPropertyChangedSignal
            | HostFnKind::InstanceGetAttributeChangedSignal
            | HostFnKind::InstanceGetStyledPropertyChangedSignal => {
                let mname = match kind {
                    HostFnKind::InstanceGetPropertyChangedSignal => "GetPropertyChangedSignal",
                    HostFnKind::InstanceGetAttributeChangedSignal => "GetAttributeChangedSignal",
                    _ => "GetStyledPropertyChangedSignal",
                };
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function {}",
                        mname
                    )));
                };
                let pb = arg_str(&args, 1, mname)?;
                let prop = String::from_utf8_lossy(&pb).into_owned();
                let sid = ev.next_id();
                self.signals.insert(sid, (*id, format!("Changed:{}", prop)));
                let stbl = Rc::new(RefCell::new(LuaTable::new(sid)));
                let _ = stbl.borrow_mut().raw_set(
                    Val::str_from(b"Name".to_vec()),
                    Val::str_from(format!("Signal {}", prop).into_bytes()),
                );
                Ok(vec![Val::Userdata(sid, "RBXScriptSignal", stbl)])
            }
            HostFnKind::InstanceGetDebugId => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetDebugId".into(),
                    ));
                };
                Ok(vec![Val::str_from(format!("inst_{}", id).into_bytes())])
            }
            HostFnKind::CollectionGetTagged => {
                if !matches!(args.first(), Some(Val::Userdata(_, "Instance", _))) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetTagged".into(),
                    ));
                }
                let tb = arg_str(&args, 1, "GetTagged")?;
                let tag = String::from_utf8_lossy(&tb);
                let out_id = ev.next_id();
                let mut out = LuaTable::new(out_id);
                let ids: Vec<u64> = self
                    .instances
                    .iter()
                    .filter(|(_, inst)| inst.tags.iter().any(|t| t == tag.as_ref()))
                    .map(|(&id, _)| id)
                    .collect();
                for (i, id) in ids.into_iter().enumerate() {
                    let _ = out.raw_set(Val::Num((i + 1) as f64), self.inst_val(id));
                }
                Ok(vec![Val::Table(Rc::new(RefCell::new(out)))])
            }
            HostFnKind::InstanceAddTag => {
                // Supports both `inst:AddTag(tag)` and `CollectionService:AddTag(inst, tag)`
                let (target_id, tag_idx) = match (args.first(), args.get(1)) {
                    (Some(Val::Userdata(id, "Instance", _)), Some(Val::Userdata(tid, "Instance", _)))
                        if self.instances.get(id).map(|i| i.class_name.as_str()) == Some("CollectionService") =>
                    {
                        (*tid, 2)
                    }
                    (Some(Val::Userdata(id, "Instance", _)), _) => (*id, 1),
                    _ => {
                        return Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: Expected ':' not '.' calling member function AddTag".into(),
                        ))
                    }
                };
                let tb = arg_str(&args, tag_idx, "AddTag")?;
                let tag = String::from_utf8_lossy(&tb).into_owned();
                if let Some(inst) = self.instances.get_mut(&target_id) {
                    if !inst.tags.contains(&tag) {
                        inst.tags.push(tag);
                    }
                }
                Ok(Vec::new())
            }
            HostFnKind::InstanceRemoveTag => {
                let (target_id, tag_idx) = match (args.first(), args.get(1)) {
                    (Some(Val::Userdata(id, "Instance", _)), Some(Val::Userdata(tid, "Instance", _)))
                        if self.instances.get(id).map(|i| i.class_name.as_str()) == Some("CollectionService") =>
                    {
                        (*tid, 2)
                    }
                    (Some(Val::Userdata(id, "Instance", _)), _) => (*id, 1),
                    _ => {
                        return Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: Expected ':' not '.' calling member function RemoveTag".into(),
                        ))
                    }
                };
                let tb = arg_str(&args, tag_idx, "RemoveTag")?;
                let tag = String::from_utf8_lossy(&tb);
                if let Some(inst) = self.instances.get_mut(&target_id) {
                    inst.tags.retain(|t| t != tag.as_ref());
                }
                Ok(Vec::new())
            }
            HostFnKind::InstanceHasTag => {
                let (target_id, tag_idx) = match (args.first(), args.get(1)) {
                    (Some(Val::Userdata(id, "Instance", _)), Some(Val::Userdata(tid, "Instance", _)))
                        if self.instances.get(id).map(|i| i.class_name.as_str()) == Some("CollectionService") =>
                    {
                        (*tid, 2)
                    }
                    (Some(Val::Userdata(id, "Instance", _)), _) => (*id, 1),
                    _ => {
                        return Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: Expected ':' not '.' calling member function HasTag".into(),
                        ))
                    }
                };
                let tb = arg_str(&args, tag_idx, "HasTag")?;
                let tag = String::from_utf8_lossy(&tb);
                let has = self
                    .instances
                    .get(&target_id)
                    .map(|i| i.tags.iter().any(|t| t == tag.as_ref()))
                    .unwrap_or(false);
                Ok(vec![Val::Bool(has)])
            }
            HostFnKind::InstanceGetTags => {
                let target_id = match (args.first(), args.get(1)) {
                    (Some(Val::Userdata(id, "Instance", _)), Some(Val::Userdata(tid, "Instance", _)))
                        if self.instances.get(id).map(|i| i.class_name.as_str()) == Some("CollectionService") =>
                    {
                        *tid
                    }
                    (Some(Val::Userdata(id, "Instance", _)), _) => *id,
                    _ => {
                        return Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetTags".into(),
                        ))
                    }
                };
                let out_id = ev.next_id();
                let mut out = LuaTable::new(out_id);
                if let Some(inst) = self.instances.get(&target_id) {
                    for (i, t) in inst.tags.iter().enumerate() {
                        let _ = out.raw_set(Val::Num((i + 1) as f64), Val::str_from(t.as_bytes().to_vec()));
                    }
                }
                Ok(vec![Val::Table(Rc::new(RefCell::new(out)))])
            }
            HostFnKind::InstanceSetAttribute => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function SetAttribute".into(),
                    ));
                };
                let nb = arg_str(&args, 1, "SetAttribute")?;
                let name = String::from_utf8_lossy(&nb).into_owned();
                let val = args.get(2).cloned().unwrap_or(Val::Nil);
                if let Some(inst) = self.instances.get_mut(id) {
                    if matches!(val, Val::Nil) {
                        inst.attributes.retain(|(k, _)| k != &name);
                    } else if let Some((_, slot)) = inst.attributes.iter_mut().find(|(k, _)| k == &name) {
                        *slot = val;
                    } else {
                        inst.attributes.push((name, val));
                    }
                }
                Ok(Vec::new())
            }
            HostFnKind::InstanceGetAttribute => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetAttribute".into(),
                    ));
                };
                let nb = arg_str(&args, 1, "GetAttribute")?;
                let name = String::from_utf8_lossy(&nb);
                let val = self
                    .instances
                    .get(id)
                    .and_then(|i| i.attributes.iter().find(|(k, _)| k == name.as_ref()).map(|(_, v)| v.clone()))
                    .unwrap_or(Val::Nil);
                Ok(vec![val])
            }
            HostFnKind::InstanceGetAttributes => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetAttributes".into(),
                    ));
                };
                let out_id = ev.next_id();
                let mut out = LuaTable::new(out_id);
                if let Some(inst) = self.instances.get(id) {
                    for (k, v) in &inst.attributes {
                        let _ = out.raw_set(Val::str_from(k.as_bytes().to_vec()), v.clone());
                    }
                }
                Ok(vec![Val::Table(Rc::new(RefCell::new(out)))])
            }
            HostFnKind::SignalConnect | HostFnKind::SignalOnce => {
                let mname = if matches!(kind, HostFnKind::SignalConnect) { "Connect" } else { "Once" };
                if !matches!(args.first(), Some(Val::Userdata(_, "RBXScriptSignal", _))) {
                    return Err(EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function {}",
                        mname
                    )));
                }
                if !matches!(
                    args.get(1),
                    Some(Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _))
                ) {
                    return Err(EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: invalid argument #2 to '{}' (function expected)",
                        mname
                    )));
                }
                let cid = ev.next_id();
                self.connections.insert(cid, true);
                let ctbl = Rc::new(RefCell::new(LuaTable::new(cid)));
                let _ = ctbl
                    .borrow_mut()
                    .raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(b"Connection".to_vec()));
                Ok(vec![Val::Userdata(cid, "RBXScriptConnection", ctbl)])
            }
            HostFnKind::SignalWait => {
                if !matches!(args.first(), Some(Val::Userdata(_, "RBXScriptSignal", _))) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function Wait".into(),
                    ));
                }
                Err(EvalError::Yield(Vec::new()))
            }
            HostFnKind::ConnectionDisconnect => {
                let Some(Val::Userdata(cid, "RBXScriptConnection", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function Disconnect".into(),
                    ));
                };
                self.connections.insert(*cid, false);
                Ok(Vec::new())
            }
            HostFnKind::RunServiceIsStudio => {
                if !matches!(args.first(), Some(Val::Userdata(_, "Instance", _))) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function IsStudio".into(),
                    ));
                }
                Ok(vec![Val::Bool(false)])
            }
            HostFnKind::RunServiceIsServer => {
                if !matches!(args.first(), Some(Val::Userdata(_, "Instance", _))) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function IsServer".into(),
                    ));
                }
                Ok(vec![Val::Bool(false)])
            }
            HostFnKind::RunServiceIsClient => {
                if !matches!(args.first(), Some(Val::Userdata(_, "Instance", _))) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function IsClient".into(),
                    ));
                }
                Ok(vec![Val::Bool(true)])
            }
            HostFnKind::Path2DControlPointNew => {
                if args.is_empty() {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: missing argument #1 to 'Path2DControlPoint.new'".into(),
                    ));
                }
                let get_u2 = |idx: usize| -> Result<(f64, f64, f64, f64), EvalError> {
                    match args.get(idx) {
                        Some(Val::Roblox(RobloxConst::UDim2(a, b, c, d))) => Ok((*a, *b, *c, *d)),
                        None if idx > 0 => Ok((0.0, 0.0, 0.0, 0.0)),
                        _ => Err(EvalError::Runtime(format!(
                            "[string \"luraph\"]:1: invalid argument #{} to 'Path2DControlPoint.new' (UDim2 expected)",
                            idx + 1
                        ))),
                    }
                };
                let pos = get_u2(0)?;
                let lt = get_u2(1)?;
                let rt = get_u2(2)?;
                let id = ev.next_id();
                self.path2d_cps.insert(id, Path2DCP { pos, lt, rt });
                Ok(vec![Val::Userdata(
                    id,
                    "Path2DControlPoint",
                    Rc::new(RefCell::new(LuaTable::new(id))),
                )])
            }
            HostFnKind::Path2DSetControlPoints => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function SetControlPoints".into(),
                    ));
                };
                let tbl = arg_table(&args, 1, "SetControlPoints")?;
                let mut cps = Vec::new();
                {
                    let tb = tbl.borrow();
                    let len = tb.raw_len();
                    for i in 1..=len {
                        if let Val::Userdata(cpid, "Path2DControlPoint", _) = tb.raw_get_int(i as i64) {
                            if let Some(&cp) = self.path2d_cps.get(&cpid) {
                                cps.push(cp);
                            }
                        }
                    }
                }
                if let Some(inst) = self.instances.get_mut(pid) {
                    inst.control_points = cps;
                }
                Ok(Vec::new())
            }
            HostFnKind::Path2DGetControlPoints => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetControlPoints".into(),
                    ));
                };
                let out_id = ev.next_id();
                let mut out = LuaTable::new(out_id);
                let cps = self
                    .instances
                    .get(pid)
                    .map(|i| i.control_points.clone())
                    .unwrap_or_default();
                for (idx, cp) in cps.into_iter().enumerate() {
                    let cid = ev.next_id();
                    self.path2d_cps.insert(cid, cp);
                    let _ = out.raw_set(
                        Val::Num((idx + 1) as f64),
                        Val::Userdata(
                            cid,
                            "Path2DControlPoint",
                            Rc::new(RefCell::new(LuaTable::new(cid))),
                        ),
                    );
                }
                Ok(vec![Val::Table(Rc::new(RefCell::new(out)))])
            }
            HostFnKind::Path2DGetControlPoint => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetControlPoint".into(),
                    ));
                };
                let idx = arg_num(&args, 1, "GetControlPoint")? as usize;
                if let Some(cp) = self
                    .instances
                    .get(pid)
                    .and_then(|i| i.control_points.get(idx.saturating_sub(1)))
                    .copied()
                {
                    let cid = ev.next_id();
                    self.path2d_cps.insert(cid, cp);
                    return Ok(vec![Val::Userdata(
                        cid,
                        "Path2DControlPoint",
                        Rc::new(RefCell::new(LuaTable::new(cid))),
                    )]);
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::Path2DUpdateControlPoint => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function UpdateControlPoint".into(),
                    ));
                };
                let idx = arg_num(&args, 1, "UpdateControlPoint")? as usize;
                let Some(Val::Userdata(cpid, "Path2DControlPoint", _)) = args.get(2) else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #2 to 'UpdateControlPoint' (Path2DControlPoint expected)".into(),
                    ));
                };
                if let Some(&cp) = self.path2d_cps.get(cpid) {
                    if let Some(inst) = self.instances.get_mut(pid) {
                        if idx >= 1 && idx <= inst.control_points.len() {
                            inst.control_points[idx - 1] = cp;
                        }
                    }
                }
                Ok(Vec::new())
            }
            HostFnKind::Path2DInsertControlPoint => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function InsertControlPoint".into(),
                    ));
                };
                let idx = arg_num(&args, 1, "InsertControlPoint")? as usize;
                let Some(Val::Userdata(cpid, "Path2DControlPoint", _)) = args.get(2) else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #2 to 'InsertControlPoint' (Path2DControlPoint expected)".into(),
                    ));
                };
                if let Some(&cp) = self.path2d_cps.get(cpid) {
                    if let Some(inst) = self.instances.get_mut(pid) {
                        let pos = idx.saturating_sub(1).min(inst.control_points.len());
                        inst.control_points.insert(pos, cp);
                    }
                }
                Ok(Vec::new())
            }
            HostFnKind::Path2DRemoveControlPoint => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function RemoveControlPoint".into(),
                    ));
                };
                let idx = arg_num(&args, 1, "RemoveControlPoint")? as usize;
                if let Some(inst) = self.instances.get_mut(pid) {
                    if idx >= 1 && idx <= inst.control_points.len() {
                        inst.control_points.remove(idx - 1);
                    }
                }
                Ok(Vec::new())
            }
            HostFnKind::Path2DGetMaxControlPoints => {
                if !matches!(args.first(), Some(Val::Userdata(_, "Instance", _))) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetMaxControlPoints".into(),
                    ));
                }
                Ok(vec![Val::Num(50.0)])
            }
            HostFnKind::Path2DGetSegmentCount => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetSegmentCount".into(),
                    ));
                };
                let n = self
                    .instances
                    .get(pid)
                    .map(|i| i.control_points.len().saturating_sub(1))
                    .unwrap_or(0);
                Ok(vec![Val::Num(n as f64)])
            }
            HostFnKind::Path2DGetLength => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetLength".into(),
                    ));
                };
                let (w, h, cps) = self.path2d_geom(*pid);
                let len = eval_path2d_bezier_length(w, h, &cps);
                Ok(vec![Val::Num(len)])
            }
            HostFnKind::Path2DGetPositionOnCurve => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetPositionOnCurve".into(),
                    ));
                };
                let t = arg_num(&args, 1, "GetPositionOnCurve")?;
                let (w, h, cps) = self.path2d_geom(*pid);
                let (xs, xo, ys, yo) = eval_path2d_pos_on_curve(w, h, &cps, t);
                Ok(vec![Val::Roblox(RobloxConst::UDim2(xs, xo, ys, yo))])
            }
            HostFnKind::Path2DGetPositionOnCurveArcLength => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetPositionOnCurveArcLength".into(),
                    ));
                };
                let t = arg_num(&args, 1, "GetPositionOnCurveArcLength")?;
                let (w, h, cps) = self.path2d_geom(*pid);
                let (xs, xo, ys, yo) = eval_path2d_pos_arc_length(w, h, &cps, t);
                Ok(vec![Val::Roblox(RobloxConst::UDim2(xs, xo, ys, yo))])
            }
            HostFnKind::Path2DGetTangentOnCurve => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetTangentOnCurve".into(),
                    ));
                };
                let t = arg_num(&args, 1, "GetTangentOnCurve")?;
                let (w, h, cps) = self.path2d_geom(*pid);
                let (tx, ty) = eval_path2d_tangent_on_curve(w, h, &cps, t);
                Ok(vec![Val::Roblox(RobloxConst::Vector2(tx, ty))])
            }
            HostFnKind::Path2DGetTangentOnCurveArcLength => {
                let Some(Val::Userdata(pid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetTangentOnCurveArcLength".into(),
                    ));
                };
                let t = arg_num(&args, 1, "GetTangentOnCurveArcLength")?;
                let (w, h, cps) = self.path2d_geom(*pid);
                let (tx, ty) = eval_path2d_tangent_arc_length(w, h, &cps, t);
                Ok(vec![Val::Roblox(RobloxConst::Vector2(tx, ty))])
            }
            HostFnKind::Path2DGetBoundingRect => {
                if !matches!(args.first(), Some(Val::Userdata(_, "Instance", _))) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetBoundingRect".into(),
                    ));
                }
                Ok(vec![Val::Roblox(RobloxConst::Rect(0.0, 0.0, 0.0, 0.0))])
            }
            HostFnKind::Vector3FromAxis => {
                let Some(Val::Userdata(id, "EnumItem", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'FromAxis' (Enum.Axis expected)".into(),
                    ));
                };
                let v = self.enum_items.get(id).map(|x| x.2).unwrap_or(-1);
                let vec = match v {
                    0 => RobloxConst::Vector3(1.0, 0.0, 0.0),
                    1 => RobloxConst::Vector3(0.0, 1.0, 0.0),
                    2 => RobloxConst::Vector3(0.0, 0.0, 1.0),
                    _ => {
                        return Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: invalid Axis enum".into(),
                        ))
                    }
                };
                Ok(vec![Val::Roblox(vec)])
            }
            HostFnKind::Vector3FromNormalId => {
                let Some(Val::Userdata(id, "EnumItem", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'FromNormalId' (Enum.NormalId expected)".into(),
                    ));
                };
                let v = self.enum_items.get(id).map(|x| x.2).unwrap_or(-1);
                let vec = match v {
                    0 => RobloxConst::Vector3(1.0, 0.0, 0.0),  // Right
                    1 => RobloxConst::Vector3(0.0, 1.0, 0.0),  // Top
                    2 => RobloxConst::Vector3(0.0, 0.0, 1.0),  // Back
                    3 => RobloxConst::Vector3(-1.0, 0.0, 0.0), // Left
                    4 => RobloxConst::Vector3(0.0, -1.0, 0.0), // Bottom
                    5 => RobloxConst::Vector3(0.0, 0.0, -1.0), // Front
                    _ => {
                        return Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: invalid NormalId enum".into(),
                        ))
                    }
                };
                Ok(vec![Val::Roblox(vec)])
            }
            HostFnKind::Vec3Method(m) => {
                let (ax, ay, az) = match args.first() {
                    Some(Val::Roblox(RobloxConst::Vector3(x, y, z)))
                    | Some(Val::Roblox(RobloxConst::Vector(x, y, z))) => (*x, *y, *z),
                    _ => (0.0, 0.0, 0.0),
                };
                let (bx, by, bz) = match args.get(1) {
                    Some(Val::Roblox(RobloxConst::Vector3(x, y, z)))
                    | Some(Val::Roblox(RobloxConst::Vector(x, y, z))) => (*x, *y, *z),
                    _ => (0.0, 0.0, 0.0),
                };
                match m {
                    "Abs" => Ok(vec![Val::Roblox(RobloxConst::Vector3(ax.abs(), ay.abs(), az.abs()))]),
                    "Ceil" => Ok(vec![Val::Roblox(RobloxConst::Vector3(ax.ceil(), ay.ceil(), az.ceil()))]),
                    "Floor" => Ok(vec![Val::Roblox(RobloxConst::Vector3(ax.floor(), ay.floor(), az.floor()))]),
                    "Sign" => {
                        let s = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
                        Ok(vec![Val::Roblox(RobloxConst::Vector3(s(ax), s(ay), s(az)))])
                    }
                    "Dot" => Ok(vec![Val::Num(ax * bx + ay * by + az * bz)]),
                    "Cross" => Ok(vec![Val::Roblox(RobloxConst::Vector3(
                        ay * bz - az * by,
                        az * bx - ax * bz,
                        ax * by - ay * bx,
                    ))]),
                    "Angle" => {
                        let d = (ax * bx + ay * by + az * bz)
                            / ((ax * ax + ay * ay + az * az).sqrt()
                                * (bx * bx + by * by + bz * bz).sqrt())
                            .max(1e-12);
                        Ok(vec![Val::Num(d.clamp(-1.0, 1.0).acos())])
                    }
                    "FuzzyEq" => {
                        let eps = args.get(2).and_then(|v| v.as_num()).unwrap_or(1e-5);
                        let ok = (ax - bx).abs() <= eps && (ay - by).abs() <= eps && (az - bz).abs() <= eps;
                        Ok(vec![Val::Bool(ok)])
                    }
                    "Lerp" => {
                        let t = args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0);
                        Ok(vec![Val::Roblox(RobloxConst::Vector3(
                            ax + (bx - ax) * t,
                            ay + (by - ay) * t,
                            az + (bz - az) * t,
                        ))])
                    }
                    "Max" => Ok(vec![Val::Roblox(RobloxConst::Vector3(ax.max(bx), ay.max(by), az.max(bz)))]),
                    "Min" => Ok(vec![Val::Roblox(RobloxConst::Vector3(ax.min(bx), ay.min(by), az.min(bz)))]),
                    _ => Ok(Vec::new()),
                }
            }
            HostFnKind::Vec2Method(m) => {
                let (ax, ay) = match args.first() {
                    Some(Val::Roblox(RobloxConst::Vector2(x, y))) => (*x, *y),
                    _ => (0.0, 0.0),
                };
                let (bx, by) = match args.get(1) {
                    Some(Val::Roblox(RobloxConst::Vector2(x, y))) => (*x, *y),
                    _ => (0.0, 0.0),
                };
                match m {
                    "Abs" => Ok(vec![Val::Roblox(RobloxConst::Vector2(ax.abs(), ay.abs()))]),
                    "Ceil" => Ok(vec![Val::Roblox(RobloxConst::Vector2(ax.ceil(), ay.ceil()))]),
                    "Floor" => Ok(vec![Val::Roblox(RobloxConst::Vector2(ax.floor(), ay.floor()))]),
                    "Sign" => {
                        let s = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
                        Ok(vec![Val::Roblox(RobloxConst::Vector2(s(ax), s(ay)))])
                    }
                    "Dot" => Ok(vec![Val::Num(ax * bx + ay * by)]),
                    "Cross" => Ok(vec![Val::Num(ax * by - ay * bx)]),
                    "Angle" => Ok(vec![Val::Num(0.0)]),
                    "FuzzyEq" => {
                        let eps = args.get(2).and_then(|v| v.as_num()).unwrap_or(1e-5);
                        Ok(vec![Val::Bool((ax - bx).abs() <= eps && (ay - by).abs() <= eps)])
                    }
                    "Lerp" => {
                        let t = args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0);
                        Ok(vec![Val::Roblox(RobloxConst::Vector2(
                            ax + (bx - ax) * t,
                            ay + (by - ay) * t,
                        ))])
                    }
                    "Max" => Ok(vec![Val::Roblox(RobloxConst::Vector2(ax.max(bx), ay.max(by)))]),
                    "Min" => Ok(vec![Val::Roblox(RobloxConst::Vector2(ax.min(bx), ay.min(by)))]),
                    _ => Ok(Vec::new()),
                }
            }
            HostFnKind::UDim2Method("Lerp") => {
                let (a1, a2, a3, a4) = match args.first() {
                    Some(Val::Roblox(RobloxConst::UDim2(a, b, c, d))) => (*a, *b, *c, *d),
                    _ => (0.0, 0.0, 0.0, 0.0),
                };
                let (b1, b2, b3, b4) = match args.get(1) {
                    Some(Val::Roblox(RobloxConst::UDim2(a, b, c, d))) => (*a, *b, *c, *d),
                    _ => (0.0, 0.0, 0.0, 0.0),
                };
                let t = args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0);
                Ok(vec![Val::Roblox(RobloxConst::UDim2(
                    a1 + (b1 - a1) * t,
                    a2 + (b2 - a2) * t,
                    a3 + (b3 - a3) * t,
                    a4 + (b4 - a4) * t,
                ))])
            }
            HostFnKind::UDim2Method(_) => Ok(Vec::new()),
            HostFnKind::CFrameCtor(_) => {
                let mut mat = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
                if let Some(Val::Roblox(RobloxConst::Vector3(x, y, z))) = args.first() {
                    mat[0] = *x;
                    mat[1] = *y;
                    mat[2] = *z;
                } else if args.len() >= 3 {
                    if let (Some(x), Some(y), Some(z)) =
                        (args[0].as_num(), args[1].as_num(), args[2].as_num())
                    {
                        mat[0] = x;
                        mat[1] = y;
                        mat[2] = z;
                    }
                }
                Ok(vec![self.new_cframe(ev, mat)])
            }
            HostFnKind::CFrameMethod(m) => {
                let mat = match args.first() {
                    Some(Val::Userdata(id, "CFrame", _)) => self
                        .cframes
                        .get(id)
                        .copied()
                        .unwrap_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
                    _ => [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                };
                match m {
                    "Inverse" | "Orthonormalize" | "Lerp" | "ToWorldSpace" | "ToObjectSpace" => {
                        Ok(vec![self.new_cframe(ev, mat)])
                    }
                    "PointToWorldSpace" | "PointToObjectSpace" | "VectorToWorldSpace"
                    | "VectorToObjectSpace" => {
                        Ok(vec![Val::Roblox(RobloxConst::Vector3(mat[0], mat[1], mat[2]))])
                    }
                    "ToEulerAnglesXYZ" | "ToEulerAnglesYXZ" | "ToEulerAngles" | "ToOrientation" => {
                        Ok(vec![Val::Num(0.0), Val::Num(0.0), Val::Num(0.0)])
                    }
                    "GetComponents" => Ok(mat.iter().map(|&v| Val::Num(v)).collect()),
                    "ToAxisAngle" => Ok(vec![
                        Val::Roblox(RobloxConst::Vector3(1.0, 0.0, 0.0)),
                        Val::Num(0.0),
                    ]),
                    "FuzzyEq" => Ok(vec![Val::Bool(true)]),
                    "AngleBetween" => Ok(vec![Val::Num(0.0)]),
                    _ => Ok(Vec::new()),
                }
            }
            HostFnKind::RandomNew => {
                let seed: u64 = match args.first() {
                    None | Some(Val::Nil) => 0x9E37_79B9_7F4A_7C15u64 ^ ev.next_id(),
                    Some(Val::Num(n)) => (n.floor() as i64) as u64,
                    Some(_) => {
                        return Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: invalid argument #1 to 'new' (number expected)".into(),
                        ))
                    }
                };
                let id = ev.next_id();
                let st0 = pcg32_seed(seed);
                self.random_states.insert(id, st0);
                Ok(vec![Val::Userdata(
                    id,
                    "Random",
                    Rc::new(RefCell::new(LuaTable::new(id))),
                )])
            }
            HostFnKind::RandomMethod(m) => {
                let Some(Val::Userdata(rid, "Random", _)) = args.first() else {
                    return Err(EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function {}",
                        m
                    )));
                };
                let rid = *rid;
                let mut st = self.random_states.get(&rid).copied().unwrap_or_else(|| pcg32_seed(0));
                if m == "Clone" {
                    let nid = ev.next_id();
                    self.random_states.insert(nid, st);
                    return Ok(vec![Val::Userdata(
                        nid,
                        "Random",
                        Rc::new(RefCell::new(LuaTable::new(nid))),
                    )]);
                }
                match m {
                    "NextNumber" => {
                        let u = pcg32_next_double(&mut st);
                        self.random_states.insert(rid, st);
                        let lo = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0);
                        let hi = args.get(2).and_then(|v| v.as_num()).unwrap_or(1.0);
                        let res = lo + u * (hi - lo);
                        Ok(vec![Val::Num(res)])
                    }
                    "NextInteger" => {
                        let lo = arg_num(&args, 1, "NextInteger")? as i64;
                        let hi = arg_num(&args, 2, "NextInteger")? as i64;
                        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                        let span = ((hi as i128 - lo as i128) + 1) as u64;
                        let off = if span == 0 || span > (u32::MAX as u64) {
                            pcg32_random(&mut st) as i128
                        } else {
                            pcg32_bounded_lemire(&mut st, span as u32) as i128
                        };
                        self.random_states.insert(rid, st);
                        let res = (lo as i128 + off) as f64;
                        Ok(vec![Val::Num(res)])
                    }
                    "NextUnitVector" => {
                        let z = pcg32_next_double(&mut st) * 2.0 - 1.0;
                        let phi = pcg32_next_double(&mut st) * std::f64::consts::TAU;
                        self.random_states.insert(rid, st);
                        let r = (1.0 - z * z).max(0.0).sqrt();
                        Ok(vec![Val::Roblox(RobloxConst::Vector3(
                            r * phi.cos(),
                            r * phi.sin(),
                            z,
                        ))])
                    }
                    "Shuffle" => {
                        let tbl = arg_table(&args, 1, "Shuffle")?;
                        let mut tb = tbl.borrow_mut();
                        let n = tb.raw_len();
                        if n >= 2 {
                            for i in (1..n).rev() {
                                let j = pcg32_bounded_lemire(&mut st, (i + 1) as u32) as usize;
                                let vi = tb.raw_get_int((i + 1) as i64);
                                let vj = tb.raw_get_int((j + 1) as i64);
                                let _ = tb.raw_set(Val::Num((i + 1) as f64), vj);
                                let _ = tb.raw_set(Val::Num((j + 1) as f64), vi);
                            }
                        }
                        self.random_states.insert(rid, st);
                        Ok(Vec::new())
                    }
                    _ => Ok(Vec::new()),
                }
            }
            HostFnKind::EnumFromValue => {
                let Some(Val::Userdata(eid, "Enum", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function FromValue".into(),
                    ));
                };
                let val = arg_num(&args, 1, "FromValue")? as i64;
                let ename = self.enum_types.get(eid).cloned().unwrap_or_default();
                if let Some(iname) = lookup_enum_name(&ename, val) {
                    Ok(vec![self.get_or_create_enum_item(ev, &ename, iname, val)])
                } else {
                    Ok(vec![Val::Nil])
                }
            }
            HostFnKind::EnumFromName => {
                let Some(Val::Userdata(eid, "Enum", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function FromName".into(),
                    ));
                };
                let nb = arg_str(&args, 1, "FromName")?;
                let iname = String::from_utf8_lossy(&nb).into_owned();
                let ename = self.enum_types.get(eid).cloned().unwrap_or_default();
                if let Some(val) = lookup_enum_value(&ename, &iname) {
                    Ok(vec![self.get_or_create_enum_item(ev, &ename, &iname, val)])
                } else {
                    Ok(vec![Val::Nil])
                }
            }
            HostFnKind::EnumGetEnumItems => {
                let Some(Val::Userdata(eid, "Enum", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetEnumItems".into(),
                    ));
                };
                let out_id = ev.next_id();
                let mut out = LuaTable::new(out_id);
                let ename = self.enum_types.get(eid).cloned().unwrap_or_default();
                let items = enum_items_for(&ename);
                for (idx, &(iname, val)) in items.iter().enumerate() {
                    let iv = self.get_or_create_enum_item(ev, &ename, iname, val);
                    let _ = out.raw_set(Val::Num((idx + 1) as f64), iv);
                }
                Ok(vec![Val::Table(Rc::new(RefCell::new(out)))])
            }
            HostFnKind::EnumItemIsA => {
                let Some(Val::Userdata(eid, "EnumItem", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function IsA".into(),
                    ));
                };
                let nb = arg_str(&args, 1, "IsA")?;
                let target = String::from_utf8_lossy(&nb);
                let ok = self
                    .enum_items
                    .get(eid)
                    .map(|(ename, _, _)| ename == target.as_ref())
                    .unwrap_or(false);
                Ok(vec![Val::Bool(ok)])
            }
            HostFnKind::MathExtra(m) => {
                let a0 = args.first().and_then(|v| v.as_num()).unwrap_or(0.0);
                if m == "isnan" {
                    return Ok(vec![Val::Bool(a0.is_nan())]);
                }
                if m == "isinf" {
                    return Ok(vec![Val::Bool(a0.is_infinite())]);
                }
                if m == "isfinite" {
                    return Ok(vec![Val::Bool(a0.is_finite())]);
                }
                let a1 = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0);
                let a2 = args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0);
                let r = match m {
                    "acos" => a0.acos(),
                    "asin" => a0.asin(),
                    "atan" => a0.atan(),
                    "atan2" => a0.atan2(a1),
                    "cosh" => a0.cosh(),
                    "deg" => a0.to_degrees(),
                    "log10" => a0.log10(),
                    "rad" => a0.to_radians(),
                    "sinh" => a0.sinh(),
                    "tanh" => a0.tanh(),
                    "lerp" => a0 + (a1 - a0) * a2,
                    "map" => {
                        let a3 = args.get(3).and_then(|v| v.as_num()).unwrap_or(0.0);
                        let a4 = args.get(4).and_then(|v| v.as_num()).unwrap_or(1.0);
                        a3 + (a0 - a1) * (a4 - a3) / (a2 - a1)
                    }
                    "random" => {
                        if args.is_empty() {
                            0.5
                        } else {
                            a0
                        }
                    }
                    "randomseed" | "noise" => 0.0,
                    _ => 0.0,
                };
                Ok(vec![Val::Num(r)])
            }
            HostFnKind::StdStub(m) => match m {
                "freeze" => Ok(vec![args.into_iter().next().unwrap_or(Val::Nil)]),
                "isfrozen" => Ok(vec![Val::Bool(false)]),
                "clock" | "time" | "difftime" => Ok(vec![Val::Num(1.0)]),
                _ => Ok(Vec::new()),
            },
            HostFnKind::StringGmatchIter(gid) => {
                let Some((s, pat, pos)) = self.gmatch_iters.get(&gid).cloned() else {
                    return Ok(vec![Val::Nil]);
                };
                if pos > s.len() {
                    return Ok(vec![Val::Nil]);
                }
                if let Some((a, b, caps)) = crate::deser::builtins::lua_pattern_search(&s, &pat, pos) {
                    let next_pos = if b > a { b } else { b + 1 };
                    if let Some(entry) = self.gmatch_iters.get_mut(&gid) {
                        entry.2 = next_pos;
                    }
                    if caps.is_empty() {
                        Ok(vec![Val::str_from(s[a..b].to_vec())])
                    } else {
                        Ok(caps.into_iter().map(Val::str_from).collect())
                    }
                } else {
                    if let Some(entry) = self.gmatch_iters.get_mut(&gid) {
                        entry.2 = s.len() + 1;
                    }
                    Ok(vec![Val::Nil])
                }
            }
            HostFnKind::GenericMethod(m) => {
                if !matches!(args.first(), Some(Val::Userdata(_, "Instance", _))) {
                    return Err(EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function {}",
                        m
                    )));
                }
                Ok(Vec::new())
            }
            HostFnKind::NoopMethod => Ok(Vec::new()),
            HostFnKind::ProbeProxy => Ok(vec![self.probe_proxy_val.clone().unwrap_or(Val::Nil)]),
            // Handled directly by BootstrapVm (needs live stack/coros)
            HostFnKind::DebugInfo
            | HostFnKind::DebugTraceback
            | HostFnKind::TaskSpawn
            | HostFnKind::TaskDefer
            | HostFnKind::TaskDelay
            | HostFnKind::TaskCancel
            | HostFnKind::TaskWait => Err(EvalError::Runtime("unrouted host fn".into())),
        }
    }
    fn path2d_geom(&self, pid: u64) -> (f64, f64, Vec<Path2DCP>) {
        if let Some(inst) = self.instances.get(&pid) {
            let (w, h) = inst
                .parent
                .and_then(|p| self.instances.get(&p))
                .map(|p| (p.size.1, p.size.3))
                .unwrap_or((0.0, 0.0));
            (w, h, inst.control_points.clone())
        } else {
            (0.0, 0.0, Vec::new())
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Path2DSeg {
    Linear((f32, f32), (f32, f32)),
    Quad((f32, f32), (f32, f32), (f32, f32)),
    Cubic((f32, f32), (f32, f32), (f32, f32), (f32, f32)),
}

#[inline]
fn dist_f32(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    (dx * dx + dy * dy).sqrt()
}

impl Path2DSeg {
    fn from_cps(w: f64, h: f64, a: &Path2DCP, b: &Path2DCP) -> Self {
        let wf = w as f32;
        let hf = h as f32;
        let to_px = |u: (f64, f64, f64, f64)| {
            ((u.0 as f32) * wf + (u.1 as f32), (u.2 as f32) * hf + (u.3 as f32))
        };
        let p0 = to_px(a.pos);
        let rt = to_px(a.rt);
        let p3 = to_px(b.pos);
        let lt = to_px(b.lt);
        let rt_zero = rt.0 == 0.0 && rt.1 == 0.0;
        let lt_zero = lt.0 == 0.0 && lt.1 == 0.0;
        match (rt_zero, lt_zero) {
            (true, true) => Path2DSeg::Linear(p0, p3),
            (true, false) => Path2DSeg::Quad(p0, (p3.0 + lt.0, p3.1 + lt.1), p3),
            (false, true) => Path2DSeg::Quad(p0, (p0.0 + rt.0, p0.1 + rt.1), p3),
            (false, false) => {
                Path2DSeg::Cubic(p0, (p0.0 + rt.0, p0.1 + rt.1), (p3.0 + lt.0, p3.1 + lt.1), p3)
            }
        }
    }

    #[inline]
    fn eval_pt_rel(&self, u: f32) -> (f32, f32) {
        match *self {
            Path2DSeg::Linear(p0, p3) => ((p3.0 - p0.0) * u, (p3.1 - p0.1) * u),
            Path2DSeg::Quad(p0, p1, p2) => {
                let ax = (p0.0 - 2.0 * p1.0) + p2.0;
                let bx = 2.0 * p1.0 - 2.0 * p0.0;
                let ay = (p0.1 - 2.0 * p1.1) + p2.1;
                let by = 2.0 * p1.1 - 2.0 * p0.1;
                ((ax * u + bx) * u, (ay * u + by) * u)
            }
            Path2DSeg::Cubic(p0, p1, p2, p3) => {
                let ax = ((-p0.0 + 3.0 * p1.0) - 3.0 * p2.0) + p3.0;
                let bx = (3.0 * p0.0 - 6.0 * p1.0) + 3.0 * p2.0;
                let cx = -3.0 * p0.0 + 3.0 * p1.0;
                let ay = ((-p0.1 + 3.0 * p1.1) - 3.0 * p2.1) + p3.1;
                let by = (3.0 * p0.1 - 6.0 * p1.1) + 3.0 * p2.1;
                let cy = -3.0 * p0.1 + 3.0 * p1.1;
                (((ax * u + bx) * u + cx) * u, ((ay * u + by) * u + cy) * u)
            }
        }
    }

    #[inline]
    fn eval_pt(&self, u: f32) -> (f32, f32) {
        let p0 = match *self {
            Path2DSeg::Linear(p0, _)
            | Path2DSeg::Quad(p0, _, _)
            | Path2DSeg::Cubic(p0, _, _, _) => p0,
        };
        let (dx, dy) = self.eval_pt_rel(u);
        (dx + p0.0, dy + p0.1)
    }

    #[inline]
    fn eval_deriv(&self, u: f32) -> (f32, f32) {
        match *self {
            Path2DSeg::Linear(p0, p3) => (p3.0 - p0.0, p3.1 - p0.1),
            Path2DSeg::Quad(p0, p1, p2) => {
                let ax = (p0.0 - 2.0 * p1.0) + p2.0;
                let bx = 2.0 * p1.0 - 2.0 * p0.0;
                let ay = (p0.1 - 2.0 * p1.1) + p2.1;
                let by = 2.0 * p1.1 - 2.0 * p0.1;
                let u2 = 2.0 * u;
                (u2 * ax + bx, u2 * ay + by)
            }
            Path2DSeg::Cubic(p0, p1, p2, p3) => {
                let ax = ((-p0.0 + 3.0 * p1.0) - 3.0 * p2.0) + p3.0;
                let bx = (3.0 * p0.0 - 6.0 * p1.0) + 3.0 * p2.0;
                let cx = -3.0 * p0.0 + 3.0 * p1.0;
                let ay = ((-p0.1 + 3.0 * p1.1) - 3.0 * p2.1) + p3.1;
                let by = (3.0 * p0.1 - 6.0 * p1.1) + 3.0 * p2.1;
                let cy = -3.0 * p0.1 + 3.0 * p1.1;
                let u3 = 3.0 * u;
                ((u3 * ax + 2.0 * bx) * u + cx, (u3 * ay + 2.0 * by) * u + cy)
            }
        }
    }

    #[inline]
    fn eval_deriv_rk4(&self, u: f32) -> (f32, f32) {
        match *self {
            Path2DSeg::Linear(p0, p3) => (p3.0 - p0.0, p3.1 - p0.1),
            Path2DSeg::Quad(p0, p1, p2) => {
                let ax = 2.0 * ((p0.0 - 2.0 * p1.0) + p2.0);
                let bx = 2.0 * p1.0 - 2.0 * p0.0;
                let ay = 2.0 * ((p0.1 - 2.0 * p1.1) + p2.1);
                let by = 2.0 * p1.1 - 2.0 * p0.1;
                (ax * u + bx, ay * u + by)
            }
            Path2DSeg::Cubic(p0, p1, p2, p3) => {
                let da_x = 3.0 * (((-p0.0 + 3.0 * p1.0) - 3.0 * p2.0) + p3.0);
                let db_x = 2.0 * ((3.0 * p0.0 - 6.0 * p1.0) + 3.0 * p2.0);
                let dc_x = -3.0 * p0.0 + 3.0 * p1.0;
                let da_y = 3.0 * (((-p0.1 + 3.0 * p1.1) - 3.0 * p2.1) + p3.1);
                let db_y = 2.0 * ((3.0 * p0.1 - 6.0 * p1.1) + 3.0 * p2.1);
                let dc_y = -3.0 * p0.1 + 3.0 * p1.1;
                ((da_x * u + db_x) * u + dc_x, (da_y * u + db_y) * u + dc_y)
            }
        }
    }

    fn length_subdiv(&self, u0: f32, u1: f32, p0: (f32, f32), p1: (f32, f32), c: f32, depth: u32) -> f32 {
        let um = 0.5f32 * (u0 + u1);
        let pm = self.eval_pt_rel(um);
        let l1 = dist_f32(p0, pm);
        let l2 = dist_f32(pm, p1);
        let s2 = l1 + l2;
        if depth >= 16 || (s2 - c).abs() <= 1e-5f32 {
            return s2;
        }
        self.length_subdiv(u0, um, p0, pm, l1, depth + 1)
            + self.length_subdiv(um, u1, pm, p1, l2, depth + 1)
    }

    fn length(&self) -> f32 {
        match *self {
            Path2DSeg::Linear(p0, p3) => dist_f32(p0, p3),
            _ => {
                // Evaluate in origin-relative segment coordinates so translating
                // by `p0` does not quantize small subdivision chords in f32.
                let p0 = (0.0f32, 0.0f32);
                let p1 = self.eval_pt_rel(1.0);
                self.length_subdiv(0.0, 1.0, p0, p1, dist_f32(p0, p1), 0)
            }
        }
    }

    fn solve_u_for_arc_len(&self, target_s: f32, seg_len: f32) -> f32 {
        if target_s <= 0.0 || seg_len <= 0.0 {
            return 0.0;
        }
        if target_s >= seg_len {
            return 1.0;
        }
        match *self {
            Path2DSeg::Linear(_, _) => target_s / seg_len,
            _ => {
                let h = target_s / 32.0f32;
                let mut u = 0.0f32;
                let step = |uu: f32| -> f32 {
                    let (dx, dy) = self.eval_deriv_rk4(uu);
                    let sp = (dx * dx + dy * dy).sqrt();
                    if sp > 1e-12f32 { h / sp } else { 0.0f32 }
                };
                for _ in 0..32 {
                    let k1 = step(u);
                    let k2 = step(u + 0.5f32 * k1);
                    let k3 = step(u + 0.5f32 * k2);
                    let k4 = step(u + k3);
                    u += (1.0f32 / 6.0f32) * ((k1 + 2.0f32 * (k2 + k3)) + k4);
                }
                u
            }
        }
    }
}

pub fn eval_path2d_bezier_length(w: f64, h: f64, cps: &[Path2DCP]) -> f64 {
    if cps.len() < 2 {
        return 0.0;
    }
    let mut total = 0.0f32;
    for i in 0..cps.len() - 1 {
        total += Path2DSeg::from_cps(w, h, &cps[i], &cps[i + 1]).length();
    }
    total as f64
}

fn path2d_seg_and_u(cps: &[Path2DCP], t: f64) -> (usize, f32) {
    let n_seg = cps.len() - 1;
    let tf = (t as f32).clamp(0.0, 1.0);
    if tf >= 1.0 {
        return (n_seg - 1, 1.0);
    }
    let scaled = tf * (n_seg as f32);
    let idx = (scaled.floor() as usize).min(n_seg - 1);
    let u = (scaled - (idx as f32)).clamp(0.0, 1.0);
    (idx, u)
}

fn path2d_arc_seg_and_u(w: f64, h: f64, cps: &[Path2DCP], t: f64) -> (Path2DSeg, f32) {
    let n_seg = cps.len() - 1;
    let mut segs = Vec::with_capacity(n_seg);
    let mut lens = Vec::with_capacity(n_seg);
    let mut total = 0.0f32;
    for i in 0..n_seg {
        let seg = Path2DSeg::from_cps(w, h, &cps[i], &cps[i + 1]);
        let l = seg.length();
        total += l;
        segs.push(seg);
        lens.push(l);
    }
    let tf = (t as f32).clamp(0.0, 1.0);
    if tf <= 0.0 {
        return (segs[0], 0.0);
    }
    if tf >= 1.0 {
        return (segs[n_seg - 1], 1.0);
    }
    let mut rem = tf * total;
    for i in 0..n_seg {
        if rem <= lens[i] || i == n_seg - 1 {
            let u = segs[i].solve_u_for_arc_len(rem, lens[i]);
            return (segs[i], u);
        }
        rem -= lens[i];
    }
    (segs[n_seg - 1], 1.0)
}

fn eval_path2d_pos_on_curve(w: f64, h: f64, cps: &[Path2DCP], t: f64) -> (f64, f64, f64, f64) {
    if cps.len() < 2 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let (seg_idx, u) = path2d_seg_and_u(cps, t);
    let seg = Path2DSeg::from_cps(w, h, &cps[seg_idx], &cps[seg_idx + 1]);
    let (x, y) = seg.eval_pt(u);
    let wf = w as f32;
    let hf = h as f32;
    let xs = if wf != 0.0 { (x / wf) as f64 } else { 0.0 };
    let ys = if hf != 0.0 { (y / hf) as f64 } else { 0.0 };
    (xs, 0.0, ys, 0.0)
}

fn eval_path2d_pos_arc_length(w: f64, h: f64, cps: &[Path2DCP], t: f64) -> (f64, f64, f64, f64) {
    if cps.len() < 2 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let (seg, u) = path2d_arc_seg_and_u(w, h, cps, t);
    let (x, y) = seg.eval_pt(u);
    let wf = w as f32;
    let hf = h as f32;
    let xs = if wf != 0.0 { (x / wf) as f64 } else { 0.0 };
    let ys = if hf != 0.0 { (y / hf) as f64 } else { 0.0 };
    (xs, 0.0, ys, 0.0)
}

fn eval_path2d_tangent_on_curve(w: f64, h: f64, cps: &[Path2DCP], t: f64) -> (f64, f64) {
    if cps.len() < 2 {
        return (0.0, 0.0);
    }
    let (seg_idx, u) = path2d_seg_and_u(cps, t);
    let seg = Path2DSeg::from_cps(w, h, &cps[seg_idx], &cps[seg_idx + 1]);
    let (dx, dy) = seg.eval_deriv(u);
    (dx as f64, dy as f64)
}

fn eval_path2d_tangent_arc_length(w: f64, h: f64, cps: &[Path2DCP], t: f64) -> (f64, f64) {
    if cps.len() < 2 {
        return (0.0, 0.0);
    }
    let (seg, u) = path2d_arc_seg_and_u(w, h, cps, t);
    let (dx, dy) = seg.eval_deriv(u);
    (dx as f64, dy as f64)
}

fn pcg32_random(state: &mut u64) -> u32 {
    const PCG32_INC: u64 = 105;
    let old = *state;
    *state = old
        .wrapping_mul(6364136223846793005u64)
        .wrapping_add(PCG32_INC | 1);
    let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
    let rot = (old >> 59) as u32;
    xorshifted.rotate_right(rot)
}

fn pcg32_seed(seed: u64) -> u64 {
    let mut state = 0u64;
    let _ = pcg32_random(&mut state);
    state = state.wrapping_add(seed);
    let _ = pcg32_random(&mut state);
    state
}

fn pcg32_bounded_lemire(state: &mut u64, bound: u32) -> u32 {
    let mut x = (pcg32_random(state) as u64) * (bound as u64);
    let mut l = x as u32;
    if l < bound {
        let t = bound.wrapping_neg() % bound;
        while l < t {
            x = (pcg32_random(state) as u64) * (bound as u64);
            l = x as u32;
        }
    }
    (x >> 32) as u32
}

fn pcg32_next_double(state: &mut u64) -> f64 {
    let rl = pcg32_random(state) as u64;
    let rh = pcg32_random(state) as u64;
    let bits = rl | (rh << 32);
    (bits as f64) * (1.0 / 18446744073709551616.0)
}

fn enum_items_for(enum_name: &str) -> &'static [(&'static str, i64)] {
    crate::roblox_enums::enum_items(enum_name)
}

fn lookup_enum_value(enum_name: &str, item_name: &str) -> Option<i64> {
    crate::roblox_enums::lookup_enum_value(enum_name, item_name)
}

fn lookup_enum_name(enum_name: &str, val: i64) -> Option<&'static str> {
    crate::roblox_enums::lookup_enum_name(enum_name, val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path2d_length_is_origin_relative_exact_f32() {
        // Quadratic segments translated far from origin must not lose f32 mantissa
        // bits when subdividing small chords during arc-length integration.
        let q1 = Path2DSeg::Quad((117.5, 6.0), (120.5, 25.375), (82.625, 3.0));
        assert_eq!(q1.length().to_bits(), 0x4231_873e);

        let q2 = Path2DSeg::Quad((84.0, 76.8125), (51.0, 87.375), (58.0, 125.5));
        assert_eq!(q2.length().to_bits(), 0x4276_6e48);

        // Translation invariance: shifting all control points preserves exact f32 length.
        let q1_shifted = Path2DSeg::Quad((0.0, 0.0), (3.0, 19.375), (-34.875, -3.0));
        assert_eq!(q1.length().to_bits(), q1_shifted.length().to_bits());
    }
}



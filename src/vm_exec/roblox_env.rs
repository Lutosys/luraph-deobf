use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::rc::Rc;

thread_local! {
    static BUILTIN_GAME_ID: Cell<u64> = Cell::new(0);
    static ALLOW_PRECHECK_HTTP: Cell<bool> = Cell::new(false);
    static SCRIPT_KEY_OVERRIDE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Sets a built-in game profile's DataModel.GameId for subsequent Stage-2.5 environments
/// on the current worker thread (keeps parallel corpus jobs isolated).
pub fn set_builtin_game_id(id: Option<u64>) {
    BUILTIN_GAME_ID.with(|cell| cell.set(id.unwrap_or(0)));
}

/// Configure per-thread remote precheck HTTP support (`api.jnkie.com/api/v1/luascripts/precheck/`)
/// and optional `SCRIPT_KEY` global (e.g. `"KEYLESS"`). Defaults to disabled in library calls so
/// unit/integration tests remain offline and deterministic.
pub fn set_precheck_config(allow_http: bool, script_key: Option<String>) {
    ALLOW_PRECHECK_HTTP.with(|cell| cell.set(allow_http));
    SCRIPT_KEY_OVERRIDE.with(|cell| *cell.borrow_mut() = script_key);
}

fn is_precheck_http_allowed() -> bool {
    ALLOW_PRECHECK_HTTP.with(|cell| cell.get())
}

fn resolve_script_key() -> Option<String> {
    SCRIPT_KEY_OVERRIDE.with(|cell| cell.borrow().clone())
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
    Newcclosure,
    ClonedFn(u64),
    CClosureWrap(u64),
    Base64Encode,
    Base64Decode,
    SharedTableFn(&'static str),
    IsFunctionHooked,
    HookFunction,
    GetConnections,
    GetHui,
    FsOp(&'static str),
    ExecStub(&'static str),
    OverlapParamsNew,
    DateTimeCtor(&'static str),
    DateTimeMethod(&'static str),
    SettingsFn,
    UserSettingsFn,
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
    ModelGetExtentsSize,
    ModelGetBoundingBox,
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
    FloatCurveKeyNew,
    FloatCurveInsertKey,
    FloatCurveSetKeys,
    FloatCurveGetKeys,
    FloatCurveGetKeyAtIndex,
    FloatCurveRemoveKeyAtIndex,
    FloatCurveGetValueAtTime,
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
    // BindableFunction:Invoke(...) — invokes the instance's `OnInvoke` callback
    BindableInvoke,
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

#[derive(Debug, Clone, Copy)]
pub struct FloatCurveKeyData {
    pub time: f64,
    pub value: f64,
    /// 0 = Constant, 1 = Linear, 2 = Cubic
    pub interpolation: i64,
    pub left_tangent: Option<f64>,
    pub right_tangent: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct MockInstance {
    pub class_name: String,
    pub name: String,
    pub parent: Option<u64>,
    pub size: (f64, f64, f64, f64),
    pub position: (f64, f64, f64, f64),
    pub size3: (f64, f64, f64),
    pub cframe: [f64; 12],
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
    pub float_curve_keys: HashMap<u64, FloatCurveKeyData>,
    pub float_curves: HashMap<u64, Vec<FloatCurveKeyData>>,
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
    pub hooked_fn_ids: std::collections::HashSet<u64>,
    pub readonly_tables: std::collections::HashSet<u64>,
    pub shared_table_frozen: HashMap<u64, bool>,
    pub memory_category: String,
    pub clock_start: std::time::Instant,
    pub math_rng: u64,
    pub teleport_settings: HashMap<String, Val>,
    pub teleport_data: HashMap<u64, Val>,
    pub tutorial_states: HashMap<String, bool>,
    pub mem_storage: HashMap<String, String>,
    pub datetimes_ms: HashMap<u64, i64>,
    pub settings_val: Option<Val>,
    pub user_settings_val: Option<Val>,
    pub server_time_offset_ms: i64,
    pub virtual_fs: HashMap<String, Vec<u8>>,
    pub virtual_dirs: std::collections::HashSet<String>,
    pub http_req_count: usize,
    pub precheck_succeeded: bool,
    pub precheck_v2_script_id: Option<String>,
    pub precheck_v2_key: Option<String>,
    pub bindable_callbacks: HashMap<u64, Val>,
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
            float_curve_keys: HashMap::new(),
            float_curves: HashMap::new(),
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
            hooked_fn_ids: std::collections::HashSet::new(),
            readonly_tables: std::collections::HashSet::new(),
            shared_table_frozen: HashMap::new(),
            memory_category: String::new(),
            clock_start: std::time::Instant::now(),
            math_rng: pcg32_seed(0x5EED_CAFE_1234_5678),
            teleport_settings: HashMap::new(),
            teleport_data: HashMap::new(),
            tutorial_states: HashMap::new(),
            mem_storage: HashMap::new(),
            datetimes_ms: HashMap::new(),
            settings_val: None,
            user_settings_val: None,
            server_time_offset_ms: 0,
            virtual_fs: HashMap::new(),
            virtual_dirs: std::collections::HashSet::new(),
            http_req_count: 0,
            precheck_succeeded: false,
            precheck_v2_script_id: None,
            precheck_v2_key: None,
            bindable_callbacks: HashMap::new(),
        };

        env.instances.insert(
            game_id,
            MockInstance {
                class_name: "DataModel".into(),
                name: "Ugc".into(),
                parent: None,
                size: (0.0, 0.0, 0.0, 0.0),
                position: (0.0, 0.0, 0.0, 0.0),
                size3: (0.0, 0.0, 0.0),
                cframe: cframe_identity(),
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
                size3: (0.0, 0.0, 0.0),
                cframe: cframe_identity(),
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
        let f_delay = self.alloc_host_fn(ev, "delay", HostFnKind::TaskDelay);
        let f_elapsed = self.alloc_host_fn(ev, "elapsedTime", HostFnKind::StdStub("clock"));
        let f_time = self.alloc_host_fn(ev, "time", HostFnKind::StdStub("clock"));
        let f_ver = self.alloc_host_fn(ev, "version", HostFnKind::StdStub("version"));
        let f_gc = self.alloc_host_fn(ev, "gcinfo", HostFnKind::StdStub("gcinfo"));
        let f_require = self.alloc_host_fn(ev, "require", HostFnKind::StdStub("require"));
        let f_settings = self.alloc_host_fn(ev, "settings", HostFnKind::SettingsFn);
        let f_usettings = self.alloc_host_fn(ev, "UserSettings", HostFnKind::UserSettingsFn);
        self.set_global("print", f_print);
        self.set_global("warn", f_warn);
        self.set_global("tick", f_tick);
        self.set_global("wait", f_wait.clone());
        self.set_global("Wait", f_wait);
        self.set_global("delay", f_delay.clone());
        self.set_global("Delay", f_delay);
        self.set_global("elapsedTime", f_elapsed.clone());
        self.set_global("ElapsedTime", f_elapsed);
        self.set_global("time", f_time);
        self.set_global("version", f_ver.clone());
        self.set_global("Version", f_ver);
        self.set_global("gcinfo", f_gc.clone());
        self.set_global("collectgarbage", f_gc);
        self.set_global("require", f_require);
        self.set_global("settings", f_settings);
        self.set_global("UserSettings", f_usettings);
        self.set_global("ypcall", Val::Builtin(BuiltinId::Pcall));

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
            } else if lib_name == "Vector2" {
                let _ = tbl.raw_set(
                    Val::str_from(b"zero".to_vec()),
                    Val::Roblox(RobloxConst::Vector2(0.0, 0.0)),
                );
                let _ = tbl.raw_set(
                    Val::str_from(b"one".to_vec()),
                    Val::Roblox(RobloxConst::Vector2(1.0, 1.0)),
                );
                let _ = tbl.raw_set(
                    Val::str_from(b"xAxis".to_vec()),
                    Val::Roblox(RobloxConst::Vector2(1.0, 0.0)),
                );
                let _ = tbl.raw_set(
                    Val::str_from(b"yAxis".to_vec()),
                    Val::Roblox(RobloxConst::Vector2(0.0, 1.0)),
                );
            } else if lib_name == "UDim2" {
                let f_off = self.alloc_host_fn(ev, "fromOffset", HostFnKind::UDim2Method("fromOffset"));
                let f_scl = self.alloc_host_fn(ev, "fromScale", HostFnKind::UDim2Method("fromScale"));
                let _ = tbl.raw_set(Val::str_from(b"fromOffset".to_vec()), f_off);
                let _ = tbl.raw_set(Val::str_from(b"fromScale".to_vec()), f_scl);
            } else if lib_name == "Color3" {
                let f_hex = self.alloc_host_fn(ev, "fromHex", HostFnKind::StdStub("Color3.fromHex"));
                let _ = tbl.raw_set(Val::str_from(b"fromHex".to_vec()), f_hex);
            }
            self.readonly_tables.insert(id);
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
            self.readonly_tables.insert(id);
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
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let f = self.alloc_host_fn(ev, "new", HostFnKind::FloatCurveKeyNew);
            let _ = tbl.raw_set(Val::str_from(b"new".to_vec()), f);
            self.set_global("FloatCurveKey", Val::Table(Rc::new(RefCell::new(tbl))));
        }
        for &seq_ty in &[
            "ColorSequence",
            "ColorSequenceKeypoint",
            "NumberSequence",
            "NumberSequenceKeypoint",
            "NumberRange",
        ] {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let f = self.alloc_host_fn(ev, "new", HostFnKind::StdStub(seq_ty));
            let _ = tbl.raw_set(Val::str_from(b"new".to_vec()), f);
            self.set_global(seq_ty, Val::Table(Rc::new(RefCell::new(tbl))));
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
            self.readonly_tables.insert(id);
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
            self.readonly_tables.insert(id);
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
            self.readonly_tables.insert(id);
            self.set_global("task", Val::Table(Rc::new(RefCell::new(tbl))));
            let f_spawn = self.alloc_host_fn(ev, "spawn", HostFnKind::TaskDefer);
            self.set_global("spawn", f_spawn);
        }

        // 9b. SharedTable library
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let entries: &[&'static str] = &[
                "new",
                "increment",
                "clone",
                "cloneAndFreeze",
                "size",
                "clear",
                "isFrozen",
                "update",
            ];
            for &name in entries {
                let f = self.alloc_host_fn(ev, name, HostFnKind::SharedTableFn(name));
                let _ = tbl.raw_set(Val::str_from(name.as_bytes().to_vec()), f);
            }
            self.readonly_tables.insert(id);
            self.set_global("SharedTable", Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // 9c. OverlapParams / RaycastParams libraries
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            let f = self.alloc_host_fn(ev, "new", HostFnKind::OverlapParamsNew);
            let _ = tbl.raw_set(Val::str_from(b"new".to_vec()), f);
            self.readonly_tables.insert(id);
            self.set_global("OverlapParams", Val::Table(Rc::new(RefCell::new(tbl))));
        }

        // 9d. DateTime library
        {
            let id = ev.next_id();
            let mut tbl = LuaTable::new(id);
            for &m in &["now", "fromUnixTimestamp", "fromUnixTimestampMillis"] {
                let f = self.alloc_host_fn(ev, m, HostFnKind::DateTimeCtor(m));
                let _ = tbl.raw_set(Val::str_from(m.as_bytes().to_vec()), f);
            }
            self.readonly_tables.insert(id);
            self.set_global("DateTime", Val::Table(Rc::new(RefCell::new(tbl))));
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
        let f_ncc = self.alloc_host_fn(ev, "newcclosure", HostFnKind::Newcclosure);
        let f_grm = self.alloc_host_fn(ev, "getrawmetatable", HostFnKind::Getrawmetatable);
        let f_srm = self.alloc_host_fn(ev, "setrawmetatable", HostFnKind::Setrawmetatable);
        let f_sro = self.alloc_host_fn(ev, "setreadonly", HostFnKind::Setreadonly);
        let f_iro = self.alloc_host_fn(ev, "isreadonly", HostFnKind::Isreadonly);
        let f_id = self.alloc_host_fn(ev, "identifyexecutor", HostFnKind::IdentifyExecutor);
        let f_isl = self.alloc_host_fn(ev, "islclosure", HostFnKind::Islclosure);
        let f_isc = self.alloc_host_fn(ev, "iscclosure", HostFnKind::Iscclosure);
        let f_req = self.alloc_host_fn(ev, "request", HostFnKind::HttpRequest);
        let f_gi = self.alloc_host_fn(ev, "getinfo", HostFnKind::DebugGetinfo);
        let f_b64e = self.alloc_host_fn(ev, "base64encode", HostFnKind::Base64Encode);
        let f_b64d = self.alloc_host_fn(ev, "base64decode", HostFnKind::Base64Decode);
        let f_ifh = self.alloc_host_fn(ev, "isfunctionhooked", HostFnKind::IsFunctionHooked);
        let f_hf = self.alloc_host_fn(ev, "hookfunction", HostFnKind::HookFunction);
        let f_gc = self.alloc_host_fn(ev, "getconnections", HostFnKind::GetConnections);
        let f_gh = self.alloc_host_fn(ev, "gethui", HostFnKind::GetHui);
        for &fs_name in &[
            "writefile",
            "readfile",
            "appendfile",
            "isfile",
            "isfolder",
            "makefolder",
            "delfile",
            "delfolder",
            "listfiles",
        ] {
            let f = self.alloc_host_fn(ev, fs_name, HostFnKind::FsOp(fs_name));
            self.set_global(fs_name, f);
        }
        for &stub_name in &[
            "cloneref",
            "compareinstances",
            "checkcaller",
            "getthreadidentity",
            "getidentity",
            "setthreadidentity",
            "setidentity",
            "setclipboard",
            "toclipboard",
            "isrbxactive",
            "iswindowactive",
            "setfpscap",
            "getnilinstances",
            "getinstances",
            "getloadedmodules",
            "getrunningscripts",
            "getgc",
            "getcallingscript",
            "gethiddenproperty",
            "sethiddenproperty",
        ] {
            let f = self.alloc_host_fn(ev, stub_name, HostFnKind::ExecStub(stub_name));
            self.set_global(stub_name, f);
        }
        self.set_global("getgenv", f_gg);
        self.set_global("getrenv", f_gr);
        self.set_global("clonefunction", f_cf);
        self.set_global("newcclosure", f_ncc);
        self.set_global("getrawmetatable", f_grm);
        self.set_global("setrawmetatable", f_srm);
        self.set_global("setreadonly", f_sro);
        self.set_global("isreadonly", f_iro);
        self.set_global("identifyexecutor", f_id.clone());
        self.set_global("getexecutorname", f_id);
        self.set_global("islclosure", f_isl);
        self.set_global("iscclosure", f_isc);
        self.set_global("isfunctionhooked", f_ifh);
        self.set_global("hookfunction", f_hf);
        self.set_global("getconnections", f_gc);
        self.set_global("gethui", f_gh);
        self.set_global("request", f_req.clone());
        self.set_global("http_request", f_req.clone());
        {
            let http_id = ev.next_id();
            let mut http_tbl = LuaTable::new(http_id);
            let _ = http_tbl.raw_set(Val::str_from(b"request".to_vec()), f_req);
            self.set_global("http", Val::Table(Rc::new(RefCell::new(http_tbl))));
        }
        self.set_global("base64encode", f_b64e.clone());
        self.set_global("base64_encode", f_b64e.clone());
        self.set_global("base64decode", f_b64d.clone());
        self.set_global("base64_decode", f_b64d.clone());
        {
            let b64_id = ev.next_id();
            let mut b64_tbl = LuaTable::new(b64_id);
            let _ = b64_tbl.raw_set(Val::str_from(b"encode".to_vec()), f_b64e.clone());
            let _ = b64_tbl.raw_set(Val::str_from(b"decode".to_vec()), f_b64d.clone());
            let crypt_id = ev.next_id();
            let mut crypt_tbl = LuaTable::new(crypt_id);
            let _ = crypt_tbl.raw_set(Val::str_from(b"base64encode".to_vec()), f_b64e.clone());
            let _ = crypt_tbl.raw_set(Val::str_from(b"base64_encode".to_vec()), f_b64e);
            let _ = crypt_tbl.raw_set(Val::str_from(b"base64decode".to_vec()), f_b64d.clone());
            let _ = crypt_tbl.raw_set(Val::str_from(b"base64_decode".to_vec()), f_b64d);
            let _ = crypt_tbl.raw_set(
                Val::str_from(b"base64".to_vec()),
                Val::Table(Rc::new(RefCell::new(b64_tbl))),
            );
            self.set_global("crypt", Val::Table(Rc::new(RefCell::new(crypt_tbl))));
        }
        if is_precheck_http_allowed() {
            if let Some(key) = resolve_script_key() {
                self.set_global("SCRIPT_KEY", Val::str_from(key.into_bytes()));
            }
        }

        // Also expose `debug.getinfo` on the `debug` table when executor globals are enabled
        if let Val::Table(dbg_tbl) = self.env_table.borrow().raw_get_str(b"debug") {
            let _ = dbg_tbl
                .borrow_mut()
                .raw_set(Val::str_from(b"getinfo".to_vec()), f_gi);
        }
    }

    fn now_unix_ms(&self) -> i64 {
        let local_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(1_700_000_000_000);
        local_ms.saturating_add(self.server_time_offset_ms)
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
                size3: (0.0, 0.0, 0.0),
                cframe: cframe_identity(),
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

    pub fn fetch_delivery_v3_token(&mut self) -> Option<String> {
        if !is_precheck_http_allowed() {
            return None;
        }
        let sid = self.precheck_v2_script_id.clone()?;
        let key = self.precheck_v2_key.clone().or_else(resolve_script_key)?;
        let url = format!(
            "https://api.jnkie.com/api/v1/luascripts/delivery/{}?v=3&errors=text",
            sid
        );
        let hdrs = vec![("Content-Type".to_string(), "text/plain".to_string())];
        let dbg_http = std::env::var("LURAPH_DBG_HTTP").is_ok();
        match execute_precheck_http("POST", &url, &hdrs, Some(key.as_bytes())) {
            Ok((status, _, resp_body)) => {
                let text = String::from_utf8_lossy(&resp_body);
                let tok = if (200..300).contains(&status) {
                    text.lines()
                        .find_map(|l| l.strip_prefix("t=").map(|s| s.trim().to_string()))
                        .filter(|s| !s.is_empty())
                } else {
                    None
                };
                if dbg_http {
                    eprintln!(
                        "[DBG HTTP] delivery_v3 status={} tok={:?}",
                        status, tok
                    );
                }
                tok
            }
            Err(e) => {
                if dbg_http {
                    eprintln!("[DBG HTTP] delivery_v3 err={}", e);
                }
                None
            }
        }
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

    fn instance_parent_world_cframe(&self, id: u64) -> [f64; 12] {
        let Some(mut cur_parent) = self.instances.get(&id).and_then(|i| i.parent) else {
            return cframe_identity();
        };
        let mut chain = Vec::new();
        for _ in 0..32 {
            let is_att = self.is_a_class(cur_parent, "Attachment");
            let is_part = self.is_a_class(cur_parent, "BasePart");
            if !is_att && !is_part {
                break;
            }
            if let Some(inst) = self.instances.get(&cur_parent) {
                chain.push(inst.cframe);
                if is_part {
                    break;
                }
                match inst.parent {
                    Some(p) => cur_parent = p,
                    None => break,
                }
            } else {
                break;
            }
        }
        let mut acc = cframe_identity();
        for cf in chain.into_iter().rev() {
            acc = cframe_mul(&acc, &cf);
        }
        acc
    }

    fn instance_world_cframe(&self, id: u64) -> [f64; 12] {
        let local = self
            .instances
            .get(&id)
            .map(|i| i.cframe)
            .unwrap_or_else(cframe_identity);
        if self.is_a_class(id, "Attachment") {
            let parent_w = self.instance_parent_world_cframe(id);
            cframe_mul(&parent_w, &local)
        } else {
            local
        }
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

    fn is_archivable(&self, id: u64) -> bool {
        if let Some(Val::Userdata(_, "Instance", tbl)) = self.instance_vals.get(&id) {
            if matches!(tbl.borrow().raw_get_str(b"Archivable"), Val::Bool(false)) {
                return false;
            }
        }
        true
    }

    fn clone_instance_subtree(&mut self, ev: &mut Evaluator, root_id: u64) -> Option<Val> {
        if !self.is_archivable(root_id) || !self.instances.contains_key(&root_id) {
            return None;
        }
        let mut id_map: HashMap<u64, u64> = HashMap::new();
        let mut cloned_ids: Vec<u64> = Vec::new();
        let mut stack: Vec<(u64, Option<u64>)> = vec![(root_id, None)];
        while let Some((orig_id, new_parent)) = stack.pop() {
            if new_parent.is_some() && !self.is_archivable(orig_id) {
                continue;
            }
            let Some(mut inst) = self.instances.get(&orig_id).cloned() else {
                continue;
            };
            let orig_children = inst.children.clone();
            let nid = ev.next_id();
            let ntbl = Rc::new(RefCell::new(LuaTable::new(nid)));
            if let Some(Val::Userdata(_, "Instance", orig_tbl)) = self.instance_vals.get(&orig_id) {
                let (arr_snap, ent_snap): (Vec<Val>, Vec<(Val, Val)>) = {
                    let tb = orig_tbl.borrow();
                    let a = tb.array.clone();
                    let e = tb
                        .entries
                        .iter()
                        .filter(|(_, _, v)| !matches!(v, Val::Nil))
                        .map(|(_, k, v)| (k.clone(), v.clone()))
                        .collect();
                    (a, e)
                };
                let mut ntb = ntbl.borrow_mut();
                for (idx, v) in arr_snap.into_iter().enumerate() {
                    if !matches!(v, Val::Nil) {
                        let _ = ntb.raw_set(Val::Num((idx + 1) as f64), v);
                    }
                }
                for (k, v) in ent_snap {
                    let _ = ntb.raw_set(k, v);
                }
            }
            let _ = ntbl
                .borrow_mut()
                .raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(inst.name.as_bytes().to_vec()));
            let _ = ntbl.borrow_mut().raw_set(
                Val::str_from(b"ClassName".to_vec()),
                Val::str_from(inst.class_name.as_bytes().to_vec()),
            );
            inst.parent = new_parent;
            inst.children.clear();
            inst.destroyed = false;
            self.instances.insert(nid, inst);
            if let Some(keys) = self.float_curves.get(&orig_id).cloned() {
                self.float_curves.insert(nid, keys);
            }
            let val = Val::Userdata(nid, "Instance", ntbl);
            self.instance_vals.insert(nid, val);
            if let Some(pid) = new_parent {
                if let Some(pinst) = self.instances.get_mut(&pid) {
                    pinst.children.push(nid);
                }
            }
            id_map.insert(orig_id, nid);
            cloned_ids.push(nid);
            for &cid in orig_children.iter().rev() {
                stack.push((cid, Some(nid)));
            }
        }
        // Remap internal Instance references (e.g. ObjectValue.Value, Model.PrimaryPart)
        // pointing inside the cloned subtree so they target the cloned counterparts.
        for &cid in &cloned_ids {
            let Some(Val::Userdata(_, "Instance", tbl)) = self.instance_vals.get(&cid).cloned() else {
                continue;
            };
            let updates: Vec<(Val, u64)> = {
                let tb = tbl.borrow();
                let mut u = Vec::new();
                for (idx, v) in tb.array.iter().enumerate() {
                    if let Val::Userdata(ref_id, "Instance", _) = v {
                        if let Some(&mapped) = id_map.get(ref_id) {
                            u.push((Val::Num((idx + 1) as f64), mapped));
                        }
                    }
                }
                for (_, k, v) in &tb.entries {
                    if let Val::Userdata(ref_id, "Instance", _) = v {
                        if let Some(&mapped) = id_map.get(ref_id) {
                            u.push((k.clone(), mapped));
                        }
                    }
                }
                u
            };
            if !updates.is_empty() {
                let mut tb = tbl.borrow_mut();
                for (k, mapped) in updates {
                    let mapped_val = self.inst_val(mapped);
                    let _ = tb.raw_set(k, mapped_val);
                }
            }
        }
        id_map.get(&root_id).map(|&nid| self.inst_val(nid))
    }

    fn model_bounding_box(&self, id: u64) -> ([f64; 12], (f64, f64, f64)) {
        let parts: Vec<u64> = self
            .collect_descendants(id)
            .into_iter()
            .filter(|&cid| self.is_a_class(cid, "BasePart"))
            .collect();
        if parts.is_empty() {
            return (cframe_identity(), (0.0, 0.0, 0.0));
        }
        let orient_cf = self
            .instance_vals
            .get(&id)
            .and_then(|v| match v {
                Val::Userdata(_, "Instance", tbl) => match tbl.borrow().raw_get_str(b"PrimaryPart") {
                    Val::Userdata(pp_id, "Instance", _) if self.is_a_class(pp_id, "BasePart") => {
                        self.instances.get(&pp_id).map(|i| i.cframe)
                    }
                    _ => None,
                },
                _ => None,
            })
            .unwrap_or_else(cframe_identity);
        let inv_orient = cframe_inverse(&orient_cf);
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for pid in parts {
            let Some(p) = self.instances.get(&pid) else {
                continue;
            };
            let rel = cframe_mul(&inv_orient, &p.cframe);
            let hx = (p.size3.0 as f32) * 0.5;
            let hy = (p.size3.1 as f32) * 0.5;
            let hz = (p.size3.2 as f32) * 0.5;
            let ex = (rel[3] as f32).abs() * hx + (rel[4] as f32).abs() * hy + (rel[5] as f32).abs() * hz;
            let ey = (rel[6] as f32).abs() * hx + (rel[7] as f32).abs() * hy + (rel[8] as f32).abs() * hz;
            let ez = (rel[9] as f32).abs() * hx + (rel[10] as f32).abs() * hy + (rel[11] as f32).abs() * hz;
            let cx = rel[0] as f32;
            let cy = rel[1] as f32;
            let cz = rel[2] as f32;
            min_x = min_x.min(cx - ex);
            min_y = min_y.min(cy - ey);
            min_z = min_z.min(cz - ez);
            max_x = max_x.max(cx + ex);
            max_y = max_y.max(cy + ey);
            max_z = max_z.max(cz + ez);
        }
        if !min_x.is_finite() {
            return (cframe_identity(), (0.0, 0.0, 0.0));
        }
        let sx = (max_x - min_x) as f64;
        let sy = (max_y - min_y) as f64;
        let sz = (max_z - min_z) as f64;
        let local_center = (
            ((min_x + max_x) * 0.5) as f64,
            ((min_y + max_y) * 0.5) as f64,
            ((min_z + max_z) * 0.5) as f64,
        );
        let world_center = cframe_mul_vec3(&orient_cf, local_center);
        let mut box_cf = orient_cf;
        box_cf[0] = world_center.0;
        box_cf[1] = world_center.1;
        box_cf[2] = world_center.2;
        (box_cf, (sx, sy, sz))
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
                    "IsLoaded" => {
                        Ok(self.cached_method(ev, "Instance", "IsLoaded", HostFnKind::GenericMethod("IsLoaded")))
                    }
                    "HttpGet" | "HttpGetAsync" => {
                        Ok(self.cached_method(ev, "Instance", "HttpGet", HostFnKind::GenericMethod("HttpGet")))
                    }
                    "GetUserAgent" => {
                        Ok(self.cached_method(ev, "HttpService", "GetUserAgent", HostFnKind::GenericMethod("GetUserAgent")))
                    }
                    "GetClientId" => {
                        Ok(self.cached_method(ev, "RbxAnalyticsService", "GetClientId", HostFnKind::GenericMethod("GetClientId")))
                    }
                    "GetSessionId" => {
                        Ok(self.cached_method(ev, "RbxAnalyticsService", "GetSessionId", HostFnKind::GenericMethod("GetSessionId")))
                    }
                    "GetPlaySessionId" => {
                        Ok(self.cached_method(ev, "RbxAnalyticsService", "GetPlaySessionId", HostFnKind::GenericMethod("GetPlaySessionId")))
                    }
                    "GetScreenResolution" => {
                        Ok(self.cached_method(ev, "GuiService", "GetScreenResolution", HostFnKind::GenericMethod("GetScreenResolution")))
                    }
                    "GetGuiInset" => {
                        Ok(self.cached_method(ev, "GuiService", "GetGuiInset", HostFnKind::GenericMethod("GetGuiInset")))
                    }
                    "GetPlatform" => {
                        Ok(self.cached_method(ev, "UserInputService", "GetPlatform", HostFnKind::GenericMethod("GetPlatform")))
                    }
                    "GetLastInputType" => {
                        Ok(self.cached_method(ev, "UserInputService", "GetLastInputType", HostFnKind::GenericMethod("GetLastInputType")))
                    }
                    "GetMouseLocation" => {
                        Ok(self.cached_method(ev, "UserInputService", "GetMouseLocation", HostFnKind::GenericMethod("GetMouseLocation")))
                    }
                    "GetMouse" => {
                        Ok(self.cached_method(ev, "Player", "GetMouse", HostFnKind::GenericMethod("GetMouse")))
                    }
                    "GetValue" => {
                        Ok(self.cached_method(ev, "StatsItem", "GetValue", HostFnKind::GenericMethod("GetValue")))
                    }
                    "GetValueString" => {
                        Ok(self.cached_method(ev, "StatsItem", "GetValueString", HostFnKind::GenericMethod("GetValueString")))
                    }
                    "SetTeleportSetting" => {
                        Ok(self.cached_method(ev, "TeleportService", "SetTeleportSetting", HostFnKind::GenericMethod("SetTeleportSetting")))
                    }
                    "GetTeleportSetting" => {
                        Ok(self.cached_method(ev, "TeleportService", "GetTeleportSetting", HostFnKind::GenericMethod("GetTeleportSetting")))
                    }
                    "SetTeleportData" => {
                        Ok(self.cached_method(ev, "TeleportOptions", "SetTeleportData", HostFnKind::GenericMethod("SetTeleportData")))
                    }
                    "GetTeleportData" => {
                        Ok(self.cached_method(ev, "TeleportOptions", "GetTeleportData", HostFnKind::GenericMethod("GetTeleportData")))
                    }
                    "SetTutorialState" => {
                        Ok(self.cached_method(ev, "UserGameSettings", "SetTutorialState", HostFnKind::GenericMethod("SetTutorialState")))
                    }
                    "GetTutorialState" => {
                        Ok(self.cached_method(ev, "UserGameSettings", "GetTutorialState", HostFnKind::GenericMethod("GetTutorialState")))
                    }
                    "GetOnboardingCompleted" => {
                        Ok(self.cached_method(ev, "UserGameSettings", "GetOnboardingCompleted", HostFnKind::GenericMethod("GetOnboardingCompleted")))
                    }
                    "SetOnboardingCompleted" => {
                        Ok(self.cached_method(ev, "UserGameSettings", "SetOnboardingCompleted", HostFnKind::GenericMethod("SetOnboardingCompleted")))
                    }
                    "SetItem" => {
                        Ok(self.cached_method(ev, "MemStorageService", "SetItem", HostFnKind::GenericMethod("SetItem")))
                    }
                    "GetItem" => {
                        Ok(self.cached_method(ev, "MemStorageService", "GetItem", HostFnKind::GenericMethod("GetItem")))
                    }
                    "HasItem" => {
                        Ok(self.cached_method(ev, "MemStorageService", "HasItem", HostFnKind::GenericMethod("HasItem")))
                    }
                    "RemoveItem" => {
                        Ok(self.cached_method(ev, "MemStorageService", "RemoveItem", HostFnKind::GenericMethod("RemoveItem")))
                    }
                    "SetMotor" => {
                        Ok(self.cached_method(ev, "HapticService", "SetMotor", HostFnKind::GenericMethod("SetMotor")))
                    }
                    "GetMotor" => {
                        Ok(self.cached_method(ev, "HapticService", "GetMotor", HostFnKind::GenericMethod("GetMotor")))
                    }
                    "IsVibrationSupported" => {
                        Ok(self.cached_method(ev, "HapticService", "IsVibrationSupported", HostFnKind::GenericMethod("IsVibrationSupported")))
                    }
                    "IsMotorSupported" => {
                        Ok(self.cached_method(ev, "HapticService", "IsMotorSupported", HostFnKind::GenericMethod("IsMotorSupported")))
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
                    "DataCost" => Ok(Val::Num(32.0)),
                    "Fire" => Ok(self.cached_method(ev, "BindableEvent", "Fire", HostFnKind::GenericMethod("Fire"))),
                    "Invoke" if self.is_a_class(id, "BindableFunction") => Ok(self.cached_method(
                        ev,
                        "BindableFunction",
                        "Invoke",
                        HostFnKind::BindableInvoke,
                    )),
                    "OnInvoke" if self.is_a_class(id, "BindableFunction") => Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: OnInvoke is a callback member of BindableFunction; you can only set the callback value, get is not available".into(),
                    )),
                    "GetExtentsSize" if self.is_a_class(id, "Model") => Ok(self.cached_method(
                        ev,
                        "Model",
                        "GetExtentsSize",
                        HostFnKind::ModelGetExtentsSize,
                    )),
                    "GetBoundingBox" if self.is_a_class(id, "Model") => Ok(self.cached_method(
                        ev,
                        "Model",
                        "GetBoundingBox",
                        HostFnKind::ModelGetBoundingBox,
                    )),
                    "InsertKey" if self.is_a_class(id, "FloatCurve") => Ok(self.cached_method(
                        ev,
                        "FloatCurve",
                        "InsertKey",
                        HostFnKind::FloatCurveInsertKey,
                    )),
                    "SetKeys" if self.is_a_class(id, "FloatCurve") => Ok(self.cached_method(
                        ev,
                        "FloatCurve",
                        "SetKeys",
                        HostFnKind::FloatCurveSetKeys,
                    )),
                    "GetKeys" if self.is_a_class(id, "FloatCurve") => Ok(self.cached_method(
                        ev,
                        "FloatCurve",
                        "GetKeys",
                        HostFnKind::FloatCurveGetKeys,
                    )),
                    "GetKeyAtIndex" if self.is_a_class(id, "FloatCurve") => Ok(self.cached_method(
                        ev,
                        "FloatCurve",
                        "GetKeyAtIndex",
                        HostFnKind::FloatCurveGetKeyAtIndex,
                    )),
                    "RemoveKeyAtIndex" if self.is_a_class(id, "FloatCurve") => Ok(self.cached_method(
                        ev,
                        "FloatCurve",
                        "RemoveKeyAtIndex",
                        HostFnKind::FloatCurveRemoveKeyAtIndex,
                    )),
                    "GetValueAtTime" if self.is_a_class(id, "FloatCurve") => Ok(self.cached_method(
                        ev,
                        "FloatCurve",
                        "GetValueAtTime",
                        HostFnKind::FloatCurveGetValueAtTime,
                    )),
                    "Length" if self.is_a_class(id, "FloatCurve") => {
                        let len = self.float_curves.get(&id).map(|v| v.len()).unwrap_or(0);
                        Ok(Val::Num(len as f64))
                    }
                    "Size" => {
                        if self.is_a_class(id, "BasePart") {
                            let s = self
                                .instances
                                .get(&id)
                                .map(|i| i.size3)
                                .unwrap_or((4.0, 1.2, 2.0));
                            Ok(Val::Roblox(RobloxConst::Vector3(s.0, s.1, s.2)))
                        } else {
                            let s = self
                                .instances
                                .get(&id)
                                .map(|i| i.size)
                                .unwrap_or((0.0, 0.0, 0.0, 0.0));
                            Ok(Val::Roblox(RobloxConst::UDim2(s.0, s.1, s.2, s.3)))
                        }
                    }
                    "Position" => {
                        if self.is_a_class(id, "BasePart") || self.is_a_class(id, "Attachment") {
                            let cf = self
                                .instances
                                .get(&id)
                                .map(|i| i.cframe)
                                .unwrap_or_else(cframe_identity);
                            Ok(Val::Roblox(RobloxConst::Vector3(cf[0], cf[1], cf[2])))
                        } else {
                            let s = self
                                .instances
                                .get(&id)
                                .map(|i| i.position)
                                .unwrap_or((0.0, 0.0, 0.0, 0.0));
                            Ok(Val::Roblox(RobloxConst::UDim2(s.0, s.1, s.2, s.3)))
                        }
                    }
                    "CFrame" if self.is_a_class(id, "BasePart") || self.is_a_class(id, "Attachment") => {
                        let cf = self
                            .instances
                            .get(&id)
                            .map(|i| i.cframe)
                            .unwrap_or_else(cframe_identity);
                        Ok(self.new_cframe(ev, cf))
                    }
                    "Orientation" if self.is_a_class(id, "BasePart") || self.is_a_class(id, "Attachment") => {
                        let cf = self
                            .instances
                            .get(&id)
                            .map(|i| i.cframe)
                            .unwrap_or_else(cframe_identity);
                        let (rx, ry, rz) = cframe_to_euler_yxz(&cf);
                        Ok(Val::Roblox(RobloxConst::Vector3(
                            rx.to_degrees(),
                            ry.to_degrees(),
                            rz.to_degrees(),
                        )))
                    }
                    "Rotation" if self.is_a_class(id, "BasePart") => {
                        let cf = self
                            .instances
                            .get(&id)
                            .map(|i| i.cframe)
                            .unwrap_or_else(cframe_identity);
                        let (rx, ry, rz) = cframe_to_euler_xyz(&cf);
                        Ok(Val::Roblox(RobloxConst::Vector3(
                            rx.to_degrees(),
                            ry.to_degrees(),
                            rz.to_degrees(),
                        )))
                    }
                    "Axis" if self.is_a_class(id, "Attachment") => {
                        let cf = self
                            .instances
                            .get(&id)
                            .map(|i| i.cframe)
                            .unwrap_or_else(cframe_identity);
                        Ok(Val::Roblox(RobloxConst::Vector3(cf[3], cf[6], cf[9])))
                    }
                    "SecondaryAxis" if self.is_a_class(id, "Attachment") => {
                        let cf = self
                            .instances
                            .get(&id)
                            .map(|i| i.cframe)
                            .unwrap_or_else(cframe_identity);
                        Ok(Val::Roblox(RobloxConst::Vector3(cf[4], cf[7], cf[10])))
                    }
                    "WorldCFrame" if self.is_a_class(id, "Attachment") => {
                        let wcf = self.instance_world_cframe(id);
                        Ok(self.new_cframe(ev, wcf))
                    }
                    "WorldPosition" if self.is_a_class(id, "Attachment") => {
                        let wcf = self.instance_world_cframe(id);
                        Ok(Val::Roblox(RobloxConst::Vector3(wcf[0], wcf[1], wcf[2])))
                    }
                    "WorldOrientation" if self.is_a_class(id, "Attachment") => {
                        let wcf = self.instance_world_cframe(id);
                        let (rx, ry, rz) = cframe_to_euler_yxz(&wcf);
                        Ok(Val::Roblox(RobloxConst::Vector3(
                            rx.to_degrees(),
                            ry.to_degrees(),
                            rz.to_degrees(),
                        )))
                    }
                    "WorldAxis" if self.is_a_class(id, "Attachment") => {
                        let wcf = self.instance_world_cframe(id);
                        Ok(Val::Roblox(RobloxConst::Vector3(wcf[3], wcf[6], wcf[9])))
                    }
                    "WorldSecondaryAxis" if self.is_a_class(id, "Attachment") => {
                        let wcf = self.instance_world_cframe(id);
                        Ok(Val::Roblox(RobloxConst::Vector3(wcf[4], wcf[7], wcf[10])))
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
                                if cls == "DataModel" && kstr.as_ref() == "JobId" {
                                    return Ok(Val::str_from(b"1a2b3c4d-5e6f-4708-9a0b-1c2d3e4f5061".to_vec()));
                                }
                                if cls == "LocalizationService" && (kstr.as_ref() == "RobloxLocaleId" || kstr.as_ref() == "SystemLocaleId") {
                                    return Ok(Val::str_from(b"en-us".to_vec()));
                                }
                                if cls == "Players" && kstr.as_ref() == "LocalPlayer" {
                                    let pid = ev.next_id();
                                    let ptbl = Rc::new(RefCell::new(LuaTable::new(pid)));
                                    let _ = ptbl.borrow_mut().raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(b"Player1".to_vec()));
                                    let _ = ptbl.borrow_mut().raw_set(Val::str_from(b"DisplayName".to_vec()), Val::str_from(b"Player1".to_vec()));
                                    let _ = ptbl.borrow_mut().raw_set(Val::str_from(b"ClassName".to_vec()), Val::str_from(b"Player".to_vec()));
                                    let _ = ptbl.borrow_mut().raw_set(Val::str_from(b"UserId".to_vec()), Val::Num(12345678.0));
                                    let _ = ptbl.borrow_mut().raw_set(Val::str_from(b"AccountAge".to_vec()), Val::Num(1000.0));
                                    self.instances.insert(
                                        pid,
                                        MockInstance {
                                            class_name: "Player".into(),
                                            name: "Player1".into(),
                                            parent: Some(id),
                                            size: (0.0, 0.0, 0.0, 0.0),
                                            position: (0.0, 0.0, 0.0, 0.0),
                                            size3: (0.0, 0.0, 0.0),
                                            cframe: cframe_identity(),
                                            control_points: Vec::new(),
                                            children: Vec::new(),
                                            tags: Vec::new(),
                                            attributes: Vec::new(),
                                            destroyed: false,
                                        },
                                    );
                                    let pval = Val::Userdata(pid, "Instance", ptbl);
                                    self.instance_vals.insert(pid, pval.clone());
                                    let _ = tbl.borrow_mut().raw_set(Val::str_from(b"LocalPlayer".to_vec()), pval.clone());
                                    return Ok(pval);
                                }
                                if cls == "Workspace" && kstr.as_ref() == "CurrentCamera" {
                                    let cid = ev.next_id();
                                    let ctbl = Rc::new(RefCell::new(LuaTable::new(cid)));
                                    let _ = ctbl.borrow_mut().raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(b"Camera".to_vec()));
                                    let _ = ctbl.borrow_mut().raw_set(Val::str_from(b"ClassName".to_vec()), Val::str_from(b"Camera".to_vec()));
                                    let _ = ctbl.borrow_mut().raw_set(Val::str_from(b"ViewportSize".to_vec()), Val::Roblox(RobloxConst::Vector2(1920.0, 1080.0)));
                                    let _ = ctbl.borrow_mut().raw_set(Val::str_from(b"FieldOfView".to_vec()), Val::Num(70.0));
                                    let cfv = self.new_cframe(ev, cframe_identity());
                                    let _ = ctbl.borrow_mut().raw_set(Val::str_from(b"CFrame".to_vec()), cfv);
                                    self.instances.insert(
                                        cid,
                                        MockInstance {
                                            class_name: "Camera".into(),
                                            name: "Camera".into(),
                                            parent: Some(id),
                                            size: (0.0, 0.0, 0.0, 0.0),
                                            position: (0.0, 0.0, 0.0, 0.0),
                                            size3: (0.0, 0.0, 0.0),
                                            cframe: cframe_identity(),
                                            control_points: Vec::new(),
                                            children: Vec::new(),
                                            tags: Vec::new(),
                                            attributes: Vec::new(),
                                            destroyed: false,
                                        },
                                    );
                                    let cval = Val::Userdata(cid, "Instance", ctbl);
                                    self.instance_vals.insert(cid, cval.clone());
                                    let _ = tbl.borrow_mut().raw_set(Val::str_from(b"CurrentCamera".to_vec()), cval.clone());
                                    return Ok(cval);
                                }
                                if cls == "Workspace" && kstr.as_ref() == "Terrain" {
                                    let tid = ev.next_id();
                                    let ttbl = Rc::new(RefCell::new(LuaTable::new(tid)));
                                    let _ = ttbl.borrow_mut().raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(b"Terrain".to_vec()));
                                    let _ = ttbl.borrow_mut().raw_set(Val::str_from(b"ClassName".to_vec()), Val::str_from(b"Terrain".to_vec()));
                                    self.instances.insert(
                                        tid,
                                        MockInstance {
                                            class_name: "Terrain".into(),
                                            name: "Terrain".into(),
                                            parent: Some(id),
                                            size: (0.0, 0.0, 0.0, 0.0),
                                            position: (0.0, 0.0, 0.0, 0.0),
                                            size3: (4.0, 4.0, 4.0),
                                            cframe: cframe_identity(),
                                            control_points: Vec::new(),
                                            children: Vec::new(),
                                            tags: Vec::new(),
                                            attributes: Vec::new(),
                                            destroyed: false,
                                        },
                                    );
                                    let tval = Val::Userdata(tid, "Instance", ttbl);
                                    self.instance_vals.insert(tid, tval.clone());
                                    let _ = tbl.borrow_mut().raw_set(Val::str_from(b"Terrain".to_vec()), tval.clone());
                                    return Ok(tval);
                                }
                                match pty {
                                    "bool" => Ok(Val::Bool(kstr.as_ref() == "Archivable")),
                                    "int" | "float" | "double" | "int64" => Ok(Val::Num(0.0)),
                                    "string" => Ok(Val::str_from(Vec::new())),
                                    "Vector2" => Ok(Val::Roblox(RobloxConst::Vector2(0.0, 0.0))),
                                    "Vector3" => Ok(Val::Roblox(RobloxConst::Vector3(0.0, 0.0, 0.0))),
                                    "CFrame" => Ok(self.new_cframe(ev, cframe_identity())),
                                    "UDim2" => Ok(Val::Roblox(RobloxConst::UDim2(0.0, 0.0, 0.0, 0.0))),
                                    "UDim" => Ok(Val::Roblox(RobloxConst::UDim(0.0, 0.0))),
                                    "Color3" => Ok(Val::Roblox(RobloxConst::Color3(0.0, 0.0, 0.0))),
                                    "Rect" => Ok(Val::Roblox(RobloxConst::Rect(0.0, 0.0, 0.0, 0.0))),
                                    other if crate::roblox_api::is_enum(other) => {
                                        let iname = enum_items_for(other)
                                            .first()
                                            .map(|(n, _)| *n)
                                            .unwrap_or("None");
                                        let ival = enum_items_for(other)
                                            .first()
                                            .map(|(_, v)| *v)
                                            .unwrap_or(0);
                                        Ok(self.get_or_create_enum_item(ev, other, iname, ival))
                                    }
                                    _ => Ok(self.probe_proxy_val.clone().unwrap_or(Val::Nil)),
                                }
                            } else if cls == "NetworkSettings" {
                                match kstr.as_ref() {
                                    "FreeMemoryMBytes" => Ok(Val::Num(4096.0)),
                                    "DataSendRate" | "ReceiveRate" | "PhysicsSendRate"
                                    | "ClientPhysicsSendRate" | "TouchSendRate" => Ok(Val::Num(60.0)),
                                    "ArePhysicsSendThrottled"
                                    | "PrintBits"
                                    | "PrintEvents"
                                    | "PrintFilters"
                                    | "PrintInstances"
                                    | "PrintProperties"
                                    | "PrintSplitMessage"
                                    | "PrintTouches"
                                    | "TrackDataTypes"
                                    | "TrackPhysicsDetails"
                                    | "UseInstancePacketCache"
                                    | "UsePhysicsPacketCache" => Ok(Val::Bool(false)),
                                    _ => Err(EvalError::Runtime(format!(
                                        "[string \"luraph\"]:1: {} is not a valid member of {} \"{}\"",
                                        kstr, cls, name
                                    ))),
                                }
                            } else if cls == "DebugSettings" {
                                match kstr.as_ref() {
                                    "AvailablePhysicalMemory" => Ok(Val::Num(8192.0)),
                                    "TotalPhysicalMemory" => Ok(Val::Num(16384.0)),
                                    "VideoMemory" => Ok(Val::Num(8192.0)),
                                    "CPUCount" | "CpuCount" => Ok(Val::Num(8.0)),
                                    "LuaRamLimit" => Ok(Val::Num(0.0)),
                                    "ElapsedTime" => {
                                        Ok(Val::Num(100.0 + self.clock_start.elapsed().as_secs_f64()))
                                    }
                                    "OsIs64Bit" => Ok(Val::Bool(true)),
                                    "OsPlatformId" => Ok(Val::Num(2.0)),
                                    "OsPlatform" => Ok(Val::str_from(b"Windows".to_vec())),
                                    "OsVer" => Ok(Val::str_from(b"10.0".to_vec())),
                                    "RobloxProductName" => {
                                        Ok(Val::str_from(b"RobloxPlayerBeta".to_vec()))
                                    }
                                    "RobloxVersion" => {
                                        Ok(Val::str_from(b"0.660.0.6600660".to_vec()))
                                    }
                                    "SystemProductName" => {
                                        Ok(Val::str_from(b"Desktop PC".to_vec()))
                                    }
                                    "GfxCard" => {
                                        Ok(Val::str_from(b"NVIDIA GeForce RTX 3060".to_vec()))
                                    }
                                    "Resolution" => Ok(Val::str_from(b"1920x1080".to_vec())),
                                    "SIMD" => Ok(Val::str_from(b"AVX2".to_vec())),
                                    "ErrorReporting" | "IsFmodProfilingEnabled" => {
                                        Ok(Val::Bool(false))
                                    }
                                    _ => Err(EvalError::Runtime(format!(
                                        "[string \"luraph\"]:1: {} is not a valid member of {} \"{}\"",
                                        kstr, cls, name
                                    ))),
                                }
                            } else if cls == "GlobalSettings" {
                                let mapped = match kstr.as_ref() {
                                    "Rendering" => Some("RenderSettings"),
                                    "Network" => Some("NetworkSettings"),
                                    "Physics" => Some("PhysicsSettings"),
                                    "Diagnostics" => Some("DebugSettings"),
                                    "Lua" => Some("LuaSettings"),
                                    "Game" => Some("GameSettings"),
                                    "Studio" => Some("Studio"),
                                    _ => None,
                                };
                                if let Some(svc) = mapped {
                                    return Ok(self.get_or_create_service(ev, svc));
                                }
                                Err(EvalError::Runtime(format!(
                                    "[string \"luraph\"]:1: {} is not a valid member of {} \"{}\"",
                                    kstr, cls, name
                                )))
                            } else if cls == "UserSettings" && kstr.as_ref() == "GameSettings" {
                                Ok(self.get_or_create_service(ev, "UserGameSettings"))
                            } else if (cls == "Stats"
                                && matches!(
                                    kstr.as_ref(),
                                    "Network"
                                        | "FrameRateManager"
                                        | "Workspace"
                                        | "PerformanceStats"
                                        | "Physics"
                                        | "Rendering"
                                        | "Contacts"
                                        | "General"
                                        | "Memory"
                                ))
                                || self.is_a_class(id, "StatsItem")
                            {
                                let sid = ev.next_id();
                                let stbl = Rc::new(RefCell::new(LuaTable::new(sid)));
                                let _ = stbl.borrow_mut().raw_set(
                                    Val::str_from(b"Name".to_vec()),
                                    Val::str_from(kstr.as_bytes().to_vec()),
                                );
                                let _ = stbl.borrow_mut().raw_set(
                                    Val::str_from(b"ClassName".to_vec()),
                                    Val::str_from(b"StatsItem".to_vec()),
                                );
                                self.instances.insert(
                                    sid,
                                    MockInstance {
                                        class_name: "StatsItem".into(),
                                        name: kstr.into_owned(),
                                        parent: Some(id),
                                        size: (0.0, 0.0, 0.0, 0.0),
                                        position: (0.0, 0.0, 0.0, 0.0),
                                        size3: (0.0, 0.0, 0.0),
                                        cframe: cframe_identity(),
                                        control_points: Vec::new(),
                                        children: Vec::new(),
                                        tags: Vec::new(),
                                        attributes: Vec::new(),
                                        destroyed: false,
                                    },
                                );
                                if let Some(parent) = self.instances.get_mut(&id) {
                                    parent.children.push(sid);
                                }
                                let sval = Val::Userdata(sid, "Instance", stbl);
                                self.instance_vals.insert(sid, sval.clone());
                                Ok(sval)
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
                    "Rotation" => {
                        let mut r = mat;
                        r[0] = 0.0;
                        r[1] = 0.0;
                        r[2] = 0.0;
                        Ok(self.new_cframe(ev, r))
                    }
                    "X" => Ok(Val::Num(mat[0])),
                    "Y" => Ok(Val::Num(mat[1])),
                    "Z" => Ok(Val::Num(mat[2])),
                    "LookVector" => Ok(Val::Roblox(RobloxConst::Vector3(-mat[5], -mat[8], -mat[11]))),
                    "RightVector" | "XVector" => Ok(Val::Roblox(RobloxConst::Vector3(mat[3], mat[6], mat[9]))),
                    "UpVector" | "YVector" => Ok(Val::Roblox(RobloxConst::Vector3(mat[4], mat[7], mat[10]))),
                    "ZVector" => Ok(Val::Roblox(RobloxConst::Vector3(mat[5], mat[8], mat[11]))),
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
            "FloatCurveKey" => {
                if let Some(k) = self.float_curve_keys.get(&id).copied() {
                    match kstr.as_ref() {
                        "Time" => Ok(Val::Num(k.time)),
                        "Value" => Ok(Val::Num(k.value)),
                        "Interpolation" => {
                            let iname = match k.interpolation {
                                0 => "Constant",
                                2 => "Cubic",
                                _ => "Linear",
                            };
                            Ok(self.get_or_create_enum_item(ev, "KeyInterpolationMode", iname, k.interpolation))
                        }
                        "LeftTangent" => Ok(k.left_tangent.map(Val::Num).unwrap_or(Val::Nil)),
                        "RightTangent" => Ok(k.right_tangent.map(Val::Num).unwrap_or(Val::Nil)),
                        _ => Ok(Val::Nil),
                    }
                } else {
                    Ok(Val::Nil)
                }
            }
            "DateTime" => {
                let ms = self.datetimes_ms.get(&id).copied().unwrap_or(0);
                match kstr.as_ref() {
                    "UnixTimestamp" => Ok(Val::Num((ms / 1000) as f64)),
                    "UnixTimestampMillis" => Ok(Val::Num(ms as f64)),
                    "ToIsoDate" => Ok(self.cached_method(ev, "DateTime", "ToIsoDate", HostFnKind::DateTimeMethod("ToIsoDate"))),
                    "ToUniversalTime" => Ok(self.cached_method(ev, "DateTime", "ToUniversalTime", HostFnKind::DateTimeMethod("ToUniversalTime"))),
                    "ToLocalTime" => Ok(self.cached_method(ev, "DateTime", "ToLocalTime", HostFnKind::DateTimeMethod("ToLocalTime"))),
                    _ => Ok(Val::Nil),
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
                        match val {
                            Val::Roblox(RobloxConst::UDim2(a, b, c, d)) => {
                                if let Some(inst) = self.instances.get_mut(&id) {
                                    inst.size = (a, b, c, d);
                                }
                            }
                            Val::Roblox(RobloxConst::Vector3(x, y, z))
                            | Val::Roblox(RobloxConst::Vector(x, y, z)) => {
                                let is_part = self.is_a_class(id, "BasePart");
                                if let Some(inst) = self.instances.get_mut(&id) {
                                    if is_part {
                                        let clamp_axis = |v: f64| -> f64 {
                                            if v.is_nan() {
                                                0.001f32 as f64
                                            } else {
                                                (v.clamp(0.001, 2048.0) as f32) as f64
                                            }
                                        };
                                        inst.size3 = (clamp_axis(x), clamp_axis(y), clamp_axis(z));
                                    } else {
                                        inst.size3 = ((x as f32) as f64, (y as f32) as f64, (z as f32) as f64);
                                    }
                                }
                            }
                            _ => {}
                        }
                        return Ok(());
                    }
                    b"Position" => {
                        match val {
                            Val::Roblox(RobloxConst::UDim2(a, b, c, d)) => {
                                if let Some(inst) = self.instances.get_mut(&id) {
                                    inst.position = (a, b, c, d);
                                }
                            }
                            Val::Roblox(RobloxConst::Vector3(x, y, z))
                            | Val::Roblox(RobloxConst::Vector(x, y, z)) => {
                                if let Some(inst) = self.instances.get_mut(&id) {
                                    inst.cframe[0] = (x as f32) as f64;
                                    inst.cframe[1] = (y as f32) as f64;
                                    inst.cframe[2] = (z as f32) as f64;
                                }
                            }
                            _ => {}
                        }
                        return Ok(());
                    }
                    b"CFrame" if self.is_a_class(id, "BasePart") || self.is_a_class(id, "Attachment") => {
                        if let Val::Userdata(cfid, "CFrame", _) = val {
                            if let Some(&mat) = self.cframes.get(&cfid) {
                                if let Some(inst) = self.instances.get_mut(&id) {
                                    inst.cframe = mat;
                                }
                            }
                        }
                        return Ok(());
                    }
                    b"Orientation" if self.is_a_class(id, "BasePart") || self.is_a_class(id, "Attachment") => {
                        if let Val::Roblox(RobloxConst::Vector3(dx, dy, dz))
                        | Val::Roblox(RobloxConst::Vector(dx, dy, dz)) = val
                        {
                            let rot = cframe_from_euler_yxz(
                                dx.to_radians(),
                                dy.to_radians(),
                                dz.to_radians(),
                            );
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.cframe[3..12].copy_from_slice(&rot[3..12]);
                            }
                        }
                        return Ok(());
                    }
                    b"Rotation" if self.is_a_class(id, "BasePart") => {
                        if let Val::Roblox(RobloxConst::Vector3(dx, dy, dz))
                        | Val::Roblox(RobloxConst::Vector(dx, dy, dz)) = val
                        {
                            let rot = cframe_from_euler_xyz(
                                dx.to_radians(),
                                dy.to_radians(),
                                dz.to_radians(),
                            );
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.cframe[3..12].copy_from_slice(&rot[3..12]);
                            }
                        }
                        return Ok(());
                    }
                    b"Axis" if self.is_a_class(id, "Attachment") => {
                        if let Val::Roblox(RobloxConst::Vector3(x, y, z))
                        | Val::Roblox(RobloxConst::Vector(x, y, z)) = val
                        {
                            if let Some(inst) = self.instances.get_mut(&id) {
                                let pos = (inst.cframe[0], inst.cframe[1], inst.cframe[2]);
                                let sy = (inst.cframe[4], inst.cframe[7], inst.cframe[10]);
                                inst.cframe = cframe_from_axes(pos, (x, y, z), sy);
                            }
                        }
                        return Ok(());
                    }
                    b"SecondaryAxis" if self.is_a_class(id, "Attachment") => {
                        if let Val::Roblox(RobloxConst::Vector3(x, y, z))
                        | Val::Roblox(RobloxConst::Vector(x, y, z)) = val
                        {
                            if let Some(inst) = self.instances.get_mut(&id) {
                                let pos = (inst.cframe[0], inst.cframe[1], inst.cframe[2]);
                                let sx = (inst.cframe[3], inst.cframe[6], inst.cframe[9]);
                                inst.cframe = cframe_from_axes(pos, sx, (x, y, z));
                            }
                        }
                        return Ok(());
                    }
                    b"WorldCFrame" if self.is_a_class(id, "Attachment") => {
                        if let Val::Userdata(cfid, "CFrame", _) = val {
                            if let Some(&target_w) = self.cframes.get(&cfid) {
                                let parent_w = self.instance_parent_world_cframe(id);
                                let local = cframe_mul(&cframe_inverse(&parent_w), &target_w);
                                if let Some(inst) = self.instances.get_mut(&id) {
                                    inst.cframe = local;
                                }
                            }
                        }
                        return Ok(());
                    }
                    b"WorldPosition" if self.is_a_class(id, "Attachment") => {
                        if let Val::Roblox(RobloxConst::Vector3(wx, wy, wz))
                        | Val::Roblox(RobloxConst::Vector(wx, wy, wz)) = val
                        {
                            let parent_w = self.instance_parent_world_cframe(id);
                            let mut wcf = self.instance_world_cframe(id);
                            wcf[0] = (wx as f32) as f64;
                            wcf[1] = (wy as f32) as f64;
                            wcf[2] = (wz as f32) as f64;
                            let local = cframe_mul(&cframe_inverse(&parent_w), &wcf);
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.cframe = local;
                            }
                        }
                        return Ok(());
                    }
                    b"WorldOrientation" if self.is_a_class(id, "Attachment") => {
                        if let Val::Roblox(RobloxConst::Vector3(dx, dy, dz))
                        | Val::Roblox(RobloxConst::Vector(dx, dy, dz)) = val
                        {
                            let parent_w = self.instance_parent_world_cframe(id);
                            let mut wcf = self.instance_world_cframe(id);
                            let rot = cframe_from_euler_yxz(
                                dx.to_radians(),
                                dy.to_radians(),
                                dz.to_radians(),
                            );
                            wcf[3..12].copy_from_slice(&rot[3..12]);
                            let local = cframe_mul(&cframe_inverse(&parent_w), &wcf);
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.cframe = local;
                            }
                        }
                        return Ok(());
                    }
                    b"WorldAxis" if self.is_a_class(id, "Attachment") => {
                        if let Val::Roblox(RobloxConst::Vector3(x, y, z))
                        | Val::Roblox(RobloxConst::Vector(x, y, z)) = val
                        {
                            let parent_w = self.instance_parent_world_cframe(id);
                            let wcf = self.instance_world_cframe(id);
                            let new_w = cframe_from_axes(
                                (wcf[0], wcf[1], wcf[2]),
                                (x, y, z),
                                (wcf[4], wcf[7], wcf[10]),
                            );
                            let local = cframe_mul(&cframe_inverse(&parent_w), &new_w);
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.cframe = local;
                            }
                        }
                        return Ok(());
                    }
                    b"WorldSecondaryAxis" if self.is_a_class(id, "Attachment") => {
                        if let Val::Roblox(RobloxConst::Vector3(x, y, z))
                        | Val::Roblox(RobloxConst::Vector(x, y, z)) = val
                        {
                            let parent_w = self.instance_parent_world_cframe(id);
                            let wcf = self.instance_world_cframe(id);
                            let new_w = cframe_from_axes(
                                (wcf[0], wcf[1], wcf[2]),
                                (wcf[3], wcf[6], wcf[9]),
                                (x, y, z),
                            );
                            let local = cframe_mul(&cframe_inverse(&parent_w), &new_w);
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.cframe = local;
                            }
                        }
                        return Ok(());
                    }
                    b"OnInvoke" if self.is_a_class(id, "BindableFunction") => {
                        match &val {
                            Val::Nil => {
                                self.bindable_callbacks.remove(&id);
                                return Ok(());
                            }
                            Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _) => {
                                self.bindable_callbacks.insert(id, val);
                                return Ok(());
                            }
                            _ => {
                                return Err(EvalError::Runtime(format!(
                                    "[string \"luraph\"]:1: Unable to assign callback OnInvoke. Function expected, got {}",
                                    val.type_name()
                                )));
                            }
                        }
                    }
                    b"OnClientInvoke" | b"OnServerInvoke"
                        if self.is_a_class(id, "RemoteFunction") =>
                    {
                        match &val {
                            Val::Nil => {
                                self.bindable_callbacks.remove(&id);
                                return Ok(());
                            }
                            Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _) => {
                                self.bindable_callbacks.insert(id, val);
                                return Ok(());
                            }
                            _ => {
                                return Err(EvalError::Runtime(format!(
                                    "[string \"luraph\"]:1: Unable to assign callback {}. Function expected, got {}",
                                    kstr,
                                    val.type_name()
                                )));
                            }
                        }
                    }
                    b"Name" => {
                        let coerced = match &val {
                            Val::Str(s) => Some(String::from_utf8_lossy(s).into_owned()),
                            Val::Num(_) => {
                                Some(String::from_utf8_lossy(&val.to_lua_string()).into_owned())
                            }
                            _ => None,
                        };
                        if let Some(new_name) = coerced {
                            if let Some(inst) = self.instances.get_mut(&id) {
                                inst.name = new_name.clone();
                            }
                            return tbl
                                .borrow_mut()
                                .raw_set(key, Val::str_from(new_name.into_bytes()))
                                .map_err(EvalError::Runtime);
                        }
                    }
                    _ => {
                        let cls = self
                            .instances
                            .get(&id)
                            .map(|i| i.class_name.clone())
                            .unwrap_or_default();
                        let Some(pty) = crate::roblox_api::lookup_property_type(&cls, &kstr) else {
                            return Err(EvalError::Runtime(format!(
                                "[string \"luraph\"]:1: {} is not a valid member of {}",
                                kstr, cls
                            )));
                        };
                        if pty == "string" {
                            if let Val::Num(_) = &val {
                                let s = val.to_lua_string();
                                return tbl
                                    .borrow_mut()
                                    .raw_set(key, Val::str_from(s))
                                    .map_err(EvalError::Runtime);
                            }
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
            RobloxConst::Rect(x0, y0, x1, y1) => match k.as_ref() {
                "Min" => Ok(Val::Roblox(RobloxConst::Vector2(*x0, *y0))),
                "Max" => Ok(Val::Roblox(RobloxConst::Vector2(*x1, *y1))),
                "Width" => Ok(Val::Num(x1 - x0)),
                "Height" => Ok(Val::Num(y1 - y0)),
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
                .unwrap_or_else(cframe_identity);
            if let Val::Userdata(bid, "CFrame", _) = r {
                if op == BinOp::Mul {
                    let b = self
                        .cframes
                        .get(bid)
                        .copied()
                        .unwrap_or_else(cframe_identity);
                    return Some(Ok(self.new_cframe(ev, cframe_mul(&a, &b))));
                }
            }
            if let Some((vx, vy, vz)) = as_v3(r) {
                match op {
                    BinOp::Mul => {
                        let (x, y, z) = cframe_mul_vec3(&a, (vx, vy, vz));
                        return Some(Ok(Val::Roblox(RobloxConst::Vector3(x, y, z))));
                    }
                    BinOp::Add => {
                        let mut m = a;
                        m[0] = ((m[0] as f32) + (vx as f32)) as f64;
                        m[1] = ((m[1] as f32) + (vy as f32)) as f64;
                        m[2] = ((m[2] as f32) + (vz as f32)) as f64;
                        return Some(Ok(self.new_cframe(ev, m)));
                    }
                    BinOp::Sub => {
                        let mut m = a;
                        m[0] = ((m[0] as f32) - (vx as f32)) as f64;
                        m[1] = ((m[1] as f32) - (vy as f32)) as f64;
                        m[2] = ((m[2] as f32) - (vz as f32)) as f64;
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
                    let slice = &s[start - 1..(*end).min(s.len())];
                    let rem = std::str::from_utf8(slice).unwrap_or("");
                    let mut it = rem.chars().peekable();
                    if let Some(first) = it.next() {
                        let mut total_bytes = first.len_utf8();
                        // Handle CRLF as single grapheme cluster
                        if first == '\r' && it.peek() == Some(&'\n') {
                            it.next();
                            total_bytes += 1;
                        } else {
                            // Extend across Unicode combining marks / variation selectors / ZWJ sequences
                            while let Some(&next_ch) = it.peek() {
                                let cp = next_ch as u32;
                                let is_extend = (0x0300..=0x036F).contains(&cp)
                                    || (0x1AB0..=0x1AFF).contains(&cp)
                                    || (0x1DC0..=0x1DFF).contains(&cp)
                                    || (0x20D0..=0x20FF).contains(&cp)
                                    || (0xFE00..=0xFE0F).contains(&cp)
                                    || (0xFE20..=0xFE2F).contains(&cp)
                                    || (0xE0100..=0xE01EF).contains(&cp);
                                if is_extend {
                                    it.next();
                                    total_bytes += next_ch.len_utf8();
                                } else if cp == 0x200D {
                                    it.next();
                                    total_bytes += next_ch.len_utf8();
                                    if let Some(after_zwj) = it.next() {
                                        total_bytes += after_zwj.len_utf8();
                                    }
                                } else {
                                    break;
                                }
                            }
                        }
                        let g_end = start + total_bytes - 1;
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
            HostFnKind::Newcclosure => {
                let Some(orig) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: missing argument #1 to 'newcclosure'".into(),
                    ));
                };
                if !matches!(
                    orig,
                    Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _)
                ) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'newcclosure' (function expected)".into(),
                    ));
                }
                let cid = ev.next_id();
                self.cloned_fns.insert(cid, orig);
                let wrapper = self.alloc_host_fn(ev, "", HostFnKind::CClosureWrap(cid));
                Ok(vec![wrapper])
            }
            HostFnKind::Base64Encode => {
                let raw = arg_str(&args, 0, "base64encode")?;
                Ok(vec![Val::str_from(b64_encode(&raw))])
            }
            HostFnKind::Base64Decode => {
                let raw = arg_str(&args, 0, "base64decode")?;
                let dec = b64_decode(&raw).map_err(|e| {
                    EvalError::Runtime(format!("base64decode error: {}", e))
                })?;
                Ok(vec![Val::str_from(dec)])
            }
            HostFnKind::IsFunctionHooked => {
                let hooked = match args.first() {
                    Some(Val::Closure(c)) => self.hooked_fn_ids.contains(&c.id),
                    Some(Val::HostFn(hid, _)) => self.hooked_fn_ids.contains(hid),
                    _ => false,
                };
                Ok(vec![Val::Bool(hooked)])
            }
            HostFnKind::HookFunction => {
                if let Some(target) = args.first() {
                    match target {
                        Val::Closure(c) => {
                            self.hooked_fn_ids.insert(c.id);
                        }
                        Val::HostFn(hid, _) => {
                            self.hooked_fn_ids.insert(*hid);
                        }
                        _ => {}
                    }
                    Ok(vec![target.clone()])
                } else {
                    Ok(vec![Val::Nil])
                }
            }
            HostFnKind::GetConnections => Ok(vec![ev.new_table_val()]),
            HostFnKind::GetHui => Ok(vec![self.get_or_create_service(ev, "CoreGui")]),
            HostFnKind::FsOp(op) => {
                let norm = |b: &[u8]| -> String {
                    String::from_utf8_lossy(b)
                        .replace('\\', "/")
                        .trim_start_matches("./")
                        .trim_start_matches('/')
                        .to_string()
                };
                match op {
                    "writefile" => {
                        let p = norm(&arg_str(&args, 0, "writefile")?);
                        let data = arg_str(&args, 1, "writefile")?;
                        self.virtual_fs.insert(p, data);
                        Ok(Vec::new())
                    }
                    "appendfile" => {
                        let p = norm(&arg_str(&args, 0, "appendfile")?);
                        let data = arg_str(&args, 1, "appendfile")?;
                        self.virtual_fs.entry(p).or_default().extend_from_slice(&data);
                        Ok(Vec::new())
                    }
                    "readfile" => {
                        let p = norm(&arg_str(&args, 0, "readfile")?);
                        match self.virtual_fs.get(&p) {
                            Some(d) => Ok(vec![Val::str_from(d.clone())]),
                            None => Err(EvalError::Runtime(format!(
                                "file '{}' does not exist",
                                p
                            ))),
                        }
                    }
                    "isfile" => {
                        let p = norm(&arg_str(&args, 0, "isfile")?);
                        Ok(vec![Val::Bool(self.virtual_fs.contains_key(&p))])
                    }
                    "isfolder" => {
                        let p = norm(&arg_str(&args, 0, "isfolder")?);
                        Ok(vec![Val::Bool(self.virtual_dirs.contains(&p))])
                    }
                    "makefolder" => {
                        let p = norm(&arg_str(&args, 0, "makefolder")?);
                        self.virtual_dirs.insert(p);
                        Ok(Vec::new())
                    }
                    "delfile" => {
                        let p = norm(&arg_str(&args, 0, "delfile")?);
                        self.virtual_fs.remove(&p);
                        Ok(Vec::new())
                    }
                    "delfolder" => {
                        let p = norm(&arg_str(&args, 0, "delfolder")?);
                        self.virtual_dirs.remove(&p);
                        Ok(Vec::new())
                    }
                    "listfiles" => {
                        let p = args
                            .first()
                            .and_then(|v| match v {
                                Val::Str(b) => Some(norm(b)),
                                _ => None,
                            })
                            .unwrap_or_default();
                        let tid = ev.next_id();
                        let mut tbl = LuaTable::new(tid);
                        let prefix = if p.is_empty() {
                            String::new()
                        } else {
                            format!("{}/", p.trim_end_matches('/'))
                        };
                        let mut idx = 1i64;
                        for k in self.virtual_fs.keys() {
                            if prefix.is_empty() || k.starts_with(&prefix) {
                                tbl.raw_set_int(idx, Val::str_from(k.as_bytes().to_vec()));
                                idx += 1;
                            }
                        }
                        Ok(vec![Val::Table(Rc::new(RefCell::new(tbl)))])
                    }
                    _ => Ok(Vec::new()),
                }
            }
            HostFnKind::ExecStub(op) => match op {
                "cloneref" => Ok(vec![args.into_iter().next().unwrap_or(Val::Nil)]),
                "compareinstances" => {
                    let eq = match (args.first(), args.get(1)) {
                        (Some(Val::Userdata(a, "Instance", _)), Some(Val::Userdata(b, "Instance", _))) => a == b,
                        _ => false,
                    };
                    Ok(vec![Val::Bool(eq)])
                }
                "checkcaller" | "isrbxactive" | "iswindowactive" => Ok(vec![Val::Bool(true)]),
                "getthreadidentity" | "getidentity" => Ok(vec![Val::Num(8.0)]),
                "getnilinstances" | "getinstances" | "getloadedmodules"
                | "getrunningscripts" | "getgc" => Ok(vec![ev.new_table_val()]),
                "getcallingscript" => Ok(vec![Val::Nil]),
                "gethiddenproperty" => Ok(vec![Val::Nil, Val::Bool(true)]),
                "sethiddenproperty" => Ok(vec![Val::Bool(true)]),
                _ => Ok(Vec::new()),
            },
            HostFnKind::OverlapParamsNew => {
                let id = ev.next_id();
                Ok(vec![Val::Userdata(
                    id,
                    "OverlapParams",
                    Rc::new(RefCell::new(LuaTable::new(id))),
                )])
            }
            HostFnKind::DateTimeCtor(m) => {
                let ms = match m {
                    "fromUnixTimestamp" => {
                        let s = args.first().and_then(|v| v.as_num()).unwrap_or(0.0);
                        (s * 1000.0) as i64
                    }
                    "fromUnixTimestampMillis" => {
                        args.first().and_then(|v| v.as_num()).unwrap_or(0.0) as i64
                    }
                    _ => self.now_unix_ms(),
                };
                let id = ev.next_id();
                self.datetimes_ms.insert(id, ms);
                Ok(vec![Val::Userdata(
                    id,
                    "DateTime",
                    Rc::new(RefCell::new(LuaTable::new(id))),
                )])
            }
            HostFnKind::DateTimeMethod(m) => {
                let ms = match args.first() {
                    Some(Val::Userdata(did, "DateTime", _)) => {
                        self.datetimes_ms.get(did).copied().unwrap_or(0)
                    }
                    _ => self.now_unix_ms(),
                };
                let (yr, mo, dy, hr, mn, sc, ml) = unix_ms_to_utc_parts(ms);
                match m {
                    "ToIsoDate" => {
                        let s = format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", yr, mo, dy, hr, mn, sc);
                        Ok(vec![Val::str_from(s.into_bytes())])
                    }
                    _ => {
                        let tid = ev.next_id();
                        let mut tbl = LuaTable::new(tid);
                        for (k, v) in [
                            ("Year", yr as f64),
                            ("Month", mo as f64),
                            ("Day", dy as f64),
                            ("Hour", hr as f64),
                            ("Minute", mn as f64),
                            ("Second", sc as f64),
                            ("Millisecond", ml as f64),
                        ] {
                            let _ = tbl.raw_set(Val::str_from(k.as_bytes().to_vec()), Val::Num(v));
                        }
                        Ok(vec![Val::Table(Rc::new(RefCell::new(tbl)))])
                    }
                }
            }
            HostFnKind::SettingsFn => {
                if let Some(v) = &self.settings_val {
                    return Ok(vec![v.clone()]);
                }
                let id = ev.next_id();
                let tbl = Rc::new(RefCell::new(LuaTable::new(id)));
                let _ = tbl.borrow_mut().raw_set(
                    Val::str_from(b"Name".to_vec()),
                    Val::str_from(b"GlobalSettings".to_vec()),
                );
                let _ = tbl.borrow_mut().raw_set(
                    Val::str_from(b"ClassName".to_vec()),
                    Val::str_from(b"GlobalSettings".to_vec()),
                );
                self.instances.insert(
                    id,
                    MockInstance {
                        class_name: "GlobalSettings".into(),
                        name: "GlobalSettings".into(),
                        parent: None,
                        size: (0.0, 0.0, 0.0, 0.0),
                        position: (0.0, 0.0, 0.0, 0.0),
                        size3: (0.0, 0.0, 0.0),
                        cframe: cframe_identity(),
                        control_points: Vec::new(),
                        children: Vec::new(),
                        tags: Vec::new(),
                        attributes: Vec::new(),
                        destroyed: false,
                    },
                );
                let val = Val::Userdata(id, "Instance", tbl);
                self.instance_vals.insert(id, val.clone());
                self.settings_val = Some(val.clone());
                Ok(vec![val])
            }
            HostFnKind::UserSettingsFn => {
                if let Some(v) = &self.user_settings_val {
                    return Ok(vec![v.clone()]);
                }
                let id = ev.next_id();
                let tbl = Rc::new(RefCell::new(LuaTable::new(id)));
                let _ = tbl.borrow_mut().raw_set(
                    Val::str_from(b"Name".to_vec()),
                    Val::str_from(b"UserSettings".to_vec()),
                );
                let _ = tbl.borrow_mut().raw_set(
                    Val::str_from(b"ClassName".to_vec()),
                    Val::str_from(b"UserSettings".to_vec()),
                );
                self.instances.insert(
                    id,
                    MockInstance {
                        class_name: "UserSettings".into(),
                        name: "UserSettings".into(),
                        parent: None,
                        size: (0.0, 0.0, 0.0, 0.0),
                        position: (0.0, 0.0, 0.0, 0.0),
                        size3: (0.0, 0.0, 0.0),
                        cframe: cframe_identity(),
                        control_points: Vec::new(),
                        children: Vec::new(),
                        tags: Vec::new(),
                        attributes: Vec::new(),
                        destroyed: false,
                    },
                );
                let val = Val::Userdata(id, "Instance", tbl);
                self.instance_vals.insert(id, val.clone());
                self.user_settings_val = Some(val.clone());
                Ok(vec![val])
            }
            HostFnKind::SharedTableFn(m) => {
                match m {
                    "new" => {
                        let id = ev.next_id();
                        let mut st = LuaTable::new(id);
                        if let Some(Val::Table(src)) = args.first() {
                            let sb = src.borrow();
                            for (i, v) in sb.array.iter().enumerate() {
                                if !matches!(v, Val::Nil) {
                                    st.raw_set_int((i + 1) as i64, v.clone());
                                }
                            }
                            for (_, k, v) in &sb.entries {
                                if !matches!(v, Val::Nil) {
                                    let _ = st.raw_set(k.clone(), v.clone());
                                }
                            }
                        }
                        self.shared_table_frozen.insert(id, false);
                        Ok(vec![Val::Userdata(id, "SharedTable", Rc::new(RefCell::new(st)))])
                    }
                    "increment" => {
                        let Some(Val::Userdata(_, "SharedTable", st)) = args.first() else {
                            return Err(EvalError::Runtime(
                                "invalid argument #1 to 'SharedTable.increment' (SharedTable expected)".into(),
                            ));
                        };
                        let key = args.get(1).cloned().unwrap_or(Val::Nil);
                        let delta = arg_num(&args, 2, "SharedTable.increment")?;
                        let old = match st.borrow().raw_get(&key) {
                            Val::Num(n) => n,
                            Val::Nil => 0.0,
                            _ => {
                                return Err(EvalError::Runtime(
                                    "SharedTable.increment: existing value is not a number".into(),
                                ))
                            }
                        };
                        let _ = st.borrow_mut().raw_set(key, Val::Num(old + delta));
                        Ok(vec![Val::Num(old)])
                    }
                    "clone" | "cloneAndFreeze" => {
                        let Some(Val::Userdata(_, "SharedTable", st)) = args.first() else {
                            return Err(EvalError::Runtime(
                                "invalid argument #1 to 'SharedTable.clone' (SharedTable expected)".into(),
                            ));
                        };
                        let nid = ev.next_id();
                        let mut cloned = LuaTable::new(nid);
                        {
                            let sb = st.borrow();
                            for (i, v) in sb.array.iter().enumerate() {
                                if !matches!(v, Val::Nil) {
                                    cloned.raw_set_int((i + 1) as i64, v.clone());
                                }
                            }
                            for (_, k, v) in &sb.entries {
                                if !matches!(v, Val::Nil) {
                                    let _ = cloned.raw_set(k.clone(), v.clone());
                                }
                            }
                        }
                        self.shared_table_frozen.insert(nid, m == "cloneAndFreeze");
                        Ok(vec![Val::Userdata(
                            nid,
                            "SharedTable",
                            Rc::new(RefCell::new(cloned)),
                        )])
                    }
                    "size" => {
                        let Some(Val::Userdata(_, "SharedTable", st)) = args.first() else {
                            return Err(EvalError::Runtime(
                                "invalid argument #1 to 'SharedTable.size' (SharedTable expected)".into(),
                            ));
                        };
                        let sb = st.borrow();
                        let n_arr = sb.array.iter().filter(|v| !matches!(v, Val::Nil)).count();
                        let n_hash = sb.entries.iter().filter(|(_, _, v)| !matches!(v, Val::Nil)).count();
                        Ok(vec![Val::Num((n_arr + n_hash) as f64)])
                    }
                    "clear" => {
                        if let Some(Val::Userdata(_, "SharedTable", st)) = args.first() {
                            let mut sb = st.borrow_mut();
                            sb.array.clear();
                            sb.entries.clear();
                        }
                        Ok(Vec::new())
                    }
                    "isFrozen" => {
                        let frozen = match args.first() {
                            Some(Val::Userdata(sid, "SharedTable", _)) => {
                                self.shared_table_frozen.get(sid).copied().unwrap_or(false)
                            }
                            _ => false,
                        };
                        Ok(vec![Val::Bool(frozen)])
                    }
                    _ => Err(EvalError::Runtime("unrouted host fn".into())),
                }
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
                    self.readonly_tables.insert(mt_id);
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
            HostFnKind::Setreadonly => {
                if let Some(Val::Table(t)) = args.first() {
                    let ro = args.get(1).map(|v| v.is_truthy()).unwrap_or(false);
                    let tid = t.borrow().id;
                    if ro {
                        self.readonly_tables.insert(tid);
                    } else {
                        self.readonly_tables.remove(&tid);
                    }
                }
                Ok(vec![])
            }
            HostFnKind::Isreadonly => {
                let ro = match args.first() {
                    Some(Val::Table(t)) => self.readonly_tables.contains(&t.borrow().id),
                    _ => false,
                };
                Ok(vec![Val::Bool(ro)])
            }
            HostFnKind::IdentifyExecutor => Ok(vec![
                Val::str_from(b"Wave".to_vec()),
                Val::str_from(b"1.0".to_vec()),
            ]),
            HostFnKind::Islclosure => {
                let target = match args.first() {
                    Some(Val::HostFn(hid, _)) => match self.host_fns.get(hid) {
                        Some(HostFnKind::ClonedFn(cid)) => self.cloned_fns.get(cid),
                        Some(HostFnKind::CClosureWrap(_)) => return Ok(vec![Val::Bool(false)]),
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
                        Some(HostFnKind::CClosureWrap(_)) => return Ok(vec![Val::Bool(true)]),
                        _ => args.first(),
                    },
                    other => other,
                };
                let is_c = matches!(target, Some(Val::Builtin(_) | Val::HostFn(_, _)));
                Ok(vec![Val::Bool(is_c)])
            }
            HostFnKind::ClonedFn(_) | HostFnKind::CClosureWrap(_) | HostFnKind::DebugGetinfo => {
                Err(EvalError::Runtime("unrouted host fn".into()))
            }
            HostFnKind::HttpRequest => {
                let mut method = "GET".to_string();
                let mut url = "<unknown>".to_string();
                let mut headers: Vec<(String, String)> = Vec::new();
                let mut body: Option<Vec<u8>> = None;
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
                    if let Val::Str(b) = tb.raw_get_str(b"Body") {
                        body = Some(b.to_vec());
                    } else if let Val::Str(b) = tb.raw_get_str(b"body") {
                        body = Some(b.to_vec());
                    }
                    let hdr_val = {
                        let v = tb.raw_get_str(b"Headers");
                        if matches!(v, Val::Nil) {
                            tb.raw_get_str(b"headers")
                        } else {
                            v
                        }
                    };
                    if let Val::Table(ht) = hdr_val {
                        let hb = ht.borrow();
                        for (_, k, v) in &hb.entries {
                            if let (Val::Str(ks), Val::Str(vs)) = (k, v) {
                                let kstr = String::from_utf8_lossy(ks)
                                    .replace(['\r', '\n'], "");
                                let vstr = String::from_utf8_lossy(vs)
                                    .replace(['\r', '\n'], "");
                                if !kstr.is_empty() {
                                    headers.push((kstr, vstr));
                                }
                            }
                        }
                    }
                }
                let dbg_http = std::env::var("LURAPH_DBG_HTTP").is_ok();
                if dbg_http {
                    eprintln!(
                        "[DBG HTTP] method={} url={} headers={:?} body={}",
                        method,
                        url,
                        headers,
                        body.as_deref()
                            .map(|b| String::from_utf8_lossy(b).into_owned())
                            .unwrap_or_else(|| "<none>".into())
                    );
                }
                // Stub external POST/GET requests (user script backends, telemetry, etc.) so
                // anti-tamper/feature code keeps executing and registers remaining closures.
                if url.starts_with("http") && !url.starts_with("https://api.jnkie.com/api/v1/") {
                    let r_id = ev.next_id();
                    let mut rtbl = LuaTable::new(r_id);
                    let _ = rtbl.raw_set(Val::str_from(b"Success".to_vec()), Val::Bool(true));
                    let _ = rtbl.raw_set(Val::str_from(b"StatusCode".to_vec()), Val::Num(200.0));
                    let _ = rtbl.raw_set(
                        Val::str_from(b"StatusMessage".to_vec()),
                        Val::str_from(b"OK".to_vec()),
                    );
                    let h_id = ev.next_id();
                    let htbl = Rc::new(RefCell::new(LuaTable::new(h_id)));
                    let _ = rtbl.raw_set(Val::str_from(b"Headers".to_vec()), Val::Table(htbl));
                    let _ = rtbl.raw_set(
                        Val::str_from(b"Body".to_vec()),
                        Val::str_from(b"{}".to_vec()),
                    );
                    return Ok(vec![Val::Table(Rc::new(RefCell::new(rtbl)))]);
                }
                if is_precheck_http_allowed()
                    && self.http_req_count < 6
                    && url.starts_with("https://api.jnkie.com/api/v1/")
                {
                    self.http_req_count += 1;
                    match execute_precheck_http(&method, &url, &headers, body.as_deref()) {
                        Ok((status, resp_hdrs, resp_body)) => {
                            if dbg_http {
                                let preview = String::from_utf8_lossy(
                                    &resp_body[..resp_body.len().min(200)],
                                );
                                eprintln!(
                                    "[DBG HTTP] status={} body_len={} body={}",
                                    status,
                                    resp_body.len(),
                                    preview
                                );
                            }
                            if let Some((_, dv)) = resp_hdrs.iter().find(|(k, _)| k == "date") {
                                if let Some(server_secs) = parse_http_date_unix_secs(dv) {
                                    let local_ms = std::time::SystemTime::now()
                                        .duration_since(std::time::UNIX_EPOCH)
                                        .map(|d| d.as_millis() as i64)
                                        .unwrap_or(0);
                                    self.server_time_offset_ms = server_secs * 1000 - local_ms;
                                    if dbg_http {
                                        eprintln!(
                                            "[DBG HTTP] server_date={} server_secs={} offset_ms={}",
                                            dv, server_secs, self.server_time_offset_ms
                                        );
                                    }
                                }
                            }
                            if (200..300).contains(&status) || url.contains("/whitelist/verify") {
                                if (200..300).contains(&status) {
                                    self.precheck_succeeded = true;
                                    if let Some(rest) = url.strip_prefix("https://api.jnkie.com/api/v1/luascripts/precheck/v2/") {
                                        if let Some(sid) = rest.split('/').next() {
                                            if !sid.is_empty() {
                                                self.precheck_v2_script_id = Some(sid.to_string());
                                                let k = body
                                                    .as_deref()
                                                    .map(|b| String::from_utf8_lossy(b).into_owned())
                                                    .or_else(resolve_script_key);
                                                self.precheck_v2_key = k;
                                            }
                                        }
                                    }
                                    if std::env::var("LURAPH_DBG_HTTP").is_ok() {
                                        eprintln!("[DBG HTTP] precheck_succeeded set true (env ptr {:p})", self);
                                    }
                                }
                                let r_id = ev.next_id();
                                let mut rtbl = LuaTable::new(r_id);
                                let _ = rtbl.raw_set(
                                    Val::str_from(b"Success".to_vec()),
                                    Val::Bool((200..300).contains(&status)),
                                );
                                let _ = rtbl.raw_set(
                                    Val::str_from(b"StatusCode".to_vec()),
                                    Val::Num(status as f64),
                                );
                                let _ = rtbl.raw_set(
                                    Val::str_from(b"StatusMessage".to_vec()),
                                    Val::str_from(
                                        if (200..300).contains(&status) {
                                            b"OK".to_vec()
                                        } else {
                                            format!("HTTP {}", status).into_bytes()
                                        },
                                    ),
                                );
                                let h_id = ev.next_id();
                                let mut htbl = LuaTable::new(h_id);
                                for (hk, hv) in resp_hdrs {
                                    let _ = htbl.raw_set(
                                        Val::str_from(hk.into_bytes()),
                                        Val::str_from(hv.into_bytes()),
                                    );
                                }
                                let _ = rtbl.raw_set(
                                    Val::str_from(b"Headers".to_vec()),
                                    Val::Table(Rc::new(RefCell::new(htbl))),
                                );
                                let _ = rtbl.raw_set(
                                    Val::str_from(b"Body".to_vec()),
                                    Val::str_from(resp_body),
                                );
                                return Ok(vec![Val::Table(Rc::new(RefCell::new(rtbl)))]);
                            }
                            let snippet = String::from_utf8_lossy(
                                &resp_body[..resp_body.len().min(120)],
                            )
                            .replace(['\r', '\n'], " ");
                            return Err(EvalError::Runtime(format!(
                                "remote HTTP request blocked ({} {} -> HTTP {}: {})",
                                method, url, status, snippet
                            )));
                        }
                        Err(err_msg) => {
                            if dbg_http {
                                eprintln!("[DBG HTTP] curl error: {}", err_msg);
                            }
                            return Err(EvalError::Runtime(format!(
                                "remote HTTP request blocked ({} {} -> {})",
                                method, url, err_msg
                            )));
                        }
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
                        size3: (4.0, 1.2, 2.0),
                        cframe: cframe_identity(),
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
                if let Some(cloned) = self.clone_instance_subtree(ev, *id) {
                    return Ok(vec![cloned]);
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::ModelGetExtentsSize => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetExtentsSize".into(),
                    ));
                };
                let (_, sz) = self.model_bounding_box(*id);
                Ok(vec![Val::Roblox(RobloxConst::Vector3(sz.0, sz.1, sz.2))])
            }
            HostFnKind::ModelGetBoundingBox => {
                let Some(Val::Userdata(id, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetBoundingBox".into(),
                    ));
                };
                let (cf, sz) = self.model_bounding_box(*id);
                let cf_val = self.new_cframe(ev, cf);
                Ok(vec![cf_val, Val::Roblox(RobloxConst::Vector3(sz.0, sz.1, sz.2))])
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
            HostFnKind::FloatCurveKeyNew => {
                let time = (arg_num(&args, 0, "FloatCurveKey.new")? as f32) as f64;
                let value = (arg_num(&args, 1, "FloatCurveKey.new")? as f32) as f64;
                let interpolation = match args.get(2) {
                    None | Some(Val::Nil) => 1, // Linear
                    Some(Val::Userdata(eid, "EnumItem", _)) => {
                        self.enum_items.get(eid).map(|(_, _, v)| *v).unwrap_or(1)
                    }
                    Some(Val::Num(n)) => *n as i64,
                    _ => 1,
                };
                let id = ev.next_id();
                self.float_curve_keys.insert(
                    id,
                    FloatCurveKeyData {
                        time,
                        value,
                        interpolation,
                        left_tangent: None,
                        right_tangent: None,
                    },
                );
                Ok(vec![Val::Userdata(
                    id,
                    "FloatCurveKey",
                    Rc::new(RefCell::new(LuaTable::new(id))),
                )])
            }
            HostFnKind::FloatCurveInsertKey => {
                let Some(Val::Userdata(fid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function InsertKey".into(),
                    ));
                };
                let Some(Val::Userdata(kid, "FloatCurveKey", _)) = args.get(1) else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'InsertKey' (FloatCurveKey expected)".into(),
                    ));
                };
                let Some(&key) = self.float_curve_keys.get(kid) else {
                    return Ok(vec![Val::Nil]);
                };
                let keys = self.float_curves.entry(*fid).or_default();
                let (inserted, idx) = if let Some(pos) = keys.iter().position(|k| (k.time - key.time).abs() <= 1e-6) {
                    keys[pos] = key;
                    (false, pos + 1)
                } else {
                    let pos = keys
                        .iter()
                        .position(|k| k.time > key.time)
                        .unwrap_or(keys.len());
                    keys.insert(pos, key);
                    (true, pos + 1)
                };
                let tid = ev.next_id();
                let mut tbl = LuaTable::new(tid);
                let _ = tbl.raw_set(Val::Num(1.0), Val::Bool(inserted));
                let _ = tbl.raw_set(Val::Num(2.0), Val::Num(idx as f64));
                Ok(vec![Val::Table(Rc::new(RefCell::new(tbl)))])
            }
            HostFnKind::FloatCurveSetKeys => {
                let Some(Val::Userdata(fid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function SetKeys".into(),
                    ));
                };
                let tbl = arg_table(&args, 1, "SetKeys")?;
                let mut keys = Vec::new();
                {
                    let tb = tbl.borrow();
                    let len = tb.raw_len();
                    for i in 1..=len {
                        if let Val::Userdata(kid, "FloatCurveKey", _) = tb.raw_get_int(i as i64) {
                            if let Some(&k) = self.float_curve_keys.get(&kid) {
                                keys.push(k);
                            }
                        }
                    }
                }
                keys.sort_by(|a, b| a.time.total_cmp(&b.time));
                let n = keys.len();
                self.float_curves.insert(*fid, keys);
                Ok(vec![Val::Num(n as f64)])
            }
            HostFnKind::FloatCurveGetKeys => {
                let Some(Val::Userdata(fid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetKeys".into(),
                    ));
                };
                let keys = self.float_curves.get(fid).cloned().unwrap_or_default();
                let tid = ev.next_id();
                let mut tbl = LuaTable::new(tid);
                for (i, k) in keys.into_iter().enumerate() {
                    let kid = ev.next_id();
                    self.float_curve_keys.insert(kid, k);
                    let _ = tbl.raw_set(
                        Val::Num((i + 1) as f64),
                        Val::Userdata(kid, "FloatCurveKey", Rc::new(RefCell::new(LuaTable::new(kid)))),
                    );
                }
                Ok(vec![Val::Table(Rc::new(RefCell::new(tbl)))])
            }
            HostFnKind::FloatCurveGetKeyAtIndex => {
                let Some(Val::Userdata(fid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetKeyAtIndex".into(),
                    ));
                };
                let idx = arg_num(&args, 1, "GetKeyAtIndex")? as isize;
                if idx >= 1 {
                    if let Some(&k) = self.float_curves.get(fid).and_then(|v| v.get((idx - 1) as usize)) {
                        let kid = ev.next_id();
                        self.float_curve_keys.insert(kid, k);
                        return Ok(vec![Val::Userdata(
                            kid,
                            "FloatCurveKey",
                            Rc::new(RefCell::new(LuaTable::new(kid))),
                        )]);
                    }
                }
                Ok(vec![Val::Nil])
            }
            HostFnKind::FloatCurveRemoveKeyAtIndex => {
                let Some(Val::Userdata(fid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function RemoveKeyAtIndex".into(),
                    ));
                };
                let idx = arg_num(&args, 1, "RemoveKeyAtIndex")? as isize;
                let count = args.get(2).and_then(|v| v.as_num()).unwrap_or(1.0).max(0.0) as usize;
                let mut removed = 0usize;
                if idx >= 1 {
                    if let Some(keys) = self.float_curves.get_mut(fid) {
                        let start = (idx - 1) as usize;
                        if start < keys.len() {
                            let end = (start + count).min(keys.len());
                            removed = end - start;
                            keys.drain(start..end);
                        }
                    }
                }
                Ok(vec![Val::Num(removed as f64)])
            }
            HostFnKind::FloatCurveGetValueAtTime => {
                let Some(Val::Userdata(fid, "Instance", _)) = args.first() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function GetValueAtTime".into(),
                    ));
                };
                let t = arg_num(&args, 1, "GetValueAtTime")? as f32;
                let Some(keys) = self.float_curves.get(fid) else {
                    return Ok(vec![Val::Nil]);
                };
                if keys.is_empty() {
                    return Ok(vec![Val::Nil]);
                }
                if t <= keys[0].time as f32 {
                    return Ok(vec![Val::Num(keys[0].value)]);
                }
                let last_idx = keys.len() - 1;
                if t >= keys[last_idx].time as f32 {
                    return Ok(vec![Val::Num(keys[last_idx].value)]);
                }
                let seg = keys
                    .windows(2)
                    .position(|w| t >= w[0].time as f32 && t <= w[1].time as f32)
                    .unwrap_or(0);
                let k0 = keys[seg];
                let k1 = keys[seg + 1];
                let t0 = k0.time as f32;
                let t1 = k1.time as f32;
                let y0 = k0.value as f32;
                let y1 = k1.value as f32;
                let dt = t1 - t0;
                if dt <= 0.0 {
                    return Ok(vec![Val::Num(k0.value)]);
                }
                let out = match k0.interpolation {
                    0 => y0, // Constant
                    2 => {
                        // Cubic Hermite
                        let u = (t - t0) / dt;
                        let u2 = u * u;
                        let u3 = u2 * u;
                        let m0 = k0.right_tangent.map(|v| v as f32).unwrap_or_else(|| {
                            if seg > 0 {
                                let kp = keys[seg - 1];
                                let d = t1 - kp.time as f32;
                                if d > 0.0 { (y1 - kp.value as f32) / d } else { (y1 - y0) / dt }
                            } else {
                                (y1 - y0) / dt
                            }
                        });
                        let m1 = k1.left_tangent.map(|v| v as f32).unwrap_or_else(|| {
                            if seg + 2 < keys.len() {
                                let kn = keys[seg + 2];
                                let d = kn.time as f32 - t0;
                                if d > 0.0 { (kn.value as f32 - y0) / d } else { (y1 - y0) / dt }
                            } else {
                                (y1 - y0) / dt
                            }
                        });
                        (2.0 * u3 - 3.0 * u2 + 1.0) * y0
                            + (u3 - 2.0 * u2 + u) * dt * m0
                            + (-2.0 * u3 + 3.0 * u2) * y1
                            + (u3 - u2) * dt * m1
                    }
                    _ => {
                        // Linear
                        let u = (t - t0) / dt;
                        y0 + (y1 - y0) * u
                    }
                };
                Ok(vec![Val::Num(out as f64)])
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
            HostFnKind::UDim2Method("fromOffset") => {
                let x = args.first().and_then(|v| v.as_num()).unwrap_or(0.0);
                let y = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0);
                Ok(vec![Val::Roblox(RobloxConst::UDim2(0.0, x, 0.0, y))])
            }
            HostFnKind::UDim2Method("fromScale") => {
                let x = args.first().and_then(|v| v.as_num()).unwrap_or(0.0);
                let y = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0);
                Ok(vec![Val::Roblox(RobloxConst::UDim2(x, 0.0, y, 0.0))])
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
            HostFnKind::CFrameCtor(cname) => {
                let as_v3 = |v: Option<&Val>| -> Option<(f64, f64, f64)> {
                    match v {
                        Some(Val::Roblox(RobloxConst::Vector3(x, y, z)))
                        | Some(Val::Roblox(RobloxConst::Vector(x, y, z))) => Some((*x, *y, *z)),
                        _ => None,
                    }
                };
                let mat = match cname {
                    "Angles" | "fromEulerAnglesXYZ" => {
                        let rx = args.first().and_then(|v| v.as_num()).unwrap_or(0.0);
                        let ry = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0);
                        let rz = args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0);
                        cframe_from_euler_xyz(rx, ry, rz)
                    }
                    "fromOrientation" | "fromEulerAnglesYXZ" => {
                        let rx = args.first().and_then(|v| v.as_num()).unwrap_or(0.0);
                        let ry = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0);
                        let rz = args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0);
                        cframe_from_euler_yxz(rx, ry, rz)
                    }
                    "fromEulerAngles" => {
                        let rx = args.first().and_then(|v| v.as_num()).unwrap_or(0.0);
                        let ry = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0);
                        let rz = args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0);
                        let order = match args.get(3) {
                            Some(Val::Userdata(eid, "EnumItem", _)) => {
                                self.enum_items.get(eid).map(|t| t.2).unwrap_or(0)
                            }
                            Some(Val::Num(n)) => *n as i64,
                            _ => 0,
                        };
                        cframe_from_euler_order(rx, ry, rz, order)
                    }
                    "fromAxisAngle" => {
                        let axis = as_v3(args.first()).unwrap_or((1.0, 0.0, 0.0));
                        let angle = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0);
                        cframe_from_axis_angle(axis, angle)
                    }
                    "fromRotationBetweenVectors" => {
                        let a = as_v3(args.first()).unwrap_or((1.0, 0.0, 0.0));
                        let b = as_v3(args.get(1)).unwrap_or((1.0, 0.0, 0.0));
                        cframe_from_rotation_between_vectors(a, b)
                    }
                    "fromMatrix" => {
                        let pos = as_v3(args.first()).unwrap_or((0.0, 0.0, 0.0));
                        let vx = as_v3(args.get(1)).unwrap_or((1.0, 0.0, 0.0));
                        let vy = as_v3(args.get(2)).unwrap_or((0.0, 1.0, 0.0));
                        let vz = as_v3(args.get(3)).unwrap_or_else(|| {
                            let c = v3_cross(vx, vy);
                            v3_unit(c, (0.0, 0.0, 1.0))
                        });
                        cframe_round_f32([
                            pos.0, pos.1, pos.2,
                            vx.0, vy.0, vz.0,
                            vx.1, vy.1, vz.1,
                            vx.2, vy.2, vz.2,
                        ])
                    }
                    "lookAt" => {
                        let at = as_v3(args.first()).unwrap_or((0.0, 0.0, 0.0));
                        let target = as_v3(args.get(1)).unwrap_or((0.0, 0.0, -1.0));
                        let up = as_v3(args.get(2)).unwrap_or((0.0, 1.0, 0.0));
                        cframe_look_at(at, target, up)
                    }
                    "lookAlong" => {
                        let at = as_v3(args.first()).unwrap_or((0.0, 0.0, 0.0));
                        let dir = as_v3(args.get(1)).unwrap_or((0.0, 0.0, -1.0));
                        let up = as_v3(args.get(2)).unwrap_or((0.0, 1.0, 0.0));
                        cframe_look_at(at, (at.0 + dir.0, at.1 + dir.1, at.2 + dir.2), up)
                    }
                    _ => {
                        // CFrame.new(...)
                        if let Some(pos) = as_v3(args.first()) {
                            if let Some(target) = as_v3(args.get(1)) {
                                cframe_look_at(pos, target, (0.0, 1.0, 0.0))
                            } else {
                                cframe_round_f32([
                                    pos.0, pos.1, pos.2, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                                    1.0,
                                ])
                            }
                        } else if args.len() >= 12 {
                            let mut m = cframe_identity();
                            for i in 0..12 {
                                m[i] = args[i].as_num().unwrap_or(m[i]);
                            }
                            cframe_round_f32(m)
                        } else if args.len() >= 7 {
                            let tx = args[0].as_num().unwrap_or(0.0);
                            let ty = args[1].as_num().unwrap_or(0.0);
                            let tz = args[2].as_num().unwrap_or(0.0);
                            let qx = args[3].as_num().unwrap_or(0.0);
                            let qy = args[4].as_num().unwrap_or(0.0);
                            let qz = args[5].as_num().unwrap_or(0.0);
                            let qw = args[6].as_num().unwrap_or(1.0);
                            cframe_from_quat(tx, ty, tz, qx, qy, qz, qw)
                        } else if args.len() >= 3 {
                            let tx = args[0].as_num().unwrap_or(0.0);
                            let ty = args[1].as_num().unwrap_or(0.0);
                            let tz = args[2].as_num().unwrap_or(0.0);
                            cframe_round_f32([
                                tx, ty, tz, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
                            ])
                        } else {
                            cframe_identity()
                        }
                    }
                };
                Ok(vec![self.new_cframe(ev, mat)])
            }
            HostFnKind::CFrameMethod(m) => {
                let mat = match args.first() {
                    Some(Val::Userdata(id, "CFrame", _)) => self
                        .cframes
                        .get(id)
                        .copied()
                        .unwrap_or_else(cframe_identity),
                    _ => cframe_identity(),
                };
                let arg_cf = |idx: usize| -> [f64; 12] {
                    match args.get(idx) {
                        Some(Val::Userdata(id, "CFrame", _)) => self
                            .cframes
                            .get(id)
                            .copied()
                            .unwrap_or_else(cframe_identity),
                        _ => cframe_identity(),
                    }
                };
                let arg_v3 = |idx: usize| -> (f64, f64, f64) {
                    match args.get(idx) {
                        Some(Val::Roblox(RobloxConst::Vector3(x, y, z)))
                        | Some(Val::Roblox(RobloxConst::Vector(x, y, z))) => (*x, *y, *z),
                        _ => (0.0, 0.0, 0.0),
                    }
                };
                match m {
                    "Inverse" => Ok(vec![self.new_cframe(ev, cframe_inverse(&mat))]),
                    "Orthonormalize" => Ok(vec![self.new_cframe(ev, cframe_orthonormalize(&mat))]),
                    "Lerp" => {
                        let goal = arg_cf(1);
                        let alpha = args.get(2).and_then(|v| v.as_num()).unwrap_or(0.0);
                        Ok(vec![self.new_cframe(ev, cframe_lerp(&mat, &goal, alpha))])
                    }
                    "ToWorldSpace" => {
                        let other = arg_cf(1);
                        Ok(vec![self.new_cframe(ev, cframe_mul(&mat, &other))])
                    }
                    "ToObjectSpace" => {
                        let other = arg_cf(1);
                        let inv = cframe_inverse(&mat);
                        Ok(vec![self.new_cframe(ev, cframe_mul(&inv, &other))])
                    }
                    "PointToWorldSpace" => {
                        let p = cframe_mul_vec3(&mat, arg_v3(1));
                        Ok(vec![Val::Roblox(RobloxConst::Vector3(p.0, p.1, p.2))])
                    }
                    "PointToObjectSpace" => {
                        let inv = cframe_inverse(&mat);
                        let p = cframe_mul_vec3(&inv, arg_v3(1));
                        Ok(vec![Val::Roblox(RobloxConst::Vector3(p.0, p.1, p.2))])
                    }
                    "VectorToWorldSpace" => {
                        let v = cframe_vec_to_world(&mat, arg_v3(1));
                        Ok(vec![Val::Roblox(RobloxConst::Vector3(v.0, v.1, v.2))])
                    }
                    "VectorToObjectSpace" => {
                        let inv = cframe_inverse(&mat);
                        let v = cframe_vec_to_world(&inv, arg_v3(1));
                        Ok(vec![Val::Roblox(RobloxConst::Vector3(v.0, v.1, v.2))])
                    }
                    "ToEulerAnglesXYZ" => {
                        let (rx, ry, rz) = cframe_to_euler_xyz(&mat);
                        Ok(vec![Val::Num(rx), Val::Num(ry), Val::Num(rz)])
                    }
                    "ToEulerAnglesYXZ" | "ToOrientation" => {
                        let (rx, ry, rz) = cframe_to_euler_yxz(&mat);
                        Ok(vec![Val::Num(rx), Val::Num(ry), Val::Num(rz)])
                    }
                    "ToEulerAngles" => {
                        let order = match args.get(1) {
                            Some(Val::Userdata(eid, "EnumItem", _)) => {
                                self.enum_items.get(eid).map(|t| t.2).unwrap_or(0)
                            }
                            _ => 0,
                        };
                        let (rx, ry, rz) = if order == 3 {
                            cframe_to_euler_yxz(&mat)
                        } else {
                            cframe_to_euler_xyz(&mat)
                        };
                        Ok(vec![Val::Num(rx), Val::Num(ry), Val::Num(rz)])
                    }
                    "GetComponents" => Ok(mat.iter().map(|&v| Val::Num(v)).collect()),
                    "ToAxisAngle" => {
                        let (axis, angle) = cframe_to_axis_angle(&mat);
                        Ok(vec![
                            Val::Roblox(RobloxConst::Vector3(axis.0, axis.1, axis.2)),
                            Val::Num(angle),
                        ])
                    }
                    "FuzzyEq" => {
                        let other = arg_cf(1);
                        let eps = args.get(2).and_then(|v| v.as_num()).unwrap_or(1e-5);
                        let ok = mat.iter().zip(other.iter()).all(|(a, b)| (a - b).abs() <= eps);
                        Ok(vec![Val::Bool(ok)])
                    }
                    "AngleBetween" => {
                        let other = arg_cf(1);
                        let rel = cframe_mul(&cframe_inverse(&mat), &other);
                        let (_, angle) = cframe_to_axis_angle(&rel);
                        Ok(vec![Val::Num(angle)])
                    }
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
                        let u = pcg32_next_double(&mut self.math_rng);
                        if args.is_empty() {
                            u
                        } else if args.len() == 1 {
                            let hi = a0.floor();
                            if hi < 1.0 {
                                1.0
                            } else {
                                (u * hi).floor() + 1.0
                            }
                        } else {
                            let lo = a0.floor();
                            let hi = a1.floor();
                            if hi <= lo {
                                lo
                            } else {
                                lo + (u * (hi - lo + 1.0)).floor()
                            }
                        }
                    }
                    "randomseed" => {
                        self.math_rng = pcg32_seed((a0 as i64) as u64);
                        0.0
                    }
                    "noise" => 0.0,
                    _ => 0.0,
                };
                Ok(vec![Val::Num(r)])
            }
            HostFnKind::StdStub(m) => match m {
                "Color3.fromHex" => {
                    let s = args
                        .first()
                        .and_then(|v| match v {
                            Val::Str(b) => Some(String::from_utf8_lossy(b).into_owned()),
                            _ => None,
                        })
                        .unwrap_or_default();
                    let h = s.trim().trim_start_matches('#');
                    let (r, g, b) = if h.len() == 6 {
                        let rv = u8::from_str_radix(&h[0..2], 16).unwrap_or(0) as f64 / 255.0;
                        let gv = u8::from_str_radix(&h[2..4], 16).unwrap_or(0) as f64 / 255.0;
                        let bv = u8::from_str_radix(&h[4..6], 16).unwrap_or(0) as f64 / 255.0;
                        (rv, gv, bv)
                    } else if h.len() == 3 {
                        let d = |c: &str| u8::from_str_radix(c, 16).unwrap_or(0) as f64 / 15.0;
                        (d(&h[0..1]), d(&h[1..2]), d(&h[2..3]))
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    Ok(vec![Val::Roblox(RobloxConst::Color3(r, g, b))])
                }
                "ColorSequence"
                | "ColorSequenceKeypoint"
                | "NumberSequence"
                | "NumberSequenceKeypoint"
                | "NumberRange" => {
                    let id = ev.next_id();
                    Ok(vec![Val::Userdata(
                        id,
                        m,
                        Rc::new(RefCell::new(LuaTable::new(id))),
                    )])
                }
                "freeze" => {
                    if let Some(Val::Table(t)) = args.first() {
                        self.readonly_tables.insert(t.borrow().id);
                    }
                    Ok(vec![args.into_iter().next().unwrap_or(Val::Nil)])
                }
                "isfrozen" => {
                    let ro = match args.first() {
                        Some(Val::Table(t)) => self.readonly_tables.contains(&t.borrow().id),
                        _ => false,
                    };
                    Ok(vec![Val::Bool(ro)])
                }
                "setmemorycategory" => {
                    let new_cat = args
                        .first()
                        .and_then(|v| match v {
                            Val::Str(b) => Some(String::from_utf8_lossy(b).into_owned()),
                            _ => None,
                        })
                        .unwrap_or_default();
                    let prev = std::mem::replace(&mut self.memory_category, new_cat);
                    Ok(vec![Val::str_from(prev.into_bytes())])
                }
                "resetmemorycategory" => {
                    self.memory_category.clear();
                    Ok(Vec::new())
                }
                "getmemorycategory" => {
                    Ok(vec![Val::str_from(self.memory_category.as_bytes().to_vec())])
                }
                "clock" => {
                    let secs = 100.0 + self.clock_start.elapsed().as_secs_f64();
                    Ok(vec![Val::Num(secs)])
                }
                "time" => {
                    let secs = (self.now_unix_ms() / 1000) as f64;
                    Ok(vec![Val::Num(secs)])
                }
                "difftime" => {
                    let t2 = args.first().and_then(|v| v.as_num()).unwrap_or(0.0);
                    let t1 = args.get(1).and_then(|v| v.as_num()).unwrap_or(0.0);
                    Ok(vec![Val::Num(t2 - t1)])
                }
                "version" => Ok(vec![Val::str_from(b"0.660.0.6600660".to_vec())]),
                "gcinfo" => Ok(vec![Val::Num(1024.0)]),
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
                match m {
                    "JSONDecode" => {
                        let raw = arg_str(&args, 1, "JSONDecode")?;
                        let v = json_decode_val(ev, &raw).map_err(|e| {
                            EvalError::Runtime(format!("Can't parse JSON: {}", e))
                        })?;
                        Ok(vec![v])
                    }
                    "JSONEncode" => {
                        let v = args.get(1).cloned().unwrap_or(Val::Nil);
                        let mut out = String::new();
                        json_encode_val(&v, &mut out, 0).map_err(EvalError::Runtime)?;
                        Ok(vec![Val::str_from(out.into_bytes())])
                    }
                    "GenerateGUID" => {
                        let wrap = !matches!(args.get(1), Some(Val::Bool(false)));
                        let id = ev.next_id();
                        let guid = format!(
                            "{:08x}-4{:03x}-4{:03x}-8{:03x}-{:012x}",
                            (id.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A) as u32,
                            (id & 0xFFF) as u16,
                            ((id >> 12) & 0xFFF) as u16,
                            ((id >> 24) & 0xFFF) as u16,
                            id.wrapping_mul(0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF
                        );
                        let s = if wrap { format!("{{{}}}", guid) } else { guid };
                        Ok(vec![Val::str_from(s.into_bytes())])
                    }
                    "GetSecret" => Err(EvalError::Runtime(
                        "Can't find secret with given key".into(),
                    )),
                    "GetUserAgent" => Ok(vec![Val::str_from(b"Roblox/WinInet".to_vec())]),
                    "GetClientId" => Ok(vec![Val::str_from(
                        b"7F2A1B3C-4D5E-4F60-8A1B-2C3D4E5F6071".to_vec(),
                    )]),
                    "IsLoaded" => Ok(vec![Val::Bool(true)]),
                    "GetSessionId" | "GetPlaySessionId" => Ok(vec![Val::str_from(
                        b"1A2B3C4D-5E6F-4708-9A0B-1C2D3E4F5061".to_vec(),
                    )]),
                    "GetTotalMemoryUsageMb" | "GetMemoryUsageMbForTag" => {
                        Ok(vec![Val::Num(256.0)])
                    }
                    "GetScreenResolution" => {
                        Ok(vec![Val::Roblox(RobloxConst::Vector2(1920.0, 1080.0))])
                    }
                    "GetGuiInset" => Ok(vec![
                        Val::Roblox(RobloxConst::Vector2(0.0, 58.0)),
                        Val::Roblox(RobloxConst::Vector2(0.0, 0.0)),
                    ]),
                    "GetPlatform" => Ok(vec![self.get_or_create_enum_item(ev, "Platform", "Windows", 0)]),
                    "GetLastInputType" => {
                        Ok(vec![self.get_or_create_enum_item(ev, "UserInputType", "Keyboard", 8)])
                    }
                    "GetMouseLocation" => {
                        Ok(vec![Val::Roblox(RobloxConst::Vector2(960.0, 540.0))])
                    }
                    "GetMouse" => {
                        let mid = ev.next_id();
                        let mtbl = Rc::new(RefCell::new(LuaTable::new(mid)));
                        let _ = mtbl.borrow_mut().raw_set(Val::str_from(b"Name".to_vec()), Val::str_from(b"Mouse".to_vec()));
                        let _ = mtbl.borrow_mut().raw_set(Val::str_from(b"ClassName".to_vec()), Val::str_from(b"Mouse".to_vec()));
                        let _ = mtbl.borrow_mut().raw_set(Val::str_from(b"X".to_vec()), Val::Num(960.0));
                        let _ = mtbl.borrow_mut().raw_set(Val::str_from(b"Y".to_vec()), Val::Num(540.0));
                        self.instances.insert(
                            mid,
                            MockInstance {
                                class_name: "Mouse".into(),
                                name: "Mouse".into(),
                                parent: None,
                                size: (0.0, 0.0, 0.0, 0.0),
                                position: (0.0, 0.0, 0.0, 0.0),
                                size3: (0.0, 0.0, 0.0),
                                cframe: cframe_identity(),
                                control_points: Vec::new(),
                                children: Vec::new(),
                                tags: Vec::new(),
                                attributes: Vec::new(),
                                destroyed: false,
                            },
                        );
                        let mval = Val::Userdata(mid, "Instance", mtbl);
                        self.instance_vals.insert(mid, mval.clone());
                        Ok(vec![mval])
                    }
                    "GetValue" => {
                        let id = match args.first() {
                            Some(Val::Userdata(id, "Instance", _)) => *id,
                            _ => 0,
                        };
                        Ok(vec![Val::Num(16.0 + ((id % 97) as f64) * 0.25)])
                    }
                    "GetValueString" => {
                        let id = match args.first() {
                            Some(Val::Userdata(id, "Instance", _)) => *id,
                            _ => 0,
                        };
                        let v = 16.0 + ((id % 97) as f64) * 0.25;
                        Ok(vec![Val::str_from(format!("{:.2}", v).into_bytes())])
                    }
                    "SetTeleportSetting" => {
                        let kb = arg_str(&args, 1, "SetTeleportSetting")?;
                        let k = String::from_utf8_lossy(&kb).into_owned();
                        let v = args.get(2).cloned().unwrap_or(Val::Nil);
                        if matches!(v, Val::Nil) {
                            self.teleport_settings.remove(&k);
                        } else {
                            self.teleport_settings.insert(k, v);
                        }
                        Ok(Vec::new())
                    }
                    "GetTeleportSetting" => {
                        let kb = arg_str(&args, 1, "GetTeleportSetting")?;
                        let k = String::from_utf8_lossy(&kb);
                        let v = self
                            .teleport_settings
                            .get(k.as_ref())
                            .cloned()
                            .unwrap_or(Val::Nil);
                        Ok(vec![v])
                    }
                    "SetTeleportData" => {
                        if let Some(Val::Userdata(id, "Instance", _)) = args.first() {
                            let v = args.get(1).cloned().unwrap_or(Val::Nil);
                            if matches!(v, Val::Nil) {
                                self.teleport_data.remove(id);
                            } else {
                                self.teleport_data.insert(*id, v);
                            }
                        }
                        Ok(Vec::new())
                    }
                    "GetTeleportData" => {
                        let v = match args.first() {
                            Some(Val::Userdata(id, "Instance", _)) => {
                                self.teleport_data.get(id).cloned().unwrap_or(Val::Nil)
                            }
                            _ => Val::Nil,
                        };
                        Ok(vec![v])
                    }
                    "SetTutorialState" => {
                        if let Ok(kb) = arg_str(&args, 1, "SetTutorialState") {
                            let val = args.get(2).map(|v| v.is_truthy()).unwrap_or(false);
                            self.tutorial_states
                                .insert(String::from_utf8_lossy(&kb).into_owned(), val);
                        }
                        Ok(Vec::new())
                    }
                    "GetTutorialState" => {
                        let val = match arg_str(&args, 1, "GetTutorialState") {
                            Ok(kb) => self
                                .tutorial_states
                                .get(String::from_utf8_lossy(&kb).as_ref())
                                .copied()
                                .unwrap_or(false),
                            Err(_) => false,
                        };
                        Ok(vec![Val::Bool(val)])
                    }
                    "SetOnboardingCompleted" => Ok(Vec::new()),
                    "GetOnboardingCompleted" => Ok(vec![Val::Bool(true)]),
                    "SetItem" => {
                        let kb = arg_str(&args, 1, "SetItem")?;
                        let vb = arg_str(&args, 2, "SetItem")?;
                        self.mem_storage.insert(
                            String::from_utf8_lossy(&kb).into_owned(),
                            String::from_utf8_lossy(&vb).into_owned(),
                        );
                        Ok(Vec::new())
                    }
                    "GetItem" => {
                        let kb = arg_str(&args, 1, "GetItem")?;
                        let k = String::from_utf8_lossy(&kb);
                        let v = self
                            .mem_storage
                            .get(k.as_ref())
                            .cloned()
                            .unwrap_or_default();
                        Ok(vec![Val::str_from(v.into_bytes())])
                    }
                    "HasItem" => {
                        let kb = arg_str(&args, 1, "HasItem")?;
                        let k = String::from_utf8_lossy(&kb);
                        Ok(vec![Val::Bool(self.mem_storage.contains_key(k.as_ref()))])
                    }
                    "RemoveItem" => {
                        let kb = arg_str(&args, 1, "RemoveItem")?;
                        let k = String::from_utf8_lossy(&kb);
                        self.mem_storage.remove(k.as_ref());
                        Ok(Vec::new())
                    }
                    "IsVibrationSupported" | "IsMotorSupported" => Ok(vec![Val::Bool(false)]),
                    "GetMotor" => Ok(vec![Val::Num(0.0)]),
                    "SetMotor" => Ok(Vec::new()),
                    "HttpGet" => {
                        let url = args
                            .get(1)
                            .and_then(|v| match v {
                                Val::Str(b) => Some(String::from_utf8_lossy(b).into_owned()),
                                _ => None,
                            })
                            .unwrap_or_else(|| "<unknown>".into());
                        if std::env::var("LURAPH_DBG_HTTP").is_ok() {
                            eprintln!("[DBG HTTP] game:HttpGet url={}", url);
                        }
                        // External UI/dependency bundles are not part of the user source we lift.
                        // Return a tiny permissive stub chunk so loadstring(dev:HttpGet(url))()
                        // yields an indexable/callable object and the user script keeps running to
                        // register its remaining closures.
                        let stub = r#"local function mk()
 local t = {}
 local function call(...) return mk() end
 return setmetatable(t, {
  __index = function(self, k) return call end,
  __call = function(self, ...) return mk() end,
  __tostring = function() return "" end,
  __len = function() return 0 end,
  __concat = function(a, b) return mk() end,
 })
end
return mk()"#;
                        Ok(vec![Val::str_from(stub.as_bytes().to_vec())])
                    }
                    _ => {
                        let cls = match args.first() {
                            Some(Val::Userdata(id, "Instance", _)) => self
                                .instances
                                .get(id)
                                .map(|i| i.class_name.clone())
                                .unwrap_or_default(),
                            _ => String::new(),
                        };
                        if let Some(rty) = crate::roblox_api::lookup_method_return_type(&cls, m, None) {
                            match rty.as_str() {
                                "int" | "int64" | "float" | "double" => return Ok(vec![Val::Num(0.0)]),
                                "bool" => return Ok(vec![Val::Bool(false)]),
                                "string" => return Ok(vec![Val::str_from(Vec::new())]),
                                "Vector2" => return Ok(vec![Val::Roblox(RobloxConst::Vector2(0.0, 0.0))]),
                                "Vector3" => return Ok(vec![Val::Roblox(RobloxConst::Vector3(0.0, 0.0, 0.0))]),
                                "CFrame" => return Ok(vec![self.new_cframe(ev, cframe_identity())]),
                                "UDim2" => return Ok(vec![Val::Roblox(RobloxConst::UDim2(0.0, 0.0, 0.0, 0.0))]),
                                "UDim" => return Ok(vec![Val::Roblox(RobloxConst::UDim(0.0, 0.0))]),
                                "Color3" => return Ok(vec![Val::Roblox(RobloxConst::Color3(0.0, 0.0, 0.0))]),
                                "Rect" => return Ok(vec![Val::Roblox(RobloxConst::Rect(0.0, 0.0, 0.0, 0.0))]),
                                "Array" | "Objects" | "Dictionary" | "Instances" | "Map"
                                | "Array?" | "Dictionary?" => {
                                    return Ok(vec![ev.new_table_val()])
                                }
                                _ => {}
                            }
                        }
                        Ok(Vec::new())
                    }
                }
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
            | HostFnKind::TaskWait
            | HostFnKind::BindableInvoke => Err(EvalError::Runtime("unrouted host fn".into())),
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

fn cframe_identity() -> [f64; 12] {
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
}

#[inline]
fn cframe_round_f32(m: [f64; 12]) -> [f64; 12] {
    let mut out = [0.0f64; 12];
    for i in 0..12 {
        out[i] = (m[i] as f32) as f64;
    }
    out
}

#[inline]
fn v3_cross(a: (f64, f64, f64), b: (f64, f64, f64)) -> (f64, f64, f64) {
    (
        a.1 * b.2 - a.2 * b.1,
        a.2 * b.0 - a.0 * b.2,
        a.0 * b.1 - a.1 * b.0,
    )
}

#[inline]
fn v3_dot(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    a.0 * b.0 + a.1 * b.1 + a.2 * b.2
}

#[inline]
fn v3_unit(v: (f64, f64, f64), fallback: (f64, f64, f64)) -> (f64, f64, f64) {
    let len = (v.0 * v.0 + v.1 * v.1 + v.2 * v.2).sqrt();
    if len > 1e-12 {
        (v.0 / len, v.1 / len, v.2 / len)
    } else {
        fallback
    }
}

fn cframe_mul(a: &[f64; 12], b: &[f64; 12]) -> [f64; 12] {
    let mut m = [0.0f64; 12];
    m[0] = ((a[3] as f32) * (b[0] as f32) + (a[4] as f32) * (b[1] as f32) + (a[5] as f32) * (b[2] as f32) + (a[0] as f32)) as f64;
    m[1] = ((a[6] as f32) * (b[0] as f32) + (a[7] as f32) * (b[1] as f32) + (a[8] as f32) * (b[2] as f32) + (a[1] as f32)) as f64;
    m[2] = ((a[9] as f32) * (b[0] as f32) + (a[10] as f32) * (b[1] as f32) + (a[11] as f32) * (b[2] as f32) + (a[2] as f32)) as f64;
    for row in 0..3 {
        for col in 0..3 {
            let v = (a[3 + row * 3] as f32) * (b[3 + col] as f32)
                + (a[3 + row * 3 + 1] as f32) * (b[6 + col] as f32)
                + (a[3 + row * 3 + 2] as f32) * (b[9 + col] as f32);
            m[3 + row * 3 + col] = v as f64;
        }
    }
    m
}

fn cframe_mul_vec3(a: &[f64; 12], v: (f64, f64, f64)) -> (f64, f64, f64) {
    let (vx, vy, vz) = (v.0 as f32, v.1 as f32, v.2 as f32);
    let x = (a[3] as f32) * vx + (a[4] as f32) * vy + (a[5] as f32) * vz + (a[0] as f32);
    let y = (a[6] as f32) * vx + (a[7] as f32) * vy + (a[8] as f32) * vz + (a[1] as f32);
    let z = (a[9] as f32) * vx + (a[10] as f32) * vy + (a[11] as f32) * vz + (a[2] as f32);
    (x as f64, y as f64, z as f64)
}

fn cframe_vec_to_world(a: &[f64; 12], v: (f64, f64, f64)) -> (f64, f64, f64) {
    let (vx, vy, vz) = (v.0 as f32, v.1 as f32, v.2 as f32);
    let x = (a[3] as f32) * vx + (a[4] as f32) * vy + (a[5] as f32) * vz;
    let y = (a[6] as f32) * vx + (a[7] as f32) * vy + (a[8] as f32) * vz;
    let z = (a[9] as f32) * vx + (a[10] as f32) * vy + (a[11] as f32) * vz;
    (x as f64, y as f64, z as f64)
}

fn cframe_inverse(a: &[f64; 12]) -> [f64; 12] {
    let (tx, ty, tz) = (a[0] as f32, a[1] as f32, a[2] as f32);
    let (r00, r01, r02) = (a[3] as f32, a[4] as f32, a[5] as f32);
    let (r10, r11, r12) = (a[6] as f32, a[7] as f32, a[8] as f32);
    let (r20, r21, r22) = (a[9] as f32, a[10] as f32, a[11] as f32);
    let ix = -(r00 * tx + r10 * ty + r20 * tz);
    let iy = -(r01 * tx + r11 * ty + r21 * tz);
    let iz = -(r02 * tx + r12 * ty + r22 * tz);
    [
        ix as f64, iy as f64, iz as f64,
        r00 as f64, r10 as f64, r20 as f64,
        r01 as f64, r11 as f64, r21 as f64,
        r02 as f64, r12 as f64, r22 as f64,
    ]
}

fn cframe_rot_x(a: f64) -> [f64; 12] {
    let (s, c) = (a as f32).sin_cos();
    let (s, c) = (s as f64, c as f64);
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c]
}

fn cframe_rot_y(a: f64) -> [f64; 12] {
    let (s, c) = (a as f32).sin_cos();
    let (s, c) = (s as f64, c as f64);
    [0.0, 0.0, 0.0, c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]
}

fn cframe_rot_z(a: f64) -> [f64; 12] {
    let (s, c) = (a as f32).sin_cos();
    let (s, c) = (s as f64, c as f64);
    [0.0, 0.0, 0.0, c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]
}

fn cframe_from_euler_xyz(rx: f64, ry: f64, rz: f64) -> [f64; 12] {
    let (sx, cx) = (rx as f32).sin_cos();
    let (sy, cy) = (ry as f32).sin_cos();
    let (sz, cz) = (rz as f32).sin_cos();
    [
        0.0, 0.0, 0.0,
        (cy * cz) as f64,
        (-cy * sz) as f64,
        sy as f64,
        (sx * sy * cz + cx * sz) as f64,
        (-sx * sy * sz + cx * cz) as f64,
        (-sx * cy) as f64,
        (-cx * sy * cz + sx * sz) as f64,
        (cx * sy * sz + sx * cz) as f64,
        (cx * cy) as f64,
    ]
}

fn cframe_from_euler_yxz(rx: f64, ry: f64, rz: f64) -> [f64; 12] {
    let (sx, cx) = (rx as f32).sin_cos();
    let (sy, cy) = (ry as f32).sin_cos();
    let (sz, cz) = (rz as f32).sin_cos();
    [
        0.0, 0.0, 0.0,
        (cy * cz + sy * sx * sz) as f64,
        (-cy * sz + sy * sx * cz) as f64,
        (sy * cx) as f64,
        (cx * sz) as f64,
        (cx * cz) as f64,
        (-sx) as f64,
        (-sy * cz + cy * sx * sz) as f64,
        (sy * sz + cy * sx * cz) as f64,
        (cy * cx) as f64,
    ]
}

fn cframe_from_euler_order(rx: f64, ry: f64, rz: f64, order: i64) -> [f64; 12] {
    match order {
        0 => cframe_from_euler_xyz(rx, ry, rz),
        1 => {
            let a = cframe_rot_x(rx);
            let b = cframe_rot_z(rz);
            let c = cframe_rot_y(ry);
            cframe_mul(&cframe_mul(&a, &b), &c)
        }
        2 => {
            let a = cframe_rot_y(ry);
            let b = cframe_rot_z(rz);
            let c = cframe_rot_x(rx);
            cframe_mul(&cframe_mul(&a, &b), &c)
        }
        3 => cframe_from_euler_yxz(rx, ry, rz),
        4 => {
            let a = cframe_rot_z(rz);
            let b = cframe_rot_x(rx);
            let c = cframe_rot_y(ry);
            cframe_mul(&cframe_mul(&a, &b), &c)
        }
        5 => {
            let a = cframe_rot_z(rz);
            let b = cframe_rot_y(ry);
            let c = cframe_rot_x(rx);
            cframe_mul(&cframe_mul(&a, &b), &c)
        }
        _ => cframe_from_euler_xyz(rx, ry, rz),
    }
}

fn cframe_to_euler_xyz(m: &[f64; 12]) -> (f64, f64, f64) {
    let r02 = m[5];
    if r02 < 1.0 - 1e-6 {
        if r02 > -1.0 + 1e-6 {
            let ry = r02.asin();
            let rx = (-m[8]).atan2(m[11]);
            let rz = (-m[4]).atan2(m[3]);
            (rx, ry, rz)
        } else {
            let ry = -std::f64::consts::FRAC_PI_2;
            let rx = -m[6].atan2(m[7]);
            (rx, ry, 0.0)
        }
    } else {
        let ry = std::f64::consts::FRAC_PI_2;
        let rx = m[6].atan2(m[7]);
        (rx, ry, 0.0)
    }
}

fn cframe_to_euler_yxz(m: &[f64; 12]) -> (f64, f64, f64) {
    let r12 = m[8];
    if r12 < 1.0 - 1e-6 {
        if r12 > -1.0 + 1e-6 {
            let rx = (-r12).asin();
            let ry = m[5].atan2(m[11]);
            let rz = m[6].atan2(m[7]);
            (rx, ry, rz)
        } else {
            let rx = std::f64::consts::FRAC_PI_2;
            let ry = m[4].atan2(m[3]);
            (rx, ry, 0.0)
        }
    } else {
        let rx = -std::f64::consts::FRAC_PI_2;
        let ry = (-m[4]).atan2(m[3]);
        (rx, ry, 0.0)
    }
}

fn cframe_from_axis_angle(axis: (f64, f64, f64), angle: f64) -> [f64; 12] {
    let (ux, uy, uz) = v3_unit(axis, (1.0, 0.0, 0.0));
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    cframe_round_f32([
        0.0, 0.0, 0.0,
        t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy,
        t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux,
        t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c,
    ])
}

fn cframe_from_rotation_between_vectors(a: (f64, f64, f64), b: (f64, f64, f64)) -> [f64; 12] {
    let ua = v3_unit(a, (1.0, 0.0, 0.0));
    let ub = v3_unit(b, (1.0, 0.0, 0.0));
    let dot = v3_dot(ua, ub).clamp(-1.0, 1.0);
    if dot > 1.0 - 1e-6 {
        return cframe_identity();
    }
    if dot < -1.0 + 1e-6 {
        let ortho = if ua.0.abs() < 0.9 {
            v3_cross(ua, (1.0, 0.0, 0.0))
        } else {
            v3_cross(ua, (0.0, 1.0, 0.0))
        };
        return cframe_from_axis_angle(ortho, std::f64::consts::PI);
    }
    let axis = v3_cross(ua, ub);
    cframe_from_axis_angle(axis, dot.acos())
}

fn cframe_from_quat(tx: f64, ty: f64, tz: f64, qx: f64, qy: f64, qz: f64, qw: f64) -> [f64; 12] {
    let n = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
    let (x, y, z, w) = if n > 1e-12 {
        (qx / n, qy / n, qz / n, qw / n)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    cframe_round_f32([
        tx, ty, tz,
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
        2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y),
    ])
}

fn cframe_look_at(pos: (f64, f64, f64), target: (f64, f64, f64), up: (f64, f64, f64)) -> [f64; 12] {
    let dz = (pos.0 - target.0, pos.1 - target.1, pos.2 - target.2);
    let len = (dz.0 * dz.0 + dz.1 * dz.1 + dz.2 * dz.2).sqrt();
    if len <= 1e-12 {
        return cframe_round_f32([pos.0, pos.1, pos.2, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    }
    let z = (dz.0 / len, dz.1 / len, dz.2 / len);
    let raw_x = v3_cross(up, z);
    let x = if (raw_x.0 * raw_x.0 + raw_x.1 * raw_x.1 + raw_x.2 * raw_x.2) <= 1e-10 {
        v3_unit(v3_cross((0.0, 0.0, 1.0), z), (1.0, 0.0, 0.0))
    } else {
        v3_unit(raw_x, (1.0, 0.0, 0.0))
    };
    let y = v3_cross(z, x);
    cframe_round_f32([
        pos.0, pos.1, pos.2,
        x.0, y.0, z.0,
        x.1, y.1, z.1,
        x.2, y.2, z.2,
    ])
}

fn cframe_from_axes(pos: (f64, f64, f64), axis_x: (f64, f64, f64), axis_y: (f64, f64, f64)) -> [f64; 12] {
    let x = v3_unit(axis_x, (1.0, 0.0, 0.0));
    let mut z = v3_cross(x, axis_y);
    if (z.0 * z.0 + z.1 * z.1 + z.2 * z.2) <= 1e-10 {
        let fb = if x.1.abs() < 0.9 { (0.0, 1.0, 0.0) } else { (1.0, 0.0, 0.0) };
        z = v3_cross(x, fb);
    }
    let z = v3_unit(z, (0.0, 0.0, 1.0));
    let y = v3_cross(z, x);
    cframe_round_f32([
        pos.0, pos.1, pos.2,
        x.0, y.0, z.0,
        x.1, y.1, z.1,
        x.2, y.2, z.2,
    ])
}

fn cframe_orthonormalize(m: &[f64; 12]) -> [f64; 12] {
    cframe_from_axes(
        (m[0], m[1], m[2]),
        (m[3], m[6], m[9]),
        (m[4], m[7], m[10]),
    )
}

fn cframe_to_axis_angle(m: &[f64; 12]) -> ((f64, f64, f64), f64) {
    let trace = m[3] + m[7] + m[11];
    let cos_a = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    let angle = cos_a.acos();
    if angle.abs() < 1e-6 {
        return ((1.0, 0.0, 0.0), 0.0);
    }
    let ax = (m[10] - m[8], m[5] - m[9], m[6] - m[4]);
    let axis = v3_unit(ax, (1.0, 0.0, 0.0));
    (axis, angle)
}

fn cframe_lerp(a: &[f64; 12], b: &[f64; 12], alpha: f64) -> [f64; 12] {
    let rel = cframe_mul(&cframe_inverse(a), b);
    let (axis, angle) = cframe_to_axis_angle(&rel);
    let step = cframe_from_axis_angle(axis, angle * alpha);
    let mut out = cframe_mul(a, &step);
    out[0] = ((a[0] + (b[0] - a[0]) * alpha) as f32) as f64;
    out[1] = ((a[1] + (b[1] - a[1]) * alpha) as f32) as f64;
    out[2] = ((a[2] + (b[2] - a[2]) * alpha) as f32) as f64;
    out
}

fn b64_encode(input: &[u8]) -> Vec<u8> {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::with_capacity(((input.len() + 2) / 3) * 4);
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i] as u32;
        let b1 = if i + 1 < input.len() { input[i + 1] as u32 } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize]);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize]);
        if i + 1 < input.len() {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize]);
        } else {
            out.push(b'=');
        }
        if i + 2 < input.len() {
            out.push(TABLE[(triple & 0x3F) as usize]);
        } else {
            out.push(b'=');
        }
        i += 3;
    }
    out
}

fn b64_decode(input: &[u8]) -> Result<Vec<u8>, String> {
    let val = |c: u8| -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for &c in input {
        if c == b'=' || c.is_ascii_whitespace() {
            continue;
        }
        let Some(v) = val(c) else {
            return Err(format!("invalid base64 byte 0x{:02x}", c));
        };
        buf = (buf << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Execute a bounded HTTPS request via system `curl` (pure Rust, zero external crates).
fn execute_precheck_http(
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: Option<&[u8]>,
) -> Result<(u16, Vec<(String, String)>, Vec<u8>), String> {
    let mut cmd = Command::new("curl");
    cmd.args(["-sS", "-i", "--max-time", "12", "-X", method]);
    for (k, v) in headers {
        cmd.arg("-H").arg(format!("{}: {}", k, v));
    }
    if body.is_some() {
        cmd.args(["--data-binary", "@-"]);
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.arg("--").arg(url);
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| format!("curl spawn failed: {}", e))?;
    if let Some(b) = body {
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(b)
                .map_err(|e| format!("curl stdin write failed: {}", e))?;
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("curl wait failed: {}", e))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("curl exit {:?}", output.status.code())
        } else {
            err
        });
    }
    let raw = output.stdout;
    // Strip any leading `HTTP/1.1 100 Continue\r\n\r\n` or proxy headers by advancing across
    // consecutive header blocks separated by `\r\n\r\n` (or `\n\n`).
    let mut pos = 0usize;
    let mut status_code: u16 = 0;
    let mut resp_hdrs: Vec<(String, String)> = Vec::new();
    loop {
        let rest = &raw[pos..];
        let sep = find_bytes(rest, b"\r\n\r\n")
            .map(|p| (p, 4usize))
            .or_else(|| find_bytes(rest, b"\n\n").map(|p| (p, 2usize)));
        let Some((hdr_end, sep_len)) = sep else {
            break;
        };
        let hdr_text = String::from_utf8_lossy(&rest[..hdr_end]);
        let mut lines = hdr_text.lines();
        let Some(first) = lines.next() else {
            break;
        };
        if !first.starts_with("HTTP/") {
            break;
        }
        let code = first
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        pos += hdr_end + sep_len;
        if code == 100 || code == 101 {
            continue;
        }
        // Proxy CONNECT tunnel preamble: `HTTP/1.1 200 Connection Established\r\n\r\n`
        if first.contains("Connection Established") {
            continue;
        }
        status_code = code;
        resp_hdrs.clear();
        for l in lines {
            if let Some((k, v)) = l.split_once(':') {
                resp_hdrs.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
            }
        }
        break;
    }
    if status_code == 0 {
        return Err("missing HTTP status line from curl".into());
    }
    Ok((status_code, resp_hdrs, raw[pos..].to_vec()))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Parse an RFC 7231 IMF-fixdate header (e.g. `Thu, 01 Jan 2026 08:36:00 GMT`) into Unix seconds.
fn parse_http_date_unix_secs(s: &str) -> Option<i64> {
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() < 5 {
        return None;
    }
    let day: i64 = parts[1].parse().ok()?;
    let mon: i64 = match parts[2] {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year: i64 = parts[3].parse().ok()?;
    let mut hms = parts[4].split(':');
    let hr: i64 = hms.next()?.parse().ok()?;
    let mn: i64 = hms.next()?.parse().ok()?;
    let sc: i64 = hms.next()?.parse().ok()?;
    // Howard Hinnant's days-from-civil algorithm (Unix epoch = 1970-01-01)
    let y = year - if mon <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m_adj = mon + if mon > 2 { -3 } else { 9 };
    let doy = (153 * m_adj + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Some(days * 86400 + hr * 3600 + mn * 60 + sc)
}

fn unix_ms_to_utc_parts(ms: i64) -> (i64, u32, u32, u32, u32, u32, u32) {
    let secs = ms.div_euclid(1000);
    let rem_ms = ms.rem_euclid(1000) as u32;
    let z = secs.div_euclid(86400) + 719468;
    let tod = secs.rem_euclid(86400) as u32;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32, tod / 3600, (tod % 3600) / 60, tod % 60, rem_ms)
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    fn parse_val(&mut self, ev: &mut Evaluator, depth: usize) -> Result<Val, String> {
        if depth > 64 {
            return Err("JSON nesting too deep".into());
        }
        self.skip_ws();
        let ch = *self.b.get(self.i).ok_or_else(|| "unexpected EOF".to_string())?;
        match ch {
            b'n' => {
                if self.b[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Ok(Val::Nil)
                } else {
                    Err("invalid token".into())
                }
            }
            b't' => {
                if self.b[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Ok(Val::Bool(true))
                } else {
                    Err("invalid token".into())
                }
            }
            b'f' => {
                if self.b[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Ok(Val::Bool(false))
                } else {
                    Err("invalid token".into())
                }
            }
            b'"' => Ok(Val::str_from(self.parse_str()?)),
            b'[' => {
                self.i += 1;
                let id = ev.next_id();
                let mut tbl = LuaTable::new(id);
                self.skip_ws();
                if self.b.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(Val::Table(Rc::new(RefCell::new(tbl))));
                }
                let mut idx = 1i64;
                loop {
                    let v = self.parse_val(ev, depth + 1)?;
                    tbl.raw_set_int(idx, v);
                    idx += 1;
                    self.skip_ws();
                    match self.b.get(self.i) {
                        Some(&b',') => self.i += 1,
                        Some(&b']') => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err("expected ',' or ']' in JSON array".into()),
                    }
                }
                Ok(Val::Table(Rc::new(RefCell::new(tbl))))
            }
            b'{' => {
                self.i += 1;
                let id = ev.next_id();
                let mut tbl = LuaTable::new(id);
                self.skip_ws();
                if self.b.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(Val::Table(Rc::new(RefCell::new(tbl))));
                }
                loop {
                    self.skip_ws();
                    if self.b.get(self.i) != Some(&b'"') {
                        return Err("expected string key in JSON object".into());
                    }
                    let key = self.parse_str()?;
                    self.skip_ws();
                    if self.b.get(self.i) != Some(&b':') {
                        return Err("expected ':' in JSON object".into());
                    }
                    self.i += 1;
                    let v = self.parse_val(ev, depth + 1)?;
                    let _ = tbl.raw_set(Val::str_from(key), v);
                    self.skip_ws();
                    match self.b.get(self.i) {
                        Some(&b',') => self.i += 1,
                        Some(&b'}') => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err("expected ',' or '}' in JSON object".into()),
                    }
                }
                Ok(Val::Table(Rc::new(RefCell::new(tbl))))
            }
            b'-' | b'0'..=b'9' => {
                let start = self.i;
                if self.b.get(self.i) == Some(&b'-') {
                    self.i += 1;
                }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
                if self.b.get(self.i) == Some(&b'.') {
                    self.i += 1;
                    while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                }
                if matches!(self.b.get(self.i), Some(&b'e' | &b'E')) {
                    self.i += 1;
                    if matches!(self.b.get(self.i), Some(&b'+' | &b'-')) {
                        self.i += 1;
                    }
                    while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                }
                let s = std::str::from_utf8(&self.b[start..self.i])
                    .map_err(|_| "invalid utf8 in number".to_string())?;
                let n = s.parse::<f64>().map_err(|_| format!("invalid number '{}'", s))?;
                Ok(Val::Num(n))
            }
            _ => Err(format!("unexpected byte '{}' in JSON", ch as char)),
        }
    }

    fn parse_str(&mut self) -> Result<Vec<u8>, String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err("expected '\"'".into());
        }
        self.i += 1;
        let mut out = Vec::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                let esc = *self.b.get(self.i).ok_or_else(|| "unterminated escape".to_string())?;
                self.i += 1;
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0C),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'u' => {
                        if self.i + 4 > self.b.len() {
                            return Err("truncated \\u escape".into());
                        }
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4])
                            .map_err(|_| "invalid \\u escape".to_string())?;
                        let cp = u32::from_str_radix(hex, 16)
                            .map_err(|_| "invalid \\u hex".to_string())?;
                        self.i += 4;
                        if let Some(ch) = char::from_u32(cp) {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                    other => out.push(other),
                }
            } else {
                out.push(c);
            }
        }
        Err("unterminated JSON string".into())
    }
}

fn json_decode_val(ev: &mut Evaluator, raw: &[u8]) -> Result<Val, String> {
    let mut p = JsonParser { b: raw, i: 0 };
    let v = p.parse_val(ev, 0)?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err("trailing characters after JSON value".into());
    }
    Ok(v)
}

fn json_push_str(bytes: &[u8], out: &mut String) {
    out.push('"');
    let s = String::from_utf8_lossy(bytes);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = std::fmt::Write::write_fmt(out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json_encode_val(v: &Val, out: &mut String, depth: usize) -> Result<(), String> {
    if depth > 64 {
        return Err("JSON encode nesting too deep".into());
    }
    match v {
        Val::Nil => out.push_str("null"),
        Val::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Val::Num(n) => {
            if !n.is_finite() {
                out.push_str("null");
            } else if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                let _ = std::fmt::Write::write_fmt(out, format_args!("{}", *n as i64));
            } else {
                let _ = std::fmt::Write::write_fmt(out, format_args!("{}", n));
            }
        }
        Val::Str(s) => json_push_str(s, out),
        Val::Table(t) => {
            let tb = t.borrow();
            let has_hash = tb.entries.iter().any(|(_, _, val)| !matches!(val, Val::Nil));
            let arr_len = tb
                .array
                .iter()
                .rposition(|val| !matches!(val, Val::Nil))
                .map(|i| i + 1)
                .unwrap_or(0);
            if !has_hash && arr_len > 0 {
                out.push('[');
                for (i, item) in tb.array[..arr_len].iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    json_encode_val(item, out, depth + 1)?;
                }
                out.push(']');
            } else if !has_hash {
                out.push_str("[]");
            } else {
                out.push('{');
                let mut first = true;
                for (i, item) in tb.array.iter().enumerate() {
                    if matches!(item, Val::Nil) {
                        continue;
                    }
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    let k = (i + 1).to_string();
                    json_push_str(k.as_bytes(), out);
                    out.push(':');
                    json_encode_val(item, out, depth + 1)?;
                }
                for (_, k, item) in &tb.entries {
                    if matches!(item, Val::Nil) {
                        continue;
                    }
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    match k {
                        Val::Str(ks) => json_push_str(ks, out),
                        Val::Num(kn) => {
                            let s = if kn.fract() == 0.0 {
                                format!("{}", *kn as i64)
                            } else {
                                format!("{}", kn)
                            };
                            json_push_str(s.as_bytes(), out);
                        }
                        other => json_push_str(format!("{:?}", other).as_bytes(), out),
                    }
                    out.push(':');
                    json_encode_val(item, out, depth + 1)?;
                }
                out.push('}');
            }
        }
        _ => out.push_str("null"),
    }
    Ok(())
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

    #[test]
    fn parse_http_date_and_utc_parts_roundtrip() {
        let secs = parse_http_date_unix_secs("Thu, 01 Jan 1970 00:00:00 GMT").expect("epoch");
        assert_eq!(secs, 0);
        assert_eq!(unix_ms_to_utc_parts(0), (1970, 1, 1, 0, 0, 0, 0));

        let secs2 = parse_http_date_unix_secs("Fri, 01 Jan 2027 09:38:06 GMT").expect("2027 date");
        assert_eq!(secs2, 1798796286);
        assert_eq!(
            unix_ms_to_utc_parts(secs2 * 1000 + 456),
            (2027, 1, 1, 9, 38, 6, 456)
        );
        assert!(parse_http_date_unix_secs("invalid").is_none());
        assert!(parse_http_date_unix_secs("Mon, 01 Bad 2027 00:00:00 GMT").is_none());
    }

    #[test]
    fn base64_encode_decode_roundtrip() {
        for sample in [b"".as_slice(), b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar"] {
            let enc = b64_encode(sample);
            let dec = b64_decode(&enc).expect("b64 decode");
            assert_eq!(dec, sample);
        }
        assert_eq!(b64_encode(b"foobar"), b"Zm9vYmFy");
        assert!(b64_decode(b"Zm9!").is_err());
    }

    #[test]
    fn json_encode_decode_roundtrip() {
        let mut ev = Evaluator::new(1000);
        let raw = br#"{"ok":true,"n":42,"arr":[1,"two",null],"nested":{"k":"v"}}"#;
        let decoded = json_decode_val(&mut ev, raw).expect("json decode");
        let Val::Table(ref t) = decoded else {
            panic!("expected table");
        };
        assert!(matches!(t.borrow().raw_get_str(b"ok"), Val::Bool(true)));
        assert!(matches!(t.borrow().raw_get_str(b"n"), Val::Num(n) if n == 42.0));
        let mut encoded = String::new();
        json_encode_val(&decoded, &mut encoded, 0).expect("json encode");
        let redecoded = json_decode_val(&mut ev, encoded.as_bytes()).expect("json redecode");
        let Val::Table(ref t2) = redecoded else {
            panic!("expected table");
        };
        assert!(matches!(t2.borrow().raw_get_str(b"n"), Val::Num(n) if n == 42.0));
        assert!(matches!(t2.borrow().raw_get_str(b"ok"), Val::Bool(true)));
        let Val::Table(ref arr) = t2.borrow().raw_get_str(b"arr") else {
            panic!("expected arr table");
        };
        assert!(matches!(arr.borrow().raw_get_int(1), Val::Num(n) if n == 1.0));
        assert!(matches!(arr.borrow().raw_get_int(2), Val::Str(ref s) if s.as_slice() == b"two"));
        assert!(json_decode_val(&mut ev, b"{bad").is_err());
    }

    #[test]
    fn cframe_attachment_world_position_and_instance_name_coercion() {
        let mut ev = Evaluator::new(1000);
        let mut env = RobloxEnv::new(&mut ev);
        let part = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceNew,
                vec![Val::str_from(b"Part".to_vec())],
            )
            .expect("Part.new")[0]
            .clone();
        let att = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceNew,
                vec![Val::str_from(b"Attachment".to_vec()), part.clone()],
            )
            .expect("Attachment.new")[0]
            .clone();
        let cf = env.new_cframe(
            &mut ev,
            [10.0, 20.0, 30.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        );
        let Val::Userdata(part_id, "Instance", ref part_tbl) = part else {
            panic!("expected part Instance");
        };
        let Val::Userdata(att_id, "Instance", ref att_tbl) = att else {
            panic!("expected attachment Instance");
        };
        env.newindex_userdata(
            part_id,
            "Instance",
            part_tbl.clone(),
            Val::str_from(b"CFrame".to_vec()),
            cf,
        )
        .expect("set part CFrame");
        env.newindex_userdata(
            att_id,
            "Instance",
            att_tbl.clone(),
            Val::str_from(b"Position".to_vec()),
            Val::Roblox(RobloxConst::Vector3(1.5, -2.5, 3.0)),
        )
        .expect("set attachment Position");
        let wp = env
            .index_userdata(
                &mut ev,
                att_id,
                "Instance",
                att_tbl.clone(),
                Val::str_from(b"WorldPosition".to_vec()),
            )
            .expect("get WorldPosition");
        match wp {
            Val::Roblox(RobloxConst::Vector3(x, y, z)) => {
                assert!((x - 11.5).abs() < 1e-5);
                assert!((y - 17.5).abs() < 1e-5);
                assert!((z - 33.0).abs() < 1e-5);
            }
            other => panic!("expected Vector3, got {:?}", other),
        }
        // Numeric write to Instance.Name coerces to Lua string (J2_055).
        env.newindex_userdata(
            part_id,
            "Instance",
            part_tbl.clone(),
            Val::str_from(b"Name".to_vec()),
            Val::Num(51914.0),
        )
        .expect("set numeric Name");
        let nm = env
            .index_userdata(
                &mut ev,
                part_id,
                "Instance",
                part_tbl.clone(),
                Val::str_from(b"Name".to_vec()),
            )
            .expect("get Name");
        assert!(matches!(nm, Val::Str(ref s) if s.as_slice() == b"51914"));
    }

    #[test]
    fn shared_table_and_newproxy_metatable() {
        use crate::deser::builtins::call_builtin;
        use crate::deser::value::BuiltinId;
        let mut ev = Evaluator::new(1000);
        let mut env = RobloxEnv::new(&mut ev);
        let st = env
            .call_pure_host_fn(&mut ev, HostFnKind::SharedTableFn("new"), vec![])
            .expect("SharedTable.new")[0]
            .clone();
        let prev = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::SharedTableFn("increment"),
                vec![st.clone(), Val::str_from(b"hits".to_vec()), Val::Num(5.0)],
            )
            .expect("SharedTable.increment")[0]
            .clone();
        assert!(matches!(prev, Val::Num(n) if n == 0.0));
        let prev2 = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::SharedTableFn("increment"),
                vec![st, Val::str_from(b"hits".to_vec()), Val::Num(3.0)],
            )
            .expect("SharedTable.increment 2")[0]
            .clone();
        assert!(matches!(prev2, Val::Num(n) if n == 5.0));

        let px = call_builtin(&mut ev, BuiltinId::Newproxy, vec![Val::Bool(true)])
            .expect("newproxy(true)")[0]
            .clone();
        assert_eq!(px.type_name(), "userdata");
        let mt = call_builtin(&mut ev, BuiltinId::Getmetatable, vec![px.clone()])
            .expect("getmetatable(proxy)")[0]
            .clone();
        let Val::Table(ref mt_tbl) = mt else {
            panic!("expected metatable table, got {:?}", mt);
        };
        let _ = mt_tbl.borrow_mut().raw_set(
            Val::str_from(b"__metatable".to_vec()),
            Val::str_from(b"locked".to_vec()),
        );
        let mt2 = call_builtin(&mut ev, BuiltinId::Getmetatable, vec![px])
            .expect("getmetatable locked")[0]
            .clone();
        assert!(matches!(mt2, Val::Str(ref s) if s.as_slice() == b"locked"));
    }

    #[test]
    fn instance_clone_remaps_internal_object_value_and_respects_archivable() {
        let mut ev = Evaluator::new(1000);
        let mut env = RobloxEnv::new(&mut ev);
        let root = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceNew,
                vec![Val::str_from(b"Folder".to_vec())],
            )
            .expect("Folder.new")[0]
            .clone();
        let target = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceNew,
                vec![Val::str_from(b"Part".to_vec()), root.clone()],
            )
            .expect("Part.new")[0]
            .clone();
        let Val::Userdata(target_id, "Instance", ref target_tbl) = target else {
            panic!("expected Part Instance");
        };
        env.newindex_userdata(
            target_id,
            "Instance",
            target_tbl.clone(),
            Val::str_from(b"Name".to_vec()),
            Val::str_from(b"9851".to_vec()),
        )
        .expect("set target Name");

        let obj_val = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceNew,
                vec![Val::str_from(b"ObjectValue".to_vec()), root.clone()],
            )
            .expect("ObjectValue.new")[0]
            .clone();
        let Val::Userdata(ov_id, "Instance", ref ov_tbl) = obj_val else {
            panic!("expected ObjectValue Instance");
        };
        env.newindex_userdata(
            ov_id,
            "Instance",
            ov_tbl.clone(),
            Val::str_from(b"Value".to_vec()),
            target.clone(),
        )
        .expect("set ObjectValue.Value");

        let hidden = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceNew,
                vec![Val::str_from(b"Folder".to_vec()), root.clone()],
            )
            .expect("hidden Folder.new")[0]
            .clone();
        let Val::Userdata(hid_id, "Instance", ref hid_tbl) = hidden else {
            panic!("expected hidden Folder");
        };
        env.newindex_userdata(
            hid_id,
            "Instance",
            hid_tbl.clone(),
            Val::str_from(b"Archivable".to_vec()),
            Val::Bool(false),
        )
        .expect("set Archivable=false");

        let cloned = env
            .call_pure_host_fn(&mut ev, HostFnKind::InstanceClone, vec![root])
            .expect("Clone")[0]
            .clone();
        let children = env
            .call_pure_host_fn(&mut ev, HostFnKind::InstanceGetChildren, vec![cloned.clone()])
            .expect("GetChildren")[0]
            .clone();
        let Val::Table(ref ch_tbl) = children else {
            panic!("expected children table");
        };
        // Non-archivable child excluded: only Part + ObjectValue remain.
        assert_eq!(ch_tbl.borrow().raw_len(), 2);

        let cloned_ov = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceFindFirstChildOfClass,
                vec![cloned, Val::str_from(b"ObjectValue".to_vec())],
            )
            .expect("FindFirstChildOfClass")[0]
            .clone();
        let Val::Userdata(cov_id, "Instance", ref cov_tbl) = cloned_ov else {
            panic!("expected cloned ObjectValue");
        };
        let remapped = env
            .index_userdata(
                &mut ev,
                cov_id,
                "Instance",
                cov_tbl.clone(),
                Val::str_from(b"Value".to_vec()),
            )
            .expect("get remapped Value");
        let Val::Userdata(remapped_id, "Instance", ref remapped_tbl) = remapped else {
            panic!("expected remapped Instance");
        };
        assert_ne!(remapped_id, target_id, "internal ObjectValue.Value must point to cloned Part");
        let nm = env
            .index_userdata(
                &mut ev,
                remapped_id,
                "Instance",
                remapped_tbl.clone(),
                Val::str_from(b"Name".to_vec()),
            )
            .expect("get remapped Name");
        assert!(matches!(nm, Val::Str(ref s) if s.as_slice() == b"9851"));
    }

    #[test]
    fn model_bounding_box_extents_and_part_size_clamping() {
        let mut ev = Evaluator::new(1000);
        let mut env = RobloxEnv::new(&mut ev);
        let model = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceNew,
                vec![Val::str_from(b"Model".to_vec())],
            )
            .expect("Model.new")[0]
            .clone();
        let p1 = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceNew,
                vec![Val::str_from(b"Part".to_vec()), model.clone()],
            )
            .expect("Part 1")[0]
            .clone();
        let p2 = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceNew,
                vec![Val::str_from(b"Part".to_vec()), model.clone()],
            )
            .expect("Part 2")[0]
            .clone();
        let Val::Userdata(p1_id, "Instance", ref p1_tbl) = p1 else {
            panic!("expected p1");
        };
        let Val::Userdata(p2_id, "Instance", ref p2_tbl) = p2 else {
            panic!("expected p2");
        };
        env.newindex_userdata(
            p1_id,
            "Instance",
            p1_tbl.clone(),
            Val::str_from(b"Size".to_vec()),
            Val::Roblox(RobloxConst::Vector3(2.0, 2.0, 2.0)),
        )
        .expect("p1 Size");
        env.newindex_userdata(
            p1_id,
            "Instance",
            p1_tbl.clone(),
            Val::str_from(b"Position".to_vec()),
            Val::Roblox(RobloxConst::Vector3(0.0, 0.0, 0.0)),
        )
        .expect("p1 Pos");
        env.newindex_userdata(
            p2_id,
            "Instance",
            p2_tbl.clone(),
            Val::str_from(b"Size".to_vec()),
            Val::Roblox(RobloxConst::Vector3(2.0, 2.0, 2.0)),
        )
        .expect("p2 Size");
        env.newindex_userdata(
            p2_id,
            "Instance",
            p2_tbl.clone(),
            Val::str_from(b"Position".to_vec()),
            Val::Roblox(RobloxConst::Vector3(34.0, 0.0, 0.0)),
        )
        .expect("p2 Pos");

        let ext = env
            .call_pure_host_fn(&mut ev, HostFnKind::ModelGetExtentsSize, vec![model.clone()])
            .expect("GetExtentsSize")[0]
            .clone();
        match ext {
            Val::Roblox(RobloxConst::Vector3(x, y, z)) => {
                assert!((x - 36.0).abs() < 1e-4);
                assert!((y - 2.0).abs() < 1e-4);
                assert!((z - 2.0).abs() < 1e-4);
            }
            other => panic!("expected Vector3 extents, got {:?}", other),
        }
        let bb = env
            .call_pure_host_fn(&mut ev, HostFnKind::ModelGetBoundingBox, vec![model])
            .expect("GetBoundingBox");
        assert_eq!(bb.len(), 2);

        // Oversized and undersized BasePart.Size axes clamp to [0.001, 2048.0].
        env.newindex_userdata(
            p1_id,
            "Instance",
            p1_tbl.clone(),
            Val::str_from(b"Size".to_vec()),
            Val::Roblox(RobloxConst::Vector3(15641.0, 0.0, -5.0)),
        )
        .expect("clamped Size");
        let sz = env
            .index_userdata(
                &mut ev,
                p1_id,
                "Instance",
                p1_tbl.clone(),
                Val::str_from(b"Size".to_vec()),
            )
            .expect("get clamped Size");
        match sz {
            Val::Roblox(RobloxConst::Vector3(x, y, z)) => {
                assert!((x - 2048.0).abs() < 1e-4);
                assert!((y - 0.001).abs() < 1e-5);
                assert!((z - 0.001).abs() < 1e-5);
            }
            other => panic!("expected Vector3 size, got {:?}", other),
        }
    }

    #[test]
    fn float_curve_key_linear_and_constant_interpolation() {
        let mut ev = Evaluator::new(1000);
        let mut env = RobloxEnv::new(&mut ev);
        let fc = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::InstanceNew,
                vec![Val::str_from(b"FloatCurve".to_vec())],
            )
            .expect("FloatCurve.new")[0]
            .clone();
        let k0 = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::FloatCurveKeyNew,
                vec![Val::Num(0.0), Val::Num(10.0)],
            )
            .expect("key 0")[0]
            .clone();
        let k1 = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::FloatCurveKeyNew,
                vec![Val::Num(2.0), Val::Num(30.0)],
            )
            .expect("key 1")[0]
            .clone();
        env.call_pure_host_fn(&mut ev, HostFnKind::FloatCurveInsertKey, vec![fc.clone(), k0])
            .expect("InsertKey 0");
        env.call_pure_host_fn(&mut ev, HostFnKind::FloatCurveInsertKey, vec![fc.clone(), k1])
            .expect("InsertKey 1");
        let mid = env
            .call_pure_host_fn(
                &mut ev,
                HostFnKind::FloatCurveGetValueAtTime,
                vec![fc, Val::Num(0.5)],
            )
            .expect("GetValueAtTime")[0]
            .clone();
        match mid {
            Val::Num(v) => assert!((v - 15.0).abs() < 1e-5, "expected 15.0, got {}", v),
            other => panic!("expected Num, got {:?}", other),
        }
    }
}



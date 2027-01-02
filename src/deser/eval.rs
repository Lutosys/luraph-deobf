use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

use crate::fast_hash::FxHashMap;
use crate::luau::ast::*;

use super::builtins::{call_builtin_hosted, step_for_coro_hosted};
use super::bytecode::{compile_func, exec_compiled, CompiledFunc};
use super::value::*;

#[derive(Debug, Clone)]
pub enum EvalError {
    Runtime(String),
    LuaErrorVal(Val),
    EnvAccessAttempt(String),
    UserEntryReached(ProtoId),
    StepLimitExceeded,
    StackOverflow,
    Yield(Vec<Val>),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::Runtime(s) => write!(f, "runtime error: {}", s),
            EvalError::LuaErrorVal(v) => write!(f, "lua error: {:?}", v),
            EvalError::EnvAccessAttempt(s) => write!(f, "sandbox halt (env access): {}", s),
            EvalError::UserEntryReached(pid) => write!(f, "sandbox halt (user entry proto #{})", pid),
            EvalError::StepLimitExceeded => write!(f, "sandbox halt: step limit exceeded"),
            EvalError::StackOverflow => write!(f, "stack overflow"),
            EvalError::Yield(vs) => write!(f, "coroutine yield ({} vals)", vs.len()),
        }
    }
}

/// Optional host callback bridge used strictly during Stage 2.5 (Chunk-1 anti-tamper unpacking)
/// and Stage 4 (Chunk-2 lazy constant decoding via Chunk-1 VM `__index` closures).
pub trait EvalHost {
    fn call_vm_proto(
        &mut self,
        ev: &mut Evaluator,
        closure: Rc<Closure>,
        pid: ProtoId,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError>;

    fn call_host_fn(
        &mut self,
        ev: &mut Evaluator,
        id: u64,
        name: &'static str,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError>;

    fn call_thread(
        &mut self,
        ev: &mut Evaluator,
        id: u64,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError>;

    fn call_builtin_hook(
        &mut self,
        ev: &mut Evaluator,
        bid: BuiltinId,
        args: Vec<Val>,
    ) -> Option<Result<Vec<Val>, EvalError>>;

    fn index_userdata(
        &mut self,
        ev: &mut Evaluator,
        id: u64,
        ty: &'static str,
        tbl: Rc<RefCell<LuaTable>>,
        key: Val,
    ) -> Result<Val, EvalError>;

    fn newindex_userdata(
        &mut self,
        ev: &mut Evaluator,
        id: u64,
        ty: &'static str,
        tbl: Rc<RefCell<LuaTable>>,
        key: Val,
        val: Val,
    ) -> Result<(), EvalError>;

    fn index_roblox(
        &mut self,
        ev: &mut Evaluator,
        r: &RobloxConst,
        key: Val,
    ) -> Result<Val, EvalError>;

    fn binop_roblox(
        &mut self,
        ev: &mut Evaluator,
        op: BinOp,
        l: &Val,
        r: &Val,
    ) -> Option<Result<Val, EvalError>>;

    fn get_global(&mut self, ev: &mut Evaluator, name: &str) -> Option<Val>;

    /// Optional permissive-probe proxy value. When set (dynamic closure-discovery probe),
    /// indexing/calling missing nil values resolves to this callable/indexable proxy instead
    /// of aborting the probe run.
    fn probe_proxy(&self) -> Option<Val> {
        None
    }

    /// Whether `loadstring` may parse/execute runtime source (used while continuing a
    /// precheck-authorized Junkie wrapper so external UI chunks can be stubbed/loaded).
    fn allow_loadstring(&self) -> bool {
        false
    }

    /// Resolve an index operation on a captured environment sentinel (e.g. `getfenv()` value
    /// that was produced before a host was attached). `None` lets the evaluator raise its
    /// sandbox EnvAccessAttempt error.
    fn env_index_get(&mut self, _ev: &mut Evaluator, _key: Val) -> Option<Result<Val, EvalError>> {
        None
    }
    /// Resolve an index-write on a captured environment sentinel. `None` falls through to the
    /// evaluator's EnvAccessAttempt error.
    fn env_index_set(
        &mut self,
        _ev: &mut Evaluator,
        _key: Val,
        _val: Val,
    ) -> Option<Result<(), EvalError>> {
        None
    }

    fn push_native_frame(&mut self, callee: Val) -> Result<(), EvalError>;
    fn pop_native_frame(&mut self);
    fn enter_c_call(&mut self) -> Result<(), EvalError>;
    fn leave_c_call(&mut self);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawProtoKind {
    Vm,
    NativeJit,
}

#[derive(Debug, Clone)]
pub struct RawProtoCapture {
    pub id: ProtoId,
    pub kind: RawProtoKind,
    pub factory_key: String,
    pub factory_args: Vec<Val>,
    pub curried_closure_id: u64,
    pub curried_val: Val,
    pub upval_args: Option<Vec<Val>>,
    pub was_invoked: bool,
    pub instance_closure_ids: Vec<u64>,
}

enum ControlFlow {
    None,
    Break,
    Continue,
    Return(Vec<Val>),
}

struct Frame {
    locals: Vec<(String, Rc<RefCell<Val>>)>,
    upvals: Vec<(String, Rc<RefCell<Val>>)>,
    varargs: Vec<Val>,
}

impl Frame {
    fn new(upvals: Vec<(String, Rc<RefCell<Val>>)>, varargs: Vec<Val>) -> Self {
        Self {
            locals: Vec::with_capacity(32),
            upvals,
            varargs,
        }
    }

    #[inline]
    fn get_slot(&self, name: &str) -> Option<Rc<RefCell<Val>>> {
        for (k, cell) in self.locals.iter().rev() {
            if k == name {
                return Some(cell.clone());
            }
        }
        for (k, cell) in self.upvals.iter().rev() {
            if k == name {
                return Some(cell.clone());
            }
        }
        None
    }

    #[inline]
    fn push_local(&mut self, name: String, val: Val) -> Rc<RefCell<Val>> {
        let cell = Rc::new(RefCell::new(val));
        self.locals.push((name, cell.clone()));
        cell
    }

    fn capture_upvals(&self) -> Vec<(String, Rc<RefCell<Val>>)> {
        let mut seen = HashMap::<String, usize>::new();
        let mut out: Vec<(String, Rc<RefCell<Val>>)> =
            Vec::with_capacity(self.upvals.len() + self.locals.len());
        for (k, cell) in self.upvals.iter().chain(self.locals.iter()) {
            if let Some(&idx) = seen.get(k) {
                out[idx].1 = cell.clone();
            } else {
                seen.insert(k.clone(), out.len());
                out.push((k.clone(), cell.clone()));
            }
        }
        out
    }
}

pub struct Evaluator {
    globals: FxHashMap<String, Val>,
    pub(super) next_obj_id: u64,
    pub steps: u64,
    pub max_steps: u64,
    pub captured_protos: Vec<RawProtoCapture>,
    /// Map from curried/instance closure ID to captured ProtoId
    pub closure_to_proto: FxHashMap<u64, ProtoId>,
    /// Optional guard: if set, halts before invoking any non-bootstrap user prototype
    pub halt_on_user_proto: bool,
    /// Set of outer-table keys classified as ChunkDecryptor or UserJitFactory
    pub chunk_decryptor_keys: std::collections::HashSet<String>,
    pub user_jit_keys: std::collections::HashSet<String>,
    /// True once a ChunkDecryptor has executed at least once
    pub chunk_decrypted: bool,
    /// ProtoIds created BEFORE vs AFTER/BY ChunkDecryptor (or tagged as user root candidates)
    pub user_proto_ids: std::collections::HashSet<ProtoId>,
    /// Trace of prototype events during Stage 2.5
    pub trace_events: Vec<String>,
    /// Set of outer-table keys that are known internal helpers vs VM/JIT factories
    pub vm_factory_keys: HashMap<String, Rc<FuncBody>>,
    pub native_factory_keys: HashMap<String, Rc<FuncBody>>,
    /// Map from `table_id` -> `chunk_id` for tracking chunks
    pub chunk_tables: Vec<Rc<RefCell<LuaTable>>>,
    /// Outer table ID & whether it contains synthetic negative-slot `[consts[k]]` UserJitFactories.
    pub outer_table_id: u64,
    pub has_synth_native_factories: bool,
    /// Lazily compiled bytecode cache keyed by `Rc::as_ptr(&FuncBody) as usize`
    compiled_cache: FxHashMap<usize, Option<Rc<CompiledFunc>>>,
    /// Per-closure cached resolved upvalues keyed by `(closure.id, func_ptr)`
    pub(super) upval_resolve_cache: FxHashMap<u64, Rc<Vec<Option<Rc<RefCell<Val>>>>>>,
    /// Reusable bytecode VM stacks (shared across recursive calls to avoid per-call allocations)
    pub(super) bc_slots: Vec<Val>,
    pub(super) bc_stack: Vec<Val>,
}

impl Evaluator {
    pub fn new(max_steps: u64) -> Self {
        let mut ev = Self {
            globals: FxHashMap::default(),
            next_obj_id: 1,
            steps: 0,
            max_steps,
            captured_protos: Vec::new(),
            closure_to_proto: FxHashMap::default(),
            halt_on_user_proto: false,
            chunk_decryptor_keys: std::collections::HashSet::new(),
            user_jit_keys: std::collections::HashSet::new(),
            chunk_decrypted: false,
            user_proto_ids: std::collections::HashSet::new(),
            trace_events: Vec::new(),
            vm_factory_keys: HashMap::new(),
            native_factory_keys: HashMap::new(),
            chunk_tables: Vec::new(),
            outer_table_id: 0,
            has_synth_native_factories: false,
            compiled_cache: FxHashMap::default(),
            upval_resolve_cache: FxHashMap::default(),
            bc_slots: Vec::with_capacity(256),
            bc_stack: Vec::with_capacity(256),
        };
        ev.init_globals();
        ev
    }

    #[inline]
    pub fn next_id(&mut self) -> u64 {
        let id = self.next_obj_id;
        self.next_obj_id += 1;
        id
    }

    pub fn new_table_val(&mut self) -> Val {
        let id = self.next_id();
        Val::Table(Rc::new(RefCell::new(LuaTable::new(id))))
    }

    pub fn new_buf_val(&mut self, bytes: Vec<u8>) -> Val {
        let id = self.next_id();
        Val::Buf(id, Rc::new(RefCell::new(bytes)))
    }

    fn init_globals(&mut self) {
        let global_fns = [
            "pcall",
            "xpcall",
            "error",
            "assert",
            "type",
            "typeof",
            "tonumber",
            "tostring",
            "select",
            "next",
            "pairs",
            "ipairs",
            "unpack",
            "rawget",
            "rawset",
            "rawequal",
            "rawlen",
            "getmetatable",
            "setmetatable",
            "getfenv",
            "setfenv",
            "loadstring",
            "load",
            "newproxy",
        ];
        for name in global_fns {
            if let Some(bid) = BuiltinId::from_name(name) {
                self.globals.insert(name.to_string(), Val::Builtin(bid));
            }
        }

        let libs: &[(&str, &[&str])] = &[
            (
                "buffer",
                &[
                    "create",
                    "fromstring",
                    "tostring",
                    "len",
                    "readi8",
                    "readu8",
                    "readi16",
                    "readu16",
                    "readi32",
                    "readu32",
                    "readf32",
                    "readf64",
                    "writei8",
                    "writeu8",
                    "writei16",
                    "writeu16",
                    "writei32",
                    "writeu32",
                    "writef32",
                    "writef64",
                    "readstring",
                    "writestring",
                    "copy",
                    "fill",
                    "readbits",
                    "writebits",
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
                    "create",
                    "wrap",
                    "resume",
                    "yield",
                    "status",
                    "close",
                    "isyieldable",
                    "running",
                ],
            ),
            ("Vector2", &["new"]),
            ("Vector3", &["new"]),
            ("vector", &["create"]),
            ("Color3", &["new", "fromRGB", "fromHSV"]),
            ("UDim", &["new"]),
            ("UDim2", &["new"]),
            ("Rect", &["new"]),
            ("CFrame", &["new"]),
        ];

        for &(lib_name, methods) in libs {
            let id = self.next_id();
            let mut tbl = LuaTable::new(id);
            for &m in methods {
                let full = format!("{}.{}", lib_name, m);
                if let Some(bid) = BuiltinId::from_name(&full) {
                    tbl.raw_set_str(LuaStr::from(m), Val::Builtin(bid));
                }
            }
            if lib_name == "math" {
                tbl.raw_set_str(LuaStr::from("huge"), Val::Num(f64::INFINITY));
                tbl.raw_set_str(LuaStr::from("pi"), Val::Num(std::f64::consts::PI));
            }
            self.globals
                .insert(lib_name.to_string(), Val::Table(Rc::new(RefCell::new(tbl))));
        }
        self.globals.insert("_VERSION".into(), Val::str_from(b"Luau"));
        self.globals.insert("_G".into(), Val::EnvSentinel);
    }

    #[inline]
    pub(super) fn tick_fast(&mut self) -> Result<(), EvalError> {
        self.tick()
    }

    #[inline]
    fn tick(&mut self) -> Result<(), EvalError> {
        self.steps += 1;
        if (self.steps & 0x1FFFF) == 0 && crate::progress::is_stage2_active() {
            crate::progress::emit_step_curve(
                13,
                12,
                self.steps,
                1_500_000,
                &format!(
                    "Stage 2: Deserializing payload ({:.2}M steps)",
                    self.steps as f64 / 1_000_000.0
                ),
            );
        }
        if self.steps > self.max_steps {
            Err(EvalError::StepLimitExceeded)
        } else {
            Ok(())
        }
    }

    pub fn eval_expr_top(&mut self, expr: &Expr) -> Result<Val, EvalError> {
        let mut frame = Frame::new(Vec::new(), Vec::new());
        self.eval_expr_one_hosted(&mut frame, expr, None)
    }

    pub fn call_val(&mut self, func: Val, args: Vec<Val>) -> Result<Vec<Val>, EvalError> {
        self.call_val_hosted(func, args, None)
    }

    pub fn call_val_hosted<'h>(
        &mut self,
        func: Val,
        args: Vec<Val>,
        mut host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<Vec<Val>, EvalError> {
        self.tick()?;
        match func {
            Val::Builtin(bid) => {
                if matches!(
                    bid,
                    BuiltinId::Getfenv
                        | BuiltinId::Pcall
                        | BuiltinId::Xpcall
                        | BuiltinId::StringGmatch
                        | BuiltinId::CoroutineCreate
                        | BuiltinId::CoroutineWrap
                        | BuiltinId::CoroutineResume
                        | BuiltinId::CoroutineYield
                        | BuiltinId::CoroutineStatus
                        | BuiltinId::CoroutineClose
                        | BuiltinId::CoroutineRunning
                        | BuiltinId::CoroutineIsyieldable
                ) {
                    if let Some(h) = host.as_deref_mut() {
                        if let Some(res) = h.call_builtin_hook(self, bid, args.clone()) {
                            return res;
                        }
                    }
                }
                call_builtin_hosted(self, bid, args, host)
            }
            Val::HostFn(id, name) => {
                if let Some(h) = host {
                    h.call_host_fn(self, id, name, args)
                } else {
                    Err(EvalError::Runtime(format!(
                        "HostFn({}) called without active Stage-2.5 host",
                        name
                    )))
                }
            }
            Val::Thread(id, _) => {
                if let Some(h) = host {
                    h.call_thread(self, id, args)
                } else {
                    Err(EvalError::Runtime("Thread called without active Stage-2.5 host".into()))
                }
            }
            Val::ForCoro(coro) => step_for_coro_hosted(self, &coro, args, host),
            Val::Closure(c) => self.call_closure_hosted(c, args, host),
            Val::Table(t) => {
                let mt_call = {
                    let tb = t.borrow();
                    tb.metatable.as_ref().map(|mt| mt.borrow().raw_get_str(b"__call"))
                };
                if let Some(call_fn) = mt_call {
                    if !matches!(call_fn, Val::Nil) {
                        let mut full = Vec::with_capacity(args.len() + 1);
                        full.push(Val::Table(t));
                        full.extend(args);
                        return self.call_val_hosted(call_fn, full, host);
                    }
                }
                Err(EvalError::Runtime("[string \"luraph\"]:1: attempt to call a table value".into()))
            }
            Val::EnvSentinel => Err(EvalError::EnvAccessAttempt(
                "attempt to call EnvSentinel".into(),
            )),
            Val::Nil => {
                if let Some(p) = host.as_deref().and_then(|h| h.probe_proxy()) {
                    Ok(vec![p])
                } else {
                    Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: attempt to call a nil value".into(),
                    ))
                }
            }
            other => Err(EvalError::Runtime(format!(
                "[string \"luraph\"]:1: attempt to call a {} value",
                other.type_name()
            ))),
        }
    }

    fn call_closure_hosted<'h>(
        &mut self,
        c: Rc<Closure>,
        args: Vec<Val>,
        mut host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<Vec<Val>, EvalError> {
        match &c.tag {
            Some(ClosureTag::VmFactory(key)) => {
                let key = key.clone();
                let res = self.exec_closure_body_hosted(&c, args.clone(), host)?;
                if let Some(Val::Closure(curried)) = res.first() {
                    let proto_id = self.captured_protos.len();
                    let tagged = Rc::new(Closure {
                        id: curried.id,
                        body: curried.body.clone(),
                        upvals: curried.upvals.clone(),
                        tag: Some(ClosureTag::ProtoCurried(proto_id)),
                    });
                    let curried_val = Val::Closure(tagged.clone());
                    self.closure_to_proto.insert(curried.id, proto_id);
                    if self.chunk_decrypted {
                        self.user_proto_ids.insert(proto_id);
                    }
                    self.trace_events.push(format!(
                        "create VmProto#{} (factory={}, after_dec={})",
                        proto_id, key, self.chunk_decrypted
                    ));
                    self.captured_protos.push(RawProtoCapture {
                        id: proto_id,
                        kind: RawProtoKind::Vm,
                        factory_key: key,
                        factory_args: args,
                        curried_closure_id: curried.id,
                        curried_val: curried_val.clone(),
                        upval_args: None,
                        was_invoked: false,
                        instance_closure_ids: Vec::new(),
                    });
                    let mut out = res;
                    out[0] = curried_val;
                    return Ok(out);
                }
                Ok(res)
            }
            Some(ClosureTag::NativeFactory(key)) => {
                let key = key.clone();
                let res = self.exec_closure_body_hosted(&c, args.clone(), host)?;
                if let Some(Val::Closure(curried)) = res.first() {
                    let proto_id = self.captured_protos.len();
                    let tagged = Rc::new(Closure {
                        id: curried.id,
                        body: curried.body.clone(),
                        upvals: curried.upvals.clone(),
                        tag: Some(ClosureTag::NativeCurried {
                            factory_key: key.clone(),
                            proto_id,
                        }),
                    });
                    let curried_val = Val::Closure(tagged.clone());
                    self.closure_to_proto.insert(curried.id, proto_id);
                    if self.user_jit_keys.contains(&key) {
                        self.user_proto_ids.insert(proto_id);
                    }
                    self.trace_events.push(format!(
                        "create NativeProto#{} (factory={}, is_jit={})",
                        proto_id,
                        key,
                        self.user_jit_keys.contains(&key)
                    ));
                    self.captured_protos.push(RawProtoCapture {
                        id: proto_id,
                        kind: RawProtoKind::NativeJit,
                        factory_key: key,
                        factory_args: args,
                        curried_closure_id: curried.id,
                        curried_val: curried_val.clone(),
                        upval_args: None,
                        was_invoked: false,
                        instance_closure_ids: Vec::new(),
                    });
                    let mut out = res;
                    out[0] = curried_val;
                    return Ok(out);
                }
                Ok(res)
            }
            Some(ClosureTag::ProtoCurried(proto_id)) => {
                let pid = *proto_id;
                let res = self.exec_closure_body_hosted(&c, args.clone(), host)?;
                if let Some(Val::Closure(inst)) = res.first() {
                    let tagged = Rc::new(Closure {
                        id: inst.id,
                        body: inst.body.clone(),
                        upvals: inst.upvals.clone(),
                        tag: Some(ClosureTag::ProtoInstance(pid)),
                    });
                    self.closure_to_proto.insert(inst.id, pid);
                    if let Some(cap) = self.captured_protos.get_mut(pid) {
                        if cap.upval_args.is_none() {
                            cap.upval_args = Some(args);
                        }
                        cap.instance_closure_ids.push(inst.id);
                    }
                    let mut out = res;
                    out[0] = Val::Closure(tagged);
                    return Ok(out);
                }
                Ok(res)
            }
            Some(ClosureTag::NativeCurried {
                factory_key,
                proto_id,
            }) => {
                let pid = *proto_id;
                let fk = factory_key.clone();
                let res = self.exec_closure_body_hosted(&c, args.clone(), host)?;
                if let Some(Val::Closure(inst)) = res.first() {
                    let tagged = Rc::new(Closure {
                        id: inst.id,
                        body: inst.body.clone(),
                        upvals: inst.upvals.clone(),
                        tag: Some(ClosureTag::NativeInstance {
                            factory_key: fk,
                            proto_id: pid,
                        }),
                    });
                    self.closure_to_proto.insert(inst.id, pid);
                    if let Some(cap) = self.captured_protos.get_mut(pid) {
                        if cap.upval_args.is_none() {
                            cap.upval_args = Some(args);
                        }
                        cap.instance_closure_ids.push(inst.id);
                    }
                    let mut out = res;
                    out[0] = Val::Closure(tagged);
                    return Ok(out);
                }
                Ok(res)
            }
            Some(ClosureTag::ProtoInstance(proto_id)) => {
                let pid = *proto_id;
                if self.halt_on_user_proto && self.user_proto_ids.contains(&pid) {
                    return Err(EvalError::UserEntryReached(pid));
                }
                if let Some(h) = host {
                    return h.call_vm_proto(self, c, pid, args);
                }
                let fk = self.captured_protos[pid].factory_key.clone();
                self.trace_events.push(format!("call VmProto#{} (factory={})", pid, fk));
                if let Some(cap) = self.captured_protos.get_mut(pid) {
                    cap.was_invoked = true;
                }
                self.exec_closure_body_hosted(&c, args, None)
            }
            Some(ClosureTag::NativeInstance {
                factory_key,
                proto_id,
            }) => {
                let pid = *proto_id;
                let fk = factory_key.clone();
                if self.halt_on_user_proto && self.user_jit_keys.contains(&fk) {
                    return Err(EvalError::UserEntryReached(pid));
                }
                let is_cd = self.chunk_decryptor_keys.contains(&fk);
                self.trace_events.push(format!(
                    "call NativeProto#{} (factory={}, chunk_dec={})",
                    pid, fk, is_cd
                ));
                if let Some(cap) = self.captured_protos.get_mut(pid) {
                    cap.was_invoked = true;
                }
                let pushed = if let Some(h) = host.as_deref_mut() {
                    h.push_native_frame(Val::Closure(c.clone()))?;
                    true
                } else {
                    false
                };
                let res = self.exec_closure_body_hosted(&c, args, host.as_deref_mut());
                if pushed {
                    if let Some(h) = host {
                        h.pop_native_frame();
                    }
                }
                if is_cd && res.is_ok() {
                    self.chunk_decrypted = true;
                }
                res
            }
            _ => {
                let pushed = if let Some(h) = host.as_deref_mut() {
                    h.push_native_frame(Val::Closure(c.clone()))?;
                    true
                } else {
                    false
                };
                let res = self.exec_closure_body_hosted(&c, args, host.as_deref_mut());
                if pushed {
                    if let Some(h) = host {
                        h.pop_native_frame();
                    }
                }
                res
            }
        }
    }

    pub(super) fn get_or_compile(&mut self, body: &Rc<FuncBody>) -> Option<Rc<CompiledFunc>> {
        if std::env::var("LURAPH_NO_BC").is_ok() {
            return None;
        }
        let key = Rc::as_ptr(body) as usize;
        if let Some(cached) = self.compiled_cache.get(&key) {
            return cached.clone();
        }
        let compiled = compile_func(body);
        self.compiled_cache.insert(key, compiled.clone());
        compiled
    }

    pub(super) fn maybe_synth_native_factory(&mut self, bv: Val, kv: Val) -> Val {
        if let (Val::Table(t), Some(fid)) = (bv, kv.as_i64()) {
            if t.borrow().id == self.outer_table_id && fid > 256 {
                let stub_key = format!("__unresolved_jit_{}", fid);
                let l3 = Rc::new(FuncBody {
                    params: Vec::new(),
                    is_vararg: true,
                    body: Vec::new(),
                });
                let l2 = Rc::new(FuncBody {
                    params: Vec::new(),
                    is_vararg: true,
                    body: vec![Stmt::Return(vec![Expr::Func(l3)])],
                });
                let l1 = Rc::new(FuncBody {
                    params: Vec::new(),
                    is_vararg: true,
                    body: vec![Stmt::Return(vec![Expr::Func(l2)])],
                });
                let cid = self.next_id();
                let stub_val = Val::Closure(Rc::new(Closure {
                    id: cid,
                    body: l1.clone(),
                    upvals: Vec::new(),
                    tag: Some(ClosureTag::NativeFactory(stub_key.clone())),
                }));
                self.native_factory_keys.insert(stub_key.clone(), l1);
                self.user_jit_keys.insert(stub_key);
                let _ = t.borrow_mut().raw_set(kv, stub_val.clone());
                return stub_val;
            }
        }
        Val::Nil
    }

    pub(super) fn get_global_only_hosted<'h>(
        &mut self,
        name: &str,
        host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<Val, EvalError> {
        if let Some(v) = self.globals.get(name) {
            return Ok(v.clone());
        }
        if let Some(h) = host {
            if let Some(v) = h.get_global(self, name) {
                return Ok(v);
            }
        }
        Err(EvalError::EnvAccessAttempt(format!(
            "read of non-sandbox global '{}'",
            name
        )))
    }

    pub fn exec_closure_body_hosted<'h>(
        &mut self,
        c: &Closure,
        args: Vec<Val>,
        host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<Vec<Val>, EvalError> {
        if let Some(cf) = self.get_or_compile(&c.body) {
            return exec_compiled(self, &cf, c, &args, host);
        }
        let param_len = c.body.params.len();
        let varargs = if c.body.is_vararg && args.len() > param_len {
            args[param_len..].to_vec()
        } else {
            Vec::new()
        };
        let mut frame = Frame::new(c.upvals.clone(), varargs);
        // Bind params left-to-right so duplicate param names shadow earlier ones (exact Lua semantics!)
        for (i, pname) in c.body.params.iter().enumerate() {
            let v = args.get(i).cloned().unwrap_or(Val::Nil);
            frame.push_local(pname.clone(), v);
        }
        match self.exec_block_hosted(&mut frame, &c.body.body, host)? {
            ControlFlow::Return(vals) => Ok(vals),
            _ => Ok(Vec::new()),
        }
    }

    fn exec_block_hosted<'h>(
        &mut self,
        frame: &mut Frame,
        stmts: &[Stmt],
        mut host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<ControlFlow, EvalError> {
        let saved_len = frame.locals.len();
        for stmt in stmts {
            let cf = self.exec_stmt_hosted(frame, stmt, host.as_deref_mut())?;
            if !matches!(cf, ControlFlow::None) {
                frame.locals.truncate(saved_len);
                return Ok(cf);
            }
        }
        frame.locals.truncate(saved_len);
        Ok(ControlFlow::None)
    }

    fn exec_stmt_hosted<'h>(
        &mut self,
        frame: &mut Frame,
        stmt: &Stmt,
        mut host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<ControlFlow, EvalError> {
        self.tick()?;
        match stmt {
            Stmt::Local { names, values } => {
                let vals = self.eval_expr_list_multi_hosted(frame, values, host)?;
                for (i, name) in names.iter().enumerate() {
                    let v = vals.get(i).cloned().unwrap_or(Val::Nil);
                    frame.push_local(name.clone(), v);
                }
                Ok(ControlFlow::None)
            }
            Stmt::LocalFunc { name, body } => {
                // Push slot first so recursive closure captures itself!
                let cell = frame.push_local(name.clone(), Val::Nil);
                let upvals = frame.capture_upvals();
                let id = self.next_id();
                let closure = Val::Closure(Rc::new(Closure {
                    id,
                    body: Rc::clone(body),
                    upvals,
                    tag: None,
                }));
                *cell.borrow_mut() = closure;
                Ok(ControlFlow::None)
            }
            Stmt::FuncDecl { name, method, body } => {
                let upvals = frame.capture_upvals();
                let body_rc = if method.is_some() {
                    let mut fb = (**body).clone();
                    fb.params.insert(0, "self".into());
                    Rc::new(fb)
                } else {
                    Rc::clone(body)
                };
                let id = self.next_id();
                let closure = Val::Closure(Rc::new(Closure {
                    id,
                    body: body_rc,
                    upvals,
                    tag: None,
                }));
                if name.len() == 1 && method.is_none() {
                    if let Some(slot) = frame.get_slot(&name[0]) {
                        *slot.borrow_mut() = closure;
                    } else {
                        return Err(EvalError::EnvAccessAttempt(format!(
                            "global function decl '{}'",
                            name[0]
                        )));
                    }
                } else {
                    let mut cur = self.get_var_hosted(frame, &name[0], host.as_deref_mut())?;
                    for part in &name[1..name.len() - 1] {
                        cur = self.index_get_hosted(
                            cur,
                            Val::str_from(part.as_str()),
                            host.as_deref_mut(),
                        )?;
                    }
                    let last_key = if let Some(m) = method {
                        if name.len() > 1 {
                            cur = self.index_get_hosted(
                                cur,
                                Val::str_from(name.last().unwrap().as_str()),
                                host.as_deref_mut(),
                            )?;
                        }
                        LuaStr::from(m.as_str())
                    } else {
                        LuaStr::from(name.last().unwrap().as_str())
                    };
                    self.index_set_hosted(cur, Val::Str(last_key), closure, host)?;
                }
                Ok(ControlFlow::None)
            }
            Stmt::Assign { targets, values } => {
                // Evaluate target bases/keys and RHS values before writing (exact Lua multi-assign swap!)
                enum ResolvedTarget {
                    Local(Rc<RefCell<Val>>),
                    Index(Val, Val),
                }
                let mut resolved = Vec::with_capacity(targets.len());
                for t in targets {
                    match t {
                        Expr::Ident(name) => {
                            if let Some(cell) = frame.get_slot(name) {
                                resolved.push(ResolvedTarget::Local(cell));
                            } else {
                                return Err(EvalError::EnvAccessAttempt(format!(
                                    "assign to global '{}'",
                                    name
                                )));
                            }
                        }
                        Expr::Index { base, key } => {
                            let b = self.eval_expr_one_hosted(frame, base, host.as_deref_mut())?;
                            let k = self.eval_expr_one_hosted(frame, key, host.as_deref_mut())?;
                            resolved.push(ResolvedTarget::Index(b, k));
                        }
                        Expr::Field { base, field } => {
                            let b = self.eval_expr_one_hosted(frame, base, host.as_deref_mut())?;
                            resolved.push(ResolvedTarget::Index(
                                b,
                                Val::str_from(field.as_str()),
                            ));
                        }
                        _ => return Err(EvalError::Runtime("invalid assignment target".into())),
                    }
                }
                let vals = self.eval_expr_list_multi_hosted(frame, values, host.as_deref_mut())?;
                for (i, tgt) in resolved.into_iter().enumerate() {
                    let v = vals.get(i).cloned().unwrap_or(Val::Nil);
                    match tgt {
                        ResolvedTarget::Local(cell) => *cell.borrow_mut() = v,
                        ResolvedTarget::Index(b, k) => {
                            self.index_set_hosted(b, k, v, host.as_deref_mut())?
                        }
                    }
                }
                Ok(ControlFlow::None)
            }
            Stmt::CompoundAssign { target, op, value } => {
                let rhs = self.eval_expr_one_hosted(frame, value, host.as_deref_mut())?;
                let binop = match op {
                    CompoundOp::Add => BinOp::Add,
                    CompoundOp::Sub => BinOp::Sub,
                    CompoundOp::Mul => BinOp::Mul,
                    CompoundOp::Div => BinOp::Div,
                    CompoundOp::FloorDiv => BinOp::FloorDiv,
                    CompoundOp::Mod => BinOp::Mod,
                    CompoundOp::Pow => BinOp::Pow,
                    CompoundOp::Concat => BinOp::Concat,
                };
                match target {
                    Expr::Ident(name) => {
                        let cell = frame.get_slot(name).ok_or_else(|| {
                            EvalError::EnvAccessAttempt(format!("compound assign global '{}'", name))
                        })?;
                        let lhs = cell.borrow().clone();
                        let res = self.eval_binop_vals_hosted(binop, lhs, rhs, host)?;
                        *cell.borrow_mut() = res;
                    }
                    Expr::Index { base, key } => {
                        let b = self.eval_expr_one_hosted(frame, base, host.as_deref_mut())?;
                        let k = self.eval_expr_one_hosted(frame, key, host.as_deref_mut())?;
                        let lhs = self.index_get_hosted(b.clone(), k.clone(), host.as_deref_mut())?;
                        let res = self.eval_binop_vals_hosted(binop, lhs, rhs, host.as_deref_mut())?;
                        self.index_set_hosted(b, k, res, host)?;
                    }
                    Expr::Field { base, field } => {
                        let b = self.eval_expr_one_hosted(frame, base, host.as_deref_mut())?;
                        let k = Val::str_from(field.as_str());
                        let lhs = self.index_get_hosted(b.clone(), k.clone(), host.as_deref_mut())?;
                        let res = self.eval_binop_vals_hosted(binop, lhs, rhs, host.as_deref_mut())?;
                        self.index_set_hosted(b, k, res, host)?;
                    }
                    _ => return Err(EvalError::Runtime("invalid compound target".into())),
                }
                Ok(ControlFlow::None)
            }
            Stmt::Call(expr) => {
                let _ = self.eval_expr_multi_hosted(frame, expr, host)?;
                Ok(ControlFlow::None)
            }
            Stmt::Do(body) => self.exec_block_hosted(frame, body, host),
            Stmt::While { cond, body } => {
                loop {
                    self.tick()?;
                    let c = self.eval_expr_one_hosted(frame, cond, host.as_deref_mut())?;
                    if !c.is_truthy() {
                        break;
                    }
                    match self.exec_block_hosted(frame, body, host.as_deref_mut())? {
                        ControlFlow::None | ControlFlow::Continue => {}
                        ControlFlow::Break => break,
                        ret @ ControlFlow::Return(_) => return Ok(ret),
                    }
                }
                Ok(ControlFlow::None)
            }
            Stmt::Repeat { body, cond } => {
                loop {
                    self.tick()?;
                    let saved = frame.locals.len();
                    let mut cf = ControlFlow::None;
                    for s in body {
                        cf = self.exec_stmt_hosted(frame, s, host.as_deref_mut())?;
                        if !matches!(cf, ControlFlow::None) {
                            break;
                        }
                    }
                    match cf {
                        ControlFlow::Break => {
                            frame.locals.truncate(saved);
                            break;
                        }
                        ret @ ControlFlow::Return(_) => {
                            frame.locals.truncate(saved);
                            return Ok(ret);
                        }
                        ControlFlow::None | ControlFlow::Continue => {
                            // In Lua, `until cond` can see locals declared inside `repeat`!
                            let c = self.eval_expr_one_hosted(frame, cond, host.as_deref_mut())?;
                            frame.locals.truncate(saved);
                            if c.is_truthy() {
                                break;
                            }
                        }
                    }
                }
                Ok(ControlFlow::None)
            }
            Stmt::If {
                cond,
                then_body,
                elseifs,
                else_body,
            } => {
                if self.eval_expr_one_hosted(frame, cond, host.as_deref_mut())?.is_truthy() {
                    return self.exec_block_hosted(frame, then_body, host);
                }
                for (ec, eb) in elseifs {
                    if self.eval_expr_one_hosted(frame, ec, host.as_deref_mut())?.is_truthy() {
                        return self.exec_block_hosted(frame, eb, host);
                    }
                }
                if let Some(eb) = else_body {
                    return self.exec_block_hosted(frame, eb, host);
                }
                Ok(ControlFlow::None)
            }
            Stmt::ForNum {
                var,
                start,
                end,
                step,
                body,
            } => {
                let s = self
                    .eval_expr_one_hosted(frame, start, host.as_deref_mut())?
                    .as_num()
                    .ok_or_else(|| EvalError::Runtime("for start must be number".into()))?;
                let e = self
                    .eval_expr_one_hosted(frame, end, host.as_deref_mut())?
                    .as_num()
                    .ok_or_else(|| EvalError::Runtime("for limit must be number".into()))?;
                let st = if let Some(se) = step {
                    self.eval_expr_one_hosted(frame, se, host.as_deref_mut())?
                        .as_num()
                        .ok_or_else(|| EvalError::Runtime("for step must be number".into()))?
                } else {
                    1.0
                };
                let mut cur = s;
                loop {
                    self.tick()?;
                    if (st > 0.0 && cur > e) || (st <= 0.0 && cur < e) {
                        break;
                    }
                    let saved = frame.locals.len();
                    frame.push_local(var.clone(), Val::Num(cur));
                    let cf = self.exec_block_hosted(frame, body, host.as_deref_mut())?;
                    frame.locals.truncate(saved);
                    match cf {
                        ControlFlow::None | ControlFlow::Continue => {}
                        ControlFlow::Break => break,
                        ret @ ControlFlow::Return(_) => return Ok(ret),
                    }
                    cur += st;
                }
                Ok(ControlFlow::None)
            }
            Stmt::ForGen { vars, iters, body } => {
                let ivals = self.eval_expr_list_multi_hosted(frame, iters, host.as_deref_mut())?;
                let mut iter_fn = ivals.first().cloned().unwrap_or(Val::Nil);
                let mut state = ivals.get(1).cloned().unwrap_or(Val::Nil);
                let mut ctrl = ivals.get(2).cloned().unwrap_or(Val::Nil);
                // Luau generalized iteration: when the generator expression evaluates to a table
                // without a `__call` metamethod, Luau's FORGPREP ignores the extra iterator
                // expressions and iterates the table using `next` (state=table, control=nil).
                let general_iter_table = if let Val::Table(tbl) = &iter_fn {
                    let has_call = tbl
                        .borrow()
                        .metatable
                        .as_ref()
                        .map(|mt| !matches!(mt.borrow().raw_get_str(b"__call"), Val::Nil))
                        .unwrap_or(false);
                    if has_call {
                        None
                    } else {
                        Some(tbl.clone())
                    }
                } else {
                    None
                };
                if let Some(tbl) = general_iter_table {
                    iter_fn = Val::Builtin(BuiltinId::Next);
                    state = Val::Table(tbl);
                    ctrl = Val::Nil;
                }
                loop {
                    self.tick()?;
                    let res = self.call_val_hosted(
                        iter_fn.clone(),
                        vec![state.clone(), ctrl.clone()],
                        host.as_deref_mut(),
                    )?;
                    let first = res.first().cloned().unwrap_or(Val::Nil);
                    if matches!(first, Val::Nil) {
                        break;
                    }
                    ctrl = first;
                    let saved = frame.locals.len();
                    for (i, vname) in vars.iter().enumerate() {
                        frame.push_local(vname.clone(), res.get(i).cloned().unwrap_or(Val::Nil));
                    }
                    let cf = self.exec_block_hosted(frame, body, host.as_deref_mut())?;
                    frame.locals.truncate(saved);
                    match cf {
                        ControlFlow::None | ControlFlow::Continue => {}
                        ControlFlow::Break => break,
                        ret @ ControlFlow::Return(_) => return Ok(ret),
                    }
                }
                Ok(ControlFlow::None)
            }
            Stmt::Return(exprs) => {
                let vals = self.eval_expr_list_multi_hosted(frame, exprs, host)?;
                Ok(ControlFlow::Return(vals))
            }
            Stmt::Break => Ok(ControlFlow::Break),
            Stmt::Continue => Ok(ControlFlow::Continue),
        }
    }

    fn eval_expr_list_multi_hosted<'h>(
        &mut self,
        frame: &mut Frame,
        exprs: &[Expr],
        mut host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<Vec<Val>, EvalError> {
        if exprs.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(exprs.len());
        for e in &exprs[..exprs.len() - 1] {
            out.push(self.eval_expr_one_hosted(frame, e, host.as_deref_mut())?);
        }
        let last = self.eval_expr_multi_hosted(frame, exprs.last().unwrap(), host)?;
        out.extend(last);
        Ok(out)
    }

    fn eval_expr_multi_hosted<'h>(
        &mut self,
        frame: &mut Frame,
        expr: &Expr,
        mut host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<Vec<Val>, EvalError> {
        match expr {
            Expr::Vararg => Ok(frame.varargs.clone()),
            Expr::Call { func, args } => {
                let mut f = self.eval_expr_one_hosted(frame, func, host.as_deref_mut())?;
                if matches!(f, Val::Nil) && self.has_synth_native_factories {
                    if let Expr::Index { base, key } = func.strip_parens() {
                        let bv = self.eval_expr_one_hosted(frame, base, host.as_deref_mut())?;
                        let kv = self.eval_expr_one_hosted(frame, key, host.as_deref_mut())?;
                        if let (Val::Table(t), Some(fid)) = (bv, kv.as_i64()) {
                            if t.borrow().id == self.outer_table_id && fid > 256 {
                                // Missing `[consts[k]] = UserJitFactory` slot invoked via `m[fid](...)`
                                // during Chunk-2 deserialization: synthesize a harmless curried stub.
                                let stub_key = format!("__unresolved_jit_{}", fid);
                                let l3 = Rc::new(FuncBody {
                                    params: Vec::new(),
                                    is_vararg: true,
                                    body: Vec::new(),
                                });
                                let l2 = Rc::new(FuncBody {
                                    params: Vec::new(),
                                    is_vararg: true,
                                    body: vec![Stmt::Return(vec![Expr::Func(l3)])],
                                });
                                let l1 = Rc::new(FuncBody {
                                    params: Vec::new(),
                                    is_vararg: true,
                                    body: vec![Stmt::Return(vec![Expr::Func(l2)])],
                                });
                                let cid = self.next_id();
                                let stub_val = Val::Closure(Rc::new(Closure {
                                    id: cid,
                                    body: l1.clone(),
                                    upvals: Vec::new(),
                                    tag: Some(ClosureTag::NativeFactory(stub_key.clone())),
                                }));
                                self.native_factory_keys.insert(stub_key.clone(), l1);
                                self.user_jit_keys.insert(stub_key);
                                let _ = t.borrow_mut().raw_set(kv, stub_val.clone());
                                f = stub_val;
                            }
                        }
                    }
                }
                let a = self.eval_expr_list_multi_hosted(frame, args, host.as_deref_mut())?;
                self.call_val_hosted(f, a, host).map_err(|e| match e {
                    EvalError::Runtime(msg) if msg.contains("attempt to call") => {
                        EvalError::Runtime(format!("{} (callee={:?})", msg, func))
                    }
                    other => other,
                })
            }
            Expr::MethodCall { base, method, args } => {
                let b = self.eval_expr_one_hosted(frame, base, host.as_deref_mut())?;
                let f = self.index_get_hosted(
                    b.clone(),
                    Val::str_from(method.as_str()),
                    host.as_deref_mut(),
                )?;
                let mut a = Vec::with_capacity(args.len() + 1);
                a.push(b);
                a.extend(self.eval_expr_list_multi_hosted(frame, args, host.as_deref_mut())?);
                self.call_val_hosted(f, a, host).map_err(|e| match e {
                    EvalError::Runtime(msg) if msg.contains("attempt to call") => {
                        EvalError::Runtime(format!("{} (method={}:{})", msg, method, format!("{:?}", base).chars().take(60).collect::<String>()))
                    }
                    other => other,
                })
            }
            _ => Ok(vec![self.eval_expr_one_hosted(frame, expr, host)?]),
        }
    }

    fn eval_expr_one_hosted<'h>(
        &mut self,
        frame: &mut Frame,
        expr: &Expr,
        mut host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<Val, EvalError> {
        match expr {
            Expr::Nil => Ok(Val::Nil),
            Expr::Bool(b) => Ok(Val::Bool(*b)),
            Expr::Num(n) => Ok(Val::Num(*n)),
            Expr::Str(s) => Ok(Val::str_from(s.as_slice())),
            Expr::Vararg => Ok(frame.varargs.first().cloned().unwrap_or(Val::Nil)),
            Expr::Ident(name) => self.get_var_hosted(frame, name, host),
            Expr::Paren(inner) => self.eval_expr_one_hosted(frame, inner, host),
            Expr::Func(fb) => {
                let upvals = frame.capture_upvals();
                let id = self.next_id();
                Ok(Val::Closure(Rc::new(Closure {
                    id,
                    body: Rc::clone(fb),
                    upvals,
                    tag: None,
                })))
            }
            Expr::Table(fields) => {
                let id = self.next_id();
                let mut tbl = LuaTable::new(id);
                let mut arr_idx: i64 = 1;
                let last_idx = fields.len().saturating_sub(1);
                for (fi, f) in fields.iter().enumerate() {
                    match f {
                        TableField::KeyVal(k, v) => {
                            let kv = self.eval_expr_one_hosted(frame, k, host.as_deref_mut())?;
                            let vv = self.eval_expr_one_hosted(frame, v, host.as_deref_mut())?;
                            tbl.raw_set(kv, vv).map_err(EvalError::Runtime)?;
                        }
                        TableField::NameVal(name, v) => {
                            let vv = self.eval_expr_one_hosted(frame, v, host.as_deref_mut())?;
                            tbl.raw_set_str(LuaStr::from(name.as_str()), vv);
                        }
                        TableField::ArrayVal(v) => {
                            if fi == last_idx {
                                let vals = self.eval_expr_multi_hosted(frame, v, host.as_deref_mut())?;
                                for vv in vals {
                                    tbl.raw_set(Val::Num(arr_idx as f64), vv)
                                        .map_err(EvalError::Runtime)?;
                                    arr_idx += 1;
                                }
                            } else {
                                let vv = self.eval_expr_one_hosted(frame, v, host.as_deref_mut())?;
                                tbl.raw_set(Val::Num(arr_idx as f64), vv)
                                    .map_err(EvalError::Runtime)?;
                                arr_idx += 1;
                            }
                        }
                    }
                }
                Ok(Val::Table(Rc::new(RefCell::new(tbl))))
            }
            Expr::UnOp { op, expr } => {
                let v = self.eval_expr_one_hosted(frame, expr, host)?;
                match op {
                    UnOp::Not => Ok(Val::Bool(!v.is_truthy())),
                    UnOp::Neg => {
                        let n = v
                            .as_num()
                            .ok_or_else(|| EvalError::Runtime("attempt to negate non-number".into()))?;
                        Ok(Val::Num(-n))
                    }
                    UnOp::Len => match v {
                        Val::Str(s) => Ok(Val::Num(s.len() as f64)),
                        Val::Table(t) => Ok(Val::Num(t.borrow().raw_len() as f64)),
                        _ => {
                            if std::env::var("LURAPH_DBG_C2_ERR").is_ok() {
                                eprintln!("[DBG LEN_NIL_AST] expr={:?} val={:?}", expr, v);
                            }
                            Err(EvalError::Runtime(format!(
                                "attempt to get length of {}",
                                v.type_name()
                            )))
                        }
                    },
                }
            }
            Expr::BinOp { op, left, right } => match op {
                BinOp::And => {
                    let l = self.eval_expr_one_hosted(frame, left, host.as_deref_mut())?;
                    if !l.is_truthy() {
                        Ok(l)
                    } else {
                        self.eval_expr_one_hosted(frame, right, host)
                    }
                }
                BinOp::Or => {
                    let l = self.eval_expr_one_hosted(frame, left, host.as_deref_mut())?;
                    if l.is_truthy() {
                        Ok(l)
                    } else {
                        self.eval_expr_one_hosted(frame, right, host)
                    }
                }
                _ => {
                    let l = self.eval_expr_one_hosted(frame, left, host.as_deref_mut())?;
                    let r = self.eval_expr_one_hosted(frame, right, host.as_deref_mut())?;
                    self.eval_binop_vals_hosted(*op, l, r, host)
                }
            },
            Expr::Index { base, key } => {
                let b = self.eval_expr_one_hosted(frame, base, host.as_deref_mut())?;
                let k = self.eval_expr_one_hosted(frame, key, host.as_deref_mut())?;
                self.index_get_hosted(b, k, host)
            }
            Expr::Field { base, field } => {
                let b = self.eval_expr_one_hosted(frame, base, host.as_deref_mut())?;
                self.index_get_hosted(b, Val::str_from(field.as_str()), host)
            }
            Expr::Call { .. } | Expr::MethodCall { .. } => {
                let res = self.eval_expr_multi_hosted(frame, expr, host)?;
                Ok(res.into_iter().next().unwrap_or(Val::Nil))
            }
            Expr::IfExpr {
                cond,
                then_expr,
                elseifs,
                else_expr,
            } => {
                if self.eval_expr_one_hosted(frame, cond, host.as_deref_mut())?.is_truthy() {
                    return self.eval_expr_one_hosted(frame, then_expr, host);
                }
                for (ec, ee) in elseifs {
                    if self.eval_expr_one_hosted(frame, ec, host.as_deref_mut())?.is_truthy() {
                        return self.eval_expr_one_hosted(frame, ee, host);
                    }
                }
                self.eval_expr_one_hosted(frame, else_expr, host)
            }
        }
    }

    fn get_var_hosted<'h>(
        &mut self,
        frame: &Frame,
        name: &str,
        host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<Val, EvalError> {
        if let Some(cell) = frame.get_slot(name) {
            return Ok(cell.borrow().clone());
        }
        if let Some(v) = self.globals.get(name) {
            return Ok(v.clone());
        }
        if let Some(h) = host {
            if let Some(v) = h.get_global(self, name) {
                return Ok(v);
            }
        }
        Err(EvalError::EnvAccessAttempt(format!(
            "read of non-sandbox global '{}'",
            name
        )))
    }

    pub fn index_get(&mut self, base: Val, key: Val) -> Result<Val, EvalError> {
        self.index_get_hosted(base, key, None)
    }

    pub fn index_get_hosted<'h>(
        &mut self,
        base: Val,
        key: Val,
        mut host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<Val, EvalError> {
        self.index_get_depth(base, key, host.as_deref_mut(), 0)
    }

    fn index_get_depth<'h>(
        &mut self,
        base: Val,
        key: Val,
        mut host: Option<&mut (dyn EvalHost + 'h)>,
        depth: usize,
    ) -> Result<Val, EvalError> {
        if depth > 199 {
            return Err(EvalError::Runtime(
                "[string \"luraph\"]:1: 'gettable' chain too long; possible loop".into(),
            ));
        }
        match base {
            Val::Table(t) => {
                let v = t.borrow().raw_get(&key);
                if !matches!(v, Val::Nil) {
                    return Ok(v);
                }
                let mt_idx = {
                    let tb = t.borrow();
                    tb.metatable
                        .as_ref()
                        .map(|mt| mt.borrow().raw_get_str(b"__index"))
                };
                match mt_idx {
                    None | Some(Val::Nil) => Ok(Val::Nil),
                    Some(Val::Table(mt_tbl)) => {
                        self.index_get_depth(Val::Table(mt_tbl), key, host, depth + 1)
                    }
                    Some(func) => {
                        if let Some(h) = host.as_deref_mut() {
                            h.enter_c_call()?;
                        }
                        let res = self.call_val_hosted(
                            func,
                            vec![Val::Table(t), key],
                            host.as_deref_mut(),
                        );
                        if let Some(h) = host {
                            h.leave_c_call();
                        }
                        let res = res?;
                        Ok(res.into_iter().next().unwrap_or(Val::Nil))
                    }
                }
            }
            Val::Str(_) => {
                // Support string method syntax like `s:rep(k)` / `s:sub(...)`
                if let Val::Str(ref m) = key {
                    let full = format!("string.{}", String::from_utf8_lossy(m));
                    if let Some(bid) = BuiltinId::from_name(&full) {
                        return Ok(Val::Builtin(bid));
                    }
                }
                Ok(Val::Nil)
            }
            Val::Userdata(id, ty, tbl) => {
                if let Some(h) = host {
                    h.index_userdata(self, id, ty, tbl, key)
                } else {
                    Ok(tbl.borrow().raw_get(&key))
                }
            }
            Val::Roblox(ref r) => {
                if let Some(h) = host {
                    h.index_roblox(self, r, key)
                } else {
                    Ok(Val::Nil)
                }
            }
            Val::EnvSentinel => {
                if let Some(h) = host.as_deref_mut() {
                    if let Some(res) = h.env_index_get(self, key.clone()) {
                        return res;
                    }
                }
                Err(EvalError::EnvAccessAttempt(format!(
                    "index read on EnvSentinel with key {:?}",
                    match &key {
                        Val::Str(b) => String::from_utf8_lossy(b).into_owned(),
                        other => format!("{:?}", other),
                    }
                )))
            }
            other => {
                let key_desc = match &key {
                    Val::Str(b) => format!("Str({:?})", String::from_utf8_lossy(b)),
                    other_key => format!("{:?}", other_key),
                };
                if let Some(p) = host.as_deref().and_then(|h| h.probe_proxy()) {
                    return Ok(p);
                }
                Err(EvalError::Runtime(format!(
                    "[string \"luraph\"]:1: attempt to index a {} value with {}",
                    other.type_name(),
                    key_desc
                )))
            }
        }
    }

    pub fn index_set(&mut self, base: Val, key: Val, val: Val) -> Result<(), EvalError> {
        self.index_set_hosted(base, key, val, None)
    }

    pub fn index_set_hosted<'h>(
        &mut self,
        base: Val,
        key: Val,
        val: Val,
        mut host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<(), EvalError> {
        match base {
            Val::Table(t) => {
                let exists = !matches!(t.borrow().raw_get(&key), Val::Nil);
                if !exists {
                    let mt_ni = {
                        let tb = t.borrow();
                        tb.metatable
                            .as_ref()
                            .map(|mt| mt.borrow().raw_get_str(b"__newindex"))
                    };
                    match mt_ni {
                        Some(Val::Table(mt_tbl)) => {
                            return self.index_set_hosted(Val::Table(mt_tbl), key, val, host);
                        }
                        Some(func) if !matches!(func, Val::Nil) => {
                            if let Some(h) = host.as_deref_mut() {
                                h.enter_c_call()?;
                            }
                            let res = self.call_val_hosted(
                                func,
                                vec![Val::Table(t), key, val],
                                host.as_deref_mut(),
                            );
                            if let Some(h) = host {
                                h.leave_c_call();
                            }
                            let _ = res?;
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                t.borrow_mut().raw_set(key, val).map_err(EvalError::Runtime)
            }
            Val::Userdata(id, ty, tbl) => {
                if let Some(h) = host {
                    h.newindex_userdata(self, id, ty, tbl, key, val)
                } else {
                    tbl.borrow_mut().raw_set(key, val).map_err(EvalError::Runtime)
                }
            }
            Val::EnvSentinel => {
                let key_desc = format!("{:?}", key);
                if let Some(h) = host.as_deref_mut() {
                    if let Some(res) = h.env_index_set(self, key, val) {
                        return res;
                    }
                }
                Err(EvalError::EnvAccessAttempt(format!(
                    "index write on EnvSentinel with key {}",
                    key_desc
                )))
            }
            other => {
                if host.as_deref().and_then(|h| h.probe_proxy()).is_some() {
                    return Ok(());
                }
                Err(EvalError::Runtime(format!(
                    "[string \"luraph\"]:1: attempt to index (write) a {} value",
                    other.type_name()
                )))
            }
        }
    }

    pub fn eval_binop_vals_hosted<'h>(
        &mut self,
        op: BinOp,
        l: Val,
        r: Val,
        host: Option<&mut (dyn EvalHost + 'h)>,
    ) -> Result<Val, EvalError> {
        let probe_proxy = host.as_deref().and_then(|h| h.probe_proxy());
        if let Some(ref proxy) = probe_proxy {
            let is_probe = |v: &Val| v.raw_eq(proxy);
            match op {
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                    if is_probe(&l) || is_probe(&r) =>
                {
                    return Ok(Val::Bool(false));
                }
                BinOp::Add
                | BinOp::Sub
                | BinOp::Mul
                | BinOp::Div
                | BinOp::FloorDiv
                | BinOp::Mod
                | BinOp::Pow
                    if is_probe(&l) || is_probe(&r) =>
                {
                    return Ok(proxy.clone());
                }
                _ => {}
            }
        }
        if let Some(h) = host {
            if matches!(&l, Val::Roblox(_) | Val::Userdata(..))
                || matches!(&r, Val::Roblox(_) | Val::Userdata(..))
            {
                if let Some(res) = h.binop_roblox(self, op, &l, &r) {
                    return res;
                }
            }
        }
        match op {
            BinOp::Eq => Ok(Val::Bool(l.raw_eq(&r))),
            BinOp::Ne => Ok(Val::Bool(!l.raw_eq(&r))),
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => match (&l, &r) {
                (Val::Num(a), Val::Num(b)) => Ok(Val::Bool(match op {
                    BinOp::Lt => a < b,
                    BinOp::Le => a <= b,
                    BinOp::Gt => a > b,
                    BinOp::Ge => a >= b,
                    _ => unreachable!(),
                })),
                (Val::Str(a), Val::Str(b)) => Ok(Val::Bool(match op {
                    BinOp::Lt => a < b,
                    BinOp::Le => a <= b,
                    BinOp::Gt => a > b,
                    BinOp::Ge => a >= b,
                    _ => unreachable!(),
                })),
                _ => Err(EvalError::Runtime(format!(
                    "[string \"luraph\"]:1: attempt to compare {} with {}",
                    l.type_name(),
                    r.type_name()
                ))),
            },
            BinOp::Concat => {
                if !matches!(&l, Val::Str(_) | Val::Num(_))
                    || !matches!(&r, Val::Str(_) | Val::Num(_))
                {
                    return Err(EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: attempt to concatenate {} with {}",
                        l.type_name(),
                        r.type_name()
                    )));
                }
                let mut out = l.to_lua_string();
                out.extend_from_slice(&r.to_lua_string());
                Ok(Val::str_from(out))
            }
            BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::FloorDiv
            | BinOp::Mod
            | BinOp::Pow => {
                let a = l.as_num().ok_or_else(|| {
                    EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: arithmetic on {} (lhs)",
                        l.type_name()
                    ))
                })?;
                let b = r.as_num().ok_or_else(|| {
                    EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: arithmetic on {} (rhs)",
                        r.type_name()
                    ))
                })?;
                let res = match op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    BinOp::Div => a / b,
                    BinOp::FloorDiv => (a / b).floor(),
                    BinOp::Mod => a - (a / b).floor() * b,
                    BinOp::Pow => a.powf(b),
                    _ => unreachable!(),
                };
                Ok(Val::Num(res))
            }
            BinOp::And | BinOp::Or => unreachable!(),
        }
    }

    /// Evaluate the outer `return setmetatable({...}, {}):<entry>(...)` table,
    /// tagging VM factories & native factories before calling `<entry>(entry_args)`.
    pub fn build_outer_table(
        &mut self,
        fields: &[TableField],
        vm_keys: &HashMap<String, Rc<FuncBody>>,
        native_keys: &HashMap<String, Rc<FuncBody>>,
    ) -> Result<Rc<RefCell<LuaTable>>, EvalError> {
        self.vm_factory_keys = vm_keys.clone();
        self.native_factory_keys = native_keys.clone();

        let id = self.next_id();
        let mut tbl = LuaTable::new(id);
        let mut frame = Frame::new(Vec::new(), Vec::new());

        for field in fields {
            let (key_val, key_str, val_expr) = match field {
                TableField::NameVal(name, v) => {
                    (Val::str_from(name.as_str()), name.clone(), v)
                }
                TableField::KeyVal(k, v) => {
                    let kv = self.eval_expr_one_hosted(&mut frame, k, None)?;
                    let ks = match &kv {
                        Val::Num(n) => format!("{}", *n as i64),
                        Val::Str(s) => String::from_utf8_lossy(s).into_owned(),
                        _ => format!("{:?}", kv),
                    };
                    (kv, ks, v)
                }
                TableField::ArrayVal(_) => continue,
            };

            let mut val = self.eval_expr_one_hosted(&mut frame, val_expr, None)?;
            if let Val::Closure(c) = val {
                if vm_keys.contains_key(&key_str) {
                    val = Val::Closure(Rc::new(Closure {
                        id: c.id,
                        body: c.body.clone(),
                        upvals: c.upvals.clone(),
                        tag: Some(ClosureTag::VmFactory(key_str.clone())),
                    }));
                } else if native_keys.contains_key(&key_str) {
                    if let Some(knum) = key_val.as_i64() {
                        if knum <= -1000 && knum >= -2000 {
                            self.has_synth_native_factories = true;
                        }
                    }
                    val = Val::Closure(Rc::new(Closure {
                        id: c.id,
                        body: c.body.clone(),
                        upvals: c.upvals.clone(),
                        tag: Some(ClosureTag::NativeFactory(key_str.clone())),
                    }));
                } else {
                    val = Val::Closure(c);
                }
            }
            tbl.raw_set(key_val, val).map_err(EvalError::Runtime)?;
        }

        self.outer_table_id = id;
        Ok(Rc::new(RefCell::new(tbl)))
    }

    pub fn deep_clone_with(&self, cloner: &mut DeepCloner) -> Self {
        let globals = self
            .globals
            .iter()
            .map(|(k, v)| (k.clone(), cloner.clone_val(v)))
            .collect();
        let captured_protos = self
            .captured_protos
            .iter()
            .map(|cp| RawProtoCapture {
                id: cp.id,
                kind: cp.kind,
                factory_key: cp.factory_key.clone(),
                factory_args: cp.factory_args.iter().map(|v| cloner.clone_val(v)).collect(),
                curried_closure_id: cp.curried_closure_id,
                curried_val: cloner.clone_val(&cp.curried_val),
                upval_args: cp
                    .upval_args
                    .as_ref()
                    .map(|vs| vs.iter().map(|v| cloner.clone_val(v)).collect()),
                was_invoked: cp.was_invoked,
                instance_closure_ids: cp.instance_closure_ids.clone(),
            })
            .collect();
        let chunk_tables = self
            .chunk_tables
            .iter()
            .map(|t| cloner.clone_table(t))
            .collect();
        Self {
            globals,
            next_obj_id: self.next_obj_id,
            steps: self.steps,
            max_steps: self.max_steps,
            captured_protos,
            closure_to_proto: self.closure_to_proto.clone(),
            halt_on_user_proto: self.halt_on_user_proto,
            chunk_decryptor_keys: self.chunk_decryptor_keys.clone(),
            user_jit_keys: self.user_jit_keys.clone(),
            chunk_decrypted: self.chunk_decrypted,
            user_proto_ids: self.user_proto_ids.clone(),
            trace_events: self.trace_events.clone(),
            vm_factory_keys: self.vm_factory_keys.clone(),
            native_factory_keys: self.native_factory_keys.clone(),
            chunk_tables,
            outer_table_id: self.outer_table_id,
            has_synth_native_factories: self.has_synth_native_factories,
            compiled_cache: self.compiled_cache.clone(),
            upval_resolve_cache: FxHashMap::default(),
            bc_slots: Vec::with_capacity(256),
            bc_stack: Vec::with_capacity(256),
        }
    }
}

/// Cycle-safe deep cloner for Stage-2 pure-data graphs (`LuaTable`, `Val::Buf`, `Closure`, upval cells).
#[derive(Default)]
pub struct DeepCloner {
    tables: FxHashMap<usize, Rc<RefCell<LuaTable>>>,
    buffers: FxHashMap<usize, Rc<RefCell<Vec<u8>>>>,
    upval_cells: FxHashMap<usize, Rc<RefCell<Val>>>,
    closures: FxHashMap<usize, Rc<Closure>>,
    for_coros: FxHashMap<usize, Rc<RefCell<ForCoroutine>>>,
}

impl DeepCloner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clone_table(&mut self, tbl: &Rc<RefCell<LuaTable>>) -> Rc<RefCell<LuaTable>> {
        let ptr = Rc::as_ptr(tbl) as usize;
        if let Some(existing) = self.tables.get(&ptr) {
            return existing.clone();
        }
        let id = tbl.borrow().id;
        let out = Rc::new(RefCell::new(LuaTable::new(id)));
        self.tables.insert(ptr, out.clone());

        let (snap, mt_orig) = {
            let b = tbl.borrow();
            (b.snapshot(), b.metatable.clone())
        };
        let array = snap.array.iter().map(|v| self.clone_val(v)).collect();
        let entries = snap
            .entries
            .iter()
            .map(|(hk, kv, vv)| (hk.clone(), self.clone_val(kv), self.clone_val(vv)))
            .collect();
        let metatable = mt_orig.as_ref().map(|m| self.clone_table(m));
        {
            let mut ob = out.borrow_mut();
            ob.array = array;
            ob.entries = entries;
            ob.int_index = snap.int_index;
            ob.str_index = snap.str_index;
            ob.other_index = snap.other_index;
            ob.metatable = metatable;
        }
        out
    }

    fn clone_upval_cell(&mut self, cell: &Rc<RefCell<Val>>) -> Rc<RefCell<Val>> {
        let ptr = Rc::as_ptr(cell) as usize;
        if let Some(existing) = self.upval_cells.get(&ptr) {
            return existing.clone();
        }
        let out = Rc::new(RefCell::new(Val::Nil));
        self.upval_cells.insert(ptr, out.clone());
        let orig = cell.borrow().clone();
        *out.borrow_mut() = self.clone_val(&orig);
        out
    }

    fn clone_closure(&mut self, c: &Rc<Closure>) -> Rc<Closure> {
        let ptr = Rc::as_ptr(c) as usize;
        if let Some(existing) = self.closures.get(&ptr) {
            return existing.clone();
        }
        let upvals = c
            .upvals
            .iter()
            .map(|(n, cell)| (n.clone(), self.clone_upval_cell(cell)))
            .collect();
        let out = Rc::new(Closure {
            id: c.id,
            body: c.body.clone(),
            upvals,
            tag: c.tag.clone(),
        });
        self.closures.insert(ptr, out.clone());
        out
    }

    fn clone_buf(&mut self, buf: &Rc<RefCell<Vec<u8>>>) -> Rc<RefCell<Vec<u8>>> {
        let ptr = Rc::as_ptr(buf) as usize;
        if let Some(existing) = self.buffers.get(&ptr) {
            return existing.clone();
        }
        let out = Rc::new(RefCell::new(buf.borrow().clone()));
        self.buffers.insert(ptr, out.clone());
        out
    }

    fn clone_for_coro(&mut self, fc: &Rc<RefCell<ForCoroutine>>) -> Rc<RefCell<ForCoroutine>> {
        let ptr = Rc::as_ptr(fc) as usize;
        if let Some(existing) = self.for_coros.get(&ptr) {
            return existing.clone();
        }
        let (id, is_wrapped, st) = {
            let b = fc.borrow();
            (b.id, b.is_wrapped, b.state.clone())
        };
        let out = Rc::new(RefCell::new(ForCoroutine {
            id,
            state: ForCoroState::Init,
            is_wrapped,
        }));
        self.for_coros.insert(ptr, out.clone());
        let new_state = match st {
            ForCoroState::Init => ForCoroState::Init,
            ForCoroState::Dead => ForCoroState::Dead,
            ForCoroState::Active { iter, state, ctrl } => ForCoroState::Active {
                iter: Box::new(self.clone_val(&iter)),
                state: Box::new(self.clone_val(&state)),
                ctrl: Box::new(self.clone_val(&ctrl)),
            },
        };
        out.borrow_mut().state = new_state;
        out
    }

    pub fn clone_val(&mut self, v: &Val) -> Val {
        match v {
            Val::Nil => Val::Nil,
            Val::Bool(b) => Val::Bool(*b),
            Val::Num(n) => Val::Num(*n),
            Val::Str(s) => Val::Str(s.clone()),
            Val::Buf(id, b) => Val::Buf(*id, self.clone_buf(b)),
            Val::Table(t) => Val::Table(self.clone_table(t)),
            Val::Closure(c) => Val::Closure(self.clone_closure(c)),
            Val::Builtin(b) => Val::Builtin(*b),
            Val::ForCoro(fc) => Val::ForCoro(self.clone_for_coro(fc)),
            Val::Roblox(r) => Val::Roblox(r.clone()),
            Val::HostFn(id, n) => Val::HostFn(*id, n),
            Val::Thread(id, w) => Val::Thread(*id, *w),
            Val::Userdata(id, ty, t) => Val::Userdata(*id, ty, self.clone_table(t)),
            Val::EnvSentinel => Val::EnvSentinel,
        }
    }
}

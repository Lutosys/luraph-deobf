pub mod roblox_env;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::OnceLock;

use crate::cfg::smc::{apply_dynamic_unpack, apply_lazy_buf_xor, apply_xorshift29};
use crate::deser::builtins::{arg_num, to_u32};
use crate::deser::extract::Stage2Session;
use crate::deser::value::{TableKeyVal, TableSnapshot};
use crate::deser::{
    BuiltinId, Closure, ClosureTag, EvalError, EvalHost, Evaluator, LuaTable, ProtoId,
    RawProtoKind, Val,
};
use crate::fast_hash::{FxHashMap, FxHashSet};
use crate::ir::{ConstVal, IrBinOp, IrUnOp};
use crate::luau::ast::BinOp;
use crate::vm::lifter::LiftedDispatcher;
use crate::vm::{
    LiftedVmFactory, TmplCallArgs, TmplCallRets, TmplCond, TmplOp, TmplReturnVals, TmplTerm,
    TmplVal, UpvalKindMap, VmHandlerSemantics,
};

use self::roblox_env::{HostFnKind, RobloxEnv};

const LUAI_MAXCALLS: usize = 20_000;
const LUAI_ERRFUNC_EXTRA: usize = 2_500;
const LUAI_MAXCCALLS: usize = 200;
// Effectively infinite: Stage-2.5 bootstrap execution is not cut off at 5,000,001 steps.
const MAX_VM_STEPS: u64 = u64::MAX;
const SELF_WIPE_THRESHOLD: u32 = 256;
const SELF_WIPE_ERR_PREFIX: &str = "anti-dump self-destruct trap: ";

fn dbg_in_step_range(step: u64) -> bool {
    static DBG_STEP_RANGE: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    match *DBG_STEP_RANGE.get_or_init(|| {
        std::env::var("LURAPH_DBG_STEP_RANGE").ok().and_then(|s| {
            let (a, b) = s.split_once("..")?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        })
    }) {
        Some((lo, hi)) => step >= lo && step <= hi,
        None => false,
    }
}

fn dbg_val_short(v: &Val) -> String {
    match v {
        Val::Nil => "nil".into(),
        Val::Bool(b) => format!("bool({})", b),
        Val::Num(n) => format!("num({})", n),
        Val::Str(s) => format!(
            "str({:?})",
            String::from_utf8_lossy(&s[..s.len().min(48)])
        ),
        Val::Userdata(id, ty, _) => format!("ud({}#{})", ty, id),
        Val::HostFn(id, n) => format!("hostfn({}#{})", n, id),
        Val::Builtin(b) => format!("builtin({:?})", b),
        Val::Roblox(r) => format!("rbx({:?})", r),
        Val::Table(t) => format!("tbl(#{}, arr={})", t.borrow().id, t.borrow().array.len()),
        Val::Closure(c) => format!("clos(#{})", c.id),
        other => other.type_name().to_string(),
    }
}

/// Roblox `BindableFunction:Invoke` crosses the Luau/Reflection Variant boundary:
/// tables are deep-copied (without metatables), buffers are cloned by value,
/// Lua functions are dropped (`nil`), and Instance/primitive values keep identity/value.
fn deep_copy_bindable_val(
    ev: &mut Evaluator,
    val: &Val,
    ancestors: &mut Vec<u64>,
    depth: usize,
) -> Val {
    match val {
        Val::Table(t) => {
            let tid = t.borrow().id;
            if depth >= 64 || ancestors.contains(&tid) {
                return Val::Nil;
            }
            ancestors.push(tid);
            let (arr_snap, ent_snap): (Vec<Val>, Vec<(Val, Val)>) = {
                let tb = t.borrow();
                let a = tb.array.clone();
                let e = tb
                    .entries
                    .iter()
                    .filter(|(_, _, v)| !matches!(v, Val::Nil))
                    .map(|(_, k, v)| (k.clone(), v.clone()))
                    .collect();
                (a, e)
            };
            let new_id = ev.next_id();
            let mut new_tbl = LuaTable::new(new_id);
            for (idx, v) in arr_snap.iter().enumerate() {
                if !matches!(v, Val::Nil) {
                    let cv = deep_copy_bindable_val(ev, v, ancestors, depth + 1);
                    if !matches!(cv, Val::Nil) {
                        let _ = new_tbl.raw_set(Val::Num((idx + 1) as f64), cv);
                    }
                }
            }
            for (k, v) in &ent_snap {
                let ck = deep_copy_bindable_val(ev, k, ancestors, depth + 1);
                let cv = deep_copy_bindable_val(ev, v, ancestors, depth + 1);
                if !matches!(ck, Val::Nil) && !matches!(cv, Val::Nil) {
                    let _ = new_tbl.raw_set(ck, cv);
                }
            }
            ancestors.pop();
            Val::Table(Rc::new(RefCell::new(new_tbl)))
        }
        Val::Buf(_, b) => Val::Buf(ev.next_id(), Rc::new(RefCell::new(b.borrow().clone()))),
        Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _) => Val::Nil,
        other => other.clone(),
    }
}

fn is_sandbox_halt_err(err: &EvalError) -> bool {
    match err {
        EvalError::UserEntryReached(_) | EvalError::StepLimitExceeded => true,
        EvalError::Runtime(msg) => {
            (msg.starts_with("remote HTTP request blocked (") && !msg.contains("<unknown>"))
                || msg.starts_with(SELF_WIPE_ERR_PREFIX)
        }
        _ => false,
    }
}

fn is_buffer_write_builtin(bid: BuiltinId) -> bool {
    matches!(
        bid,
        BuiltinId::BufferWritei8
            | BuiltinId::BufferWriteu8
            | BuiltinId::BufferWritei16
            | BuiltinId::BufferWriteu16
            | BuiltinId::BufferWritei32
            | BuiltinId::BufferWriteu32
            | BuiltinId::BufferWritef32
            | BuiltinId::BufferWritef64
            | BuiltinId::BufferWritestring
            | BuiltinId::BufferFill
            | BuiltinId::BufferWritebits
    )
}

/// Runtime-observed `JumpReg` target PCs and decryption keys recorded during Stage-2.5 execution:
/// `(proto_id, disp_id, pc) -> Vec<(raw_target_int, [key0, key1])>` where `next_pc = raw_target_int + 1`.
pub type JumpRegHints = HashMap<(ProtoId, u32, usize), Vec<(i64, [Option<u32>; 3])>>;

/// Runtime hints harvested from Stage-2.5 Chunk-1 execution to guide Stage-4 CFG recovery on fallback.
#[derive(Debug, Default, Clone)]
pub struct FallbackHints {
    pub jump_regs: JumpRegHints,
    pub dyn_keys: HashMap<(ProtoId, usize), [Option<u32>; 3]>,
}

impl FallbackHints {
    pub fn is_empty(&self) -> bool {
        self.jump_regs.is_empty() && self.dyn_keys.is_empty()
    }

    pub fn merge(&mut self, other: FallbackHints) {
        for (k, vs) in other.jump_regs {
            let ent = self.jump_regs.entry(k).or_default();
            for v in vs {
                if !ent.contains(&v) && ent.len() < 512 {
                    ent.push(v);
                }
            }
        }
        for (k, v) in other.dyn_keys {
            self.dyn_keys.entry(k).or_insert(v);
        }
    }
}

#[derive(Debug)]
pub struct UnpackReport {
    pub user_root_proto_id: ProtoId,
    pub user_root_closure: Val,
    pub user_root_args: Vec<Val>,
    pub user_chunk_id: Option<u64>,
    pub chunk1_id: u64,
    pub bootstrap_chunks: HashSet<u64>,
    pub vm_steps: u64,
    pub bootstrap_proto_ids: HashSet<ProtoId>,
}

#[derive(Debug, Clone)]
pub enum UnpackError {
    NoSecondChunk,
    RemoteLoader {
        endpoint: String,
        vm_steps: u64,
    },
    TamperDetected(String),
    Runtime(String),
    StepLimitExceeded(u64),
}

impl std::fmt::Display for UnpackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UnpackError::NoSecondChunk => write!(f, "no second chunk (single-layer sample)"),
            UnpackError::RemoteLoader { endpoint, vm_steps } => write!(
                f,
                "remote key-gated loader ({} after {} steps; payload fetched remotely)",
                endpoint, vm_steps
            ),
            UnpackError::TamperDetected(s) => write!(f, "anti-tamper trap triggered: {}", s),
            UnpackError::Runtime(s) => write!(f, "Stage-2.5 unpack error: {}", s),
            UnpackError::StepLimitExceeded(n) => {
                write!(f, "Stage-2.5 step limit exceeded after {} steps", n)
            }
        }
    }
}

struct VmProtoRuntime {
    factory_key: String,
    factory_idx: usize,
    cols: [Vec<i64>; 4],
    int_col_tables: [Option<Rc<RefCell<LuaTable>>>; 4],
    const_cols: [Option<Rc<RefCell<LuaTable>>>; 4],
    chunk_tbl: Option<Rc<RefCell<LuaTable>>>,
    chunk_id: u64,
    entry_pc: usize,
    init_disp: u32,
    stack_size: usize,
    init_keys: [Option<u32>; 3],
}

#[derive(Clone)]
enum ForFrameState {
    Num {
        idx: f64,
        limit: f64,
        step: f64,
        first: bool,
    },
    Gen {
        iter: Val,
        state: Val,
        ctrl: Val,
    },
}

struct VmFrame {
    proto_id: ProtoId,
    factory_idx: usize,
    rt: Rc<RefCell<VmProtoRuntime>>,
    disp_id: u32,
    pc: usize,
    keys: [Option<u32>; 3],
    regs: Rc<RefCell<LuaTable>>,
    upvals: Val,
    varargs: Vec<Val>,
    open_upvals: FxHashMap<u32, Rc<RefCell<LuaTable>>>,
    vararg_upvals: Vec<(u32, u32, Rc<RefCell<LuaTable>>)>,
    for_stack: Vec<ForFrameState>,
    pending_call: Option<(TmplCallRets, u32, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoroStatus {
    Suspended,
    Running,
    Normal,
    Dead,
}

/// State for a coroutine whose entry is a plain (non-VM) interpreter closure.
/// The AST evaluator is not resumable, so we run such a body eagerly once,
/// capturing every `coroutine.yield(...)` call (which returns no values to the
/// body), and then replay the captured yields on successive resumes.
#[derive(Default)]
struct AstCoroState {
    yields: Vec<Vec<Val>>,
    final_vals: Vec<Val>,
    next_yield: usize,
    captured: bool,
    finished: bool,
    deferred_err: Option<EvalError>,
}

struct LuaCoro {
    status: CoroStatus,
    entry_func: Val,
    started: bool,
    frames: Vec<VmFrame>,
    debug_stack: Vec<Val>,
    call_depth: usize,
    c_call_depth: usize,
    max_calls: usize,
    ast_eager: Option<AstCoroState>,
}


pub struct BootstrapVm<'a> {
    pub lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    factory_vec: Vec<&'a LiftedVmFactory>,
    factory_key_to_idx: FxHashMap<String, usize>,
    pub outer_table: Rc<RefCell<LuaTable>>,
    pub outer_roles: HashMap<String, crate::deser::OuterEntryRole>,
    pub env: RobloxEnv,
    pub chunk1_id: u64,
    pub bootstrap_chunks: HashSet<u64>,
    pub vm_steps: u64,
    pub max_vm_steps: u64,
    /// When true, calling ANY VM proto whose `chunk_id != chunk1_id` halts immediately with `UserEntryReached`.
    pub enforce_user_halt: bool,
    /// Permit `loadstring` while executing a precheck-authorized Chunk #2 continuation.
    pub allow_loadstring: bool,
    pub user_root_captured: Option<(ProtoId, Val, Option<u64>, Vec<Val>)>,
    /// Cached per-proto runtime tables (shared across recursive calls so SMC persists!)
    proto_cache: FxHashMap<ProtoId, Rc<RefCell<VmProtoRuntime>>>,
    /// Per-instance upvals & l2 keys extracted from `ProtoCurried` instantiation
    inst_l2_args: FxHashMap<u64, Vec<Val>>,
    /// Guard set preventing double-XOR on `LazyBufferXor`
    pub(crate) decrypted_consts: FxHashSet<(u64, i64)>,
    /// Guard set preventing double-decrypt on `XorshiftBlockDecrypt`
    xorshift_done: FxHashSet<(ProtoId, usize)>,
    /// Memoized lazy constant lookups
    const_pool_cache: FxHashMap<(u64, i64, Option<TableKeyVal>), Val>,
    /// Coroutines table & active coroutine stack
    coros: FxHashMap<u64, LuaCoro>,
    active_coro: u64,
    coro_call_chain: Vec<u64>,
    /// Diagnostic state
    pub last_diag: String,
    pub recent_pcs: VecDeque<(ProtoId, u32, usize, u32)>,
    pub recent_nil_lookups: Vec<String>,
    /// Runtime-resolved `JumpReg` targets & dynamic unpack keys observed during Chunk-1 execution
    pub observed_jump_regs: JumpRegHints,
    pub observed_dyn_keys: HashMap<(ProtoId, usize), [Option<u32>; 3]>,
    /// Anti-dump self-destruct wiper tracking (VM int-column tables & Chunk-1 buffers)
    int_col_table_ids: FxHashSet<u64>,
    chunk1_buf_ids: FxHashSet<u64>,
    self_wipe_writes: u32,
    /// Optional buffer id protected against any VM write during brute-force descriptor probing
    /// (halts immediately on the first destructive write from anti-tamper traps like `fn10`).
    pub brute_guard_buf_id: Option<u64>,
    /// When true, halt immediately with `__PROBE_DYN_SALT__:<cid>` if a `DynamicOpUnpack`
    /// unpacks an unknown `salt_const_id` that is actually consumed (opcode col or read operand col).
    pub probe_unknown_salt: bool,
    /// Records runtime `disp_id` targets that matched `UNRESOLVED_DISP_ID` (per factory_key).
    pub observed_disp_aliases: HashMap<String, u32>,
    /// Optional distinct `(proto_id, disp_id, pc)` tracker for salt candidate scoring.
    pub visited_pcs: Option<FxHashSet<(ProtoId, u32, usize)>>,
    /// Builtins parked at synthetic negative slots (`-2000..-1000`) when an external hoisted
    /// `consts` table obscured their real outer-table integer keys.
    unassigned_rt_builtins: Vec<BuiltinId>,
    deferred_rt_slots: FxHashMap<u64, i64>,
    pub resolved_rt_builtins: HashMap<i64, BuiltinId>,
    /// Probe mode: capture pristine copies of user-proto int-column tables before runtime SMC
    /// mutates them, so static Stage-4 lifting can re-apply SMC cleanly afterwards.
    probe_snapshot_cols: bool,
    snapshot_target_chunk: Option<u64>,
    probe_col_snapshots: Vec<(Rc<RefCell<LuaTable>>, TableSnapshot)>,
    probe_snapshotted_ids: FxHashSet<u64>,
    /// Live Lua tables/closures harvested from suspended VM frames during probing, scanned by
    /// `probe_explore_closures` so local-only feature modules/callbacks are reachable.
    probe_scan_roots: Vec<Val>,
}

fn trusted_user_closure(
    ev: &Evaluator,
    c: &Rc<Closure>,
    root_pid_opt: Option<ProtoId>,
) -> bool {
    if let Some(&pid) = ev.closure_to_proto.get(&c.id) {
        if Some(pid) == root_pid_opt {
            return false;
        }
        if let Some(root) = root_pid_opt {
            if pid < root {
                return false;
            }
        }
        if let Some(cap) = ev.captured_protos.get(pid) {
            return cap.kind == crate::deser::RawProtoKind::Vm;
        }
    }
    false
}

impl<'a> BootstrapVm<'a> {
    pub fn new(
        session: &mut Stage2Session,
        lifted_factories: &'a HashMap<String, LiftedVmFactory>,
        chunk1_id: u64,
    ) -> Self {
        let env = RobloxEnv::new(&mut session.evaluator);
        let main_coro_id = session.evaluator.next_id();
        let mut coros = FxHashMap::default();
        coros.insert(
            main_coro_id,
            LuaCoro {
                status: CoroStatus::Running,
                entry_func: Val::Nil,
                started: true,
                frames: Vec::with_capacity(64),
                debug_stack: Vec::with_capacity(64),
                call_depth: 0,
                c_call_depth: 0,
                max_calls: LUAI_MAXCALLS,
                ast_eager: None,
            },
        );
        let mut factory_vec: Vec<&'a LiftedVmFactory> = Vec::with_capacity(lifted_factories.len());
        let mut factory_key_to_idx: FxHashMap<String, usize> = FxHashMap::default();
        for (k, fac) in lifted_factories {
            let idx = factory_vec.len();
            factory_vec.push(fac);
            factory_key_to_idx.insert(k.clone(), idx);
        }
        let mut unassigned_rt_builtins = Vec::new();
        {
            let ob = session.outer_table.borrow();
            let mut assigned_pos: HashSet<BuiltinId> = HashSet::new();
            for (idx, val) in ob.array.iter().enumerate() {
                let _ = idx;
                if let Val::Builtin(bid) = val {
                    assigned_pos.insert(*bid);
                }
            }
            for (hk, _, val) in &ob.entries {
                if let (TableKeyVal::Int(k), Val::Builtin(bid)) = (hk, val) {
                    if *k > 0 {
                        assigned_pos.insert(*bid);
                    }
                }
            }
            for (hk, _, val) in &ob.entries {
                if let (TableKeyVal::Int(k), Val::Builtin(bid)) = (hk, val) {
                    if *k <= -1000
                        && *k >= -2000
                        && !assigned_pos.contains(bid)
                        && !unassigned_rt_builtins.contains(bid)
                    {
                        unassigned_rt_builtins.push(*bid);
                    }
                }
            }
        }
        Self {
            lifted_factories,
            factory_vec,
            factory_key_to_idx,
            outer_table: session.outer_table.clone(),
            outer_roles: session.outer_roles.clone(),
            env,
            chunk1_id,
            bootstrap_chunks: {
                let mut s = HashSet::new();
                s.insert(chunk1_id);
                s
            },
            vm_steps: 0,
            max_vm_steps: MAX_VM_STEPS,
            enforce_user_halt: true,
        allow_loadstring: false,
            user_root_captured: None,
            proto_cache: FxHashMap::default(),
            inst_l2_args: FxHashMap::default(),
            decrypted_consts: FxHashSet::default(),
            xorshift_done: FxHashSet::default(),
            const_pool_cache: FxHashMap::default(),
            coros,
            active_coro: main_coro_id,
            coro_call_chain: Vec::new(),
            last_diag: String::new(),
            recent_pcs: VecDeque::with_capacity(34),
            recent_nil_lookups: Vec::with_capacity(16),
            observed_jump_regs: HashMap::new(),
            observed_dyn_keys: HashMap::new(),
            int_col_table_ids: FxHashSet::default(),
            chunk1_buf_ids: FxHashSet::default(),
            self_wipe_writes: 0,
            brute_guard_buf_id: None,
            probe_unknown_salt: false,
            observed_disp_aliases: HashMap::new(),
            visited_pcs: None,
            unassigned_rt_builtins,
            deferred_rt_slots: FxHashMap::default(),
            resolved_rt_builtins: HashMap::new(),
            probe_snapshot_cols: false,
            snapshot_target_chunk: None,
            probe_col_snapshots: Vec::new(),
            probe_snapshotted_ids: FxHashSet::default(),
            probe_scan_roots: Vec::new(),
        }
    }

    fn record_self_wipe_write(&mut self, _kind: &str, _k: &Val, _old_v: &Val, _new_v: &Val) -> Result<(), EvalError> {
        self.self_wipe_writes = self.self_wipe_writes.saturating_add(1);
                if self.self_wipe_writes >= SELF_WIPE_THRESHOLD {
                        let key_globals: Vec<String> = self
                .recent_nil_lookups
                .iter()
                .filter_map(|entry| {
                    let name = entry.strip_prefix("G[")?.split(']').next()?;
                    if matches!(
                        name,
                        "LUAW_DATA" | "ACTIVE_KEY" | "script_key" | "luaw_key" | "SCRIPT_KEY"
                    ) {
                        Some(name.to_string())
                    } else {
                        None
                    }
                })
                .collect();
            let detail = if key_globals.is_empty() {
                format!(
                    "{}VM bytecode/buffer wiper triggered ({} destructive writes at {} steps)",
                    SELF_WIPE_ERR_PREFIX, self.self_wipe_writes, self.vm_steps
                )
            } else {
                format!(
                    "{}key-gated VM bytecode/buffer wiper triggered (missing external globals [{}]; {} destructive writes at {} steps)",
                    SELF_WIPE_ERR_PREFIX,
                    key_globals.join(", "),
                    self.self_wipe_writes,
                    self.vm_steps
                )
            };
            return Err(EvalError::Runtime(detail));
        }
        Ok(())
    }

    #[inline]
    fn cur_coro(&self) -> Result<&LuaCoro, EvalError> {
        self.coros
            .get(&self.active_coro)
            .ok_or_else(|| EvalError::Runtime("missing active coroutine".into()))
    }

    #[inline]
    fn cur_coro_mut(&mut self) -> Result<&mut LuaCoro, EvalError> {
        self.coros
            .get_mut(&self.active_coro)
            .ok_or_else(|| EvalError::Runtime("missing active coroutine".into()))
    }

    #[inline]
    fn coro_mut(&mut self, cid: u64) -> Result<&mut LuaCoro, EvalError> {
        self.coros
            .get_mut(&cid)
            .ok_or_else(|| EvalError::Runtime(format!("missing coroutine #{}", cid)))
    }

    #[inline]
    fn top_frame(&self) -> Result<&VmFrame, EvalError> {
        self.cur_coro()?
            .frames
            .last()
            .ok_or_else(|| EvalError::Runtime("empty VM frame stack".into()))
    }

    #[inline]
    fn top_frame_mut(&mut self) -> Result<&mut VmFrame, EvalError> {
        self.cur_coro_mut()?
            .frames
            .last_mut()
            .ok_or_else(|| EvalError::Runtime("empty VM frame stack".into()))
    }

    #[inline]
    fn pop_frame(&mut self) -> Result<VmFrame, EvalError> {
        self.cur_coro_mut()?
            .frames
            .pop()
            .ok_or_else(|| EvalError::Runtime("empty VM frame stack on pop".into()))
    }

    #[inline]
    fn proto_rt(&self, pid: ProtoId) -> Result<Rc<RefCell<VmProtoRuntime>>, EvalError> {
        self.proto_cache
            .get(&pid)
            .cloned()
            .ok_or_else(|| EvalError::Runtime(format!("missing cached runtime for proto #{}", pid)))
    }

    #[inline]
    fn factory_by_idx(&self, idx: usize) -> Result<&'a LiftedVmFactory, EvalError> {
        self.factory_vec
            .get(idx)
            .copied()
            .ok_or_else(|| EvalError::Runtime(format!("missing lifted VM factory idx {}", idx)))
    }

    fn chunk_id_of_proto(&self, ev: &Evaluator, pid: ProtoId) -> Option<u64> {
        let cap = ev.captured_protos.get(pid)?;
        let fac = self.lifted_factories.get(&cap.factory_key)?;
        let cidx = fac.roles.chunk_arg_idx?;
        match cap.factory_args.get(cidx) {
            Some(Val::Table(t)) => Some(t.borrow().id),
            _ => None,
        }
    }

    fn snapshot_proto_cols_if_needed(&mut self, ev: &Evaluator, pid: ProtoId) {
        if !self.probe_snapshot_cols {
            return;
        }
        let Some(cap) = ev.captured_protos.get(pid) else {
            return;
        };
        let Some(fac) = self.lifted_factories.get(&cap.factory_key) else {
            return;
        };
        let chunk_id = fac
            .roles
            .chunk_arg_idx
            .and_then(|aidx| match cap.factory_args.get(aidx) {
                Some(Val::Table(t)) => Some(t.borrow().id),
                _ => None,
            })
            .unwrap_or(0);
        let should_snap = match self.snapshot_target_chunk {
            Some(target_cid) => chunk_id == target_cid,
            None => !self.bootstrap_chunks.contains(&chunk_id),
        };
        if !should_snap {
            return;
        }
        let mut to_snap: Vec<Rc<RefCell<LuaTable>>> = Vec::new();
        for c in 0..4 {
            if let Some(aidx) = fac.roles.int_col_arg_idx[c] {
                if let Some(Val::Table(tbl)) = cap.factory_args.get(aidx) {
                    to_snap.push(tbl.clone());
                }
            }
        }
        for tbl in to_snap {
            let tid = tbl.borrow().id;
            if self.probe_snapshotted_ids.insert(tid) {
                self.probe_col_snapshots
                    .push((tbl.clone(), tbl.borrow().snapshot()));
            }
        }
    }

    fn get_or_build_proto_rt(
        &mut self,
        ev: &Evaluator,
        pid: ProtoId,
    ) -> Result<Rc<RefCell<VmProtoRuntime>>, EvalError> {
        if let Some(rt) = self.proto_cache.get(&pid) {
            return Ok(rt.clone());
        }
        let cap = ev
            .captured_protos
            .get(pid)
            .ok_or_else(|| EvalError::Runtime(format!("unknown proto #{}", pid)))?;
        let fac_idx = self
            .factory_key_to_idx
            .get(&cap.factory_key)
            .copied()
            .ok_or_else(|| EvalError::Runtime(format!("missing factory '{}'", cap.factory_key)))?;
        let fac = self.factory_by_idx(fac_idx)?;
        let roles = &fac.roles;

        let mut cols: [Vec<i64>; 4] = Default::default();
        let mut int_col_tables: [Option<Rc<RefCell<LuaTable>>>; 4] = [None, None, None, None];
        for c in 0..4 {
            if let Some(aidx) = roles.int_col_arg_idx[c] {
                if let Some(v) = cap.factory_args.get(aidx) {
                    cols[c] = extract_int_col_fast(v);
                    if let Val::Table(t) = v {
                        int_col_tables[c] = Some(t.clone());
                    }
                }
            }
        }
        let mut const_cols: [Option<Rc<RefCell<LuaTable>>>; 4] = [None, None, None, None];
        for c in 0..4 {
            if let Some(aidx) = roles.const_col_arg_idx[c] {
                if let Some(Val::Table(t)) = cap.factory_args.get(aidx) {
                    const_cols[c] = Some(t.clone());
                }
            }
        }
        let chunk_tbl = roles.chunk_arg_idx.and_then(|aidx| {
            if let Some(Val::Table(t)) = cap.factory_args.get(aidx) {
                Some(t.clone())
            } else {
                None
            }
        });
        let chunk_id = chunk_tbl.as_ref().map(|t| t.borrow().id).unwrap_or(0);
        let should_snap = self.probe_snapshot_cols
            && match self.snapshot_target_chunk {
                Some(target_cid) => chunk_id == target_cid,
                None => !self.bootstrap_chunks.contains(&chunk_id),
            };
        if should_snap {
            for tbl_opt in &int_col_tables {
                if let Some(tbl) = tbl_opt {
                    let tid = tbl.borrow().id;
                    if self.probe_snapshotted_ids.insert(tid) {
                        self.probe_col_snapshots
                            .push((tbl.clone(), tbl.borrow().snapshot()));
                    }
                }
            }
        }
        let entry_pc = roles
            .entry_pc_arg_idx
            .and_then(|aidx| cap.factory_args.get(aidx)?.as_i64())
            .map(|n| n.max(1) as usize)
            .unwrap_or(1);
        let init_disp = roles
            .init_disp_arg_idx
            .and_then(|aidx| cap.factory_args.get(aidx)?.as_i64())
            .map(|n| n as u32)
            .filter(|d| fac.dispatchers.contains_key(d))
            .unwrap_or_else(|| {
                if fac.dispatchers.contains_key(&0) {
                    0
                } else {
                    fac.dispatchers.keys().copied().next().unwrap_or(0)
                }
            });
        if std::env::var("LURAPH_DBG_C2_ERR").is_ok() && pid == 168 {
            eprintln!("[DBG PID168 RT] init_disp_arg_idx={:?} raw_arg={:?} init_disp={} entry_pc={:?} fac={} disps={:?}", roles.init_disp_arg_idx, roles.init_disp_arg_idx.and_then(|i| cap.factory_args.get(i)), init_disp, roles.entry_pc_arg_idx.and_then(|i| cap.factory_args.get(i)), fac.factory_key, fac.dispatchers.keys().collect::<Vec<_>>());
            for c in 0..4 {
                let vals: Vec<i64> = (780..=795).map(|p| cols[c].get(p).copied().unwrap_or(-999)).collect();
                eprintln!("[DBG PID168 INITCOL{}] len={} vals780..795={:?}", c, cols[c].len(), vals);
            }
            let mut rv: Vec<(String, String)> = roles.var_roles.iter().map(|(k,v)| (k.clone(), format!("{:?}", v))).collect();
            rv.sort();
            eprintln!("[DBG PID168 ROLES] {:?}", rv);
        }
        let stack_size = roles
            .stack_size_arg_idx
            .and_then(|aidx| cap.factory_args.get(aidx)?.as_i64())
            .map(|n| (n.clamp(16, 4096)) as usize)
            .unwrap_or(256);

        let mut init_keys = [None, None, None];
        if let Some(karg) = roles.keys_arg_idx {
            if let Some(Val::Table(kt)) = cap.factory_args.get(karg) {
                let kb = kt.borrow();
                if let Some(v0) = kb.raw_get_int(1).as_i64() {
                    init_keys[0] = Some(v0 as u32);
                }
                if let Some(v1) = kb.raw_get_int(2).as_i64() {
                    init_keys[1] = Some(v1 as u32);
                }
            }
        }

        for tbl_opt in &int_col_tables {
            if let Some(ref tbl) = tbl_opt {
                self.int_col_table_ids.insert(tbl.borrow().id);
            }
        }
        if self.bootstrap_chunks.contains(&chunk_id) {
            if let Some(ref ct) = chunk_tbl {
                let ctb = ct.borrow();
                for v in ctb
                    .array
                    .iter()
                    .chain(ctb.entries.iter().map(|(_, _, v)| v))
                {
                    if let Val::Buf(bid, _) = v {
                        self.chunk1_buf_ids.insert(*bid);
                    }
                }
            }
        }

        let rt = Rc::new(RefCell::new(VmProtoRuntime {
            factory_key: cap.factory_key.clone(),
            factory_idx: fac_idx,
            cols,
            int_col_tables,
            const_cols,
            chunk_tbl,
            chunk_id,
            entry_pc,
            init_disp,
            stack_size,
            init_keys,
        }));
        self.proto_cache.insert(pid, rt.clone());
        Ok(rt)
    }

    fn resolve_closure_l2_state(
        &self,
        ev: &Evaluator,
        closure: &Closure,
        pid: ProtoId,
        rt: &VmProtoRuntime,
    ) -> (Val, [Option<u32>; 3]) {
        let Some(fac) = self.lifted_factories.get(&rt.factory_key) else {
            return (Val::Nil, rt.init_keys);
        };
        let roles = &fac.roles;
        let mut keys = rt.init_keys;
        let mut upvals = Val::Nil;

        // Priority 1: recorded per-instance l2 args (exact upvals table per closure instance!)
        let l2_opt = self
            .inst_l2_args
            .get(&closure.id)
            .or_else(|| ev.captured_protos.get(pid).and_then(|c| c.upval_args.as_ref()));

        if let Some(l2) = l2_opt {
            if let Some(uidx) = roles.upvals_l2_arg_idx {
                if let Some(v) = l2.get(uidx) {
                    upvals = v.clone();
                }
            }
            for kidx in 0..3 {
                if keys[kidx].is_none() {
                    if let Some(aidx) = roles.key_l2_arg_idx[kidx] {
                        if let Some(v) = l2.get(aidx).and_then(|x| x.as_i64()) {
                            keys[kidx] = Some(v as u32);
                        }
                    }
                }
            }
        }

        // Fallback: extract upvals & keys directly from `closure.upvals` (created by Level-2 closure!)
        if matches!(upvals, Val::Nil) {
            for (name, cell) in &closure.upvals {
                if matches!(roles.var_roles.get(name), Some(crate::vm::VmRole::Upvals)) {
                    upvals = cell.borrow().clone();
                    break;
                }
            }
        }
        for kidx in 0..3 {
            if keys[kidx].is_none() {
                for (name, cell) in &closure.upvals {
                    if matches!(
                        roles.var_roles.get(name),
                        Some(crate::vm::VmRole::KeyReg(k)) if *k == kidx as u8
                    ) {
                        if let Some(v) = cell.borrow().as_i64() {
                            keys[kidx] = Some(v as u32);
                            break;
                        }
                    }
                }
            }
        }
        // Also check param_indices/level-2 captured names directly from closure.upvals if still missing
        if matches!(upvals, Val::Nil) {
            if let Some(uidx) = roles.upvals_l2_arg_idx {
                if let Some((_, cell)) = closure.upvals.iter().rev().find(|(_, c)| matches!(&*c.borrow(), Val::Table(_))) {
                    let _ = uidx;
                    upvals = cell.borrow().clone();
                }
            }
        }

        (upvals, keys)
    }

    fn close_frame_upvals(&self, frame: &mut VmFrame) {
        if frame.open_upvals.is_empty() && frame.vararg_upvals.is_empty() {
            return;
        }
        let slots = self
            .factory_vec
            .get(frame.factory_idx)
            .map(|f| f.roles.upval_cell_slots)
            .unwrap_or_default();
        let regs_ref = frame.regs.borrow();
        for (reg_idx, cell) in frame.open_upvals.drain() {
            let val = regs_ref.raw_get_int(reg_idx as i64);
            let mut cb = cell.borrow_mut();
            cb.raw_set_int(slots.closed_field, val);
            cb.raw_set_int(slots.storage_field, Val::Table(cell.clone()));
            cb.raw_set_int(slots.index_field, Val::Num(slots.closed_field as f64));
        }
        // Snapshot contiguous `VarargRange` upvalue windows without collapsing them to a single slot.
        for (slot, len, cell) in frame.vararg_upvals.drain(..) {
            if len == 0 {
                continue;
            }
            let copy_id = cell.borrow().id.wrapping_mul(1315423911).wrapping_add(slot as u64);
            let mut copy_tbl = LuaTable::with_nil_array(copy_id, len as usize);
            for off in 0..len {
                let v = regs_ref.raw_get_int((slot + off) as i64);
                copy_tbl.raw_set_int((off + 1) as i64, v);
            }
            let mut cb = cell.borrow_mut();
            cb.raw_set_int(slots.storage_field, Val::Table(Rc::new(RefCell::new(copy_tbl))));
            cb.raw_set_int(slots.index_field, Val::Num(1.0));
        }
    }

    /// Push a VM frame onto the current coroutine's heap stack (checks user-chunk halt + stack overflow).
    fn push_vm_frame(
        &mut self,
        ev: &mut Evaluator,
        closure: Rc<Closure>,
        pid: ProtoId,
        args: Vec<Val>,
        _barrier_depth: usize,
    ) -> Result<(), EvalError> {
        // STRICT SAFETY GATE: NEVER execute a single instruction of Chunk #2 (user code)!
                if self.enforce_user_halt {
            let cid = self.chunk_id_of_proto(ev, pid);
            if cid.map(|c| !self.bootstrap_chunks.contains(&c)).unwrap_or(true) {
                static DBG_HALT: OnceLock<bool> = OnceLock::new();
                if *DBG_HALT.get_or_init(|| std::env::var("LURAPH_DBG_HALT").is_ok()) {
                    let d: Vec<String> = args.iter().map(|v| match v {
                        Val::Nil => "nil".into(),
                        Val::Num(n) => format!("num({})", n),
                        Val::Str(s) => format!("str({})", String::from_utf8_lossy(&s[..s.len().min(24)])),
                        Val::Bool(b) => format!("bool({})", b),
                        Val::Table(t) => format!("table(id={},arr={})", t.borrow().id, t.borrow().array.len()),
                        Val::Closure(c) => format!("closure({})", c.id),
                        other => other.type_name().to_string(),
                    }).collect();
                    eprintln!("[DBG HALT] pid={} chunk={:?} argcount={} args=[{}]", pid, cid, args.len(), d.join(", "));
                }
                self.user_root_captured = Some((pid, Val::Closure(closure.clone()), cid, args));
                return Err(EvalError::UserEntryReached(pid));
            }
        }

        static DBG_POISON: OnceLock<Option<i64>> = OnceLock::new();
        if let Some(poison) = *DBG_POISON
            .get_or_init(|| std::env::var("LURAPH_DBG_POISON").ok().and_then(|s| s.parse().ok()))
        {
            if args.first().and_then(|v| v.as_i64()) == Some(poison) {
                let caller = self
                    .coros
                    .get(&self.active_coro)
                    .and_then(|co| co.frames.last())
                    .map(|f| (f.proto_id, f.disp_id, f.pc));
                eprintln!(
                    "[DBG POISON] val={} callee=p#{} caller={:?} steps={}",
                    poison, pid, caller, self.vm_steps
                );
            }
        }
        static DBG_CALL_PIDS: OnceLock<Vec<usize>> = OnceLock::new();
        let dbg_pids = DBG_CALL_PIDS.get_or_init(|| {
            std::env::var("LURAPH_DBG_CALL_PIDS")
                .ok()
                .map(|s| {
                    s.split(',')
                        .filter_map(|t| t.trim().parse::<usize>().ok())
                        .collect()
                })
                .unwrap_or_default()
        });
        if dbg_pids.contains(&pid) {
            let caller = self
                .coros
                .get(&self.active_coro)
                .and_then(|co| co.frames.last())
                .map(|f| (f.proto_id, f.disp_id, f.pc));
            let arg_desc: Vec<String> = args
                .iter()
                .map(|v| match v {
                    Val::Nil => "nil".into(),
                    Val::Bool(b) => format!("bool({})", b),
                    Val::Num(n) => format!("num({})", n),
                    Val::Str(s) => format!(
                        "str(len={}, {:?})",
                        s.len(),
                        String::from_utf8_lossy(&s[..s.len().min(32)])
                    ),
                    Val::Buf(_, b) => {
                        let bb = b.borrow();
                        let hex: String = bb
                            .iter()
                            .take(16)
                            .map(|x| format!("{:02x}", x))
                            .collect();
                        format!("buf(len={}, head={})", bb.len(), hex)
                    }
                    Val::Table(t) => format!("tbl(arr={})", t.borrow().array.len()),
                    other => other.type_name().to_string(),
                })
                .collect();
            eprintln!(
                "[DBG CALL] p#{} caller={:?} steps={} args=[{}]",
                pid,
                caller,
                self.vm_steps,
                arg_desc.join(", ")
            );
        }

        // Exact Luau stack overflow check:
        // Entering a Luraph VM closure pushes 1 Lua frame AND immediately calls `table.create(stack_size)` (+1 C call)!
        {
            let co = self.cur_coro()?;
            if co.call_depth + 2 >= co.max_calls {
                return Err(EvalError::StackOverflow);
            }
        }

        let rt = self.get_or_build_proto_rt(ev, pid)?;
        let (factory_idx, entry_pc, init_disp, stack_size, upvals, keys) = {
            let rtb = rt.borrow();
            let (uv, ks) = self.resolve_closure_l2_state(ev, &closure, pid, &rtb);
            (
                rtb.factory_idx,
                rtb.entry_pc,
                rtb.init_disp,
                rtb.stack_size,
                uv,
                ks,
            )
        };

        let regs_id = ev.next_id();
        let regs = Rc::new(RefCell::new(LuaTable::with_nil_array(regs_id, stack_size)));
        let cval = Val::Closure(closure);

        let co = self.cur_coro_mut()?;
        co.call_depth += 1;
        co.debug_stack.push(cval.clone());
        co.frames.push(VmFrame {
            proto_id: pid,
            factory_idx,
            rt,
            disp_id: init_disp,
            pc: entry_pc,
            keys,
            regs,
            upvals,
            varargs: args,
            open_upvals: FxHashMap::default(),
            vararg_upvals: Vec::new(),
            for_stack: Vec::new(),
            pending_call: None,
        });
        Ok(())
    }

    /// Run the active coroutine's stackless VM loop until `frames.len() == target_depth`.
    fn run_vm_until(
        &mut self,
        ev: &mut Evaluator,
        target_depth: usize,
    ) -> Result<Vec<Val>, EvalError> {
        let mut cached_disp_key: (usize, u32) = (usize::MAX, u32::MAX);
        let mut cached_disp: Option<&'a LiftedDispatcher> = None;

        loop {
            self.vm_steps += 1;
            if (self.vm_steps & 0xFFFF) == 0
                && !self.probe_unknown_salt
                && crate::progress::is_enabled()
            {
                crate::progress::emit_step_curve(
                    35,
                    26,
                    self.vm_steps,
                    450_000,
                    &format!(
                        "Stage 2.5: Unpacking Chunk #2 ({:.2}M VM steps)",
                        self.vm_steps as f64 / 1_000_000.0
                    ),
                );
            }
            if self.vm_steps > self.max_vm_steps {
                let (stack, depth) = match self.cur_coro() {
                    Ok(co) => (
                        co.frames
                            .iter()
                            .rev()
                            .take(8)
                            .map(|f| format!("p#{} d={} pc={}", f.proto_id, f.disp_id, f.pc))
                            .collect::<Vec<_>>(),
                        co.frames.len(),
                    ),
                    Err(_) => (Vec::new(), 0),
                };
                self.last_diag = format!("stack(top->bot)=[{}] depth={}", stack.join(", "), depth);
                return Err(EvalError::StepLimitExceeded);
            }

            let (pid, fac_idx, rt, disp_id, pc, mut keys) = {
                let co = self.cur_coro()?;
                if co.frames.len() <= target_depth {
                    return Ok(Vec::new());
                }
                let f = co
                    .frames
                    .last()
                    .ok_or_else(|| EvalError::Runtime("empty VM frame stack".into()))?;
                (
                    f.proto_id,
                    f.factory_idx,
                    Rc::clone(&f.rt),
                    f.disp_id,
                    f.pc,
                    f.keys,
                )
            };

            let disp: &'a LiftedDispatcher = if cached_disp_key == (fac_idx, disp_id) {
                match cached_disp {
                    Some(d) => d,
                    None => {
                        return Err(EvalError::Runtime(format!(
                            "proto#{}: unknown disp {}",
                            pid, disp_id
                        )));
                    }
                }
            } else {
                let fac = self.factory_by_idx(fac_idx)?;
                let d = if let Some(d) = fac.dispatchers.get(&disp_id) {
                    d
                } else if let Some(d) = fac.dispatchers.get(&crate::vm::UNRESOLVED_DISP_ID) {
                    self.observed_disp_aliases
                        .entry(fac.factory_key.clone())
                        .or_insert(disp_id);
                    d
                } else {
                    return Err(EvalError::Runtime(format!(
                        "proto#{}: unknown disp {}",
                        pid, disp_id
                    )));
                };
                cached_disp_key = (fac_idx, disp_id);
                cached_disp = Some(d);
                d
            };
            let op_col = disp.op_col as usize;

            // 1. Fetch opcode & resolve DynamicOpUnpack in-place at `pc` (single handler lookup on non-SMC ops!)
            let mut unpack_iters = 0usize;
            let (opcode, sem) = loop {
                let raw_op = {
                    let rtb = rt.borrow();
                    let col = &rtb.cols[op_col];
                    if pc == 0 || pc >= col.len() {
                        return Err(EvalError::Runtime(format!(
                            "proto#{} disp={}: pc={} oob (len={})",
                            pid,
                            disp_id,
                            pc,
                            col.len()
                        )));
                    }
                    col[pc] as u32
                };
                let Some(h) = disp.get_handler(raw_op) else {
                    if self.recent_pcs.len() >= 32 {
                        self.recent_pcs.pop_front();
                    }
                    self.recent_pcs.push_back((pid, disp_id, pc, raw_op));
                    if std::env::var("LURAPH_DBG_C2_ERR").is_ok() {
                        if let Ok(fac) = self.factory_by_idx(fac_idx) {
                            let dcnt = disp.handlers.len();
                            let mut cand: Vec<u32> = disp.handlers.keys().copied().collect();
                            cand.sort_unstable();
                            eprintln!("[DBG UNLIFT] pid={} fk={} stack={} handlers={}/{} disps={} disp={} dcnt={} raw={} pc={} keys={:?} cand_head={:?} cand_tail={:?}", pid, fac.factory_key, fac.roles.is_stack_vm, fac.lifted_handlers, fac.total_handlers, fac.dispatchers.len(), disp_id, dcnt, raw_op, pc, keys, &cand[..cand.len().min(8)], &cand[cand.len().saturating_sub(8)..]);
                            for probe in [53u32, 58, 19, 49, 13, 5] {
                                if let Some(sh) = disp.handlers.get(&probe) {
                                    eprintln!("[DBG UNLIFT H{}] {:?}", probe, sh);
                                }
                            }
                            eprintln!("[DBG UNLIFT PCS] {:?}", self.recent_pcs.iter().rev().take(8).collect::<Vec<_>>());
                            {
                                let mut lines = String::new();
                                for (rp, rd, rpc, rop) in self.recent_pcs.iter().rev().take(40) {
                                    let rfac = self.factory_by_idx(fac_idx).ok();
                                    let rsem = rfac.and_then(|f2| f2.dispatchers.get(rd)).and_then(|d2| d2.handlers.get(rop)).map(|s2| format!("{:?}", s2)).unwrap_or_else(|| "?".into());
                                    lines.push_str(&format!("\n  (p{} d={} pc={} op={}) {}", rp, rd, rpc, rop, &rsem[..rsem.len().min(180)]));
                                }
                                eprintln!("[DBG UNLIFT TRACE]{}", lines);
                            }
                            for (did, dd) in &fac.dispatchers {
                                for probe in [75u32, 11, 12, 13, 53, 56, 58] {
                                    if let Some(sh) = dd.handlers.get(&probe) {
                                        eprintln!("[DBG UNLIFT D{} H{}] {:?}", did, probe, sh);
                                    }
                                }
                            }
                            eprintln!("[DBG UNLIFT ROLES] key_l2={:?} keys_arg={:?} int_cols={:?} const_cols={:?} entry={:?} init_disp={:?}", fac.roles.key_l2_arg_idx, fac.roles.keys_arg_idx, fac.roles.int_col_arg_idx, fac.roles.const_col_arg_idx, fac.roles.entry_pc_arg_idx, fac.roles.init_disp_arg_idx);
                            let mut specials = Vec::new();
                            for (op, sh) in &disp.handlers {
                                let ss = format!("{:?}", sh);
                                if !ss.starts_with("Generic {") {
                                    specials.push(format!("{}:{}", op, ss.chars().take(160).collect::<String>()));
                                }
                            }
                            eprintln!("[DBG UNLIFT SPECIALS] {:?}", specials);
                            for (did, dd) in &fac.dispatchers {
                                let mut kk: Vec<u32> = dd.handlers.keys().copied().collect();
                                kk.sort_unstable();
                                eprintln!("[DBG UNLIFT DISP] id={} op_col={} n={} keys={:?}", did, dd.op_col, kk.len(), kk);
                            }
                            let rtb = rt.borrow();
                            for wp in 780..=795usize {
                                let vals: Vec<i64> = (0..4).map(|c| rtb.cols.get(c).and_then(|v| v.get(wp)).copied().unwrap_or(-999)).collect();
                                eprintln!("[DBG UNLIFT WIN] pc={} cols={:?}", wp, vals);
                            }
                        }
                    }
                    return Err(EvalError::Runtime(format!(
                        "proto#{} disp={} pc={}: unlifted opcode {}",
                        pid, disp_id, pc, raw_op
                    )));
                };
                if let VmHandlerSemantics::DynamicOpUnpack {
                    key_idx,
                    key_init_disp,
                    packed_col,
                    split_mode,
                    patches,
                } = h
                {
                    if unpack_iters >= 16 {
                        return Err(EvalError::Runtime(format!(
                            "proto#{} pc={}: dynamic unpack loop",
                            pid, pc
                        )));
                    }
                    let mut probe_cid: Option<i64> = None;
                    {
                        let mut rtb = rt.borrow_mut();
                        self.observed_dyn_keys.entry((pid, pc)).or_insert(keys);
                        let mut eff_keys = keys;
                        let eff_key_idx = if *key_init_disp {
                            eff_keys[0] = Some(205);
                            0
                        } else {
                            *key_idx
                        };
                        apply_dynamic_unpack(
                            &mut rtb.cols,
                            pc,
                            eff_key_idx,
                            *packed_col,
                            *split_mode,
                            patches,
                            eff_keys,
                        )
                        .map_err(EvalError::Runtime)?;
                        if self.probe_unknown_salt {
                            let unpacked_op = rtb.cols[op_col][pc] as u32;
                            for p in patches {
                                if let Some(cid) = p.salt_const_id {
                                    let needed = (p.target_col as usize) == op_col
                                        || disp
                                            .get_handler(unpacked_op)
                                            .map_or(true, |h| semantics_reads_col(h, p.target_col));
                                    if needed {
                                        probe_cid = Some(cid);
                                        break;
                                    }
                                }
                            }
                        }
                        sync_cols_to_tables(&rtb.cols, &rtb.int_col_tables, pc, pc + 1);
                    }
                    if let Some(cid) = probe_cid {
                        return Err(EvalError::Runtime(format!("__PROBE_DYN_SALT__:{}", cid)));
                    }
                    self.observed_dyn_keys.entry((pid, pc)).or_insert(keys);
                    unpack_iters += 1;
                    continue;
                }
                break (raw_op, h);
            };

            if let Some(ref mut vpcs) = self.visited_pcs {
                vpcs.insert((pid, disp_id, pc));
            }
            if self.recent_pcs.len() >= 32 {
                self.recent_pcs.pop_front();
            }
            self.recent_pcs.push_back((pid, disp_id, pc, opcode));
            if dbg_in_step_range(self.vm_steps) {
                let rtb = rt.borrow();
                let c0 = rtb.cols[0].get(pc).copied().unwrap_or(0);
                let c1 = rtb.cols[1].get(pc).copied().unwrap_or(0);
                let c2 = rtb.cols[2].get(pc).copied().unwrap_or(0);
                let c3 = rtb.cols[3].get(pc).copied().unwrap_or(0);
                let sem_s = format!("{:?}", sem);
                let cut: String = sem_s.chars().take(160).collect();
                eprintln!(
                    "[DBG STEP] {} p#{} d={} pc={} op={} cols=[{},{},{},{}] {}",
                    self.vm_steps, pid, disp_id, pc, opcode, c0, c1, c2, c3, cut
                );
            }
            match sem {
                VmHandlerSemantics::Nop => {
                    self.top_frame_mut()?.pc = pc + 1;
                }
                VmHandlerSemantics::DispatchSwitch {
                    disp_col,
                    pc_col,
                    pc_add,
                } => {
                    let (nd, np) = {
                        let rtb = rt.borrow();
                        let d = *rtb.cols[*disp_col as usize].get(pc).unwrap_or(&0) as u32;
                        let p = (*rtb.cols[*pc_col as usize].get(pc).unwrap_or(&0) + *pc_add).max(0)
                            as usize;
                        (d, p)
                    };
                    if std::env::var("LURAPH_DBG_C2_ERR").is_ok() && self.top_frame().map(|f| f.proto_id).ok() == Some(168) {
                        eprintln!("[DBG PID168 SWITCH] pc={} old_disp={} -> new_disp={} new_pc={}", pc, disp_id, nd, np);
                    }
                    let f = self.top_frame_mut()?;
                    f.disp_id = nd;
                    f.pc = np;
                }
                VmHandlerSemantics::XorshiftBlockDecrypt {
                    start_col,
                    start_add,
                    len_col,
                    len_off,
                    seed_off,
                    seed_source,
                    col_shifts,
                    nop_col,
                    nop_val,
                    pc_extra_advance,
                } => {
                    self.observed_dyn_keys.entry((pid, pc)).or_insert(keys);
                    if self.xorshift_done.insert((pid, pc)) {
                        let mut rtb = rt.borrow_mut();
                        let before789 = rtb.cols.get(3).and_then(|c| c.get(789)).copied();
                        let dbg_xs = std::env::var("LURAPH_DBG_C2_ERR").is_ok() && pid == 168;
                        let (s, e) = apply_xorshift29(
                            &mut rtb.cols,
                            pc,
                            *start_col,
                            *start_add,
                            *len_col,
                            *len_off,
                            *seed_off,
                            *seed_source,
                            col_shifts,
                            *nop_col,
                            *nop_val,
                            keys,
                        )
                        .map_err(EvalError::Runtime)?;
                        if dbg_xs {
                            let after789 = rtb.cols.get(3).and_then(|c| c.get(789)).copied();
                            eprintln!("[DBG XS] pid={} pc={} start_col={:?} start_add={:?} len_col={:?} len_off={:?} seed_off={:?} seed={:?} shifts={:?} nop=({:?},{:?}) keys={:?} s={} e={} before789={:?} after789={:?}", pid, pc, start_col, start_add, len_col, len_off, seed_off, seed_source, col_shifts, nop_col, nop_val, keys, s, e, before789, after789);
                        }
                        sync_cols_to_tables(&rtb.cols, &rtb.int_col_tables, s, e);
                        sync_cols_to_tables(&rtb.cols, &rtb.int_col_tables, pc, pc + 1);
                    }
                    self.top_frame_mut()?.pc = ((pc as i64) + 1 + *pc_extra_advance as i64).max(0) as usize;
                }
                VmHandlerSemantics::LazyBufferXor {
                    const_id_col,
                    key_source,
                    packed_shift8,
                    off_slot,
                    buf_slot,
                    magic_xor,
                    varint,
                    patches,
                } => {
                    self.observed_dyn_keys.entry((pid, pc)).or_insert(keys);
                    {
                        let mut rtb = rt.borrow_mut();
                        let ctbl = rtb.chunk_tbl.clone();
                        apply_lazy_buf_xor(
                            &mut rtb.cols,
                            pc,
                            ctbl.as_ref(),
                            *const_id_col,
                            *key_source,
                            *packed_shift8,
                            *off_slot,
                            *buf_slot,
                            *magic_xor,
                            *varint,
                            patches,
                            keys,
                            &mut self.decrypted_consts,
                        )
                        .map_err(EvalError::Runtime)?;
                        sync_cols_to_tables(&rtb.cols, &rtb.int_col_tables, pc, pc + 1);
                    }
                    self.top_frame_mut()?.pc = pc + 1;
                }
                VmHandlerSemantics::DynamicOpUnpack { .. } => {
                    return Err(EvalError::Runtime(format!(
                        "proto#{} disp={} pc={}: unresolved DynamicOpUnpack",
                        pid, disp_id, pc
                    )));
                }
                VmHandlerSemantics::Unlifted(msg) => {
                                        return Err(EvalError::Runtime(format!(
                        "proto#{} disp={} pc={}: {}",
                        pid, disp_id, pc, msg
                    )));
                }
                VmHandlerSemantics::Generic {
                    ops,
                    term,
                    pc_extra_advance,
                } => {
                    let fallthrough_pc = ((pc as i64) + 1 + (*pc_extra_advance as i64)).max(0) as usize;
                    let mut pushed_child = false;

                    for (op_idx, op) in ops.iter().enumerate() {
                        // Fast-path VM-to-VM call without Rust recursion when Call is the last op
                        // and terminator is Fallthrough/Jump!
                        if let TmplOp::Call { func, args, rets } = op {
                            let fval = self.eval_tmpl_val(ev, &rt, pc, func)?;
                            let avals = self.eval_tmpl_call_args(ev, &rt, pc, args)?;
                            if let Val::Closure(ref c) = fval {
                                if let Some(ClosureTag::ProtoInstance(child_pid)) = c.tag {
                                    // Can push stacklessly if this is the LAST op and term is simple
                                    // (and the child's VM factory is cleanly lifted, not a Stack VM)!
                                    if !self.proto_needs_ast_fallback(ev, child_pid)
                                        && op_idx + 1 == ops.len()
                                        && matches!(term, TmplTerm::Fallthrough | TmplTerm::Jump(_))
                                    {
                                        let next_pc = match term {
                                            TmplTerm::Fallthrough => fallthrough_pc,
                                            TmplTerm::Jump(tgt) => {
                                                let t = self
                                                    .eval_tmpl_i64(ev, &rt, pc, tgt)
                                                    .unwrap_or(-1);
                                                (t + 1).max(0) as usize
                                            }
                                            _ => fallthrough_pc,
                                        };
                                        {
                                            let f = self.top_frame_mut()?;
                                            f.pending_call = Some((rets.clone(), disp_id, next_pc));
                                        }
                                        self.push_vm_frame(
                                            ev,
                                            c.clone(),
                                            child_pid,
                                            avals,
                                            target_depth,
                                        )?;
                                        pushed_child = true;
                                        break;
                                    }
                                }
                            }
                            let caller_frame_idx = self.cur_coro()?.frames.len().saturating_sub(1);
                            let res = match self.call_value_sync(ev, fval, avals) {
                                Ok(v) => v,
                                Err(EvalError::Yield(yvals)) => {
                                    let next_pc = match term {
                                        TmplTerm::Fallthrough => fallthrough_pc,
                                        TmplTerm::Jump(tgt) => {
                                            let t = self
                                                .eval_tmpl_i64(ev, &rt, pc, tgt)
                                                .unwrap_or(-1);
                                            (t + 1).max(0) as usize
                                        }
                                        _ => fallthrough_pc,
                                    };
                                    if let Some(f) =
                                        self.cur_coro_mut()?.frames.get_mut(caller_frame_idx)
                                    {
                                        if f.pending_call.is_none() {
                                            f.pending_call =
                                                Some((rets.clone(), disp_id, next_pc));
                                        }
                                    }
                                    return Err(EvalError::Yield(yvals));
                                }
                                Err(e) => return Err(e),
                            };
                            self.store_call_rets(ev, &rt, pc, rets, res)?;
                            continue;
                        }
                        if let TmplOp::BuiltinCall { dst, builtin, args } = op {
                            let mut avals = Vec::with_capacity(args.len());
                            for a in args {
                                avals.push(self.eval_tmpl_val(ev, &rt, pc, a)?);
                            }
                            let caller_frame_idx = self.cur_coro()?.frames.len().saturating_sub(1);
                            let res = match self.call_value_sync(ev, Val::Builtin(*builtin), avals)
                            {
                                Ok(v) => v,
                                Err(EvalError::Yield(yvals)) => {
                                    let next_pc = match term {
                                        TmplTerm::Fallthrough => fallthrough_pc,
                                        TmplTerm::Jump(tgt) => {
                                            let t = self
                                                .eval_tmpl_i64(ev, &rt, pc, tgt)
                                                .unwrap_or(-1);
                                            (t + 1).max(0) as usize
                                        }
                                        _ => fallthrough_pc,
                                    };
                                    let rets_spec = match dst {
                                        Some(d) => TmplCallRets::Single(d.clone()),
                                        None => TmplCallRets::None,
                                    };
                                    if let Some(f) =
                                        self.cur_coro_mut()?.frames.get_mut(caller_frame_idx)
                                    {
                                        if f.pending_call.is_none() {
                                            f.pending_call =
                                                Some((rets_spec, disp_id, next_pc));
                                        }
                                    }
                                    return Err(EvalError::Yield(yvals));
                                }
                                Err(e) => return Err(e),
                            };
                            if let Some(d_tv) = dst {
                                let d = self.eval_tmpl_i64(ev, &rt, pc, d_tv).unwrap_or(0);
                                let v = res.into_iter().next().unwrap_or(Val::Nil);
                                self.top_frame()?.regs.borrow_mut().raw_set_int(d, v);
                            }
                            continue;
                        }
                        self.exec_tmpl_op(ev, &rt, pc, op)?;
                    }

                    if pushed_child {
                        continue;
                    }

                    // Refresh keys if SetKey ran
                    keys = self.top_frame()?.keys;
                    let _ = keys;

                    // Execute terminator
                    match term {
                        TmplTerm::Fallthrough => {
                            self.top_frame_mut()?.pc = fallthrough_pc;
                        }
                        TmplTerm::Jump(tgt) => {
                            let t = self.eval_tmpl_i64(ev, &rt, pc, tgt).unwrap_or(-1);
                            self.top_frame_mut()?.pc = (t + 1).max(0) as usize;
                        }
                        TmplTerm::JumpReg(r_tv) => {
                            let r = self.eval_tmpl_u32(ev, &rt, pc, r_tv);
                            let v = self.top_frame()?.regs.borrow().raw_get_int(r as i64);
                            let tgt = v.as_i64().ok_or_else(|| {
                                EvalError::Runtime(format!(
                                    "proto#{} pc={}: JumpReg r{} is non-int {:?}",
                                    pid, pc, r, v
                                ))
                            })?;
                            let cur_keys = self.top_frame()?.keys;
                            let jent = self.observed_jump_regs.entry((pid, disp_id, pc)).or_default();
                            if !jent.iter().any(|&(t, k)| t == tgt && k == cur_keys) && jent.len() < 512 {
                                jent.push((tgt, cur_keys));
                            }
                            self.top_frame_mut()?.pc = (tgt + 1).max(0) as usize;
                        }
                        TmplTerm::CondJump {
                            cond,
                            then_target,
                            else_target,
                        } => {
                            let taken = self.eval_tmpl_cond(ev, &rt, pc, cond)?;
                            let target_opt = if taken { then_target } else { else_target };
                            let next_pc = match target_opt {
                                Some(tv) => {
                                    (self.eval_tmpl_i64(ev, &rt, pc, tv).unwrap_or(-1) + 1).max(0)
                                        as usize
                                }
                                None => fallthrough_pc,
                            };
                            self.top_frame_mut()?.pc = next_pc;
                        }
                        TmplTerm::ForNumStep {
                            var_reg,
                            body_target,
                            exit_target,
                        } => {
                            let vr = self.eval_tmpl_u32(ev, &rt, pc, var_reg);
                            let cont_val = {
                                let f = self.top_frame_mut()?;
                                match f.for_stack.last_mut() {
                                    Some(ForFrameState::Num {
                                        idx,
                                        limit,
                                        step,
                                        first,
                                    }) => {
                                        if *first {
                                            *first = false;
                                        } else {
                                            *idx += *step;
                                        }
                                        let ok = (*step > 0.0 && *idx <= *limit)
                                            || (*step <= 0.0 && *idx >= *limit);
                                        if ok {
                                            Some(*idx)
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                }
                            };
                            if let Some(v) = cont_val {
                                self.top_frame()?
                                    .regs
                                    .borrow_mut()
                                    .raw_set_int(vr as i64, Val::Num(v));
                                let bt =
                                    (self.eval_tmpl_i64(ev, &rt, pc, body_target).unwrap_or(-1) + 1)
                                        .max(0) as usize;
                                self.top_frame_mut()?.pc = bt;
                            } else {
                                let et =
                                    (self.eval_tmpl_i64(ev, &rt, pc, exit_target).unwrap_or(-1) + 1)
                                        .max(0) as usize;
                                self.top_frame_mut()?.pc = et;
                            }
                        }
                        TmplTerm::ForGenStep {
                            base_reg,
                            num_vars,
                            body_target,
                            exit_target,
                        } => {
                            let br = self.eval_tmpl_u32(ev, &rt, pc, base_reg);
                            let step_info = {
                                let f = self.top_frame()?;
                                match f.for_stack.last() {
                                    Some(ForFrameState::Gen { iter, state, ctrl }) => {
                                        Some((iter.clone(), state.clone(), ctrl.clone()))
                                    }
                                    _ => None,
                                }
                            };
                            if let Some((iter, state, ctrl)) = step_info {
                                let vals = self.call_value_sync(ev, iter, vec![state, ctrl])?;
                                let first = vals.first().cloned().unwrap_or(Val::Nil);
                                if matches!(first, Val::Nil) {
                                    let et = (self
                                        .eval_tmpl_i64(ev, &rt, pc, exit_target)
                                        .unwrap_or(-1)
                                        + 1)
                                    .max(0) as usize;
                                    self.top_frame_mut()?.pc = et;
                                } else {
                                    if let Some(ForFrameState::Gen { ctrl: c, .. }) =
                                        self.top_frame_mut()?.for_stack.last_mut()
                                    {
                                        *c = first;
                                    }
                                    {
                                        let mut regs = self.top_frame()?.regs.borrow_mut();
                                        for i in 0..*num_vars {
                                            let v = vals.get(i).cloned().unwrap_or(Val::Nil);
                                            let _ = regs.raw_set(
                                                Val::Num((br + i as u32) as f64),
                                                v,
                                            );
                                        }
                                    }
                                    let bt = (self
                                        .eval_tmpl_i64(ev, &rt, pc, body_target)
                                        .unwrap_or(-1)
                                        + 1)
                                    .max(0) as usize;
                                    self.top_frame_mut()?.pc = bt;
                                }
                            } else {
                                let et = (self
                                    .eval_tmpl_i64(ev, &rt, pc, exit_target)
                                    .unwrap_or(-1)
                                    + 1)
                                .max(0) as usize;
                                self.top_frame_mut()?.pc = et;
                            }
                        }
                        TmplTerm::Return(rv) => {
                            let ret_vals = self.eval_tmpl_return_vals(ev, &rt, pc, rv)?;
                            let mut popped = self.pop_frame()?;
                            {
                                let co = self.cur_coro_mut()?;
                                co.call_depth = co.call_depth.saturating_sub(1);
                                co.debug_stack.pop();
                            }
                            self.close_frame_upvals(&mut popped);

                            if self.cur_coro()?.frames.len() <= target_depth {
                                return Ok(ret_vals);
                            }
                            // Deliver return values to caller frame!
                            let (caller_pid, caller_pc, pending) = {
                                let cf = self.top_frame_mut()?;
                                (cf.proto_id, cf.pc, cf.pending_call.take())
                            };
                            if let Some((rets_spec, next_disp, next_pc)) = pending {
                                let caller_rt = self.proto_rt(caller_pid)?;
                                self.store_call_rets(ev, &caller_rt, caller_pc, &rets_spec, ret_vals)?;
                                let cf = self.top_frame_mut()?;
                                cf.disp_id = next_disp;
                                cf.pc = next_pc;
                            }
                        }
                        TmplTerm::TailCall { func, args } => {
                            let fval = self.eval_tmpl_val(ev, &rt, pc, func)?;
                            let avals = self.eval_tmpl_call_args(ev, &rt, pc, args)?;

                            // Check if tail-calling another lifted VM closure -> true tail call!
                            if let Val::Closure(ref c) = fval {
                                if let Some(ClosureTag::ProtoInstance(child_pid)) = c.tag {
                                    if !self.proto_needs_ast_fallback(ev, child_pid) {
                                        // Pop current frame first (keeping caller's pending_call!)
                                        let mut popped = self.pop_frame()?;
                                        {
                                            let co = self.cur_coro_mut()?;
                                            co.call_depth = co.call_depth.saturating_sub(1);
                                            co.debug_stack.pop();
                                        }
                                        self.close_frame_upvals(&mut popped);
                                        self.push_vm_frame(
                                            ev,
                                            c.clone(),
                                            child_pid,
                                            avals,
                                            target_depth,
                                        )?;
                                        continue;
                                    }
                                }
                            }
                            // Non-VM tail call: execute and return its values!
                            let ret_vals = self.call_value_sync(ev, fval, avals)?;
                            let mut popped = self.pop_frame()?;
                            {
                                let co = self.cur_coro_mut()?;
                                co.call_depth = co.call_depth.saturating_sub(1);
                                co.debug_stack.pop();
                            }
                            self.close_frame_upvals(&mut popped);

                            if self.cur_coro()?.frames.len() <= target_depth {
                                return Ok(ret_vals);
                            }
                            let (caller_pid, caller_pc, pending) = {
                                let cf = self.top_frame_mut()?;
                                (cf.proto_id, cf.pc, cf.pending_call.take())
                            };
                            if let Some((rets_spec, next_disp, next_pc)) = pending {
                                let caller_rt = self.proto_rt(caller_pid)?;
                                self.store_call_rets(ev, &caller_rt, caller_pc, &rets_spec, ret_vals)?;
                                let cf = self.top_frame_mut()?;
                                cf.disp_id = next_disp;
                                cf.pc = next_pc;
                            }
                        }
                    }
                }
            }
        }
    }

    /// True when a VM proto's factory is unlifted or predominantly unlifted (e.g. a Stack VM
    /// dialect), so Stage-2.5 should interpret its Luau AST directly via `Evaluator` instead of
    /// failing on unlifted `TmplOp` handlers.
    fn proto_needs_ast_fallback(&self, ev: &Evaluator, pid: ProtoId) -> bool {
        let Some(cap) = ev.captured_protos.get(pid) else {
            return true;
        };
        let Some(fac) = self.lifted_factories.get(&cap.factory_key) else {
            return true;
        };
        fac.roles.is_stack_vm
            || fac.total_handlers == 0
            || fac.lifted_handlers * 4 < fac.total_handlers * 3
    }

    fn exec_vm_proto_ast_fallback(
        &mut self,
        ev: &mut Evaluator,
        c: Rc<Closure>,
        pid: ProtoId,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        if ev.halt_on_user_proto && ev.user_proto_ids.contains(&pid) {
            return Err(EvalError::UserEntryReached(pid));
        }
        // Same strict Chunk-2 safety gate as `push_vm_frame`: unlifted / Stack-VM protos
        // (e.g. an inner-layer VM factory) must halt at the Chunk-2 boundary instead of
        // executing user bytecode through the AST fallback!
        if self.enforce_user_halt {
            if let Some(cid) = self.chunk_id_of_proto(ev, pid) {
                if !self.bootstrap_chunks.contains(&cid) {
                    static DBG_HALT_AST: OnceLock<bool> = OnceLock::new();
                    if *DBG_HALT_AST.get_or_init(|| std::env::var("LURAPH_DBG_HALT").is_ok()) {
                        eprintln!("[DBG HALT-AST] pid={} chunk={:?} argcount={}", pid, cid, args.len());
                    }
                    self.user_root_captured = Some((pid, Val::Closure(c.clone()), Some(cid), args));
                    return Err(EvalError::UserEntryReached(pid));
                }
            }
        }
        {
            let co = self.cur_coro()?;
            if co.call_depth + 1 >= co.max_calls {
                return Err(EvalError::StackOverflow);
            }
        }
        if std::env::var("LURAPH_DBG_C2_ERR").is_ok() && pid == 112 {
            if let Some(cap) = ev.captured_protos.get(pid) {
                let fa: Vec<String> = cap.factory_args.iter().map(|v| match v { Val::Table(t) => { let tb=t.borrow(); format!("T{}[arr={},ent={}]", tb.id, tb.array.len(), tb.entries.len()) }, Val::Num(n) => format!("N{}", *n as i64), other => other.type_name().to_string() }).collect();
                eprintln!("[DBG FB112] fk={} fa=[{}]", cap.factory_key, fa.join(", "));
                if let Some(fac) = self.lifted_factories.get(&cap.factory_key) {
                    eprintln!("[DBG FB112_FAC] stack={} handlers={} lifted={} disps={}", fac.roles.is_stack_vm, fac.total_handlers, fac.lifted_handlers, fac.dispatchers.len());
                }
            }
            let uv: Vec<String> = c.upvals.iter().take(24).map(|(n,cell)| {
                let v=cell.borrow().clone();
                format!("{}={}", n, match v { Val::Table(t)=>{let tb=t.borrow(); format!("T{}[arr={},ent={}]",tb.id,tb.array.len(),tb.entries.len())}, Val::Num(x)=>format!("N{}",x as i64), other=>other.type_name().to_string() })
            }).collect();
            eprintln!("[DBG FB112_UV] {}", uv.join(" "));
        }
        self.snapshot_proto_cols_if_needed(ev, pid);
        if let Some(cap) = ev.captured_protos.get_mut(pid) {
            cap.was_invoked = true;
            let fk = cap.factory_key.clone();
            ev.trace_events.push(format!(
                "call VmProto#{} (factory={}, ast_fallback=true)",
                pid, fk
            ));
        }
        {
            let co = self.cur_coro_mut()?;
            co.call_depth += 1;
            co.debug_stack.push(Val::Closure(c.clone()));
        }
        ev.max_steps = ev.max_steps.max(ev.steps.saturating_add(25_000_000));
                let res = ev.exec_closure_body_hosted(&c, args, Some(self));
        if let Ok(co) = self.cur_coro_mut() {
            co.debug_stack.pop();
            co.call_depth = co.call_depth.saturating_sub(1);
        }
        res
    }


    fn call_value_sync(
        &mut self,
        ev: &mut Evaluator,
        func: Val,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        match func {
            Val::Closure(c) => match &c.tag {
                Some(ClosureTag::ProtoInstance(pid)) => {
                    let pid = *pid;
                    if self.proto_needs_ast_fallback(ev, pid) {
                        return self.exec_vm_proto_ast_fallback(ev, c, pid, args);
                    }
                    let base_depth = self.cur_coro()?.frames.len();
                    self.push_vm_frame(ev, c, pid, args, base_depth)?;
                    self.run_vm_until(ev, base_depth)
                }
                _ => {
                    ev.call_val_hosted(Val::Closure(c), args, Some(self))
                }
            },
            Val::Builtin(bid) => {
                let dbg = dbg_in_step_range(self.vm_steps);
                let arg_str = if dbg {
                    format!("{:?}", args.iter().map(dbg_val_short).collect::<Vec<_>>())
                } else {
                    String::new()
                };
                if let Some(res) = self.handle_builtin_hook(ev, bid, args.clone()) {
                    if dbg {
                        let rs = match &res {
                            Ok(vs) => format!("Ok({:?})", vs.iter().map(dbg_val_short).collect::<Vec<_>>()),
                            Err(e) => format!("Err({:?})", e),
                        };
                        eprintln!("[DBG BUILTIN] step={} {:?}({}) => {}", self.vm_steps, bid, arg_str, rs);
                    }
                    return res;
                }
                if is_buffer_write_builtin(bid) {
                    if let Some(Val::Buf(buf_id, _)) = args.first() {
                        if self.brute_guard_buf_id == Some(*buf_id) {
                            return Err(EvalError::Runtime(
                                "brute-force buffer write trap".into(),
                            ));
                        }
                        if self.chunk1_buf_ids.contains(buf_id) {
                            let k = args.get(1).cloned().unwrap_or(Val::Nil);
                            let nv = args.get(2).cloned().unwrap_or(Val::Nil);
                            self.record_self_wipe_write("chunk1_buf", &k, &Val::Nil, &nv)?;
                        }
                    }
                }
                // Check call stack limit for C builtins too
                {
                    let co = self.cur_coro()?;
                    if co.call_depth + 1 >= co.max_calls {
                        return Err(EvalError::StackOverflow);
                    }
                }
                {
                    let co = self.cur_coro_mut()?;
                    co.call_depth += 1;
                    co.debug_stack.push(Val::Builtin(bid));
                }
                let res = ev.call_val_hosted(Val::Builtin(bid), args, Some(self));
                if let Ok(co) = self.cur_coro_mut() {
                    co.debug_stack.pop();
                    co.call_depth = co.call_depth.saturating_sub(1);
                }
                res
            }
            Val::HostFn(id, name) => {
                let dbg = dbg_in_step_range(self.vm_steps);
                let arg_str = if dbg { format!("{:?}", args.iter().map(dbg_val_short).collect::<Vec<_>>()) } else { String::new() };
                let r = self.handle_host_fn(ev, id, name, args);
                if dbg {
                    let res_str = match &r {
                        Ok(vs) => format!("Ok({:?})", vs.iter().map(dbg_val_short).collect::<Vec<_>>()),
                        Err(e) => format!("Err({:?})", e),
                    };
                    eprintln!("[DBG HOSTFN] step={} {}({}) => {}", self.vm_steps, name, arg_str, res_str);
                }
                r
            }
            Val::Thread(id, _) => self.resume_coro_wrapped(ev, id, args),
            other => ev.call_val_hosted(other, args, Some(self)),
        }
    }

    fn handle_builtin_hook(
        &mut self,
        ev: &mut Evaluator,
        bid: BuiltinId,
        args: Vec<Val>,
    ) -> Option<Result<Vec<Val>, EvalError>> {
        match bid {
            BuiltinId::Getfenv => {
                if let Some(Val::Num(n)) = args.first() {
                    if *n < 0.0 {
                        return Some(Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: invalid argument #1 to 'getfenv' (level must be non-negative)".into(),
                        )));
                    }
                }
                Some(Ok(vec![Val::Table(self.env.env_table.clone())]))
            }
            BuiltinId::Setfenv => {
                if let Some(Val::Num(n)) = args.first() {
                    let level = *n as i64;
                    if level < 0 {
                        return Some(Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: invalid argument #1 to 'setfenv' (level must be non-negative)".into(),
                        )));
                    }
                    if level >= 1 {
                        let is_c = self
                            .cur_coro()
                            .ok()
                            .and_then(|co| {
                                let idx = level as usize;
                                if idx <= co.debug_stack.len() {
                                    Some(&co.debug_stack[co.debug_stack.len() - idx])
                                } else {
                                    None
                                }
                            })
                            .map(|v| matches!(v, Val::Builtin(_) | Val::HostFn(_, _)))
                            .unwrap_or(false);
                        if is_c {
                            return Some(Err(EvalError::Runtime(
                                "[string \"luraph\"]:1: 'setfenv' cannot change environment of given object".into(),
                            )));
                        }
                    }
                } else if matches!(args.first(), Some(Val::Builtin(_) | Val::HostFn(_, _))) {
                    return Some(Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: 'setfenv' cannot change environment of given object".into(),
                    )));
                }
                Some(Ok(vec![args.first().cloned().unwrap_or(Val::Nil)]))
            }
            BuiltinId::Rawset => {
                if let Some(Val::Table(t)) = args.first() {
                    if self.env.readonly_tables.contains(&t.borrow().id) {
                        return Some(Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: attempt to modify a readonly table".into(),
                        )));
                    }
                }
                None
            }
            BuiltinId::Pcall => Some(self.exec_pcall(ev, args)),
            BuiltinId::Xpcall => Some(self.exec_xpcall(ev, args)),
            BuiltinId::StringGmatch => {
                let s = match crate::deser::builtins::arg_str(&args, 0, "string.gmatch") {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                };
                let pat = match crate::deser::builtins::arg_str(&args, 1, "string.gmatch") {
                    Ok(v) => v,
                    Err(e) => return Some(Err(e)),
                };
                let gid = ev.next_id();
                self.env.gmatch_iters.insert(gid, (s, pat, 0));
                let iter_fn = self.env.alloc_host_fn(ev, "", HostFnKind::StringGmatchIter(gid));
                Some(Ok(vec![iter_fn]))
            }
            BuiltinId::CoroutineCreate | BuiltinId::CoroutineWrap => {
                let is_wrapped = matches!(bid, BuiltinId::CoroutineWrap);
                let Some(entry_func) = args.first().cloned() else {
                    return Some(Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: missing argument #1 to 'coroutine.create'".into(),
                    )));
                };
                if !matches!(
                    entry_func,
                    Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _) | Val::Thread(_, true)
                ) {
                    return Some(Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'coroutine.create' (function expected)".into(),
                    )));
                }
                let id = ev.next_id();
                self.coros.insert(
                    id,
                    LuaCoro {
                        status: CoroStatus::Suspended,
                        entry_func,
                        started: false,
                        frames: Vec::new(),
                        debug_stack: Vec::new(),
                        call_depth: 0,
                        c_call_depth: 0,
                        max_calls: LUAI_MAXCALLS,
                        ast_eager: None,
                    },
                );
                Some(Ok(vec![Val::Thread(id, is_wrapped)]))
            }
            BuiltinId::CoroutineResume => {
                let Some(Val::Thread(cid, false)) = args.first().cloned() else {
                    return Some(Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'coroutine.resume' (thread expected)".into(),
                    )));
                };
                Some(self.resume_coro(ev, cid, args[1..].to_vec()))
            }
            BuiltinId::CoroutineYield => {
                // AST coroutine eager capture: while running a plain interpreter closure
                // eagerly (no VM frames on this coroutine), record the yielded values and
                // continue the body as if resumed immediately.
                let capturing = self
                    .coros
                    .get(&self.active_coro)
                    .map(|c| {
                        c.frames.is_empty()
                            && c.ast_eager
                                .as_ref()
                                .map(|st| !st.captured)
                                .unwrap_or(false)
                    })
                    .unwrap_or(false);
                if capturing {
                    if let Some(st) = self
                        .coros
                        .get_mut(&self.active_coro)
                        .and_then(|c| c.ast_eager.as_mut())
                    {
                        st.yields.push(args);
                    }
                    Some(Ok(Vec::new()))
                } else {
                    Some(Err(EvalError::Yield(args)))
                }
            }
            BuiltinId::CoroutineStatus => {
                let Some(Val::Thread(cid, false)) = args.first().cloned() else {
                    return Some(Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'coroutine.status' (thread expected)".into(),
                    )));
                };
                let st = match self.coros.get(&cid).map(|c| c.status) {
                    Some(CoroStatus::Suspended) => "suspended",
                    Some(CoroStatus::Running) => "running",
                    Some(CoroStatus::Normal) => "normal",
                    _ => "dead",
                };
                Some(Ok(vec![Val::str_from(st.as_bytes().to_vec())]))
            }
            BuiltinId::CoroutineClose => {
                let Some(Val::Thread(cid, false)) = args.first().cloned() else {
                    return Some(Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'coroutine.close' (thread expected)".into(),
                    )));
                };
                if let Some(co) = self.coros.get_mut(&cid) {
                    if co.status == CoroStatus::Running || co.status == CoroStatus::Normal {
                        return Some(Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: cannot close a running/normal coroutine".into(),
                        )));
                    }
                    co.status = CoroStatus::Dead;
                    co.frames.clear();
                    co.debug_stack.clear();
                    co.ast_eager = None;
                }
                Some(Ok(vec![Val::Bool(true)]))
            }
            BuiltinId::CoroutineRunning => {
                let id = self.active_coro;
                let is_main = self.coro_call_chain.is_empty();
                Some(Ok(vec![Val::Thread(id, false), Val::Bool(is_main)]))
            }
            BuiltinId::CoroutineIsyieldable => {
                Some(Ok(vec![Val::Bool(!self.coro_call_chain.is_empty())]))
            }
            _ => None,
        }
    }

    fn exec_pcall(&mut self, ev: &mut Evaluator, args: Vec<Val>) -> Result<Vec<Val>, EvalError> {
        if args.is_empty() {
            return Err(EvalError::Runtime(
                "[string \"luraph\"]:1: missing argument #1 to 'pcall'".into(),
            ));
        }
        {
            let co = self.cur_coro()?;
            if co.call_depth + 1 >= co.max_calls {
                return Err(EvalError::StackOverflow);
            }
            if co.c_call_depth + 1 >= LUAI_MAXCCALLS {
                return Err(EvalError::Runtime("C stack overflow".into()));
            }
        }
        let func = args[0].clone();
        let call_args = args[1..].to_vec();
        let (saved_frames, saved_dbg, saved_depth, saved_c_depth) = {
            let co = self.cur_coro()?;
            (
                co.frames.len(),
                co.debug_stack.len(),
                co.call_depth,
                co.c_call_depth,
            )
        };

        {
            let co = self.cur_coro_mut()?;
            co.call_depth += 1;
            co.c_call_depth += 1;
            co.debug_stack.push(Val::Builtin(BuiltinId::Pcall));
        }

        let is_c_callee = matches!(func, Val::Builtin(_) | Val::HostFn(_, _));
        let res = self.call_value_sync(ev, func, call_args);

        // Unwind any leftover VM frames if an error occurred (yields keep frames intact).
        if !matches!(res, Err(EvalError::Yield(_))) {
            while self.cur_coro()?.frames.len() > saved_frames {
                if let Some(mut f) = self.cur_coro_mut()?.frames.pop() {
                    self.close_frame_upvals(&mut f);
                }
            }
        }
        {
            let co = self.cur_coro_mut()?;
            co.debug_stack.truncate(saved_dbg);
            co.call_depth = saved_depth;
            co.c_call_depth = saved_c_depth;
        }

        match res {
            Ok(mut vals) => {
                let mut out = Vec::with_capacity(vals.len() + 1);
                out.push(Val::Bool(true));
                out.append(&mut vals);
                Ok(out)
            }
            Err(EvalError::UserEntryReached(pid)) => Err(EvalError::UserEntryReached(pid)),
            Err(EvalError::StepLimitExceeded) => Err(EvalError::StepLimitExceeded),
            Err(err) if is_sandbox_halt_err(&err) => Err(err),
            Err(EvalError::Yield(vs)) => Err(EvalError::Yield(vs)),
            Err(EvalError::StackOverflow) => Ok(vec![
                Val::Bool(false),
                Val::str_from(
                    if is_c_callee {
                        b"stack overflow".to_vec()
                    } else {
                        b"[string \"luraph\"]:1: stack overflow".to_vec()
                    },
                ),
            ]),
            Err(EvalError::Runtime(msg)) => {
                if dbg_in_step_range(self.vm_steps) {
                    eprintln!("[DBG PCALL_ERR] step={} is_c={} msg={}", self.vm_steps, is_c_callee, msg);
                }
                let clean = if is_c_callee {
                    msg.strip_prefix("[string \"luraph\"]:1: ")
                        .unwrap_or(&msg)
                        .to_string()
                } else {
                    msg
                };
                Ok(vec![Val::Bool(false), Val::str_from(clean.into_bytes())])
            }
            Err(EvalError::LuaErrorVal(v)) => Ok(vec![Val::Bool(false), v]),
            Err(EvalError::EnvAccessAttempt(msg)) => {
                                Ok(vec![Val::Bool(false), Val::str_from(msg.into_bytes())])
            }
        }
    }

    fn exec_xpcall(&mut self, ev: &mut Evaluator, args: Vec<Val>) -> Result<Vec<Val>, EvalError> {
        if args.len() < 2 {
            return Err(EvalError::Runtime(
                "[string \"luraph\"]:1: missing argument to 'xpcall'".into(),
            ));
        }
        {
            let co = self.cur_coro()?;
            if co.call_depth + 1 >= co.max_calls {
                return Err(EvalError::StackOverflow);
            }
            if co.c_call_depth + 1 >= LUAI_MAXCCALLS {
                return Err(EvalError::Runtime("C stack overflow".into()));
            }
        }
        let func = args[0].clone();
        let handler = args[1].clone();
        let call_args = args[2..].to_vec();
        let (saved_frames, saved_dbg, saved_depth, saved_c_depth) = {
            let co = self.cur_coro()?;
            (
                co.frames.len(),
                co.debug_stack.len(),
                co.call_depth,
                co.c_call_depth,
            )
        };

        {
            let co = self.cur_coro_mut()?;
            co.call_depth += 1;
            co.c_call_depth += 1;
            co.debug_stack.push(Val::Builtin(BuiltinId::Xpcall));
        }

        let is_c_callee = matches!(func, Val::Builtin(_) | Val::HostFn(_, _));
        let res = self.call_value_sync(ev, func.clone(), call_args);

        match res {
            Ok(mut vals) => {
                {
                    let co = self.cur_coro_mut()?;
                    co.debug_stack.truncate(saved_dbg);
                    co.call_depth = saved_depth;
                    co.c_call_depth = saved_c_depth;
                }
                let mut out = Vec::with_capacity(vals.len() + 1);
                out.push(Val::Bool(true));
                out.append(&mut vals);
                Ok(out)
            }
            Err(err) if is_sandbox_halt_err(&err) => Err(err),
            Err(EvalError::Yield(vs)) => Err(EvalError::Yield(vs)),
            Err(err) => {
                let err_val = match err {
                    EvalError::StackOverflow => Val::str_from(
                        if is_c_callee {
                            b"stack overflow".to_vec()
                        } else {
                            b"[string \"luraph\"]:1: stack overflow".to_vec()
                        },
                    ),
                    EvalError::Runtime(msg) => {
                        let clean = if is_c_callee {
                            msg.strip_prefix("[string \"luraph\"]:1: ")
                                .unwrap_or(&msg)
                                .to_string()
                        } else {
                            msg
                        };
                        Val::str_from(clean.into_bytes())
                    }
                    EvalError::LuaErrorVal(v) => v,
                    EvalError::EnvAccessAttempt(msg) => {
                                                Val::str_from(msg.into_bytes())
                    }
                    _ => Val::Nil,
                };
                // In Luau, `xpcall`'s error handler sees `[..., xpcall, failed_func]` on the debug stack
                // AND gets +2500 extra call frames (`LUAI_ERRFUNC_EXTRA`) so `fn_18` can recurse 2,499 times!
                let mut pushed_failed = false;
                if self
                    .cur_coro()?
                    .debug_stack
                    .last()
                    .map(|v| !v.raw_eq(&func))
                    .unwrap_or(true)
                {
                    self.cur_coro_mut()?.debug_stack.push(func);
                    pushed_failed = true;
                }
                self.cur_coro_mut()?.max_calls += LUAI_ERRFUNC_EXTRA;
                let hres = self.call_value_sync(ev, handler, vec![err_val]);
                self.cur_coro_mut()?.max_calls -= LUAI_ERRFUNC_EXTRA;
                if pushed_failed {
                    self.cur_coro_mut()?.debug_stack.pop();
                }

                // Unwind all frames back to `saved_frames`
                while self.cur_coro()?.frames.len() > saved_frames {
                    if let Some(mut f) = self.cur_coro_mut()?.frames.pop() {
                        self.close_frame_upvals(&mut f);
                    }
                }
                {
                    let co = self.cur_coro_mut()?;
                    co.debug_stack.truncate(saved_dbg);
                    co.call_depth = saved_depth;
                    co.c_call_depth = saved_c_depth;
                }

                match hres {
                    Ok(vals) => Ok(vec![
                        Val::Bool(false),
                        vals.into_iter().next().unwrap_or(Val::Nil),
                    ]),
                    Err(err) if is_sandbox_halt_err(&err) => Err(err),
                    Err(_) => Ok(vec![
                        Val::Bool(false),
                        Val::str_from(b"error in error handling".to_vec()),
                    ]),
                }
            }
        }
    }

    fn resume_coro(
        &mut self,
        ev: &mut Evaluator,
        cid: u64,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        let Some(status) = self.coros.get(&cid).map(|c| c.status) else {
            return Ok(vec![
                Val::Bool(false),
                Val::str_from(b"cannot resume dead coroutine".to_vec()),
            ]);
        };
        if status != CoroStatus::Suspended {
            return Ok(vec![
                Val::Bool(false),
                Val::str_from(b"cannot resume non-suspended coroutine".to_vec()),
            ]);
        }

        let caller_cid = self.active_coro;
        let caller_c_depth = self
            .coros
            .get(&caller_cid)
            .map(|c| c.c_call_depth)
            .unwrap_or(0);
        // Iteratively collapse nested `coroutine.wrap(coroutine.wrap(...))` chains
        // in O(1) Rust stack space so 197 unhooked wrappers succeed (matching Luau's
        // LUAI_MAXCCALLS=200 anti-hook check) while 200+ wrappers trigger `C stack overflow`.
        let mut wrap_chain: Vec<u64> = Vec::new();
        let mut target_cid = cid;
        while let Some(inner) = self.coros.get(&target_cid).and_then(|c| {
            if !c.started && c.status == CoroStatus::Suspended {
                if let Val::Thread(inner, true) = c.entry_func {
                    return Some(inner);
                }
            }
            None
        }) {
            wrap_chain.push(target_cid);
            if caller_c_depth + wrap_chain.len() >= LUAI_MAXCCALLS {
                return Ok(vec![
                    Val::Bool(false),
                    Val::str_from(b"C stack overflow".to_vec()),
                ]);
            }
            target_cid = inner;
        }
        let cid = target_cid;
        for &wcid in &wrap_chain {
            if let Some(wc) = self.coros.get_mut(&wcid) {
                wc.started = true;
                wc.status = CoroStatus::Dead;
            }
        }
        self.coro_mut(caller_cid)?.status = CoroStatus::Normal;
        self.coro_call_chain.push(caller_cid);
        self.active_coro = cid;
        self.coro_mut(cid)?.status = CoroStatus::Running;

        let started = self.cur_coro()?.started;
        // Plain interpreter-closure coroutines: the AST evaluator cannot suspend its Rust
        // call stack, so run the body eagerly once (recording every coroutine.yield) and
        // serve the recorded yields on subsequent resumes.
        let is_ast_entry = if started {
            self.coros
                .get(&cid)
                .map(|c| c.ast_eager.is_some())
                .unwrap_or(false)
        } else {
            matches!(
                self.coros.get(&cid).map(|c| &c.entry_func),
                Some(Val::Closure(cl)) if cl.tag.is_none()
            )
        };
        if is_ast_entry {
            let res = self.resume_ast_coro(ev, cid, args);
            self.coro_call_chain.pop();
            self.active_coro = caller_cid;
            if let Some(caller) = self.coros.get_mut(&caller_cid) {
                caller.status = CoroStatus::Running;
            }
            return res;
        }
        let run_res = if !started {
            self.cur_coro_mut()?.started = true;
            let entry = self.cur_coro()?.entry_func.clone();
            self.call_value_sync(ev, entry, args)
        } else {
            // Resuming after a yield inside a VM frame: deliver `args` into the yielding call's rets!
            let pending_opt = if let Some(cf) = self.cur_coro_mut()?.frames.last_mut() {
                cf.pending_call
                    .take()
                    .map(|(rets_spec, next_disp, next_pc)| {
                        (cf.proto_id, cf.pc, rets_spec, next_disp, next_pc)
                    })
            } else {
                None
            };
            if let Some((pid, cpc, rets_spec, next_disp, next_pc)) = pending_opt {
                let rt = self.proto_rt(pid)?;
                let _ = self.store_call_rets(ev, &rt, cpc, &rets_spec, args);
                if let Some(cf) = self.cur_coro_mut()?.frames.last_mut() {
                    cf.disp_id = next_disp;
                    cf.pc = next_pc;
                }
            }
            self.run_vm_until(ev, 0)
        };

        // Restore caller coroutine
        self.coro_call_chain.pop();
        self.active_coro = caller_cid;
        if let Some(caller) = self.coros.get_mut(&caller_cid) {
            caller.status = CoroStatus::Running;
        }

        match run_res {
            Ok(vals) => {
                if let Some(co) = self.coros.get_mut(&cid) {
                    co.status = CoroStatus::Dead;
                    co.frames.clear();
                    co.debug_stack.clear();
                }
                let mut out = Vec::with_capacity(vals.len() + 1);
                out.push(Val::Bool(true));
                out.extend(vals);
                Ok(out)
            }
            Err(EvalError::Yield(yvals)) => {
                if let Some(co) = self.coros.get_mut(&cid) {
                    co.status = CoroStatus::Suspended;
                }
                let mut out = Vec::with_capacity(yvals.len() + 1);
                out.push(Val::Bool(true));
                out.extend(yvals);
                Ok(out)
            }
            Err(err) if is_sandbox_halt_err(&err) => Err(err),
            Err(err) => {
                if let Some(co) = self.coros.get_mut(&cid) {
                    co.status = CoroStatus::Dead;
                    co.frames.clear();
                    co.debug_stack.clear();
                }
                let msg = match err {
                    EvalError::Runtime(m) => Val::str_from(m.into_bytes()),
                    EvalError::LuaErrorVal(v) => v,
                    EvalError::StackOverflow => {
                        Val::str_from(b"[string \"luraph\"]:1: stack overflow".to_vec())
                    }
                    other => Val::str_from(format!("{}", other).into_bytes()),
                };
                Ok(vec![Val::Bool(false), msg])
            }
        }
    }

    /// Eager-capture coroutine driver for entry closures evaluated by the AST interpreter.
    /// The first resume runs the body to completion while recording every `coroutine.yield`;
    /// each yield returns no values to the body. Subsequent resumes hand out the recorded
    /// yields in order, followed by the body's return values (or its deferred error).
    fn resume_ast_coro(
        &mut self,
        ev: &mut Evaluator,
        cid: u64,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        let need_capture = self
            .coros
            .get(&cid)
            .map(|c| match &c.ast_eager {
                None => true,
                Some(st) => !st.captured,
            })
            .unwrap_or(false);
        if need_capture {
            let entry = match self.coros.get(&cid) {
                Some(c) => c.entry_func.clone(),
                None => Val::Nil,
            };
            if let Some(c) = self.coros.get_mut(&cid) {
                c.started = true;
                if c.ast_eager.is_none() {
                    c.ast_eager = Some(AstCoroState::default());
                }
            }
            let run_res = self.call_value_sync(ev, entry, args);
            match run_res {
                Ok(vals) => {
                    if let Some(st) = self
                        .coros
                        .get_mut(&cid)
                        .and_then(|c| c.ast_eager.as_mut())
                    {
                        st.final_vals = vals;
                        st.captured = true;
                    }
                }
                Err(EvalError::Yield(yvals)) => {
                    // A VM frame yielded inside the AST coroutine; capture what was produced.
                    if let Some(st) = self
                        .coros
                        .get_mut(&cid)
                        .and_then(|c| c.ast_eager.as_mut())
                    {
                        st.yields.push(yvals);
                        st.captured = true;
                    }
                }
                Err(err) if is_sandbox_halt_err(&err) => {
                    if let Some(co) = self.coros.get_mut(&cid) {
                        co.status = CoroStatus::Dead;
                        co.ast_eager = None;
                    }
                    return Err(err);
                }
                Err(err) => {
                    if let Some(st) = self
                        .coros
                        .get_mut(&cid)
                        .and_then(|c| c.ast_eager.as_mut())
                    {
                        st.deferred_err = Some(err);
                        st.captured = true;
                    }
                }
            }
        }

        enum AstDelivery {
            Yield(Vec<Val>),
            Return(Vec<Val>),
            Error(EvalError),
            Dead,
        }
        let delivery = match self.coros.get_mut(&cid).and_then(|c| c.ast_eager.as_mut()) {
            None => AstDelivery::Dead,
            Some(st) => {
                if st.next_yield < st.yields.len() {
                    let vals = st.yields[st.next_yield].clone();
                    st.next_yield += 1;
                    AstDelivery::Yield(vals)
                } else if !st.finished {
                    st.finished = true;
                    match st.deferred_err.take() {
                        Some(err) => AstDelivery::Error(err),
                        None => AstDelivery::Return(st.final_vals.clone()),
                    }
                } else {
                    AstDelivery::Dead
                }
            }
        };
        match delivery {
            AstDelivery::Yield(vals) => {
                if let Some(co) = self.coros.get_mut(&cid) {
                    co.status = CoroStatus::Suspended;
                }
                let mut out = Vec::with_capacity(vals.len() + 1);
                out.push(Val::Bool(true));
                out.extend(vals);
                Ok(out)
            }
            AstDelivery::Return(vals) => {
                if let Some(co) = self.coros.get_mut(&cid) {
                    co.status = CoroStatus::Dead;
                    co.ast_eager = None;
                }
                let mut out = Vec::with_capacity(vals.len() + 1);
                out.push(Val::Bool(true));
                out.extend(vals);
                Ok(out)
            }
            AstDelivery::Error(err) => {
                if let Some(co) = self.coros.get_mut(&cid) {
                    co.status = CoroStatus::Dead;
                    co.ast_eager = None;
                }
                if is_sandbox_halt_err(&err) {
                    return Err(err);
                }
                let msg = match err {
                    EvalError::Runtime(m) => Val::str_from(m.into_bytes()),
                    EvalError::LuaErrorVal(v) => v,
                    EvalError::StackOverflow => {
                        Val::str_from(b"[string \"luraph\"]:1: stack overflow".to_vec())
                    }
                    other => Val::str_from(format!("{}", other).into_bytes()),
                };
                Ok(vec![Val::Bool(false), msg])
            }
            AstDelivery::Dead => Ok(vec![
                Val::Bool(false),
                Val::str_from(b"cannot resume dead coroutine".to_vec()),
            ]),
        }
    }

    fn resume_coro_wrapped(
        &mut self,
        ev: &mut Evaluator,
        cid: u64,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        let mut res = self.resume_coro(ev, cid, args)?;
        if res.first().map(|v| v.is_truthy()).unwrap_or(false) {
            res.remove(0);
            Ok(res)
        } else {
            let err = res.get(1).cloned().unwrap_or(Val::Nil);
            Err(EvalError::LuaErrorVal(err))
        }
    }

    fn handle_host_fn(
        &mut self,
        ev: &mut Evaluator,
        id: u64,
        name: &'static str,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        if name == "__deferred_rt_slot" {
            let Some(&slot) = self.deferred_rt_slots.get(&id) else {
                return Err(EvalError::Runtime(
                    "[string \"luraph\"]:1: attempt to call a nil value".into(),
                ));
            };
            // If this outer-table slot was already resolved earlier, dispatch directly.
            let existing = self.outer_table.borrow().raw_get_int(slot);
            if let Val::Builtin(bid) = existing {
                return self.call_value_sync(ev, Val::Builtin(bid), args);
            }
            let inferred = infer_deferred_rt_builtin(&args, &self.unassigned_rt_builtins);
            if let Some(bid) = inferred {
                self.unassigned_rt_builtins.retain(|&b| b != bid);
                self.resolved_rt_builtins.insert(slot, bid);
                let _ = self
                    .outer_table
                    .borrow_mut()
                    .raw_set(Val::Num(slot as f64), Val::Builtin(bid));
                return self.call_value_sync(ev, Val::Builtin(bid), args);
            }
                        return Err(EvalError::Runtime(
                "[string \"luraph\"]:1: attempt to call a nil value".into(),
            ));
        }
        let Some(&kind) = self.env.host_fns.get(&id) else {
            return Err(EvalError::Runtime(format!("unknown HostFn #{}", id)));
        };
                match kind {
            HostFnKind::DebugInfo => self.exec_debug_info(args),
            HostFnKind::DebugGetinfo => {
                let target = args.first().cloned().unwrap_or(Val::Nil);
                let tid = ev.next_id();
                let mut tbl = LuaTable::new(tid);
                let (what, src, name_s) = match &target {
                    Val::Closure(_) => ("Lua", "[string \"luraph\"]", ""),
                    Val::Builtin(b) => ("C", "=[C]", b.luau_short_name()),
                    Val::HostFn(_, n) => ("C", "=[C]", *n),
                    _ => ("Lua", "[string \"luraph\"]", ""),
                };
                let _ = tbl.raw_set(Val::str_from(b"what".to_vec()), Val::str_from(what.as_bytes().to_vec()));
                let _ = tbl.raw_set(Val::str_from(b"source".to_vec()), Val::str_from(src.as_bytes().to_vec()));
                let _ = tbl.raw_set(Val::str_from(b"short_src".to_vec()), Val::str_from(src.as_bytes().to_vec()));
                let _ = tbl.raw_set(Val::str_from(b"name".to_vec()), Val::str_from(name_s.as_bytes().to_vec()));
                let _ = tbl.raw_set(Val::str_from(b"currentline".to_vec()), Val::Num(if what == "C" { -1.0 } else { 1.0 }));
                let _ = tbl.raw_set(Val::str_from(b"nups".to_vec()), Val::Num(0.0));
                let _ = tbl.raw_set(Val::str_from(b"numparams".to_vec()), Val::Num(0.0));
                let _ = tbl.raw_set(Val::str_from(b"is_vararg".to_vec()), Val::Num(1.0));
                let _ = tbl.raw_set(Val::str_from(b"func".to_vec()), target);
                Ok(vec![Val::Table(Rc::new(RefCell::new(tbl)))])
            }
            HostFnKind::ClonedFn(cid) | HostFnKind::CClosureWrap(cid) => {
                let Some(orig) = self.env.cloned_fns.get(&cid).cloned() else {
                    return Err(EvalError::Runtime("missing cloned function".into()));
                };
                self.call_value_sync(ev, orig, args)
            }
            HostFnKind::SharedTableFn("update") => {
                let Some(Val::Userdata(_, "SharedTable", st)) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "invalid argument #1 to 'SharedTable.update' (SharedTable expected)".into(),
                    ));
                };
                let key = args.get(1).cloned().unwrap_or(Val::Nil);
                let cb = args.get(2).cloned().unwrap_or(Val::Nil);
                let old = st.borrow().raw_get(&key);
                let res = self.call_value_sync(ev, cb, vec![old])?;
                let new_val = res.into_iter().next().unwrap_or(Val::Nil);
                let _ = st.borrow_mut().raw_set(key, new_val);
                Ok(Vec::new())
            }
            HostFnKind::BindableInvoke => {
                let Some(Val::Userdata(inst_id, "Instance", _)) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function Invoke".into(),
                    ));
                };
                if std::env::var("LURAPH_DBG_HTTP").is_ok() {
                    eprintln!("[DBG HTTP] BindableInvoke inst={} nargs={}", inst_id, args.len().saturating_sub(1));
                }
                let cb = self.env.bindable_callbacks.get(&inst_id).cloned();
                match cb {
                    Some(f) if !matches!(f, Val::Nil) => {
                        let mut ancestors = Vec::new();
                        let copied_args: Vec<Val> = args[1..]
                            .iter()
                            .map(|v| deep_copy_bindable_val(ev, v, &mut ancestors, 0))
                            .collect();
                        let r = self.call_value_sync(ev, f, copied_args).map(|vs| {
                            let mut ret_ancestors = Vec::new();
                            vs.iter()
                                .map(|v| deep_copy_bindable_val(ev, v, &mut ret_ancestors, 0))
                                .collect::<Vec<Val>>()
                        });
                        if std::env::var("LURAPH_DBG_HTTP").is_ok() {
                            if let Ok(ref vs) = r {
                                let desc: Vec<String> = vs
                                    .iter()
                                    .map(|v| match v {
                                        Val::Table(t) => {
                                            let tb = t.borrow();
                                            let items: Vec<String> = tb
                                                .array
                                                .iter()
                                                .take(12)
                                                .map(|x| format!("{:?}", x))
                                                .collect();
                                            format!("tbl(arr={}, [{}])", tb.array.len(), items.join(", "))
                                        }
                                        other => format!("{:?}", other),
                                    })
                                    .collect();
                                eprintln!("[DBG HTTP] BindableInvoke res=Ok({}) vals=[{}]", vs.len(), desc.join("; "));
                            } else {
                                eprintln!("[DBG HTTP] BindableInvoke res={:?}", r.as_ref().map(|v| v.len()));
                            }
                        }
                        r
                    }
                    _ => Ok(Vec::new()),
                }
            }
            HostFnKind::DebugTraceback => Ok(vec![Val::str_from(b"[string \"luraph\"]:1\n".to_vec())]),
            HostFnKind::TaskSpawn => {
                let Some(entry_func) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: missing argument #1 to 'task.spawn'".into(),
                    ));
                };
                if !matches!(
                    entry_func,
                    Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _)
                ) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'task.spawn'".into(),
                    ));
                }
                let cid = ev.next_id();
                self.coros.insert(
                    cid,
                    LuaCoro {
                        status: CoroStatus::Suspended,
                        entry_func,
                        started: false,
                        frames: Vec::new(),
                        debug_stack: Vec::new(),
                        call_depth: 0,
                        c_call_depth: 0,
                        max_calls: LUAI_MAXCALLS,
                        ast_eager: None,
                    },
                );
                let _ = self.resume_coro(ev, cid, args[1..].to_vec())?;
                Ok(vec![Val::Thread(cid, false)])
            }
            HostFnKind::TaskDefer => {
                let Some(entry_func) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: missing argument #1 to 'task.defer'".into(),
                    ));
                };
                if !matches!(
                    entry_func,
                    Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _)
                ) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'task.defer'".into(),
                    ));
                }
                let cid = ev.next_id();
                self.coros.insert(
                    cid,
                    LuaCoro {
                        status: CoroStatus::Suspended,
                        entry_func,
                        started: false,
                        frames: Vec::new(),
                        debug_stack: Vec::new(),
                        call_depth: 0,
                        c_call_depth: 0,
                        max_calls: LUAI_MAXCALLS,
                        ast_eager: None,
                    },
                );
                Ok(vec![Val::Thread(cid, false)])
            }
            HostFnKind::TaskDelay => {
                if args.len() < 2 {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: missing argument to 'task.delay'".into(),
                    ));
                }
                let _ = arg_num(&args, 0, "task.delay")?;
                let entry_func = args[1].clone();
                if !matches!(
                    entry_func,
                    Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _)
                ) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #2 to 'task.delay'".into(),
                    ));
                }
                let cid = ev.next_id();
                self.coros.insert(
                    cid,
                    LuaCoro {
                        status: CoroStatus::Suspended,
                        entry_func,
                        started: false,
                        frames: Vec::new(),
                        debug_stack: Vec::new(),
                        call_depth: 0,
                        c_call_depth: 0,
                        max_calls: LUAI_MAXCALLS,
                        ast_eager: None,
                    },
                );
                Ok(vec![Val::Thread(cid, false)])
            }
            HostFnKind::TaskCancel => {
                let Some(Val::Thread(cid, false)) = args.first().cloned() else {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'task.cancel' (thread expected)".into(),
                    ));
                };
                if let Some(co) = self.coros.get_mut(&cid) {
                    co.status = CoroStatus::Dead;
                    co.frames.clear();
                    co.debug_stack.clear();
                }
                Ok(Vec::new())
            }
            HostFnKind::TaskWait => {
                if let Some(v) = args.first() {
                    if !matches!(v, Val::Nil) && v.as_num().is_none() {
                        return Err(EvalError::Runtime(
                            "[string \"luraph\"]:1: invalid argument #1 to 'task.wait' (number expected)".into(),
                        ));
                    }
                }
                if self.env.precheck_succeeded && self.coro_call_chain.is_empty() {
                    return Ok(vec![Val::Num(0.016)]);
                }
                Err(EvalError::Yield(vec![Val::Num(0.0)]))
            }
            HostFnKind::SignalWait => {
                if !matches!(args.first(), Some(Val::Userdata(_, "RBXScriptSignal", _))) {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: Expected ':' not '.' calling member function Wait".into(),
                    ));
                }
                if self.env.precheck_succeeded && self.coro_call_chain.is_empty() {
                    return Ok(vec![Val::Num(0.016)]);
                }
                Err(EvalError::Yield(Vec::new()))
            }
            _ => {
                {
                    let co = self.cur_coro()?;
                    if co.call_depth + 1 >= co.max_calls {
                        return Err(EvalError::StackOverflow);
                    }
                }
                {
                    let co = self.cur_coro_mut()?;
                    co.call_depth += 1;
                    co.debug_stack.push(Val::HostFn(id, name));
                }
                let res = self.env.call_pure_host_fn(ev, kind, args);
                if let Ok(co) = self.cur_coro_mut() {
                    co.debug_stack.pop();
                    co.call_depth = co.call_depth.saturating_sub(1);
                }
                res
            }
        }
    }

    fn exec_debug_info(&self, args: Vec<Val>) -> Result<Vec<Val>, EvalError> {
        if args.len() < 2 {
            return Err(EvalError::Runtime(
                "[string \"luraph\"]:1: missing argument to 'debug.info'".into(),
            ));
        }
        let (coro_id_opt, target_arg, opts_arg) = match &args[0] {
            Val::Thread(tid, _) => {
                if args.len() < 3 {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: missing argument #3 to 'debug.info'".into(),
                    ));
                }
                (Some(*tid), &args[1], &args[2])
            }
            _ => (None, &args[0], &args[1]),
        };
        let target_val = match target_arg {
            Val::Num(n) => {
                let level = *n as i64;
                if level < 0 {
                    return Err(EvalError::Runtime(
                        "[string \"luraph\"]:1: invalid argument #1 to 'debug.info' (level must be non-negative)".into(),
                    ));
                }
                let co = match coro_id_opt {
                    Some(tid) => self.coros.get(&tid).ok_or_else(|| {
                        EvalError::Runtime("[string \"luraph\"]:1: invalid thread".into())
                    })?,
                    None => self.cur_coro()?,
                };
                let stk = &co.debug_stack;
                let is_cur = coro_id_opt.is_none() || coro_id_opt == Some(self.active_coro);
                if level == 0 && is_cur {
                    // level 0 = debug.info itself
                    Val::HostFn(0, "info")
                } else if !is_cur {
                    // External thread: level 0 = top of its stack (or entry_func if not yet started)
                    if stk.is_empty() {
                        if level == 0 && !co.started {
                            co.entry_func.clone()
                        } else {
                            return Ok(Vec::new());
                        }
                    } else {
                        let idx_from_end = (level as usize) + 1;
                        if idx_from_end > stk.len() {
                            return Ok(Vec::new());
                        }
                        stk[stk.len() - idx_from_end].clone()
                    }
                } else {
                    // level 1 = top of debug_stack (direct caller of debug.info)
                    let idx_from_end = level as usize;
                    if idx_from_end > stk.len() {
                        return Ok(Vec::new());
                    }
                    stk[stk.len() - idx_from_end].clone()
                }
            }
            Val::Closure(_) | Val::Builtin(_) | Val::HostFn(_, _) => target_arg.clone(),
            other => {
                return Err(EvalError::Runtime(format!(
                    "[string \"luraph\"]:1: invalid argument #1 to 'debug.info' (got {})",
                    other.type_name()
                )));
            }
        };
        let opts = match opts_arg {
            Val::Str(s) => s.as_slice(),
            _ => {
                return Err(EvalError::Runtime(
                    "[string \"luraph\"]:1: invalid argument #2 to 'debug.info' (string expected)".into(),
                ));
            }
        };

        let (src, line, name, nparams, isvararg) = match &target_val {
            Val::Builtin(bid) => ("[C]", -1i64, bid.luau_short_name(), 0i64, true),
            Val::HostFn(_, nm) => ("[C]", -1i64, *nm, 0i64, true),
            Val::Closure(c) => (
                "[string \"luraph\"]",
                1i64,
                "",
                c.body.params.len() as i64,
                c.body.is_vararg,
            ),
            _ => ("[C]", -1i64, "", 0i64, true),
        };

        let mut out = Vec::new();
        let mut seen = [false; 256];
        for &ch in opts {
            if seen[ch as usize] {
                return Err(EvalError::Runtime(format!(
                    "[string \"luraph\"]:1: duplicate option '{}' to 'debug.info'",
                    ch as char
                )));
            }
            seen[ch as usize] = true;
            match ch {
                b's' => out.push(Val::str_from(src.as_bytes().to_vec())),
                b'l' => out.push(Val::Num(line as f64)),
                b'n' => out.push(Val::str_from(name.as_bytes().to_vec())),
                b'a' => {
                    out.push(Val::Num(nparams as f64));
                    out.push(Val::Bool(isvararg));
                }
                b'f' => out.push(target_val.clone()),
                _ => {
                    return Err(EvalError::Runtime(format!(
                        "[string \"luraph\"]:1: invalid option '{}' to 'debug.info'",
                        ch as char
                    )));
                }
            }
        }
        Ok(out)
    }

    // ========================================================================
    // Template evaluation & opcode execution
    // ========================================================================

    fn decode_raw_const(
        &mut self,
        ev: &mut Evaluator,
        rt: &Rc<RefCell<VmProtoRuntime>>,
        pc: usize,
        col: u8,
        off: i32,
    ) -> Result<Val, EvalError> {
        let idx = (pc as i64 + off as i64).max(0) as usize;
        let (tbl_opt, chunk_id) = {
            let rtb = rt.borrow();
            (rtb.const_cols[col as usize].clone(), rtb.chunk_id)
        };
        let Some(tbl) = tbl_opt else {
            return Ok(Val::Nil);
        };
        let (existing, pool_key) = {
            let tb = tbl.borrow();
            let ex = tb.raw_get_int(idx as i64);
            let pk = if matches!(ex, Val::Nil) && chunk_id != 0 {
                let m1 = tb.raw_get_int(-1);
                let m2 = tb.raw_get_int(-2);
                let cid_from = |v: &Val| -> Option<i64> {
                    if let Val::Table(t) = v {
                        t.borrow().raw_get_int(idx as i64).as_i64()
                    } else {
                        None
                    }
                };
                if let Some(cid) = cid_from(&m1) {
                    Some((chunk_id, cid, m2.to_table_key()))
                } else if let Some(cid) = cid_from(&m2) {
                    Some((chunk_id, cid, m1.to_table_key()))
                } else {
                    None
                }
            } else {
                None
            };
            (ex, pk)
        };
        if !matches!(existing, Val::Nil) {
            return Ok(existing);
        }
        if let Some(ref pk) = pool_key {
            if let Some(cached) = self.const_pool_cache.get(pk) {
                tbl.borrow_mut().raw_set_int(idx as i64, cached.clone());
                return Ok(cached.clone());
            }
        }
        let saved_max = ev.max_steps;
        let next_max = ev.steps.saturating_add(10_000_000);
        ev.max_steps = if self.brute_guard_buf_id.is_some() {
            next_max.min(saved_max)
        } else {
            next_max
        };
        let tbl_id_for_dbg = tbl.borrow().id;
        let res = ev.index_get_hosted(Val::Table(tbl), Val::Num(idx as f64), Some(self));
        ev.max_steps = saved_max;
        let v = res?;
        static DBG_PROTO_CONST: OnceLock<bool> = OnceLock::new();
        if *DBG_PROTO_CONST.get_or_init(|| std::env::var("LURAPH_DBG_PROTO_CONST").is_ok()) && matches!(&v, Val::Closure(_)) {
            if let Some((_, cid, _)) = &pool_key {
                eprintln!("[DBG VMPROTOCONST] tbl={} idx={} cid={}", tbl_id_for_dbg, idx, cid);
            }
        }
        if let Some(pk) = pool_key {
            self.const_pool_cache.insert(pk, v.clone());
        }
        Ok(v)
    }

    fn read_int_col(rt: &Rc<RefCell<VmProtoRuntime>>, pc: usize, col: u8, off: i32) -> i64 {
        let idx = (pc as i64 + off as i64).max(0) as usize;
        *rt.borrow().cols[col as usize].get(idx).unwrap_or(&0)
    }

    fn eval_tmpl_i64(
        &mut self,
        ev: &mut Evaluator,
        rt: &Rc<RefCell<VmProtoRuntime>>,
        pc: usize,
        tv: &TmplVal,
    ) -> Option<i64> {
        match tv {
            TmplVal::IntCol(c, off) => Some(Self::read_int_col(rt, pc, *c, *off)),
            TmplVal::Lit(c) => c.as_i64(),
            TmplVal::Add(a, b) => Some(
                self.eval_tmpl_i64(ev, rt, pc, a)?
                    .wrapping_add(self.eval_tmpl_i64(ev, rt, pc, b)?),
            ),
            TmplVal::Sub(a, b) => Some(
                self.eval_tmpl_i64(ev, rt, pc, a)?
                    .wrapping_sub(self.eval_tmpl_i64(ev, rt, pc, b)?),
            ),
            TmplVal::ConstCol(c, off) => self.decode_raw_const(ev, rt, pc, *c, *off).ok()?.as_i64(),
            _ => self.eval_tmpl_val(ev, rt, pc, tv).ok()?.as_i64(),
        }
    }

    fn eval_tmpl_u32(
        &mut self,
        ev: &mut Evaluator,
        rt: &Rc<RefCell<VmProtoRuntime>>,
        pc: usize,
        tv: &TmplVal,
    ) -> u32 {
        self.eval_tmpl_i64(ev, rt, pc, tv).unwrap_or(0).max(0) as u32
    }

    fn read_upval_slot(&self, idx: u32, is_cell: bool) -> Result<Val, EvalError> {
        let f = self.top_frame()?;
        let Val::Table(ref uvt) = f.upvals else {
            return Ok(Val::Nil);
        };
        let entry = uvt.borrow().raw_get_int(idx as i64);
        if !is_cell {
            return Ok(entry);
        }
        let Val::Table(cell) = entry else {
            return Ok(entry);
        };
        let slots = self
            .factory_vec
            .get(f.factory_idx)
            .map(|fac| fac.roles.upval_cell_slots)
            .unwrap_or_default();
        let cb = cell.borrow();
        let storage = cb.raw_get_int(slots.storage_field);
        let key = cb.raw_get_int(slots.index_field);
        drop(cb);
        Ok(match storage {
            Val::Table(st) => st.borrow().raw_get(&key),
            _ => Val::Nil,
        })
    }

    fn write_upval_slot(&self, idx: u32, is_cell: bool, val: Val) -> Result<(), EvalError> {
        let f = self.top_frame()?;
        let Val::Table(ref uvt) = f.upvals else {
            return Ok(());
        };
        if !is_cell {
            uvt.borrow_mut().raw_set_int(idx as i64, val);
            return Ok(());
        }
        let entry = uvt.borrow().raw_get_int(idx as i64);
        let Val::Table(cell) = entry else {
            return Ok(());
        };
        let slots = self
            .factory_vec
            .get(f.factory_idx)
            .map(|fac| fac.roles.upval_cell_slots)
            .unwrap_or_default();
        let (storage, key) = {
            let cb = cell.borrow();
            (
                cb.raw_get_int(slots.storage_field),
                cb.raw_get_int(slots.index_field),
            )
        };
        if let Val::Table(st) = storage {
            st.borrow_mut()
                .raw_set(key, val)
                .map_err(EvalError::Runtime)?;
        }
        Ok(())
    }

    fn eval_tmpl_val(
        &mut self,
        ev: &mut Evaluator,
        rt: &Rc<RefCell<VmProtoRuntime>>,
        pc: usize,
        tv: &TmplVal,
    ) -> Result<Val, EvalError> {
        match tv {
            TmplVal::IntCol(c, off) => Ok(Val::Num(Self::read_int_col(rt, pc, *c, *off) as f64)),
            TmplVal::ConstCol(c, off) => self.decode_raw_const(ev, rt, pc, *c, *off),
            TmplVal::Reg(inner) => {
                let r = match inner.as_ref() {
                    TmplVal::IntCol(c, off) => Self::read_int_col(rt, pc, *c, *off),
                    _ => self.eval_tmpl_i64(ev, rt, pc, inner).unwrap_or(0),
                };
                Ok(self.top_frame()?.regs.borrow().raw_get_int(r))
            }
            TmplVal::Add(a, b) => {
                let lv = self.eval_tmpl_val(ev, rt, pc, a)?;
                let rv = self.eval_tmpl_val(ev, rt, pc, b)?;
                ev.eval_binop_vals_hosted(BinOp::Add, lv, rv, Some(self))
            }
            TmplVal::Sub(a, b) => {
                let lv = self.eval_tmpl_val(ev, rt, pc, a)?;
                let rv = self.eval_tmpl_val(ev, rt, pc, b)?;
                ev.eval_binop_vals_hosted(BinOp::Sub, lv, rv, Some(self))
            }
            TmplVal::Lit(c) => Ok(const_to_val(c)),
            TmplVal::UpvalCell(inner) => {
                let idx = self.eval_tmpl_u32(ev, rt, pc, inner);
                self.read_upval_slot(idx, true)
            }
            TmplVal::UpvalRaw(inner) => {
                let idx = self.eval_tmpl_u32(ev, rt, pc, inner);
                self.read_upval_slot(idx, false)
            }
            TmplVal::Env => Ok(Val::Table(self.env.env_table.clone())),
            TmplVal::Chunk => Ok(rt
                .borrow()
                .chunk_tbl
                .clone()
                .map(Val::Table)
                .unwrap_or(Val::Nil)),
            TmplVal::VmInternal(name) => match name.as_str() {
                "REGFILE" => Ok(Val::Table(self.top_frame()?.regs.clone())),
                "INTCOL0" => Ok(rt.borrow().int_col_tables[0].clone().map(Val::Table).unwrap_or(Val::Nil)),
                "INTCOL1" => Ok(rt.borrow().int_col_tables[1].clone().map(Val::Table).unwrap_or(Val::Nil)),
                "INTCOL2" => Ok(rt.borrow().int_col_tables[2].clone().map(Val::Table).unwrap_or(Val::Nil)),
                "INTCOL3" => Ok(rt.borrow().int_col_tables[3].clone().map(Val::Table).unwrap_or(Val::Nil)),
                _ => Ok(Val::Nil),
            },
            TmplVal::RuntimeTable => Ok(Val::Table(self.outer_table.clone())),
            TmplVal::RuntimeIndex(key_tv) => {
                let kv = self.eval_tmpl_val(ev, rt, pc, key_tv)?;
                let v = self.outer_table.borrow().raw_get(&kv);
                if matches!(v, Val::Nil) {
                    if let Some(slot) = kv.as_i64() {
                        if !self.unassigned_rt_builtins.is_empty() && (0..=256).contains(&slot) {
                            let hid = ev.next_id();
                            self.deferred_rt_slots.insert(hid, slot);
                            return Ok(Val::HostFn(hid, "__deferred_rt_slot"));
                        }
                                            }
                }
                Ok(v)
            }
            TmplVal::KeyReg(k) => {
                let kv = self
                    .top_frame()?
                    .keys
                    .get(*k as usize)
                    .copied()
                    .flatten()
                    .unwrap_or(0);
                Ok(Val::Num(kv as f64))
            }
            TmplVal::Vararg => Ok(self
                .top_frame()?
                .varargs
                .first()
                .cloned()
                .unwrap_or(Val::Nil)),
            TmplVal::Index(t_tv, k_tv) => {
                let tbl = self.eval_tmpl_val(ev, rt, pc, t_tv)?;
                let key = self.eval_tmpl_val(ev, rt, pc, k_tv)?;
                ev.index_get_hosted(tbl, key, Some(self))
            }
            TmplVal::BinOp(op, l, r) => {
                let lv = self.eval_tmpl_val(ev, rt, pc, l)?;
                let rv = self.eval_tmpl_val(ev, rt, pc, r)?;
                self.eval_ir_binop(ev, *op, lv, rv)
            }
            TmplVal::UnOp(op, v) => {
                let val = self.eval_tmpl_val(ev, rt, pc, v)?;
                self.eval_ir_unop(ev, *op, val)
            }
            TmplVal::BuiltinCall(bid, args) => {
                let mut avals = Vec::with_capacity(args.len());
                for a in args {
                    avals.push(self.eval_tmpl_val(ev, rt, pc, a)?);
                }
                let res = self.call_value_sync(ev, Val::Builtin(*bid), avals)?;
                Ok(res.into_iter().next().unwrap_or(Val::Nil))
            }
            TmplVal::NewTable => Ok(ev.new_table_val()),
            TmplVal::CallResult { func, args, packed } => {
                let fval = self.eval_tmpl_val(ev, rt, pc, func)?;
                let avals = self.eval_tmpl_call_args(ev, rt, pc, args)?;
                let res = self.call_value_sync(ev, fval, avals)?;
                if *packed {
                    Ok(pack_vals_table(ev, res))
                } else {
                    Ok(res.into_iter().next().unwrap_or(Val::Nil))
                }
            }
            TmplVal::UnpackPack(r_tv) | TmplVal::UnpackPackFrom(r_tv, _) => {
                let r = self.eval_tmpl_u32(ev, rt, pc, r_tv);
                Ok(self.top_frame()?.regs.borrow().raw_get_int(r as i64))
            }
            TmplVal::UnpackRegRange(a_tv, _) => {
                let r = self.eval_tmpl_u32(ev, rt, pc, a_tv);
                Ok(self.top_frame()?.regs.borrow().raw_get_int(r as i64))
            }
        }
    }

    fn eval_tmpl_val_multi(
        &mut self,
        ev: &mut Evaluator,
        rt: &Rc<RefCell<VmProtoRuntime>>,
        pc: usize,
        tv: &TmplVal,
    ) -> Result<Vec<Val>, EvalError> {
        match tv {
            TmplVal::Vararg => Ok(self.top_frame()?.varargs.clone()),
            TmplVal::UnpackPack(r_tv) => {
                let r = self.eval_tmpl_u32(ev, rt, pc, r_tv);
                let pack = self.top_frame()?.regs.borrow().raw_get_int(r as i64);
                Ok(unpack_pack_table(&pack, 1))
            }
            TmplVal::UnpackPackFrom(r_tv, s_tv) => {
                let r = self.eval_tmpl_u32(ev, rt, pc, r_tv);
                let s = self.eval_tmpl_i64(ev, rt, pc, s_tv).unwrap_or(1).max(1);
                let pack = self.top_frame()?.regs.borrow().raw_get_int(r as i64);
                Ok(unpack_pack_table(&pack, s))
            }
            TmplVal::UnpackRegRange(a_tv, b_tv) => {
                let a = self.eval_tmpl_i64(ev, rt, pc, a_tv).unwrap_or(0);
                let b = self.eval_tmpl_i64(ev, rt, pc, b_tv).unwrap_or(-1);
                let regs = self.top_frame()?.regs.borrow();
                let mut out = Vec::new();
                for i in a..=b {
                    out.push(regs.raw_get_int(i));
                }
                Ok(out)
            }
            TmplVal::CallResult {
                func,
                args,
                packed: false,
            } => {
                let fval = self.eval_tmpl_val(ev, rt, pc, func)?;
                let avals = self.eval_tmpl_call_args(ev, rt, pc, args)?;
                self.call_value_sync(ev, fval, avals)
            }
            _ => Ok(vec![self.eval_tmpl_val(ev, rt, pc, tv)?]),
        }
    }

    fn eval_tmpl_call_args(
        &mut self,
        ev: &mut Evaluator,
        rt: &Rc<RefCell<VmProtoRuntime>>,
        pc: usize,
        args: &TmplCallArgs,
    ) -> Result<Vec<Val>, EvalError> {
        match args {
            TmplCallArgs::Fixed(vs) => {
                let Some((last_tv, init)) = vs.split_last() else {
                    return Ok(Vec::new());
                };
                let mut out = Vec::with_capacity(vs.len());
                for v in init {
                    out.push(self.eval_tmpl_val(ev, rt, pc, v)?);
                }
                let last = self.eval_tmpl_val_multi(ev, rt, pc, last_tv)?;
                out.extend(last);
                Ok(out)
            }
            TmplCallArgs::Range { base, count } => {
                let b = self.eval_tmpl_i64(ev, rt, pc, base).unwrap_or(0);
                let c = self.eval_tmpl_i64(ev, rt, pc, count).unwrap_or(0).max(0) as usize;
                let regs = self.top_frame()?.regs.borrow();
                let mut out = Vec::with_capacity(c);
                for i in 0..c {
                    out.push(regs.raw_get_int(b + i as i64));
                }
                Ok(out)
            }
            TmplCallArgs::RangeWithPack { fixed, pack_reg } => {
                let mut out = Vec::with_capacity(fixed.len() + 4);
                for v in fixed {
                    out.push(self.eval_tmpl_val(ev, rt, pc, v)?);
                }
                let pr = self.eval_tmpl_i64(ev, rt, pc, pack_reg).unwrap_or(0);
                let pack = self.top_frame()?.regs.borrow().raw_get_int(pr);
                out.extend(unpack_pack_table(&pack, 1));
                Ok(out)
            }
            TmplCallArgs::RangeOpen {
                base,
                fixed_count,
                pack_reg,
            } => {
                let b = self.eval_tmpl_i64(ev, rt, pc, base).unwrap_or(0);
                let c = self.eval_tmpl_i64(ev, rt, pc, fixed_count).unwrap_or(0).max(0) as usize;
                let pr = self.eval_tmpl_i64(ev, rt, pc, pack_reg).unwrap_or(0);
                let (mut out, pack) = {
                    let regs = self.top_frame()?.regs.borrow();
                    let mut v = Vec::with_capacity(c + 4);
                    for i in 0..c {
                        v.push(regs.raw_get_int(b + i as i64));
                    }
                    (v, regs.raw_get_int(pr))
                };
                out.extend(unpack_pack_table(&pack, 1));
                Ok(out)
            }
        }
    }

    fn eval_tmpl_return_vals(
        &mut self,
        ev: &mut Evaluator,
        rt: &Rc<RefCell<VmProtoRuntime>>,
        pc: usize,
        rv: &TmplReturnVals,
    ) -> Result<Vec<Val>, EvalError> {
        match rv {
            TmplReturnVals::Empty => Ok(Vec::new()),
            TmplReturnVals::Fixed(vs) => {
                let Some((last_tv, init)) = vs.split_last() else {
                    return Ok(Vec::new());
                };
                let mut out = Vec::with_capacity(vs.len());
                for v in init {
                    out.push(self.eval_tmpl_val(ev, rt, pc, v)?);
                }
                let last = self.eval_tmpl_val_multi(ev, rt, pc, last_tv)?;
                out.extend(last);
                Ok(out)
            }
            TmplReturnVals::Range { base, end } => {
                let b = self.eval_tmpl_i64(ev, rt, pc, base).unwrap_or(0);
                let e = self.eval_tmpl_i64(ev, rt, pc, end).unwrap_or(-1);
                let regs = self.top_frame()?.regs.borrow();
                let mut out = Vec::new();
                for i in b..=e {
                    out.push(regs.raw_get_int(i));
                }
                Ok(out)
            }
            TmplReturnVals::Pack(r_tv) => {
                let r = self.eval_tmpl_i64(ev, rt, pc, r_tv).unwrap_or(0);
                let pack = self.top_frame()?.regs.borrow().raw_get_int(r);
                Ok(unpack_pack_table(&pack, 1))
            }
            TmplReturnVals::FixedPlusPack { fixed, pack_reg } => {
                let mut out = Vec::with_capacity(fixed.len() + 4);
                for v in fixed {
                    out.push(self.eval_tmpl_val(ev, rt, pc, v)?);
                }
                let pr = self.eval_tmpl_i64(ev, rt, pc, pack_reg).unwrap_or(0);
                let pack = self.top_frame()?.regs.borrow().raw_get_int(pr);
                out.extend(unpack_pack_table(&pack, 1));
                Ok(out)
            }
            TmplReturnVals::RangePlusPack {
                base,
                fixed_count,
                pack_reg,
            } => {
                let b = self.eval_tmpl_i64(ev, rt, pc, base).unwrap_or(0);
                let fc = self.eval_tmpl_i64(ev, rt, pc, fixed_count).unwrap_or(0).clamp(0, 256);
                let pr = self.eval_tmpl_i64(ev, rt, pc, pack_reg).unwrap_or(0);
                let regs = self.top_frame()?.regs.borrow();
                let mut out = Vec::with_capacity((fc as usize) + 4);
                for i in 0..fc {
                    out.push(regs.raw_get_int(b + i));
                }
                let pack = regs.raw_get_int(pr);
                out.extend(unpack_pack_table(&pack, 1));
                Ok(out)
            }
        }
    }

    fn store_call_rets(
        &mut self,
        ev: &mut Evaluator,
        rt: &Rc<RefCell<VmProtoRuntime>>,
        pc: usize,
        rets: &TmplCallRets,
        vals: Vec<Val>,
    ) -> Result<(), EvalError> {
        match rets {
            TmplCallRets::None => Ok(()),
            TmplCallRets::Single(r_tv) => {
                let r = self.eval_tmpl_i64(ev, rt, pc, r_tv).unwrap_or(0);
                let v = vals.into_iter().next().unwrap_or(Val::Nil);
                self.top_frame()?.regs.borrow_mut().raw_set_int(r, v);
                Ok(())
            }
            TmplCallRets::Multi(rs) => {
                let mut idxs = Vec::with_capacity(rs.len());
                for r_tv in rs {
                    idxs.push(self.eval_tmpl_i64(ev, rt, pc, r_tv).unwrap_or(0));
                }
                let mut regs = self.top_frame()?.regs.borrow_mut();
                for (i, r) in idxs.into_iter().enumerate() {
                    let v = vals.get(i).cloned().unwrap_or(Val::Nil);
                    regs.raw_set_int(r, v);
                }
                Ok(())
            }
            TmplCallRets::Range { base, count } => {
                let b = self.eval_tmpl_i64(ev, rt, pc, base).unwrap_or(0);
                let c = self.eval_tmpl_i64(ev, rt, pc, count).unwrap_or(0).max(0) as usize;
                let mut regs = self.top_frame()?.regs.borrow_mut();
                for i in 0..c {
                    let v = vals.get(i).cloned().unwrap_or(Val::Nil);
                    regs.raw_set_int(b + i as i64, v);
                }
                Ok(())
            }
            TmplCallRets::Pack(r_tv) => {
                let r = self.eval_tmpl_i64(ev, rt, pc, r_tv).unwrap_or(0);
                let pt = pack_vals_table(ev, vals);
                self.top_frame()?.regs.borrow_mut().raw_set_int(r, pt);
                Ok(())
            }
        }
    }

    fn eval_tmpl_cond(
        &mut self,
        ev: &mut Evaluator,
        rt: &Rc<RefCell<VmProtoRuntime>>,
        pc: usize,
        cond: &TmplCond,
    ) -> Result<bool, EvalError> {
        match cond {
            TmplCond::Truthy(v) => Ok(self.eval_tmpl_val(ev, rt, pc, v)?.is_truthy()),
            TmplCond::Falsy(v) => Ok(!self.eval_tmpl_val(ev, rt, pc, v)?.is_truthy()),
            TmplCond::Cmp { op, lhs, rhs } => {
                let l = self.eval_tmpl_val(ev, rt, pc, lhs)?;
                let r = self.eval_tmpl_val(ev, rt, pc, rhs)?;
                Ok(self.eval_ir_binop(ev, *op, l, r)?.is_truthy())
            }
        }
    }

    fn eval_ir_binop(
        &mut self,
        ev: &mut Evaluator,
        op: IrBinOp,
        l: Val,
        r: Val,
    ) -> Result<Val, EvalError> {
        if let (Val::Num(a), Val::Num(b)) = (&l, &r) {
            return Ok(match op {
                IrBinOp::Add => Val::Num(*a + *b),
                IrBinOp::Sub => Val::Num(*a - *b),
                IrBinOp::Mul => Val::Num(*a * *b),
                IrBinOp::Div => Val::Num(*a / *b),
                IrBinOp::FloorDiv => Val::Num((*a / *b).floor()),
                IrBinOp::Mod => Val::Num(*a - (*a / *b).floor() * *b),
                IrBinOp::Pow => Val::Num(a.powf(*b)),
                IrBinOp::Eq => Val::Bool(*a == *b),
                IrBinOp::Ne => Val::Bool(*a != *b),
                IrBinOp::Lt => Val::Bool(*a < *b),
                IrBinOp::Le => Val::Bool(*a <= *b),
                IrBinOp::Gt => Val::Bool(*a > *b),
                IrBinOp::Ge => Val::Bool(*a >= *b),
                IrBinOp::BitXor => Val::Num((to_u32(*a) ^ to_u32(*b)) as f64),
                IrBinOp::BitAnd => Val::Num((to_u32(*a) & to_u32(*b)) as f64),
                IrBinOp::BitOr => Val::Num((to_u32(*a) | to_u32(*b)) as f64),
                IrBinOp::Imul32 => Val::Num(to_u32(*a).wrapping_mul(to_u32(*b)) as f64),
                IrBinOp::BitLshift => {
                    let au = to_u32(*a);
                    let bi = *b as i64;
                    let res = if bi >= 32 || bi <= -32 { 0 } else if bi >= 0 { au << (bi as u32) } else { au >> ((-bi) as u32) };
                    Val::Num(res as f64)
                }
                IrBinOp::BitRshift => {
                    let au = to_u32(*a);
                    let bi = *b as i64;
                    let res = if bi >= 32 || bi <= -32 { 0 } else if bi >= 0 { au >> (bi as u32) } else { au << ((-bi) as u32) };
                    Val::Num(res as f64)
                }
                IrBinOp::BitArshift => {
                    let au = to_u32(*a);
                    let bi = *b as i64;
                    let res = if bi >= 32 {
                        if (au as i32) < 0 { u32::MAX } else { 0 }
                    } else if bi <= -32 {
                        0
                    } else if bi >= 0 {
                        ((au as i32) >> (bi as u32)) as u32
                    } else {
                        au << ((-bi) as u32)
                    };
                    Val::Num(res as f64)
                }
                IrBinOp::BitLrotate => {
                    let au = to_u32(*a);
                    let bi = (*b as i64).rem_euclid(32) as u32;
                    Val::Num(au.rotate_left(bi) as f64)
                }
                IrBinOp::BitRrotate => {
                    let au = to_u32(*a);
                    let bi = (*b as i64).rem_euclid(32) as u32;
                    Val::Num(au.rotate_right(bi) as f64)
                }
                IrBinOp::Concat => return ev.eval_binop_vals_hosted(BinOp::Concat, l, r, Some(self)),
            });
        }
        match op {
            IrBinOp::Add => ev.eval_binop_vals_hosted(BinOp::Add, l, r, Some(self)),
            IrBinOp::Sub => ev.eval_binop_vals_hosted(BinOp::Sub, l, r, Some(self)),
            IrBinOp::Mul => ev.eval_binop_vals_hosted(BinOp::Mul, l, r, Some(self)),
            IrBinOp::Div => ev.eval_binop_vals_hosted(BinOp::Div, l, r, Some(self)),
            IrBinOp::FloorDiv => ev.eval_binop_vals_hosted(BinOp::FloorDiv, l, r, Some(self)),
            IrBinOp::Mod => ev.eval_binop_vals_hosted(BinOp::Mod, l, r, Some(self)),
            IrBinOp::Pow => ev.eval_binop_vals_hosted(BinOp::Pow, l, r, Some(self)),
            IrBinOp::Concat => ev.eval_binop_vals_hosted(BinOp::Concat, l, r, Some(self)),
            IrBinOp::Eq => ev.eval_binop_vals_hosted(BinOp::Eq, l, r, Some(self)),
            IrBinOp::Ne => ev.eval_binop_vals_hosted(BinOp::Ne, l, r, Some(self)),
            IrBinOp::Lt => ev.eval_binop_vals_hosted(BinOp::Lt, l, r, Some(self)),
            IrBinOp::Le => ev.eval_binop_vals_hosted(BinOp::Le, l, r, Some(self)),
            IrBinOp::Gt => ev.eval_binop_vals_hosted(BinOp::Gt, l, r, Some(self)),
            IrBinOp::Ge => ev.eval_binop_vals_hosted(BinOp::Ge, l, r, Some(self)),
            IrBinOp::BitXor => {
                let a = to_u32(l.as_num().ok_or_else(|| EvalError::Runtime("bitxor lhs".into()))?);
                let b = to_u32(r.as_num().ok_or_else(|| EvalError::Runtime("bitxor rhs".into()))?);
                Ok(Val::Num((a ^ b) as f64))
            }
            IrBinOp::BitAnd => {
                let a = to_u32(l.as_num().ok_or_else(|| EvalError::Runtime("bitand lhs".into()))?);
                let b = to_u32(r.as_num().ok_or_else(|| EvalError::Runtime("bitand rhs".into()))?);
                Ok(Val::Num((a & b) as f64))
            }
            IrBinOp::BitOr => {
                let a = to_u32(l.as_num().ok_or_else(|| EvalError::Runtime("bitor lhs".into()))?);
                let b = to_u32(r.as_num().ok_or_else(|| EvalError::Runtime("bitor rhs".into()))?);
                Ok(Val::Num((a | b) as f64))
            }
            IrBinOp::BitLshift => {
                let a = to_u32(l.as_num().ok_or_else(|| EvalError::Runtime("lshift lhs".into()))?);
                let b = r.as_num().ok_or_else(|| EvalError::Runtime("lshift rhs".into()))? as i64;
                let res = if b >= 32 || b <= -32 {
                    0
                } else if b >= 0 {
                    a << (b as u32)
                } else {
                    a >> ((-b) as u32)
                };
                Ok(Val::Num(res as f64))
            }
            IrBinOp::BitRshift => {
                let a = to_u32(l.as_num().ok_or_else(|| EvalError::Runtime("rshift lhs".into()))?);
                let b = r.as_num().ok_or_else(|| EvalError::Runtime("rshift rhs".into()))? as i64;
                let res = if b >= 32 || b <= -32 {
                    0
                } else if b >= 0 {
                    a >> (b as u32)
                } else {
                    a << ((-b) as u32)
                };
                Ok(Val::Num(res as f64))
            }
            IrBinOp::BitArshift => {
                let a = to_u32(l.as_num().ok_or_else(|| EvalError::Runtime("arshift lhs".into()))?);
                let b = r.as_num().ok_or_else(|| EvalError::Runtime("arshift rhs".into()))? as i64;
                let res = if b >= 32 {
                    if (a as i32) < 0 { u32::MAX } else { 0 }
                } else if b <= -32 {
                    0
                } else if b >= 0 {
                    ((a as i32) >> (b as u32)) as u32
                } else {
                    a << ((-b) as u32)
                };
                Ok(Val::Num(res as f64))
            }
            IrBinOp::BitLrotate => {
                let a = to_u32(l.as_num().ok_or_else(|| EvalError::Runtime("lrotate lhs".into()))?);
                let b = (r.as_num().ok_or_else(|| EvalError::Runtime("lrotate rhs".into()))? as i64)
                    .rem_euclid(32) as u32;
                Ok(Val::Num(a.rotate_left(b) as f64))
            }
            IrBinOp::BitRrotate => {
                let a = to_u32(l.as_num().ok_or_else(|| EvalError::Runtime("rrotate lhs".into()))?);
                let b = (r.as_num().ok_or_else(|| EvalError::Runtime("rrotate rhs".into()))? as i64)
                    .rem_euclid(32) as u32;
                Ok(Val::Num(a.rotate_right(b) as f64))
            }
            IrBinOp::Imul32 => {
                let a = to_u32(l.as_num().ok_or_else(|| EvalError::Runtime("imul32 lhs".into()))?);
                let b = to_u32(r.as_num().ok_or_else(|| EvalError::Runtime("imul32 rhs".into()))?);
                Ok(Val::Num(a.wrapping_mul(b) as f64))
            }
        }
    }

    fn eval_ir_unop(&mut self, ev: &mut Evaluator, op: IrUnOp, val: Val) -> Result<Val, EvalError> {
        match op {
            IrUnOp::Not => Ok(Val::Bool(!val.is_truthy())),
            IrUnOp::Neg => match val {
                Val::Num(n) => Ok(Val::Num(-n)),
                Val::Str(_) => {
                    if let Some(n) = val.as_num() {
                        Ok(Val::Num(-n))
                    } else {
                        Err(EvalError::Runtime("attempt to negate non-number".into()))
                    }
                }
                Val::Roblox(crate::deser::RobloxConst::Vector3(x, y, z)) => {
                    Ok(Val::Roblox(crate::deser::RobloxConst::Vector3(-x, -y, -z)))
                }
                Val::Roblox(crate::deser::RobloxConst::Vector(x, y, z)) => {
                    Ok(Val::Roblox(crate::deser::RobloxConst::Vector(-x, -y, -z)))
                }
                Val::Roblox(crate::deser::RobloxConst::Vector2(x, y)) => {
                    Ok(Val::Roblox(crate::deser::RobloxConst::Vector2(-x, -y)))
                }
                Val::Table(t) => {
                    let mm = t
                        .borrow()
                        .metatable
                        .as_ref()
                        .map(|mt| mt.borrow().raw_get_str(b"__unm"))
                        .filter(|v| !matches!(v, Val::Nil));
                    if let Some(f) = mm {
                        let v = Val::Table(t);
                        let res = self.call_value_sync(ev, f, vec![v.clone(), v])?;
                        Ok(res.into_iter().next().unwrap_or(Val::Nil))
                    } else {
                        Err(EvalError::Runtime("attempt to negate table".into()))
                    }
                }
                Val::Userdata(id, ty, t) => {
                    let mm = t
                        .borrow()
                        .metatable
                        .as_ref()
                        .map(|mt| mt.borrow().raw_get_str(b"__unm"))
                        .filter(|v| !matches!(v, Val::Nil));
                    if let Some(f) = mm {
                        let v = Val::Userdata(id, ty, t);
                        let res = self.call_value_sync(ev, f, vec![v.clone(), v])?;
                        Ok(res.into_iter().next().unwrap_or(Val::Nil))
                    } else {
                        Err(EvalError::Runtime("attempt to negate userdata".into()))
                    }
                }
                _ => Err(EvalError::Runtime("attempt to negate non-number".into())),
            },
            IrUnOp::Len => match val {
                Val::Str(s) => Ok(Val::Num(s.len() as f64)),
                Val::Table(t) => {
                    let mm = t
                        .borrow()
                        .metatable
                        .as_ref()
                        .map(|mt| mt.borrow().raw_get_str(b"__len"))
                        .filter(|v| !matches!(v, Val::Nil));
                    if let Some(f) = mm {
                        let res = self.call_value_sync(ev, f, vec![Val::Table(t)])?;
                        Ok(res.into_iter().next().unwrap_or(Val::Nil))
                    } else {
                        Ok(Val::Num(t.borrow().raw_len() as f64))
                    }
                }
                Val::Userdata(id, ty, t) => {
                    let mm = t
                        .borrow()
                        .metatable
                        .as_ref()
                        .map(|mt| mt.borrow().raw_get_str(b"__len"))
                        .filter(|v| !matches!(v, Val::Nil));
                    if let Some(f) = mm {
                        let res = self.call_value_sync(ev, f, vec![Val::Userdata(id, ty, t)])?;
                        Ok(res.into_iter().next().unwrap_or(Val::Nil))
                    } else {
                        Err(EvalError::Runtime("attempt to get length of userdata".into()))
                    }
                }
                Val::Num(n) => {
                    if std::env::var("LURAPH_DBG_HTTP").is_ok() {
                        let top = self.cur_coro().ok().and_then(|co| co.frames.last().map(|f| (f.proto_id, f.disp_id, f.pc)));
                        eprintln!("[DBG LEN_NUM] n={} top={:?} recent={:?}", n, top, self.recent_pcs.iter().rev().take(10).collect::<Vec<_>>());
                    }
                    Err(EvalError::Runtime(format!(
                        "attempt to get length of number ({})",
                        n
                    )))
                }
                _ => {
                    if std::env::var("LURAPH_DBG_C2_ERR").is_ok() {
                        eprintln!("[DBG LEN_NIL_VM] val={:?}", val);
                    }
                    Err(EvalError::Runtime(format!(
                        "attempt to get length of {}",
                        val.type_name()
                    )))
                }
            },
            IrUnOp::BitNot => {
                let n = to_u32(val.as_num().ok_or_else(|| EvalError::Runtime("bnot".into()))?);
                Ok(Val::Num((!n) as f64))
            }
            IrUnOp::ToU32 => {
                let n = to_u32(val.as_num().ok_or_else(|| EvalError::Runtime("tou32".into()))?);
                Ok(Val::Num(n as f64))
            }
        }
    }

    fn exec_tmpl_op(
        &mut self,
        ev: &mut Evaluator,
        rt: &Rc<RefCell<VmProtoRuntime>>,
        pc: usize,
        op: &TmplOp,
    ) -> Result<(), EvalError> {
        match op {
            TmplOp::Move { dst, src } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let v = self.eval_tmpl_val(ev, rt, pc, src)?;
                self.top_frame()?.regs.borrow_mut().raw_set_int(d, v);
                Ok(())
            }
            TmplOp::MoveDyn {
                dst_base,
                dst_off,
                src,
            } => {
                let b = self.eval_tmpl_i64(ev, rt, pc, dst_base).unwrap_or(0);
                let o = self.eval_tmpl_i64(ev, rt, pc, dst_off).unwrap_or(0);
                let v = self.eval_tmpl_val(ev, rt, pc, src)?;
                self.top_frame()?.regs.borrow_mut().raw_set_int(b + o, v);
                Ok(())
            }
            TmplOp::LoadGlobal { dst, key } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let k = self.eval_tmpl_val(ev, rt, pc, key)?;
                let v = {
                    let eb = self.env.env_table.borrow();
                    if eb.metatable.is_none() {
                        eb.raw_get(&k)
                    } else {
                        drop(eb);
                        let env_rc = self.env.env_table.clone();
                        ev.index_get_hosted(Val::Table(env_rc), k.clone(), Some(self))?
                    }
                };
                if matches!(v, Val::Nil) {
                    if let Val::Str(ref bs) = k {
                        if self.recent_nil_lookups.len() >= 12 {
                            self.recent_nil_lookups.remove(0);
                        }
                        self.recent_nil_lookups.push(format!(
                            "G[{}]@pc={}",
                            String::from_utf8_lossy(&bs[..bs.len().min(48)]),
                            pc
                        ));
                    }
                }
                self.top_frame()?.regs.borrow_mut().raw_set_int(d, v);
                Ok(())
            }
            TmplOp::SetGlobal { key, val } => {
                let k = self.eval_tmpl_val(ev, rt, pc, key)?;
                let v = self.eval_tmpl_val(ev, rt, pc, val)?;
                let has_mt = self.env.env_table.borrow().metatable.is_some();
                if has_mt {
                    let env_rc = self.env.env_table.clone();
                    ev.index_set_hosted(Val::Table(env_rc), k, v, Some(self))
                } else {
                    self.env
                        .env_table
                        .borrow_mut()
                        .raw_set(k, v)
                        .map_err(EvalError::Runtime)
                }
            }
            TmplOp::GetTable { dst, tbl, key } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let t = self.eval_tmpl_val(ev, rt, pc, tbl)?;
                let k = self.eval_tmpl_val(ev, rt, pc, key)?;
                let v = if let Val::Table(ref trc) = t {
                    let tb = trc.borrow();
                    let raw = tb.raw_get(&k);
                    if !matches!(raw, Val::Nil) || tb.metatable.is_none() {
                        raw
                    } else {
                        drop(tb);
                        ev.index_get_hosted(t.clone(), k.clone(), Some(self))?
                    }
                } else {
                    ev.index_get_hosted(t.clone(), k.clone(), Some(self))?
                };
                if matches!(v, Val::Nil) {
                    if let Val::Str(ref bs) = k {
                        if self.recent_nil_lookups.len() >= 12 {
                            self.recent_nil_lookups.remove(0);
                        }
                        self.recent_nil_lookups.push(format!(
                            "{}.{}@pc={}",
                            t.type_name(),
                            String::from_utf8_lossy(&bs[..bs.len().min(48)]),
                            pc
                        ));
                    }
                }
                self.top_frame()?.regs.borrow_mut().raw_set_int(d, v);
                Ok(())
            }
            TmplOp::SetTable { tbl, key, val } => {
                let t = self.eval_tmpl_val(ev, rt, pc, tbl)?;
                let k = self.eval_tmpl_val(ev, rt, pc, key)?;
                let v = self.eval_tmpl_val(ev, rt, pc, val)?;
                if let Val::Table(ref tbl_rc) = t {
                    let tid = tbl_rc.borrow().id;
                    if self.int_col_table_ids.contains(&tid) {
                        let old_v = tbl_rc.borrow().raw_get(&k);
                        self.record_self_wipe_write("int_col", &k, &old_v, &v)?;
                    }
                    let mut tb = tbl_rc.borrow_mut();
                    if tb.metatable.is_none() {
                        return tb.raw_set(k, v).map_err(EvalError::Runtime);
                    }
                }
                ev.index_set_hosted(t, k, v, Some(self))
            }
            TmplOp::NewTable { dst } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let t = ev.new_table_val();
                self.top_frame()?.regs.borrow_mut().raw_set_int(d, t);
                Ok(())
            }
            TmplOp::SetList {
                tbl_reg,
                start_reg,
                count,
                offset,
                vararg_reg,
            } => {
                let tr = self.eval_tmpl_i64(ev, rt, pc, tbl_reg).unwrap_or(0);
                let sr = self.eval_tmpl_i64(ev, rt, pc, start_reg).unwrap_or(0);
                let c = self.eval_tmpl_i64(ev, rt, pc, count).unwrap_or(0).max(0) as usize;
                let off = self.eval_tmpl_i64(ev, rt, pc, offset).unwrap_or(0);
                let vr = vararg_reg
                    .as_ref()
                    .map(|r| self.eval_tmpl_i64(ev, rt, pc, r).unwrap_or(0));

                let (tbl_val, fixed_vals, pack_vals) = {
                    let regs = self.top_frame()?.regs.borrow();
                    let tv = regs.raw_get_int(tr);
                    let mut fv = Vec::with_capacity(c);
                    for i in 0..c {
                        fv.push(regs.raw_get_int(sr + i as i64));
                    }
                    let pv = vr
                        .map(|r| unpack_pack_table(&regs.raw_get_int(r), 1))
                        .unwrap_or_default();
                    (tv, fv, pv)
                };
                if let Val::Table(tbl) = tbl_val {
                    let mut tb = tbl.borrow_mut();
                    for (i, v) in fixed_vals.into_iter().enumerate() {
                        tb.raw_set_int(off + i as i64 + 1, v);
                    }
                    let base = off + c as i64;
                    for (i, v) in pack_vals.into_iter().enumerate() {
                        tb.raw_set_int(base + i as i64 + 1, v);
                    }
                }
                Ok(())
            }
            TmplOp::BinOp { dst, op, lhs, rhs } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let lv = self.eval_tmpl_val(ev, rt, pc, lhs)?;
                let rv = self.eval_tmpl_val(ev, rt, pc, rhs)?;
                let res = self.eval_ir_binop(ev, *op, lv, rv)?;
                self.top_frame()?.regs.borrow_mut().raw_set_int(d, res);
                Ok(())
            }
            TmplOp::UnOp { dst, op, val } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let v = self.eval_tmpl_val(ev, rt, pc, val)?;
                let res = self.eval_ir_unop(ev, *op, v)?;
                self.top_frame()?.regs.borrow_mut().raw_set_int(d, res);
                Ok(())
            }
            TmplOp::BuiltinCall { dst, builtin, args } => {
                let mut avals = Vec::with_capacity(args.len());
                for a in args {
                    avals.push(self.eval_tmpl_val(ev, rt, pc, a)?);
                }
                let res = self.call_value_sync(ev, Val::Builtin(*builtin), avals)?;
                if let Some(d_tv) = dst {
                    let d = self.eval_tmpl_i64(ev, rt, pc, d_tv).unwrap_or(0);
                    let v = res.into_iter().next().unwrap_or(Val::Nil);
                    self.top_frame()?.regs.borrow_mut().raw_set_int(d, v);
                }
                Ok(())
            }
            TmplOp::MethodPrep {
                dst_base,
                obj,
                method,
            } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst_base).unwrap_or(0);
                let o = self.eval_tmpl_val(ev, rt, pc, obj)?;
                let m = self.eval_tmpl_val(ev, rt, pc, method)?;
                let f = ev.index_get_hosted(o.clone(), m, Some(self))?;
                let mut regs = self.top_frame()?.regs.borrow_mut();
                regs.raw_set_int(d + 1, o);
                regs.raw_set_int(d, f);
                Ok(())
            }
            TmplOp::Call { func, args, rets } => {
                let fval = self.eval_tmpl_val(ev, rt, pc, func)?;
                let avals = self.eval_tmpl_call_args(ev, rt, pc, args)?;
                let res = self.call_value_sync(ev, fval, avals)?;
                self.store_call_rets(ev, rt, pc, rets, res)
            }
            TmplOp::PackRange {
                dst,
                start_reg,
                end_reg,
            } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let s = self.eval_tmpl_i64(ev, rt, pc, start_reg).unwrap_or(0);
                let e = self.eval_tmpl_i64(ev, rt, pc, end_reg).unwrap_or(-1);
                let vals = {
                    let regs = self.top_frame()?.regs.borrow();
                    let mut v = Vec::new();
                    for i in s..=e {
                        v.push(regs.raw_get_int(i));
                    }
                    v
                };
                let pt = pack_vals_table(ev, vals);
                self.top_frame()?.regs.borrow_mut().raw_set_int(d, pt);
                Ok(())
            }
            TmplOp::PackSlice {
                dst,
                src_pack_reg,
                start_idx,
            } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let sr = self.eval_tmpl_i64(ev, rt, pc, src_pack_reg).unwrap_or(0);
                let si = self.eval_tmpl_i64(ev, rt, pc, start_idx).unwrap_or(1).max(1);
                let pack = self.top_frame()?.regs.borrow().raw_get_int(sr);
                let sliced = unpack_pack_table(&pack, si);
                let pt = pack_vals_table(ev, sliced);
                self.top_frame()?.regs.borrow_mut().raw_set_int(d, pt);
                Ok(())
            }
            TmplOp::VarargLoad {
                base_reg,
                count,
                pack_rest,
            } => {
                let b = self.eval_tmpl_i64(ev, rt, pc, base_reg).unwrap_or(0);
                let c = self.eval_tmpl_i64(ev, rt, pc, count).unwrap_or(0).max(0) as usize;
                let varargs = self.top_frame()?.varargs.clone();
                let pack_opt = if *pack_rest {
                    let rest = if varargs.len() > c {
                        varargs[c..].to_vec()
                    } else {
                        Vec::new()
                    };
                    Some(pack_vals_table(ev, rest))
                } else {
                    None
                };
                let mut regs = self.top_frame()?.regs.borrow_mut();
                for i in 0..c {
                    let v = varargs.get(i).cloned().unwrap_or(Val::Nil);
                    regs.raw_set_int(b + i as i64, v);
                }
                if let Some(pt) = pack_opt {
                    regs.raw_set_int(b + c as i64, pt);
                }
                Ok(())
            }
            TmplOp::GetUpval { dst, idx, is_cell } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let i = self.eval_tmpl_u32(ev, rt, pc, idx);
                let v = self.read_upval_slot(i, *is_cell)?;
                self.top_frame()?.regs.borrow_mut().raw_set_int(d, v);
                Ok(())
            }
            TmplOp::SetUpval { idx, is_cell, val } => {
                let i = self.eval_tmpl_u32(ev, rt, pc, idx);
                let v = self.eval_tmpl_val(ev, rt, pc, val)?;
                if dbg_in_step_range(self.vm_steps) {
                    eprintln!("[DBG SETUPVAL] step={} idx={} val={}", self.vm_steps, i, dbg_val_short(&v));
                }
                self.write_upval_slot(i, *is_cell, v)
            }
            TmplOp::GetUpvalTable {
                dst,
                idx,
                is_cell,
                key,
            } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let i = self.eval_tmpl_u32(ev, rt, pc, idx);
                let tbl = self.read_upval_slot(i, *is_cell)?;
                let k = self.eval_tmpl_val(ev, rt, pc, key)?;
                let v = ev.index_get_hosted(tbl, k, Some(self))?;
                self.top_frame()?.regs.borrow_mut().raw_set_int(d, v);
                Ok(())
            }
            TmplOp::SetUpvalTable {
                idx,
                is_cell,
                key,
                val,
            } => {
                let i = self.eval_tmpl_u32(ev, rt, pc, idx);
                let tbl = self.read_upval_slot(i, *is_cell)?;
                let k = self.eval_tmpl_val(ev, rt, pc, key)?;
                let v = self.eval_tmpl_val(ev, rt, pc, val)?;
                ev.index_set_hosted(tbl, k, v, Some(self))
            }
            TmplOp::NewClosure {
                dst_col,
                proto_col,
                proto_in_reg,
                desc_col,
                is_args_table,
                kinds,
                pc_off,
            } => {
                let dst = Self::read_int_col(rt, pc, *dst_col, *pc_off).max(0);
                let proto_val = if *proto_in_reg {
                    let preg = Self::read_int_col(rt, pc, *proto_col, *pc_off).max(0);
                    self.top_frame()?.regs.borrow().raw_get_int(preg)
                } else {
                    self.decode_raw_const(ev, rt, pc, *proto_col, *pc_off)?
                };
                let desc_val = self.decode_raw_const(ev, rt, pc, *desc_col, *pc_off)?;
                let inst_val = self.instantiate_closure(
                    ev,
                    proto_val,
                    desc_val,
                    *is_args_table,
                    *kinds,
                )?;
                self.top_frame()?.regs.borrow_mut().raw_set_int(dst, inst_val);
                Ok(())
            }
            TmplOp::CloseUpvals { regs } => {
                let mut rs = Vec::with_capacity(regs.len());
                for r in regs {
                    rs.push(self.eval_tmpl_u32(ev, rt, pc, r));
                }
                let fac_idx = self.top_frame()?.factory_idx;
                let slots = self
                    .factory_vec
                    .get(fac_idx)
                    .map(|fac| fac.roles.upval_cell_slots)
                    .unwrap_or_default();
                let f = self.top_frame_mut()?;
                if f.open_upvals.is_empty() && f.vararg_upvals.is_empty() {
                    return Ok(());
                }
                let regs_ref = f.regs.borrow();
                for r in rs {
                    if let Some(cell) = f.open_upvals.remove(&r) {
                        let val = regs_ref.raw_get_int(r as i64);
                        let mut cb = cell.borrow_mut();
                        cb.raw_set_int(slots.closed_field, val);
                        cb.raw_set_int(slots.storage_field, Val::Table(cell.clone()));
                        cb.raw_set_int(slots.index_field, Val::Num(slots.closed_field as f64));
                    }
                    let mut i = 0;
                    while i < f.vararg_upvals.len() {
                        let (slot, len, _) = &f.vararg_upvals[i];
                        if r >= *slot && r < slot.saturating_add(*len) {
                            let (slot, len, cell) = f.vararg_upvals.swap_remove(i);
                            if len > 0 {
                                let copy_id =
                                    cell.borrow().id.wrapping_mul(1315423911).wrapping_add(slot as u64);
                                let mut copy_tbl = LuaTable::with_nil_array(copy_id, len as usize);
                                for off in 0..len {
                                    let v = regs_ref.raw_get_int((slot + off) as i64);
                                    copy_tbl.raw_set_int((off + 1) as i64, v);
                                }
                                let mut cb = cell.borrow_mut();
                                cb.raw_set_int(
                                    slots.storage_field,
                                    Val::Table(Rc::new(RefCell::new(copy_tbl))),
                                );
                                cb.raw_set_int(slots.index_field, Val::Num(1.0));
                            }
                        } else {
                            i += 1;
                        }
                    }
                }
                Ok(())
            }
            TmplOp::SetKey { key_idx, val } => {
                let v = self.eval_tmpl_val(ev, rt, pc, val)?;
                let kv = v.as_num().map(to_u32).unwrap_or(0);
                let dbg_pid = std::env::var("LURAPH_DBG_PID")
                    .ok()
                    .and_then(|x| x.parse::<u32>().ok());
                let fpid = self.top_frame().map(|f| f.proto_id).unwrap_or(0);
                if dbg_pid == Some(fpid as u32) {
                    eprintln!("[DBG RUNTIME KEY] pid={} pc={} k={} new={} (val={:?})", fpid, pc, key_idx, kv, v);
                }
                if let Some(slot) = self.top_frame_mut()?.keys.get_mut(*key_idx as usize) {
                    *slot = Some(kv);
                }
                Ok(())
            }
            TmplOp::GetKey { dst, key_idx } => {
                let d = self.eval_tmpl_i64(ev, rt, pc, dst).unwrap_or(0);
                let kv = self
                    .top_frame()?
                    .keys
                    .get(*key_idx as usize)
                    .copied()
                    .flatten()
                    .unwrap_or(0);
                self.top_frame()?
                    .regs
                    .borrow_mut()
                    .raw_set_int(d, Val::Num(kv as f64));
                Ok(())
            }
            TmplOp::ForNumPrep { base_reg } => {
                let b = self.eval_tmpl_i64(ev, rt, pc, base_reg).unwrap_or(0);
                let (s, l, st) = {
                    let regs = self.top_frame()?.regs.borrow();
                    let s = regs
                        .raw_get_int(b)
                        .as_num()
                        .ok_or_else(|| EvalError::Runtime("for start must be number".into()))?;
                    let l = regs
                        .raw_get_int(b + 1)
                        .as_num()
                        .ok_or_else(|| EvalError::Runtime("for limit must be number".into()))?;
                    let st = regs
                        .raw_get_int(b + 2)
                        .as_num()
                        .ok_or_else(|| EvalError::Runtime("for step must be number".into()))?;
                    (s, l, st)
                };
                self.top_frame_mut()?.for_stack.push(ForFrameState::Num {
                    idx: s,
                    limit: l,
                    step: st,
                    first: true,
                });
                Ok(())
            }
            TmplOp::ForGenPrep { base_reg, .. } => {
                let b = self.eval_tmpl_i64(ev, rt, pc, base_reg).unwrap_or(0);
                let (a, st, ct) = {
                    let regs = self.top_frame()?.regs.borrow();
                    (
                        regs.raw_get_int(b),
                        regs.raw_get_int(b + 1),
                        regs.raw_get_int(b + 2),
                    )
                };
                // Luau generalized iteration: `for k, v in tbl do` -> `__iter(tbl)` if present, else `(next, tbl, nil)`.
                let (iter, state, ctrl) = if matches!(st, Val::Nil) {
                    if let Val::Table(ref t) = a {
                        let iter_mm = t
                            .borrow()
                            .metatable
                            .as_ref()
                            .map(|mt| mt.borrow().raw_get_str(b"__iter"))
                            .filter(|v| !matches!(v, Val::Nil));
                        if let Some(mm) = iter_mm {
                            let res = self.call_value_sync(ev, mm, vec![a])?;
                            let it = res.first().cloned().unwrap_or(Val::Nil);
                            let s0 = res.get(1).cloned().unwrap_or(Val::Nil);
                            let c0 = res.get(2).cloned().unwrap_or(Val::Nil);
                            (it, s0, c0)
                        } else {
                            (Val::Builtin(BuiltinId::Next), a, Val::Nil)
                        }
                    } else {
                        (a, st, ct)
                    }
                } else {
                    (a, st, ct)
                };
                self.top_frame_mut()?
                    .for_stack
                    .push(ForFrameState::Gen { iter, state, ctrl });
                Ok(())
            }
            TmplOp::ForPop => {
                self.top_frame_mut()?.for_stack.pop();
                Ok(())
            }
            TmplOp::ClearRegs { start, end } => {
                let s = self.eval_tmpl_i64(ev, rt, pc, start).unwrap_or(0);
                let e = self.eval_tmpl_i64(ev, rt, pc, end).unwrap_or(-1);
                let mut regs = self.top_frame()?.regs.borrow_mut();
                for r in s..=e {
                    regs.raw_set_int(r, Val::Nil);
                }
                Ok(())
            }
            TmplOp::UnpackToRegs {
                src_reg,
                start_idx,
                end_idx,
                dst_base,
            } => {
                let sr = self.eval_tmpl_i64(ev, rt, pc, src_reg).unwrap_or(0);
                let s = self.eval_tmpl_i64(ev, rt, pc, start_idx).unwrap_or(1);
                let e = self.eval_tmpl_i64(ev, rt, pc, end_idx).unwrap_or(0);
                let dst = self.eval_tmpl_i64(ev, rt, pc, dst_base).unwrap_or(0);
                let src_val = self.top_frame()?.regs.borrow().raw_get_int(sr);
                let vals: Vec<Val> = if let Val::Table(tbl) = src_val {
                    let tb = tbl.borrow();
                    (s..=e).map(|i| tb.raw_get_int(i)).collect()
                } else {
                    (s..=e).map(|_| Val::Nil).collect()
                };
                let mut regs = self.top_frame()?.regs.borrow_mut();
                for (off, v) in vals.into_iter().enumerate() {
                    regs.raw_set_int(dst + off as i64, v);
                }
                Ok(())
            }
        }
    }

    fn instantiate_closure(
        &mut self,
        ev: &mut Evaluator,
        proto_val: Val,
        desc_val: Val,
        is_args_table: bool,
        kinds: UpvalKindMap,
    ) -> Result<Val, EvalError> {
        let (uv_desc_val, l2_template): (Val, Option<(Rc<RefCell<LuaTable>>, i64, i64)>) =
            if is_args_table {
                if let Val::Table(args_tbl) = desc_val {
                    let (uv_tbl, b_slot, n_args) = {
                        let ab = args_tbl.borrow();
                        let v_m2 = ab.raw_get_int(-2);
                        let v_m1 = ab.raw_get_int(-1);
                        let v_0 = ab.raw_get_int(0);
                        let uv_t = if matches!(v_m2, Val::Table(_)) {
                            v_m2
                        } else if matches!(v_m1, Val::Table(_)) {
                            v_m1
                        } else if matches!(v_0, Val::Table(_)) {
                            v_0
                        } else {
                            Val::Nil
                        };
                        let mut ints: Vec<i64> = Vec::new();
                        for v in [ab.raw_get_int(-2), ab.raw_get_int(-1), ab.raw_get_int(0)] {
                            if let Some(n) = v.as_i64() {
                                ints.push(n);
                            }
                        }
                        // Between the two ints `(slot_b, n_args)`:
                        // `slot_b` is the index where `args_tbl[slot_b]` is nil (the hole for runtime `upvals`)!
                        // `n_args` is the max count!
                        let (b_slot, n_args) = if ints.len() == 2 {
                            let (i0, i1) = (ints[0], ints[1]);
                            let i0_nil = matches!(ab.raw_get_int(i0), Val::Nil);
                            let i1_nil = matches!(ab.raw_get_int(i1), Val::Nil);
                            if i0_nil && !i1_nil {
                                (i0, i1.max(i0))
                            } else if i1_nil && !i0_nil {
                                (i1, i0.max(i1))
                            } else {
                                // `b = C[-2]`, `n = C[-1]` default!
                                (i0, i1)
                            }
                        } else if ints.len() == 1 {
                            (1, ints[0])
                        } else {
                            (1, 1)
                        };
                        (uv_t, b_slot, n_args)
                    };
                    (uv_tbl, Some((args_tbl, b_slot, n_args)))
                } else {
                    (Val::Nil, None)
                }
            } else {
                (desc_val, None)
            };

        // Build the runtime upvals table matching exact Luraph upval cell format!
        let upvals_tbl_id = ev.next_id();
        let mut upvals_tbl = LuaTable::new(upvals_tbl_id);
        if let Val::Table(desc_t) = uv_desc_val {
            let slots = {
                let f = self.top_frame()?;
                self.factory_vec
                    .get(f.factory_idx)
                    .map(|fac| fac.roles.upval_cell_slots)
                    .unwrap_or_default()
            };
            let db = desc_t.borrow();
            let count = db.raw_len() / 3;
            for i in 0..count {
                let base = i * 3;
                let slot = db
                    .raw_get_int((base + kinds.slot_off) as i64)
                    .as_i64()
                    .unwrap_or(0)
                    .max(0) as u32;
                let kind = db
                    .raw_get_int((base + kinds.kind_off) as i64)
                    .as_i64()
                    .unwrap_or(-1);
                let uv_entry = if kind == kinds.kind_open {
                    // Reuse existing open upval cell for `slot` in current frame or allocate a live cell!
                    let existing = self.top_frame()?.open_upvals.get(&slot).cloned();
                    let cell = if let Some(c) = existing {
                        c
                    } else {
                        let cid = ev.next_id();
                        let regs_rc = self.top_frame()?.regs.clone();
                        let mut ct = LuaTable::new(cid);
                        ct.raw_set_int(slots.storage_field, Val::Table(regs_rc));
                        ct.raw_set_int(slots.index_field, Val::Num(slot as f64));
                        let cell_rc = Rc::new(RefCell::new(ct));
                        if std::env::var("LURAPH_DBG_C2_ERR").is_ok() {
                            let tf = self.top_frame()?;
                            let rb = tf.regs.borrow();
                            let mut near = Vec::new();
                            for off in 0..32i64 {
                                let v = rb.raw_get_int(slot as i64 + off);
                                near.push(match v {
                                    Val::Num(n) => format!("{}", n),
                                    Val::Nil => "_".into(),
                                    other => other.type_name().into(),
                                });
                            }
                            dbg_cell_log(cid, format!("OPEN p#{} d={} pc={} r={} kind={} slots=({},{},{}) near=[{}]", tf.proto_id, tf.disp_id, tf.pc, slot, kind, slots.index_field, slots.storage_field, slots.closed_field, near.join(",")));
                        }
                        self.top_frame_mut()?
                            .open_upvals
                            .insert(slot, cell_rc.clone());
                        cell_rc
                    };
                    Val::Table(cell)
                } else if kind == kinds.kind_parent {
                    let parent_uv = &self.top_frame()?.upvals;
                    if let Val::Table(pt) = parent_uv {
                        pt.borrow().raw_get_int(slot as i64)
                    } else {
                        Val::Nil
                    }
                } else if kind == kinds.kind_copy {
                    // CopyReg: `K[i] = R[slot]` (direct value copy, NOT an upval cell!)
                    self.top_frame()?.regs.borrow().raw_get_int(slot as i64)
                } else if kind == kinds.kind_vararg {
                    // VarargRange: contiguous register window `R[slot..slot+len-1]`.
                    // Do NOT place into `open_upvals`, because scalar closing overwrites
                    // `storage_field = cell` and `index_field = closed_field`, losing elements 1..len-1.
                    let len = db
                        .raw_get_int((base + kinds.len_off) as i64)
                        .as_i64()
                        .unwrap_or(0)
                        .clamp(0, 65_536) as u32;
                    let cid = ev.next_id();
                    let regs_rc = self.top_frame()?.regs.clone();
                    let mut ct = LuaTable::new(cid);
                    ct.raw_set_int(slots.storage_field, Val::Table(regs_rc));
                    ct.raw_set_int(slots.index_field, Val::Num(slot as f64));
                    let cell_rc = Rc::new(RefCell::new(ct));
                    if std::env::var("LURAPH_DBG_C2_ERR").is_ok() {
                        let tf = self.top_frame()?;
                        eprintln!(
                            "[DBG VARARG_UV] p#{} d={} pc={} r={} len={} kinds=({},{},{},{}) offs=({},{},{})",
                            tf.proto_id, tf.disp_id, tf.pc, slot, len,
                            kinds.kind_open, kinds.kind_copy, kinds.kind_parent, kinds.kind_vararg,
                            kinds.kind_off, kinds.slot_off, kinds.len_off,
                        );
                    }
                    if len > 0 {
                        self.top_frame_mut()?
                            .vararg_upvals
                            .push((slot, len, cell_rc.clone()));
                    }
                    Val::Table(cell_rc)
                } else {
                    // Fallback: single-slot open cell
                    let existing = self.top_frame()?.open_upvals.get(&slot).cloned();
                    let cell = if let Some(c) = existing {
                        c
                    } else {
                        let cid = ev.next_id();
                        let regs_rc = self.top_frame()?.regs.clone();
                        let mut ct = LuaTable::new(cid);
                        ct.raw_set_int(slots.storage_field, Val::Table(regs_rc));
                        ct.raw_set_int(slots.index_field, Val::Num(slot as f64));
                        let cell_rc = Rc::new(RefCell::new(ct));
                        self.top_frame_mut()?
                            .open_upvals
                            .insert(slot, cell_rc.clone());
                        cell_rc
                    };
                    Val::Table(cell)
                };
                upvals_tbl.raw_set_int((i + 1) as i64, uv_entry);
            }
        }
        let upvals_val = Val::Table(Rc::new(RefCell::new(upvals_tbl)));

        let call_args: Vec<Val> = if let Some((args_tbl, b_slot, n_args)) = l2_template {
            let mut out = Vec::with_capacity(n_args.max(1) as usize);
            let ab = args_tbl.borrow();
            for i in 1..=n_args.max(1) {
                if i == b_slot {
                    out.push(upvals_val.clone());
                } else {
                    out.push(ab.raw_get_int(i));
                }
            }
            out
        } else {
            vec![upvals_val]
        };

        let saved_args = call_args.clone();
        let res = ev.call_val_hosted(proto_val, call_args, Some(self))?;
        let inst = res.into_iter().next().unwrap_or(Val::Nil);
        if let Val::Closure(ref c) = inst {
            self.inst_l2_args.insert(c.id, saved_args);
        }
        Ok(inst)
    }

    /// Extract Level-2 instantiation arguments for a captured closure (used to seed Stage 4).
    pub fn extract_closure_l2_args(
        &self,
        ev: &Evaluator,
        closure_val: &Val,
        pid: ProtoId,
    ) -> Option<Vec<Val>> {
        if let Val::Closure(c) = closure_val {
            if let Some(args) = self.inst_l2_args.get(&c.id) {
                return Some(args.clone());
            }
        }
        ev.captured_protos.get(pid).and_then(|c| c.upval_args.clone())
    }

    /// Collect all recorded Level-2 instantiation arguments keyed by `ProtoId`.
    pub fn all_inst_l2_args(&self, ev: &Evaluator) -> HashMap<ProtoId, Vec<Val>> {
        let mut out = HashMap::new();
        for (&cid, args) in &self.inst_l2_args {
            if let Some(&pid) = ev.closure_to_proto.get(&cid) {
                out.entry(pid).or_insert_with(|| args.clone());
            }
        }
        out
    }

    /// Resolve initial KeyH / KeyL for a closure using the same priority chain as VM execution.
    pub fn resolve_closure_init_keys(
        &self,
        ev: &Evaluator,
        closure_val: &Val,
        pid: ProtoId,
    ) -> [Option<u32>; 3] {
        let mut keys = [None, None, None];
        let Some(cap) = ev.captured_protos.get(pid) else {
            return keys;
        };
        let Some(fac) = self.lifted_factories.get(&cap.factory_key) else {
            return keys;
        };
        let roles = &fac.roles;
        if let Some(karg) = roles.keys_arg_idx {
            if let Some(Val::Table(kt)) = cap.factory_args.get(karg) {
                let kb = kt.borrow();
                if let Some(v0) = kb.raw_get_int(1).as_i64() {
                    keys[0] = Some(v0 as u32);
                }
                if let Some(v1) = kb.raw_get_int(2).as_i64() {
                    keys[1] = Some(v1 as u32);
                }
            }
        }
        if let Some(l2) = self.extract_closure_l2_args(ev, closure_val, pid) {
            for kidx in 0..3 {
                if keys[kidx].is_none() {
                    if let Some(aidx) = roles.key_l2_arg_idx[kidx] {
                        if let Some(v) = l2.get(aidx).and_then(|x| x.as_i64()) {
                            keys[kidx] = Some(v as u32);
                        }
                    }
                }
            }
        }
        if let Val::Closure(closure) = closure_val {
            for kidx in 0..3 {
                if keys[kidx].is_none() {
                    for (name, cell) in &closure.upvals {
                        if matches!(
                            roles.var_roles.get(name),
                            Some(crate::vm::VmRole::KeyReg(k)) if *k == kidx as u8
                        ) {
                            if let Some(v) = cell.borrow().as_i64() {
                                keys[kidx] = Some(v as u32);
                                break;
                            }
                        }
                    }
                }
            }
        }
        keys
    }

    /// Restore int-column tables of user protos mutated while probing dynamic execution,
    /// so static Stage-4 lifting sees the original columns and can run its own SMC pass.
    pub fn restore_probe_pristine_cols(&mut self) {
        for (tbl, snap) in self.probe_col_snapshots.drain(..) {
            tbl.borrow_mut().restore_owned(snap);
        }
        self.probe_snapshotted_ids.clear();
        let bchunks = &self.bootstrap_chunks;
        let mut evicted_pids: FxHashSet<ProtoId> = FxHashSet::default();
        self.proto_cache.retain(|&pid, rt| {
            let cid = rt.borrow().chunk_id;
            if bchunks.contains(&cid) {
                true
            } else {
                evicted_pids.insert(pid);
                false
            }
        });
        if !evicted_pids.is_empty() {
            self.xorshift_done.retain(|(pid, _)| !evicted_pids.contains(pid));
        }
    }

    /// Probe-run a captured user-chunk prototype (Stage-2.5 chunk #2) with a bounded step budget.
    /// Used to let the real VM reach `NewClosure` sites so their Level-2 instantiation arguments
    /// (keys + upvalue tables) are recorded before static lifting.
    fn harvest_probe_frames(&mut self, _min_frames: usize) {
        // Disabled: retaining suspended/local frame tables across thousands of speculative probe
        // calls can pin huge temporary allocations and exhaust memory.
    }

    pub fn probe_run_user_root(
        &mut self,
        ev: &mut Evaluator,
        closure_val: &Val,
        pid: ProtoId,
        args: Vec<Val>,
        max_steps: u64,
        max_yields: usize,
    ) -> Result<Vec<Val>, EvalError> {
        let Val::Closure(c) = closure_val.clone() else {
            return Err(EvalError::Runtime("probe_run_user_root: not a closure".into()));
        };
        let prev_halt = self.enforce_user_halt;
        self.enforce_user_halt = false;
        let prev_snapshot = self.probe_snapshot_cols;
        self.probe_snapshot_cols = true;
        let saved_vm_max = self.max_vm_steps;
        self.max_vm_steps = self.vm_steps.saturating_add(max_steps);
        let saved_ev_max = ev.max_steps;
        ev.max_steps = ev.steps.saturating_add(max_steps.saturating_mul(8).saturating_add(20_000_000));
        let saved_active_p = self.active_coro;
        let (outer_base, saved_dbg_p, saved_cdepth_p, saved_ccdepth_p) = match self.cur_coro() {
            Ok(co) => (co.frames.len(), co.debug_stack.len(), co.call_depth, co.c_call_depth),
            Err(_) => (0, 0, 0, 0),
        };
        let mut res = <Self as EvalHost>::call_vm_proto(self, ev, c, pid, args);
        // Automatically resume top-level yields (wait()/task.wait/IsLoaded loops): deliver an
        // empty result set to the pending VM call and continue execution.
        let mut yields = 0usize;
        while matches!(&res, Err(EvalError::Yield(_))) && yields < max_yields {
            yields += 1;
            let pending = {
                match self.cur_coro_mut() {
                    Ok(co) => match co.frames.last_mut() {
                        Some(f) => {
                            let pid = f.proto_id;
                            let pc = f.pc;
                            f.pending_call
                                .take()
                                .map(|(rets, next_disp, next_pc)| (pid, pc, rets, next_disp, next_pc))
                        }
                        None => None,
                    },
                    Err(_) => None,
                }
            };
            let Some((pid, pc, rets, next_disp, next_pc)) = pending else {
                break;
            };
            let Ok(rt) = self.proto_rt(pid) else { break; };
            if self.store_call_rets(ev, &rt, pc, &rets, Vec::new()).is_err() {
                break;
            }
            if let Ok(co) = self.cur_coro_mut() {
                if let Some(f) = co.frames.last_mut() {
                    f.disp_id = next_disp;
                    f.pc = next_pc;
                }
            }
            res = self.run_vm_until(ev, outer_base);
        }
        static DBG_VM_ERR: OnceLock<bool> = OnceLock::new();
        if res.is_err()
            && !matches!(res, Err(EvalError::Yield(_)))
            && *DBG_VM_ERR.get_or_init(|| std::env::var("LURAPH_DBG_VM_ERR").is_ok())
        {
            if let Ok(co) = self.cur_coro() {
                let fr: Vec<String> = co.frames.iter().rev().take(16).map(|f| format!("p#{} d={} pc={}", f.proto_id, f.disp_id, f.pc)).collect();
                eprintln!("[DBG PROBEERR] yields={} err={:?} frames=[{}]", yields, res.as_ref().err(), fr.join(", "));
                for f in co.frames.iter().rev().take(4) {
                    let pid = f.proto_id; let did = f.disp_id; let pc = f.pc;
                    if let Ok(rt) = self.proto_rt(pid) {
                        let rtb = rt.borrow();
                        if let Some(fac) = self.factory_vec.get(f.factory_idx) {
                            if let Some(disp) = fac.dispatchers.get(&did) {
                                let raw = rtb.cols[disp.op_col as usize].get(pc).copied().unwrap_or(-1) as u32;
                                let sem = disp.handlers.get(&raw).map(|s| format!("{:?}", s)).unwrap_or_else(|| "NONE".into());
                                eprintln!("[DBG PROBEFRAME] p#{} d={} pc={} rawop={} sem={}", pid, did, pc, raw, sem.chars().take(600).collect::<String>());
                            }
                        }
                    }
                }
            }
        }
        // Harvest locals/upvalues from the suspended root frame (or returned closures) so the
        // closure explorer can invoke feature modules that are never stored in globals.
        self.harvest_probe_frames(0);
        if let Ok(vals) = &res {
            for v in vals {
                if matches!(v, Val::Table(_) | Val::Closure(_)) {
                    self.probe_scan_roots.push(v.clone());
                }
            }
        }
        if res.is_err() {
            // Restore stack state after terminal errors/yield-limit stops so subsequent
            // constant-decoding calls do not inherit stale probe frames.
            self.active_coro = saved_active_p;
            if let Some(co) = self.coros.get_mut(&saved_active_p) {
                co.frames.truncate(outer_base);
                co.debug_stack.truncate(saved_dbg_p);
                co.call_depth = saved_cdepth_p;
                co.c_call_depth = saved_ccdepth_p;
            }
        }
        self.max_vm_steps = saved_vm_max;
        ev.max_steps = saved_ev_max;
        self.enforce_user_halt = prev_halt;
        self.probe_snapshot_cols = prev_snapshot;
        res
    }

    fn probe_call_value_bounded(
        &mut self,
        ev: &mut Evaluator,
        func: &Val,
        args: Vec<Val>,
        max_steps: u64,
    ) -> Result<Vec<Val>, EvalError> {
        let saved_active = self.active_coro;
        let (base_frames, saved_dbg, saved_cdepth, saved_ccdepth) = match self.cur_coro() {
            Ok(co) => (
                co.frames.len(),
                co.debug_stack.len(),
                co.call_depth,
                co.c_call_depth,
            ),
            Err(_) => (0, 0, 0, 0),
        };
        let prev_halt = self.enforce_user_halt;
        let prev_snap = self.probe_snapshot_cols;
        self.enforce_user_halt = false;
        self.probe_snapshot_cols = true;
        let saved_vm_max = self.max_vm_steps;
        self.max_vm_steps = self.vm_steps.saturating_add(max_steps);
        let saved_ev_max = ev.max_steps;
        ev.max_steps = ev
            .steps
            .saturating_add(max_steps.saturating_mul(8).saturating_add(2_000_000));
        let res = ev.call_val_hosted(func.clone(), args, Some(self));
        self.max_vm_steps = saved_vm_max;
        ev.max_steps = saved_ev_max;
        self.enforce_user_halt = prev_halt;
        self.probe_snapshot_cols = prev_snap;
        if res.is_err() {
            self.active_coro = saved_active;
            if let Some(co) = self.coros.get_mut(&saved_active) {
                if co.frames.len() > base_frames {
                    co.frames.truncate(base_frames);
                }
                if co.debug_stack.len() > saved_dbg {
                    co.debug_stack.truncate(saved_dbg);
                }
                if co.call_depth > saved_cdepth {
                    co.call_depth = saved_cdepth;
                }
                if co.c_call_depth > saved_ccdepth {
                    co.c_call_depth = saved_ccdepth;
                }
            }
        }
        res
    }

    /// Probe exploration: traverse tables reachable from the script environment and invoke
    /// user closures with permissive proxy args (bounded steps per call) so their bodies can
    /// instantiate nested prototypes not reached by top-level initialization.
    pub fn probe_explore_closures(
        &mut self,
        ev: &mut Evaluator,
        max_calls: usize,
        steps_per_call: u64,
        max_rounds: usize,
    ) -> (usize, usize) {
        let Some(proxy) = self.env.probe_proxy_val.clone() else {
            return (0, 0);
        };
        let start_cap = ev.captured_protos.len();
        let mut called_ids: HashSet<u64> = HashSet::new();
        let mut total_calls = 0usize;
        let root_pid_opt = self.user_root_captured.as_ref().map(|(p, _, _, _)| *p);
        let prev_panic_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        for _round in 0..max_rounds {
            let mut q: std::collections::VecDeque<(Rc<RefCell<LuaTable>>, usize)> =
                std::collections::VecDeque::new();
            let mut seen_tbl: HashSet<u64> = HashSet::new();
            let mut funcs: Vec<(u64, Val)> = Vec::new();
            let mut seen_fn: HashSet<u64> = HashSet::new();
            let et = self.env.env_table.clone();
            let eid = et.borrow().id;
            seen_tbl.insert(eid);
            q.push_back((et, 0));
            let scan_roots = std::mem::take(&mut self.probe_scan_roots);
            for root in scan_roots {
                match root {
                    Val::Table(tt) => {
                        let id = tt.borrow().id;
                        if seen_tbl.insert(id) {
                            q.push_back((tt, 0));
                        }
                    }
                    Val::Closure(cc) => {
                        if trusted_user_closure(ev, &cc, root_pid_opt)
                            && seen_fn.insert(cc.id)
                            && !called_ids.contains(&cc.id)
                        {
                            funcs.push((cc.id, Val::Closure(cc)));
                        }
                    }
                    _ => {}
                }
            }
            let max_depth = 4usize;
            while let Some((tbl, depth)) = q.pop_front() {
                if seen_tbl.len() > 8000 {
                    break;
                }
                let vals: Vec<Val> = {
                    let tb = tbl.borrow();
                    if tb.array.len() > 500_000 || tb.entries.len() > 500_000 {
                        continue;
                    }
                    tb.array
                        .iter()
                        .cloned()
                        .chain(tb.entries.iter().map(|(_, _, v)| v.clone()))
                        .collect()
                };
                for v in vals {
                    match &v {
                        Val::Table(tt) => {
                            if depth < max_depth {
                                let id = tt.borrow().id;
                                if seen_tbl.insert(id) {
                                    q.push_back((tt.clone(), depth + 1));
                                }
                            }
                        }
                        Val::Closure(c) => {
                            // Enqueue upvalue values (tables/closures) too; script registries often
                            // hang off closure upvalues rather than globals.
                            if depth < max_depth {
                                let uvals: Vec<Val> = c
                                    .upvals
                                    .iter()
                                    .map(|(_, cell)| cell.borrow().clone())
                                    .collect();
                                for uv in uvals {
                                    match uv {
                                        Val::Table(tt) => {
                                            let id = tt.borrow().id;
                                            if seen_tbl.insert(id) {
                                                q.push_back((tt.clone(), depth + 1));
                                            }
                                        }
                                        Val::Closure(cc) => {
                                            if trusted_user_closure(ev, &cc, root_pid_opt) && seen_fn.insert(cc.id)
                                                && !called_ids.contains(&cc.id)
                                            {
                                                funcs.push((cc.id, Val::Closure(cc)));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            if called_ids.contains(&c.id) || !seen_fn.insert(c.id) {
                                continue;
                            }
                            if trusted_user_closure(ev, c, root_pid_opt) {
                                funcs.push((c.id, v.clone()));
                            }
                        }
                        _ => {}
                    }
                }
            }
            if funcs.is_empty() {
                break;
            }
            if std::env::var("LURAPH_DBG_EXPLORE").is_ok() {
                eprintln!(
                    "[DBG EXPLORE] round={} funcs_avail={} called={} cap={}",
                    _round,
                    funcs.len(),
                    total_calls,
                    ev.captured_protos.len()
                );
            }
            let args_mode = std::env::var("LURAPH_EXPLORE_ARGS")
                .or_else(|_| std::env::var("DIAG_EXPLORE_ARGS"))
                .unwrap_or_default();
            let mut new_this_round = 0usize;
            for (cid, fval) in funcs {
                if total_calls >= max_calls {
                    break;
                }
                called_ids.insert(cid);
                total_calls += 1;
                let before = ev.captured_protos.len();
                let try_args: Vec<Val> = if args_mode == "nil" {
                    Vec::new()
                } else if args_mode == "alt" && total_calls % 2 == 0 {
                    Vec::new()
                } else if args_mode == "many" && total_calls % 3 == 1 {
                    Vec::new()
                } else if args_mode == "many" && total_calls % 3 == 2 {
                    vec![Val::Num(0.0), Val::str_from(b"".to_vec()), proxy.clone()]
                } else {
                    vec![proxy.clone(), proxy.clone(), proxy.clone()]
                };
                let saved_active_p = self.active_coro;
                let (pf, pd, pcd, pccd) = match self.cur_coro() {
                    Ok(co) => (co.frames.len(), co.debug_stack.len(), co.call_depth, co.c_call_depth),
                    Err(_) => (0, 0, 0, 0),
                };
                let call_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.probe_call_value_bounded(ev, &fval, try_args.clone(), steps_per_call)
                }));
                if call_res.is_err() {
                    self.active_coro = saved_active_p;
                    if let Some(co) = self.coros.get_mut(&saved_active_p) {
                        co.frames.truncate(pf);
                        co.debug_stack.truncate(pd);
                        co.call_depth = pcd;
                        co.c_call_depth = pccd;
                    }
                }
                if ev.captured_protos.len() == before && (args_mode == "both" || args_mode == "many") {
                    let nil_args: Vec<Val> = Vec::new();
                    let saved_active_p2 = self.active_coro;
                    let (pf2, pd2, pcd2, pccd2) = match self.cur_coro() {
                        Ok(co) => (co.frames.len(), co.debug_stack.len(), co.call_depth, co.c_call_depth),
                        Err(_) => (0, 0, 0, 0),
                    };
                    let call_res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        self.probe_call_value_bounded(ev, &fval, nil_args, steps_per_call)
                    }));
                    if call_res2.is_err() {
                        self.active_coro = saved_active_p2;
                        if let Some(co) = self.coros.get_mut(&saved_active_p2) {
                            co.frames.truncate(pf2);
                            co.debug_stack.truncate(pd2);
                            co.call_depth = pcd2;
                            co.c_call_depth = pccd2;
                        }
                    }
                }
                new_this_round += ev.captured_protos.len().saturating_sub(before);
            }
            if total_calls >= max_calls || new_this_round == 0 {
                break;
            }
        }
        std::panic::set_hook(prev_panic_hook);
        (total_calls, ev.captured_protos.len().saturating_sub(start_cap))
    }

    /// Execute a Stage-4 lazy constant lookup (`const_table[pc]`) using this VM so Chunk-2's
    /// Chunk-1 VM `__index` constant decoder (`fn_25` -> `fn_32`) executes at native speed!
    pub fn decode_const_hosted(
        &mut self,
        ev: &mut Evaluator,
        const_table: &Rc<RefCell<LuaTable>>,
        pc: usize,
    ) -> Result<Val, EvalError> {
        let prev_halt = self.enforce_user_halt;
        self.enforce_user_halt = false;
        let saved_ev_max = ev.max_steps;
        let saved_vm_max = self.max_vm_steps;
        let saved_active = self.active_coro;
        let saved_chain_len = self.coro_call_chain.len();
        let (saved_frames, saved_dbg, saved_cdepth, saved_ccdepth) = {
            let co = self.cur_coro()?;
            (
                co.frames.len(),
                co.debug_stack.len(),
                co.call_depth,
                co.c_call_depth,
            )
        };
        ev.max_steps = ev.steps.saturating_add(40_000_000).min(saved_ev_max);
        self.max_vm_steps = self.vm_steps.saturating_add(250_000);
        let res = ev.index_get_hosted(
            Val::Table(const_table.clone()),
            Val::Num(pc as f64),
            Some(self),
        );
        if res.is_err() {
            self.active_coro = saved_active;
            self.coro_call_chain.truncate(saved_chain_len);
            if let Some(co) = self.coros.get_mut(&saved_active) {
                co.frames.truncate(saved_frames);
                co.debug_stack.truncate(saved_dbg);
                co.call_depth = saved_cdepth;
                co.c_call_depth = saved_ccdepth;
            }
        }
        ev.max_steps = saved_ev_max;
        self.max_vm_steps = saved_vm_max;
        self.enforce_user_halt = prev_halt;
        res
    }
    /// Track a missing global lookup so callers (and the Stage-2.5 retry heuristic in
    /// `main.rs`) can tell when a script unconditionally calls an executor-only global
    /// such as `getgenv`.
    fn record_nil_global(&mut self, name: &str) {
        if self.recent_nil_lookups.len() >= 12 {
            self.recent_nil_lookups.remove(0);
        }
        self.recent_nil_lookups.push(format!("G[{}]", name));
    }
}

impl<'a> EvalHost for BootstrapVm<'a> {
    fn call_vm_proto(
        &mut self,
        ev: &mut Evaluator,
        closure: Rc<Closure>,
        pid: ProtoId,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        if self.proto_needs_ast_fallback(ev, pid) {
            return self.exec_vm_proto_ast_fallback(ev, closure, pid, args);
        }
        let saved_active = self.active_coro;
        let saved_chain_len = self.coro_call_chain.len();
        let (saved_frames, saved_dbg, saved_cdepth, saved_ccdepth) = {
            let co = self.cur_coro()?;
            (
                co.frames.len(),
                co.debug_stack.len(),
                co.call_depth,
                co.c_call_depth,
            )
        };
        let base_depth = saved_frames;
        self.push_vm_frame(ev, closure, pid, args, base_depth)?;
        let res = self.run_vm_until(ev, base_depth);
        // On fatal errors the VM aborts mid-stack: unwind the frames/call counters back to
        // the pre-call snapshot so failed speculative calls (e.g. constant decoding probes)
        // never leak stack depth into subsequent evaluations. Yields are resumable control
        // flow and must keep their frames intact.
        if res.is_err() && !matches!(res, Err(EvalError::Yield(_))) {
            static DBG_VM_ERR_CALL: OnceLock<bool> = OnceLock::new();
            static DBG_VM_ERR_TC_CNT: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            static DBG_VM_ERR_RU_CNT: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            if *DBG_VM_ERR_CALL.get_or_init(|| std::env::var("LURAPH_DBG_VM_ERR").is_ok()) {
                if let Some(co) = self.coros.get(&saved_active) {
                    let fr: Vec<String> = co.frames.iter().rev().take(12).map(|f| format!("p#{} d={} pc={}", f.proto_id, f.disp_id, f.pc)).collect();
                    let err_str = format!("{:?}", res.as_ref().err());
                    eprintln!("[DBG VMERR] err={} frames=[{}]", err_str, fr.join(", "));
                    let want_det = if err_str.contains("readu32") {
                        DBG_VM_ERR_RU_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4
                    } else if err_str.contains("table.create") {
                        DBG_VM_ERR_TC_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 2
                    } else {
                        false
                    };
                    if want_det
                    {
                        if let Some(top) = co.frames.last() {
                            let (op_dbg, cols_at_pc) = {
                                let rt = top.rt.borrow();
                                let c = [
                                    rt.cols[0].get(top.pc).copied().unwrap_or(-1),
                                    rt.cols[1].get(top.pc).copied().unwrap_or(-1),
                                    rt.cols[2].get(top.pc).copied().unwrap_or(-1),
                                    rt.cols[3].get(top.pc).copied().unwrap_or(-1),
                                ];
                                let h = self
                                    .factory_vec
                                    .get(top.factory_idx)
                                    .and_then(|fac| fac.dispatchers.get(&top.disp_id))
                                    .map(|d| {
                                        let opv = c[d.op_col as usize] as u32;
                                        format!("op={} h={:?}", opv, d.get_handler(opv))
                                    })
                                    .unwrap_or_default();
                                (h, c)
                            };
                            let regs_b = top.regs.borrow();
                            let r_summary: Vec<String> = [3i64, 4, 5, 6, 9, 10, 13, 16, 17, 29, 30, 31, 109, 110, 111, 112, 113]
                                .iter()
                                .map(|&k| {
                                    let v = regs_b.raw_get_int(k);
                                    let vs = match v {
                                        Val::Nil => "nil".to_string(),
                                        Val::Num(n) => format!("{}", n),
                                        Val::Bool(b) => format!("{}", b),
                                        Val::Buf(id, ref brc) => format!("Buf(id={},len={})", id, brc.borrow().len()),
                                        Val::Table(ref trc) => format!("Tbl(id={})", trc.borrow().id),
                                        Val::Str(ref s) => format!("Str({}B)", s.len()),
                                        Val::Builtin(b) => format!("B({:?})", b),
                                        _ => "other".to_string(),
                                    };
                                    format!("r{}={}", k, vs)
                                })
                                .collect();
                            let rpcs: Vec<(usize, u32, usize, u32)> = self.recent_pcs.iter().rev().take(24).copied().collect();
                            eprintln!(
                                "  [DBG VMERR DET] cols={:?} {} regs=[{}] rpcs={:?}",
                                cols_at_pc,
                                op_dbg,
                                r_summary.join(" "),
                                rpcs
                            );
                        }
                    }
                }
            }
            self.active_coro = saved_active;
            self.coro_call_chain.truncate(saved_chain_len);
            if let Some(co) = self.coros.get_mut(&saved_active) {
                co.frames.truncate(saved_frames);
                co.debug_stack.truncate(saved_dbg);
                co.call_depth = saved_cdepth;
                co.c_call_depth = saved_ccdepth;
            }
        }
        res
    }

    fn call_host_fn(
        &mut self,
        ev: &mut Evaluator,
        id: u64,
        name: &'static str,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        self.handle_host_fn(ev, id, name, args)
    }

    fn call_thread(
        &mut self,
        ev: &mut Evaluator,
        id: u64,
        args: Vec<Val>,
    ) -> Result<Vec<Val>, EvalError> {
        self.resume_coro_wrapped(ev, id, args)
    }

    fn call_builtin_hook(
        &mut self,
        ev: &mut Evaluator,
        bid: BuiltinId,
        args: Vec<Val>,
    ) -> Option<Result<Vec<Val>, EvalError>> {
        self.handle_builtin_hook(ev, bid, args)
    }

    fn index_userdata(
        &mut self,
        ev: &mut Evaluator,
        id: u64,
        ty: &'static str,
        tbl: Rc<RefCell<LuaTable>>,
        key: Val,
    ) -> Result<Val, EvalError> {
        let dbg = dbg_in_step_range(self.vm_steps);
        let ks = if dbg { dbg_val_short(&key) } else { String::new() };
        let r = self.env.index_userdata(ev, id, ty, tbl, key);
        if dbg {
            let rs = match &r {
                Ok(v) => dbg_val_short(v),
                Err(e) => format!("Err({:?})", e),
            };
            eprintln!("[DBG UD_GET] step={} {}#{}.{} => {}", self.vm_steps, ty, id, ks, rs);
        }
        r
    }

    fn newindex_userdata(
        &mut self,
        _ev: &mut Evaluator,
        id: u64,
        ty: &'static str,
        tbl: Rc<RefCell<LuaTable>>,
        key: Val,
        val: Val,
    ) -> Result<(), EvalError> {
        if dbg_in_step_range(self.vm_steps) {
            eprintln!("[DBG UD_SET] step={} {}#{}.{} = {}", self.vm_steps, ty, id, dbg_val_short(&key), dbg_val_short(&val));
        }
        self.env.newindex_userdata(id, ty, tbl, key, val)
    }

    fn index_roblox(
        &mut self,
        ev: &mut Evaluator,
        r: &crate::deser::RobloxConst,
        key: Val,
    ) -> Result<Val, EvalError> {
        self.env.index_roblox(ev, r, key)
    }

    fn binop_roblox(
        &mut self,
        ev: &mut Evaluator,
        op: BinOp,
        l: &Val,
        r: &Val,
    ) -> Option<Result<Val, EvalError>> {
        self.env.binop_roblox(ev, op, l, r)
    }

    fn probe_proxy(&self) -> Option<Val> {
        self.env.probe_proxy_val.clone()
    }

    fn allow_loadstring(&self) -> bool {
        self.allow_loadstring
    }

    fn get_global(&mut self, _ev: &mut Evaluator, name: &str) -> Option<Val> {
        let v = self.env.env_table.borrow().raw_get_str(name.as_bytes());
        if matches!(v, Val::Nil) {
            self.record_nil_global(name);
            None
        } else {
            Some(v)
        }
    }

    fn env_index_get(&mut self, ev: &mut Evaluator, key: Val) -> Option<Result<Val, EvalError>> {
        // A captured `getfenv()` sentinel denotes the global environment. Resolve reads
        // against the emulated Roblox env table (missing globals read as nil).
        let has_mt = self.env.env_table.borrow().metatable.is_some();
        if has_mt {
            let env_rc = self.env.env_table.clone();
            let res = ev.index_get_hosted(Val::Table(env_rc), key.clone(), Some(self));
            if let Ok(Val::Nil) = &res {
                if let Val::Str(bs) = &key {
                    self.record_nil_global(&String::from_utf8_lossy(bs));
                }
            }
            return Some(res);
        }
        let res = self.env.env_table.borrow().raw_get(&key);
        if matches!(res, Val::Nil) {
            if let Val::Str(bs) = &key {
                self.record_nil_global(&String::from_utf8_lossy(bs));
            }
        }
        Some(Ok(res))
    }

    fn env_index_set(
        &mut self,
        ev: &mut Evaluator,
        key: Val,
        val: Val,
    ) -> Option<Result<(), EvalError>> {
        let has_mt = self.env.env_table.borrow().metatable.is_some();
        if has_mt {
            let env_rc = self.env.env_table.clone();
            return Some(ev.index_set_hosted(Val::Table(env_rc), key, val, Some(self)));
        }
        Some(
            self.env
                .env_table
                .borrow_mut()
                .raw_set(key, val)
                .map_err(EvalError::Runtime),
        )
    }

    fn push_native_frame(&mut self, callee: Val) -> Result<(), EvalError> {
        {
            let co = self.cur_coro()?;
            if co.call_depth + 1 >= co.max_calls {
                return Err(EvalError::StackOverflow);
            }
        }
        let co = self.cur_coro_mut()?;
        co.call_depth += 1;
        co.debug_stack.push(callee);
        Ok(())
    }

    fn pop_native_frame(&mut self) {
        if let Ok(co) = self.cur_coro_mut() {
            co.debug_stack.pop();
            co.call_depth = co.call_depth.saturating_sub(1);
        }
    }

    fn enter_c_call(&mut self) -> Result<(), EvalError> {
        {
            let co = self.cur_coro()?;
            if co.c_call_depth + 1 >= LUAI_MAXCCALLS {
                return Err(EvalError::Runtime("C stack overflow".into()));
            }
        }
        self.cur_coro_mut()?.c_call_depth += 1;
        Ok(())
    }

    fn leave_c_call(&mut self) {
        if let Ok(co) = self.cur_coro_mut() {
            co.c_call_depth = co.c_call_depth.saturating_sub(1);
        }
    }
}

/// Public entry point: executes ONLY Luraph v15.2's Chunk #1 anti-tamper / RC4-key-builder /
/// Chunk-2 loader inside the pure-data deterministic sandbox, halting strictly BEFORE the
/// first instruction of Chunk #2 (the actual user script)!
pub fn unpack_user_chunk<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
) -> Result<(BootstrapVm<'a>, UnpackReport), UnpackError> {
    unpack_user_chunk_with_opts(session, lifted_factories, false)
}

/// Same as `unpack_user_chunk`, with optional Roblox executor globals enabled (`getgenv`,
/// `clonefunction`, `getrawmetatable`, `setrawmetatable`, `request`).
pub fn unpack_user_chunk_with_opts<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    executor_globals: bool,
) -> Result<(BootstrapVm<'a>, UnpackReport), UnpackError> {
    unpack_user_chunk_detailed(session, lifted_factories, executor_globals).map_err(|(e, _)| e)
}

/// Same as `unpack_user_chunk_with_opts`, additionally returning any runtime-observed `JumpReg`
/// targets & decryption keys on fallback so Stage-4 static CFG can continue past anti-tamper jumps.
pub fn unpack_user_chunk_detailed<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    executor_globals: bool,
) -> Result<(BootstrapVm<'a>, UnpackReport), (UnpackError, FallbackHints)> {
    let Some(root_pid) = session.root_proto_id else {
        return Err((UnpackError::NoSecondChunk, FallbackHints::default()));
    };
    let Some(root_closure) = session.root_closure.clone() else {
        return Err((UnpackError::NoSecondChunk, FallbackHints::default()));
    };
    let Val::Closure(root_c) = root_closure else {
        return Err((UnpackError::NoSecondChunk, FallbackHints::default()));
    };

    // Determine Chunk #1's table ID
    let chunk1_id = {
        let cap = session
            .evaluator
            .captured_protos
            .get(root_pid)
            .ok_or_else(|| (UnpackError::NoSecondChunk, FallbackHints::default()))?;
        let fac = lifted_factories
            .get(&cap.factory_key)
            .ok_or_else(|| (UnpackError::NoSecondChunk, FallbackHints::default()))?;
        let cidx = match fac.roles.chunk_arg_idx {
            Some(i) => i,
            None => {
                return Err((UnpackError::NoSecondChunk, FallbackHints::default()));
            }
        };
        match cap.factory_args.get(cidx) {
            Some(Val::Table(t)) => t.borrow().id,
            _ => {
                return Err((UnpackError::NoSecondChunk, FallbackHints::default()));
            }
        }
    };

    let mut vm = BootstrapVm::new(session, lifted_factories, chunk1_id);
    if executor_globals {
        vm.env.enable_executor_globals(&mut session.evaluator);
    }
    // Give Evaluator generous steps for RC4 JIT & Stage-2 Chunk-2 deserialization (`M:zO`/`M:DO`)!
    session.evaluator.max_steps = session.evaluator.steps.saturating_add(120_000_000);

    let push_res = vm.push_vm_frame(&mut session.evaluator, root_c, root_pid, Vec::new(), 0);
    let exec_res: Result<Vec<Val>, EvalError> = match push_res {
        Ok(()) => vm.run_vm_until(&mut session.evaluator, 0),
        Err(e) => Err(e),
    };

    if std::env::var("LURAPH_DBG_HTTP").is_ok() {
        match &exec_res {
            Ok(v) => eprintln!("[DBG HTTP] bootstrap exec_res=Ok({}) output_log={:?}", v.len(), vm.env.output_log),
            Err(e) => eprintln!("[DBG HTTP] bootstrap exec_res=Err({:?}) output_log={:?}", e, vm.env.output_log),
        }
    }
    match exec_res {
        Err(EvalError::UserEntryReached(user_pid)) => {
            if std::env::var("LURAPH_DBG_HTTP").is_ok() {
                eprintln!("[DBG HTTP] UserEntryReached pid={} precheck={} closure={} chunk_id={:?}", user_pid, vm.env.precheck_succeeded, matches!(vm.user_root_captured.as_ref().map(|x| &x.1), Some(Val::Closure(_))), vm.user_root_captured.as_ref().and_then(|x| x.2));
            }
            let (mut pid, mut closure_val, mut user_chunk_id, mut user_root_args) = vm
                .user_root_captured
                .clone()
                .unwrap_or((user_pid, Val::Nil, None, Vec::new()));
            let mut bootstrap_chunk_ids = HashSet::new();
            bootstrap_chunk_ids.insert(chunk1_id);

            // Continue through Junkie's Chunk #2 inline-auth wrapper (`IA-*` / `whitelist/verify`)
            // automatically when a live remote precheck succeeded, bounded to 6M extra VM steps.
            // If Chunk #2 exits or errors before spawning a Chunk #3, restore its column/buffer
            // snapshots for clean Stage-4 lifting while retaining newly captured protos and jump hints.
            if vm.env.precheck_succeeded {
                if let (Val::Closure(c2), Some(c2_id)) = (closure_val.clone(), user_chunk_id) {
                    if user_root_args.len() == 2 {
                        let tok = std::env::var("LURAPH_DELIVERY_TOKEN")
                            .ok()
                            .filter(|s| !s.is_empty())
                            .or_else(|| vm.env.fetch_delivery_v3_token());
                        if let Some(t) = tok {
                            user_root_args.push(Val::str_from(t.into_bytes()));
                        }
                    }
                    vm.env.enable_executor_globals(&mut session.evaluator);
                    vm.env.enable_permissive_globals(&mut session.evaluator);
                    let mut c2_snap = Vec::new();
                    let mut c2_buf_snap: Vec<(Rc<RefCell<Vec<u8>>>, Vec<u8>)> = Vec::new();
                    let mut snapped_tbl_ids: HashSet<u64> = HashSet::new();
                    if let Some(cap) = session.evaluator.captured_protos.get(pid) {
                        if let Some(fac) = lifted_factories.get(&cap.factory_key) {
                            let mut snap_tbl = |tbl: &Rc<RefCell<LuaTable>>| {
                                let tid = tbl.borrow().id;
                                if snapped_tbl_ids.insert(tid) {
                                    c2_snap.push((tbl.clone(), tbl.borrow().snapshot()));
                                }
                            };
                            for c in 0..4 {
                                if let Some(aidx) = fac.roles.int_col_arg_idx[c] {
                                    if let Some(Val::Table(tbl)) = cap.factory_args.get(aidx) {
                                        snap_tbl(tbl);
                                    }
                                }
                                if let Some(aidx) = fac.roles.const_col_arg_idx[c] {
                                    if let Some(Val::Table(tbl)) = cap.factory_args.get(aidx) {
                                        snap_tbl(tbl);
                                        for neg in [-1i64, -2] {
                                            if let Val::Table(sub) = tbl.borrow().raw_get_int(neg) {
                                                snap_tbl(&sub);
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(cidx) = fac.roles.chunk_arg_idx {
                                if let Some(Val::Table(ct)) = cap.factory_args.get(cidx) {
                                    snap_tbl(ct);
                                    let ctb = ct.borrow();
                                    for v in ctb.array.iter().chain(ctb.entries.iter().map(|(_, _, v)| v)) {
                                        match v {
                                            Val::Buf(_, brc) => {
                                                c2_buf_snap.push((brc.clone(), brc.borrow().clone()));
                                            }
                                            Val::Table(sub) => {
                                                snap_tbl(sub);
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                    bootstrap_chunk_ids.insert(c2_id);
                    vm.bootstrap_chunks.insert(c2_id);
                    vm.user_root_captured = None;
                    // Allow Chunk #2 to call its runtime-generated nested helper chunks; do NOT treat
                    // those helpers as a replacement user root. The real source module remains c2.
                    vm.enforce_user_halt = false;
                    vm.allow_loadstring = true;
                    vm.probe_snapshot_cols = true;
                    vm.snapshot_target_chunk = Some(c2_id);
                    vm.probe_col_snapshots.clear();
                    vm.probe_snapshotted_ids.clear();
                    for &tid in &snapped_tbl_ids {
                        vm.probe_snapshotted_ids.insert(tid);
                    }
                    let cap_before_c2 = session.evaluator.captured_protos.len();
                    let saved_vm_max = vm.max_vm_steps;
                    vm.max_vm_steps = vm.vm_steps.saturating_add(6_000_000);
                    let saved_base = vm.cur_coro().map(|co| co.frames.len()).unwrap_or(0);
                    let mut r2 = match vm.push_vm_frame(&mut session.evaluator, c2, pid, user_root_args.clone(), 0) {
                        Ok(()) => vm.run_vm_until(&mut session.evaluator, saved_base),
                        Err(e) => Err(e),
                    };
                    let mut yields = 0usize;
                    while matches!(&r2, Err(EvalError::Yield(_))) && yields < 32 {
                        yields += 1;
                        let pending = match vm.cur_coro_mut() {
                            Ok(co) => match co.frames.last_mut() {
                                Some(f) => {
                                    let fpid = f.proto_id;
                                    let fpc = f.pc;
                                    f.pending_call
                                        .take()
                                        .map(|(rets, next_disp, next_pc)| (fpid, fpc, rets, next_disp, next_pc))
                                }
                                None => None,
                            },
                            Err(_) => None,
                        };
                        let Some((fpid, fpc, rets, next_disp, next_pc)) = pending else {
                            break;
                        };
                        let Ok(rt) = vm.proto_rt(fpid) else { break; };
                        if vm.store_call_rets(&mut session.evaluator, &rt, fpc, &rets, vec![Val::Num(0.016)]).is_err() {
                            break;
                        }
                        if let Ok(co) = vm.cur_coro_mut() {
                            if let Some(f) = co.frames.last_mut() {
                                f.disp_id = next_disp;
                                f.pc = next_pc;
                            }
                        }
                        r2 = vm.run_vm_until(&mut session.evaluator, saved_base);
                    }
                    vm.max_vm_steps = saved_vm_max;
                    vm.enforce_user_halt = true;
                    vm.allow_loadstring = false;
                    if std::env::var("LURAPH_DBG_HTTP").is_ok() {
                        let cap_after_c2 = session.evaluator.captured_protos.len();
                        let r_glob = vm.env.env_table.borrow().raw_get_str(b"r");
                        eprintln!(
                            "[DBG HTTP] c2 yields={} res={:?} r={:?} caps={}->{} jump_regs={} vm_steps={}",
                            yields,
                            r2.as_ref().map(|v| v.len()),
                            match &r_glob {
                                Val::Str(b) => String::from_utf8_lossy(b).into_owned(),
                                other => format!("{:?}", other),
                            },
                            cap_before_c2,
                            cap_after_c2,
                            vm.observed_jump_regs.len(),
                            vm.vm_steps,
                        );
                        if std::env::var("LURAPH_DBG_C2_ERR").is_ok() {
                            let top_info = vm.cur_coro().ok().and_then(|co| {
                                let fr: Vec<String> = co.frames.iter().rev().take(10).map(|f| format!("p#{} d={} pc={}", f.proto_id, f.disp_id, f.pc)).collect();
                                let f = co.frames.last()?;
                                Some((fr, f.proto_id, f.disp_id, f.pc, f.factory_idx, f.regs.clone()))
                            });
                            if let Some((fr, fpid, fdid, fpc, fidx, fregs)) = top_info {
                                eprintln!("[DBG C2ERR] frames=[{}] nil_lookups={:?}", fr.join(", "), vm.recent_nil_lookups);
                                eprintln!("[DBG C2ERR] recent_pcs={:?}", vm.recent_pcs.iter().rev().take(24).collect::<Vec<_>>());
                                if let Ok(rt) = vm.proto_rt(fpid) {
                                    let (ic, sem) = {
                                        let rtb = rt.borrow();
                                        let ic = [
                                            rtb.cols.first().and_then(|c| c.get(fpc)).copied().unwrap_or(-1),
                                            rtb.cols.get(1).and_then(|c| c.get(fpc)).copied().unwrap_or(-1),
                                            rtb.cols.get(2).and_then(|c| c.get(fpc)).copied().unwrap_or(-1),
                                            rtb.cols.get(3).and_then(|c| c.get(fpc)).copied().unwrap_or(-1),
                                        ];
                                        let sem = vm.factory_vec.get(fidx)
                                            .and_then(|fac| fac.dispatchers.get(&fdid))
                                            .and_then(|d| rtb.cols.get(d.op_col as usize).and_then(|c| c.get(fpc)).and_then(|op| d.handlers.get(&(*op as u32))))
                                            .map(|s| format!("{:?}", s))
                                            .unwrap_or_else(|| "NONE".into());
                                        (ic, sem)
                                    };
                                    let mut cc = Vec::new();
                                    for c_idx in 0u8..4u8 {
                                        let dv = vm.decode_raw_const(&mut session.evaluator, &rt, fpc, c_idx, 0).unwrap_or(Val::Nil);
                                        cc.push(match dv {
                                            Val::Str(b) => format!("{:?}", String::from_utf8_lossy(&b[..b.len().min(32)])),
                                            Val::Num(n) => format!("{}", n),
                                            Val::Bool(b) => format!("{}", b),
                                            Val::Nil => "_".into(),
                                            other => other.type_name().into(),
                                        });
                                    }
                                    let rb = fregs.borrow();
                                    let mut rvals = Vec::new();
                                    for (ci, &ri) in ic.iter().enumerate() {
                                        if ri >= 0 && ri < 260 {
                                        let rv = rb.raw_get_int(ri);
                                        let rs = match rv {
                                            Val::Str(b) => format!("{:?}", String::from_utf8_lossy(&b[..b.len().min(32)])),
                                            Val::Num(n) => format!("{}", n),
                                            Val::Bool(b) => format!("{}", b),
                                            Val::Nil => "nil".into(),
                                            Val::Userdata(_, ty, _) => format!("UD:{}", ty),
                                            Val::HostFn(_, n) => format!("H:{}", n),
                                            Val::Builtin(b) => format!("B:{:?}", b),
                                            Val::Closure(ref c) => format!("C#{}(tag={:?},up={})", c.id, c.tag, c.upvals.len()),
                                            Val::Table(ref t) => {
                                                let tb = t.borrow();
                                                let arr_s: Vec<String> = tb.array.iter().take(20).map(|v| match v {
                                                    Val::Num(n) => format!("{}", n),
                                                    Val::Nil => "nil".into(),
                                                    Val::Str(b) => format!("{:?}", String::from_utf8_lossy(&b[..b.len().min(16)])),
                                                    other => other.type_name().into(),
                                                }).collect();
                                                format!("tbl(id={},arr={} [{}],ent={})", tb.id, tb.array.len(), arr_s.join(","), tb.entries.len())
                                            }
                                            other => other.type_name().into(),
                                        };
                                        rvals.push(format!("r{}(c{})={}", ri, ci, rs));
                                    }
                                }
                                eprintln!("[DBG C2ERR] top p#{} d={} pc={} ic={:?} cc=[{}] regs=[{}] sem={}", fpid, fdid, fpc, ic, cc.join(","), rvals.join(","), sem);
                                // Also dump the window of instructions around fpc and caller frames.
                                if let Some(fac) = vm.factory_vec.get(fidx) {
                                    if let Some(disp) = fac.dispatchers.get(&fdid) {
                                        let rtb = rt.borrow();
                                        let lo = fpc.saturating_sub(10);
                                        let hi = (fpc + 10).min(rtb.cols[disp.op_col as usize].len());
                                        for wp in lo..hi {
                                            let op = rtb.cols[disp.op_col as usize].get(wp).copied().unwrap_or(-1) as u32;
                                            let wic = [
                                                rtb.cols.first().and_then(|c| c.get(wp)).copied().unwrap_or(-1),
                                                rtb.cols.get(1).and_then(|c| c.get(wp)).copied().unwrap_or(-1),
                                                rtb.cols.get(2).and_then(|c| c.get(wp)).copied().unwrap_or(-1),
                                                rtb.cols.get(3).and_then(|c| c.get(wp)).copied().unwrap_or(-1),
                                            ];
                                            let wsem = disp.handlers.get(&op).map(|s| format!("{:?}", s)).unwrap_or_else(|| "NONE".into());
                                            eprintln!("  [WIN p#{} d={} pc={} op={}] ic={:?} sem={}", fpid, fdid, wp, op, wic, wsem.chars().take(220).collect::<String>());
                                        }
                                    }
                                }
                                if let Ok(co) = vm.cur_coro() {
                                    for cf in co.frames.iter().rev().take(4) {
                                        eprintln!("  [FRAME p#{} d={} pc={} keys={:?}]", cf.proto_id, cf.disp_id, cf.pc, cf.keys);
                                    }
                                }
                                if let Some(cap39) = session.evaluator.captured_protos.get(39) {
                                    eprintln!("  [CAP39] kind={:?} fk={} args={} upval_args={:?}", cap39.kind, cap39.factory_key, cap39.factory_args.len(), cap39.upval_args.as_ref().map(|v| v.len()));
                                    for (i, a) in cap39.factory_args.iter().enumerate() {
                                        eprintln!("    [CAP39 fa[{}]] = {:?}", i, a);
                                    }
                                    if let Some(ua) = &cap39.upval_args {
                                        for (i, a) in ua.iter().enumerate() {
                                            eprintln!("    [CAP39 ua[{}]] = {:?}", i, format!("{:?}", a).chars().take(120).collect::<String>());
                                        }
                                    }
                                }
                                // Check ALL SetList ops across all dispatchers of factory_vec and check p#40 full instructions!
                                for (fi, fac) in vm.factory_vec.iter().enumerate() {
                                    for (di, disp) in &fac.dispatchers {
                                        for (op, sem) in &disp.handlers {
                                            let ss = format!("{:?}", sem);
                                            if ss.contains("SetList") {
                                                eprintln!("  [FAC{} D{} OP={}] {}", fi, di, op, ss);
                                            }
                                        }
                                    }
                                }
                                // Check for compiled/AST native error in `p#40` regs
                                let rb = fregs.borrow();
                                for ri in 0..40 {
                                    if let Val::Closure(ref c) = rb.raw_get_int(ri) {
                                        if matches!(c.tag, Some(ClosureTag::NativeInstance { .. })) {
                                            eprintln!("  [NAT_R{}] tag={:?} params={:?} vararg={} up={}", ri, c.tag, c.body.params, c.body.is_vararg, c.upvals.len());
                                            for (ui, u) in c.upvals.iter().enumerate() {
                                                let uv = u.1.borrow().clone();
                                                eprintln!("    up[{}] {} = {:?}", ui, u.0, match uv {
                                                    Val::Table(ref t) => {
                                                        let tb = t.borrow();
                                                        let arr_s: Vec<String> = tb.array.iter().take(20).map(|v| format!("{:?}", v).chars().take(40).collect()).collect();
                                                        let mut ents: Vec<String> = tb.entries.iter().map(|(_, k, v)| format!("{:?}={}", k, match v { Val::Closure(cl) => format!("Cl#{}(up={})", cl.id, cl.upvals.len()), other => format!("{:?}", other).chars().take(30).collect() })).collect();
                                                        ents.sort();
                                                        format!("tbl(id={},arr={} [{}],ent={} [{}])", tb.id, tb.array.len(), arr_s.join(","), tb.entries.len(), ents.iter().filter(|s| s.contains("kj") || s.contains("oY") || s.contains("105") || s.contains("52") || s.contains("43") || s.contains("124")).cloned().collect::<Vec<_>>().join(","))
                                                    }
                                                    other => format!("{:?}", other).chars().take(120).collect::<String>(),
                                                });
                                            }
                                            if let Some((_, k_cell)) = c.upvals.iter().find(|(n, _)| n == "K" || n == "y") {
                                                if let Val::Table(kt) = &*k_cell.borrow() {
                                                    let kb = kt.borrow();
                                                    for kname in ["kj", "oY"] {
                                                        if let Val::Closure(kcl) = kb.raw_get_str(kname.as_bytes()) {
                                                            eprintln!("    [K.{}] params={:?} body={:?}", kname, kcl.body.params, kcl.body.body);
                                                        }
                                                    }
                                                    for kn in [43.0, 124.0, 105.0, 52.0] {
                                                        let kv = kb.raw_get(&Val::Num(kn));
                                                        if !matches!(kv, Val::Nil) {
                                                            eprintln!("    [K[{}]] = {:?}", kn, kv);
                                                        }
                                                    }
                                                }
                                            }
                                            if let Some((_, j_cell)) = c.upvals.iter().find(|(n, _)| n == "j" || n == "z") {
                                                if let Val::Table(jt) = &*j_cell.borrow() {
                                                    let jb = jt.borrow();
                                                    eprintln!("    [j] id={} arr={:?} ent={:?}", jb.id, jb.array, jb.entries);
                                                    for line in dbg_cell_get(jb.id) {
                                                        eprintln!("    [j LOG] {}", line);
                                                    }
                                                }
                                            }
                                            // Dump `p#40`'s and `p#41`'s `upvals` and `p#40` bytecode around `NewClosure` / `j`
                                            if let Ok(co) = vm.cur_coro() {
                                                for cf in co.frames.iter().rev().take(3) {
                                                    eprintln!("    [FR p#{} d={} pc={}] upvals={}", cf.proto_id, cf.disp_id, cf.pc, cf.upvals.type_name());
                                                    if cf.proto_id == 41 {
                                                        if let Ok(rt41) = vm.proto_rt(41) {
                                                            let rtb = rt41.borrow();
                                                            if let Some(fac) = vm.factory_vec.get(cf.factory_idx) {
                                                                if let Some(disp) = fac.dispatchers.get(&cf.disp_id) {
                                                                    let lo = cf.pc.saturating_sub(25);
                                                                    let hi = (cf.pc + 10).min(rtb.cols[disp.op_col as usize].len());
                                                                    for wp in lo..hi {
                                                                        let op = rtb.cols[disp.op_col as usize].get(wp).copied().unwrap_or(-1) as u32;
                                                                        let wic = [
                                                                            rtb.cols.first().and_then(|c| c.get(wp)).copied().unwrap_or(-1),
                                                                            rtb.cols.get(1).and_then(|c| c.get(wp)).copied().unwrap_or(-1),
                                                                            rtb.cols.get(2).and_then(|c| c.get(wp)).copied().unwrap_or(-1),
                                                                            rtb.cols.get(3).and_then(|c| c.get(wp)).copied().unwrap_or(-1),
                                                                        ];
                                                                        let wsem = disp.handlers.get(&op).map(|s| format!("{:?}", s)).unwrap_or_else(|| "NONE".into());
                                                                        eprintln!("      [41 pc={} op={}] ic={:?} sem={}", wp, op, wic, wsem.chars().take(180).collect::<String>());
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            // Execute NAT_R1 directly via AST interpreter vs bytecode to compare!
                                            let a0 = rb.raw_get_int(ic[0]);
                                            let a1 = rb.raw_get_int(ic[1]);
                                            eprintln!("    [TEST CALL] a0={} a1={:?}", a0.type_name(), a1);
                                            if let Val::Table(wt) = &a0 {
                                                eprintln!("    [TEST W before] {:?}", wt.borrow().array);
                                            }
                                            let r_bc = session.evaluator.exec_closure_body_hosted(c, vec![a0.clone(), a1.clone()], None);
                                            eprintln!("    [TEST BC res] {:?}", r_bc);
                                            // Now force AST interpreter check via exec_block!
                                        }
                                    }
                                }
                            }
                            }
                            if std::env::var("LURAPH_DBG_EXIT_C2").is_ok() {
                                std::process::exit(0);
                            }
                        }
                    }
                    if let Err(EvalError::UserEntryReached(p3)) = r2 {
                        let (npid, ncl, ncid, nargs) = vm
                            .user_root_captured
                            .clone()
                            .unwrap_or((p3, Val::Nil, None, Vec::new()));
                        if std::env::var("LURAPH_DBG_C2_ERR").is_ok() {
                            if let Val::Closure(ref c3) = ncl {
                                eprintln!("[DBG P3] pid={} cid={:?} upvals_len={} nargs={}", npid, ncid, c3.upvals.len(), nargs.len());
                                // Also print `p#168`'s captured `factory_args` & the caller `p#51`'s `recent_pcs`
                                if let Some(cap3) = session.evaluator.captured_protos.get(npid) {
                                    eprintln!("  [P3 CAP] fk={} kind={:?} fa_len={}", cap3.factory_key, cap3.kind, cap3.factory_args.len());
                                }
                                if let Ok(co) = vm.cur_coro() {
                                    for cf in co.frames.iter().rev().take(4) {
                                        eprintln!("  [P3 CALLER] p#{} d={} pc={}", cf.proto_id, cf.disp_id, cf.pc);
                                    }
                                }
                            }
                        }
                        if std::env::var("LURAPH_DBG_ALLOW_C3").is_ok() {
                            // Diagnostic only: see what `uv4` is called with when `p#168` executes!
                            if let (Val::Closure(c3), Some(c3_id)) = (ncl.clone(), ncid) {
                                vm.bootstrap_chunks.insert(c3_id);
                                vm.user_root_captured = None;
                                vm.max_vm_steps = vm.vm_steps.saturating_add(500_000);
                                let sb = vm.cur_coro().map(|co| co.frames.len()).unwrap_or(0);
                                let r3 = match vm.push_vm_frame(&mut session.evaluator, c3, npid, nargs.clone(), 0) {
                                    Ok(()) => vm.run_vm_until(&mut session.evaluator, sb),
                                    Err(e) => Err(e),
                                };
                                eprintln!("[DBG C3 RUN] res={:?} r={:?}", r3.as_ref().map(|v| v.len()), vm.env.env_table.borrow().raw_get_str(b"r"));
                                if let Ok(co) = vm.cur_coro() {
                                    for cf in co.frames.iter().rev().take(4) {
                                        eprintln!("  [C3 FR] p#{} d={} pc={} keys={:?}", cf.proto_id, cf.disp_id, cf.pc, cf.keys);
                                    }
                                }
                                eprintln!("  [C3 PCS] {:?}", vm.recent_pcs.iter().rev().take(24).collect::<Vec<_>>());
                                eprintln!("  [C3 NIL] {:?}", vm.recent_nil_lookups);
                            }
                        }
                        pid = npid;
                        closure_val = ncl;
                        user_chunk_id = ncid;
                        user_root_args = nargs;
                        vm.probe_snapshot_cols = false;
                        vm.snapshot_target_chunk = None;
                        vm.probe_col_snapshots.clear();
                        vm.probe_snapshotted_ids.clear();
                    } else {
                        for (tbl, ts) in &c2_snap {
                            tbl.borrow_mut().restore(ts);
                        }
                        for (tbl, ts) in vm.probe_col_snapshots.drain(..) {
                            tbl.borrow_mut().restore(&ts);
                        }
                        vm.probe_snapshotted_ids.clear();
                        vm.probe_snapshot_cols = false;
                        vm.snapshot_target_chunk = None;
                        let mut evicted_c2_pids: FxHashSet<ProtoId> = FxHashSet::default();
                        vm.proto_cache.retain(|&cpid, rt| {
                            if rt.borrow().chunk_id == c2_id {
                                evicted_c2_pids.insert(cpid);
                                false
                            } else {
                                true
                            }
                        });
                        if !evicted_c2_pids.is_empty() {
                            vm.xorshift_done
                                .retain(|(cpid, _)| !evicted_c2_pids.contains(cpid));
                        }
                        vm.decrypted_consts.retain(|&(cid, _)| cid != c2_id);
                        vm.const_pool_cache.retain(|&(cid, _, _), _| cid != c2_id);
                        for (brc, orig) in &c2_buf_snap {
                            *brc.borrow_mut() = orig.clone();
                        }
                        bootstrap_chunk_ids.remove(&c2_id);
                    }
                }
            }

            // Collect all Chunk-1 bootstrap proto IDs so Stage 6 can hide them unless `--keep-bootstrap`!
            let mut bootstrap_proto_ids = HashSet::new();
            for cap in &session.evaluator.captured_protos {
                if cap.id == pid {
                    continue;
                }
                let is_c1 = vm
                    .chunk_id_of_proto(&session.evaluator, cap.id)
                    .map(|cid| bootstrap_chunk_ids.contains(&cid))
                    .unwrap_or(false)
                    || cap.kind == RawProtoKind::NativeJit && cap.id < pid;
                if is_c1 {
                    bootstrap_proto_ids.insert(cap.id);
                }
            }

            let report = UnpackReport {
                user_root_proto_id: pid,
                user_root_closure: closure_val,
                user_root_args,
                user_chunk_id,
                chunk1_id,
                bootstrap_chunks: bootstrap_chunk_ids,
                vm_steps: vm.vm_steps,
                bootstrap_proto_ids,
            };
            Ok((vm, report))
        }
        Ok(_) => {
            let err = if vm.env.output_log.is_empty() {
                UnpackError::NoSecondChunk
            } else {
                UnpackError::Runtime(format!(
                    "no second chunk (output=[{}], vm_steps={}, jump_regs={})",
                    vm.env.output_log.join("; "),
                    vm.vm_steps,
                    vm.observed_jump_regs.len()
                ))
            };
            Err((
                err,
                FallbackHints {
                    jump_regs: vm.observed_jump_regs,
                    dyn_keys: vm.observed_dyn_keys,
                },
            ))
        }
        Err(EvalError::StepLimitExceeded) => Err((
            UnpackError::Runtime(format!("StepLimitExceeded({}) {}", vm.vm_steps, vm.last_diag)),
            FallbackHints {
                jump_regs: vm.observed_jump_regs,
                dyn_keys: vm.observed_dyn_keys,
            },
        )),
        Err(e) => {
            if let EvalError::Runtime(ref msg) = e {
                if let Some(rest) = msg.strip_prefix("remote HTTP request blocked (") {
                    let endpoint = rest.trim_end_matches(')').to_string();
                    return Err((
                        UnpackError::RemoteLoader {
                            endpoint,
                            vm_steps: vm.vm_steps,
                        },
                        FallbackHints {
                            jump_regs: vm.observed_jump_regs,
                            dyn_keys: vm.observed_dyn_keys,
                        },
                    ));
                }
                if let Some(detail) = msg.strip_prefix(SELF_WIPE_ERR_PREFIX) {
                    return Err((
                        UnpackError::TamperDetected(detail.to_string()),
                        FallbackHints {
                            jump_regs: vm.observed_jump_regs,
                            dyn_keys: vm.observed_dyn_keys,
                        },
                    ));
                }
            }
            let stack: Vec<String> = vm
                .cur_coro()
                .map(|co| {
                    co.frames
                        .iter()
                        .rev()
                        .take(8)
                        .map(|f| format!("p#{} d={} pc={}", f.proto_id, f.disp_id, f.pc))
                        .collect()
                })
                .unwrap_or_default();
            let recent: Vec<String> = vm
                .recent_pcs
                .iter()
                .rev()
                .take(12)
                .rev()
                .map(|(p, d, pc, op)| format!("p#{} d={} pc={} op={}", p, d, pc, op))
                .collect();
            let nils = if vm.recent_nil_lookups.is_empty() {
                String::new()
            } else {
                format!(", nil_lookups=[{}]", vm.recent_nil_lookups.join(", "))
            };
            let outs = if vm.env.output_log.is_empty() {
                String::new()
            } else {
                format!(", output=[{}]", vm.env.output_log.join("; "))
            };
            Err((
                UnpackError::Runtime(format!(
                    "{} (at vm_steps={}, stack=[{}], recent=[{}]{}{})",
                    e,
                    vm.vm_steps,
                    stack.join(", "),
                    recent.join(" -> "),
                    nils,
                    outs
                )),
                FallbackHints {
                    jump_regs: vm.observed_jump_regs,
                    dyn_keys: vm.observed_dyn_keys,
                },
            ))
        }
    }
}

fn extract_int_col_fast(val: &Val) -> Vec<i64> {
    let Val::Table(t) = val else {
        return Vec::new();
    };
    let tb = t.borrow();
    let mut max_idx = tb.array.len();
    for (k, _, v) in &tb.entries {
        if !matches!(v, Val::Nil) {
            if let TableKeyVal::Int(i) = k {
                if *i >= 1 && (*i as usize) <= 5_000_000 {
                    max_idx = max_idx.max(*i as usize);
                }
            }
        }
    }
    let mut out = vec![0i64; max_idx + 1];
    for (i, v) in tb.array.iter().enumerate() {
        if let Some(n) = v.as_i64() {
            out[i + 1] = n;
        } else if let Val::Num(f) = v {
            out[i + 1] = *f as i64;
        }
    }
    for (k, _, v) in &tb.entries {
        if let TableKeyVal::Int(i) = k {
            if *i >= 1 && (*i as usize) < out.len() {
                if let Some(n) = v.as_i64() {
                    out[*i as usize] = n;
                } else if let Val::Num(f) = v {
                    out[*i as usize] = *f as i64;
                }
            }
        }
    }
    out
}

fn sync_cols_to_tables(
    cols: &[Vec<i64>; 4],
    int_col_tables: &[Option<Rc<RefCell<LuaTable>>>; 4],
    start: usize,
    end: usize,
) {
    for c in 0..4 {
        if let Some(ref tbl) = int_col_tables[c] {
            let mut tb = tbl.borrow_mut();
            let lim = end.min(cols[c].len());
            for p in start..lim {
                tb.raw_set_int(p as i64, Val::Num(cols[c][p] as f64));
            }
        }
    }
}

fn dbg_cell_log(id: u64, msg: String) {
    DBG_CELL_LOGS.with(|m| m.borrow_mut().entry(id).or_default().push(msg));
}

fn dbg_cell_get(id: u64) -> Vec<String> {
    DBG_CELL_LOGS.with(|m| m.borrow().get(&id).cloned().unwrap_or_default())
}

thread_local! {
    static DBG_CELL_LOGS: RefCell<HashMap<u64, Vec<String>>> = RefCell::new(HashMap::new());
}

fn pack_vals_table(ev: &mut Evaluator, vals: Vec<Val>) -> Val {
    let id = ev.next_id();
    let mut tbl = LuaTable::new(id);
    let n = vals.len();
    tbl.array = vals;
    tbl.raw_set_str(crate::deser::LuaStr::from("n"), Val::Num(n as f64));
    Val::Table(Rc::new(RefCell::new(tbl)))
}

fn unpack_pack_table(pack: &Val, start: i64) -> Vec<Val> {
    let Val::Table(t) = pack else {
        return Vec::new();
    };
    let tb = t.borrow();
    let n = tb
        .raw_get_str(b"n")
        .as_i64()
        .unwrap_or_else(|| tb.raw_len() as i64);
    if start > n {
        return Vec::new();
    }
    let mut out = Vec::with_capacity((n - start + 1).min(4096) as usize);
    for i in start..=n {
        out.push(tb.raw_get_int(i));
    }
    out
}

fn const_to_val(c: &ConstVal) -> Val {
    match c {
        ConstVal::Nil => Val::Nil,
        ConstVal::Bool(b) => Val::Bool(*b),
        ConstVal::Num(n) => Val::Num(*n),
        ConstVal::Str(s) => Val::str_from(s.clone()),
        ConstVal::Roblox(r) => Val::Roblox(r.clone()),
        ConstVal::Builtin(b) => Val::Builtin(*b),
        ConstVal::ProtoRef(_) | ConstVal::GlobalPath(_) | ConstVal::RawOpaque(_) => Val::Nil,
    }
}

fn tmpl_val_reads_col(v: &TmplVal, col: u8) -> bool {
    match v {
        TmplVal::IntCol(c, _) => *c == col,
        TmplVal::Reg(x)
        | TmplVal::UpvalCell(x)
        | TmplVal::UpvalRaw(x)
        | TmplVal::RuntimeIndex(x)
        | TmplVal::UnOp(_, x)
        | TmplVal::UnpackPack(x) => tmpl_val_reads_col(x, col),
        TmplVal::Add(a, b)
        | TmplVal::Sub(a, b)
        | TmplVal::Index(a, b)
        | TmplVal::BinOp(_, a, b)
        | TmplVal::UnpackPackFrom(a, b)
        | TmplVal::UnpackRegRange(a, b) => {
            tmpl_val_reads_col(a, col) || tmpl_val_reads_col(b, col)
        }
        TmplVal::BuiltinCall(_, args) => args.iter().any(|a| tmpl_val_reads_col(a, col)),
        TmplVal::CallResult { func, args, .. } => {
            tmpl_val_reads_col(func, col) || tmpl_call_args_reads_col(args, col)
        }
        TmplVal::ConstCol(_, _)
        | TmplVal::Lit(_)
        | TmplVal::Env
        | TmplVal::Chunk
        | TmplVal::VmInternal(_)
        | TmplVal::RuntimeTable
        | TmplVal::KeyReg(_)
        | TmplVal::Vararg
        | TmplVal::NewTable => false,
    }
}

fn tmpl_call_args_reads_col(args: &TmplCallArgs, col: u8) -> bool {
    match args {
        TmplCallArgs::Fixed(vs) => vs.iter().any(|v| tmpl_val_reads_col(v, col)),
        TmplCallArgs::Range { base, count } => {
            tmpl_val_reads_col(base, col) || tmpl_val_reads_col(count, col)
        }
        TmplCallArgs::RangeWithPack { fixed, pack_reg } => {
            fixed.iter().any(|v| tmpl_val_reads_col(v, col)) || tmpl_val_reads_col(pack_reg, col)
        }
        TmplCallArgs::RangeOpen {
            base,
            fixed_count,
            pack_reg,
        } => {
            tmpl_val_reads_col(base, col)
                || tmpl_val_reads_col(fixed_count, col)
                || tmpl_val_reads_col(pack_reg, col)
        }
    }
}

fn tmpl_call_rets_reads_col(rets: &TmplCallRets, col: u8) -> bool {
    match rets {
        TmplCallRets::None => false,
        TmplCallRets::Single(v) | TmplCallRets::Pack(v) => tmpl_val_reads_col(v, col),
        TmplCallRets::Multi(vs) => vs.iter().any(|v| tmpl_val_reads_col(v, col)),
        TmplCallRets::Range { base, count } => {
            tmpl_val_reads_col(base, col) || tmpl_val_reads_col(count, col)
        }
    }
}

fn tmpl_ret_vals_reads_col(rv: &TmplReturnVals, col: u8) -> bool {
    match rv {
        TmplReturnVals::Empty => false,
        TmplReturnVals::Fixed(vs) => vs.iter().any(|v| tmpl_val_reads_col(v, col)),
        TmplReturnVals::Range { base, end } => {
            tmpl_val_reads_col(base, col) || tmpl_val_reads_col(end, col)
        }
        TmplReturnVals::Pack(v) => tmpl_val_reads_col(v, col),
        TmplReturnVals::FixedPlusPack { fixed, pack_reg } => {
            fixed.iter().any(|v| tmpl_val_reads_col(v, col)) || tmpl_val_reads_col(pack_reg, col)
        }
        TmplReturnVals::RangePlusPack {
            base,
            fixed_count,
            pack_reg,
        } => {
            tmpl_val_reads_col(base, col)
                || tmpl_val_reads_col(fixed_count, col)
                || tmpl_val_reads_col(pack_reg, col)
        }
    }
}

fn tmpl_cond_reads_col(cond: &TmplCond, col: u8) -> bool {
    match cond {
        TmplCond::Truthy(v) | TmplCond::Falsy(v) => tmpl_val_reads_col(v, col),
        TmplCond::Cmp { lhs, rhs, .. } => {
            tmpl_val_reads_col(lhs, col) || tmpl_val_reads_col(rhs, col)
        }
    }
}

fn semantics_reads_col(sem: &VmHandlerSemantics, col: u8) -> bool {
    match sem {
        VmHandlerSemantics::Nop => false,
        VmHandlerSemantics::DispatchSwitch {
            disp_col, pc_col, ..
        } => col == *disp_col || col == *pc_col,
        VmHandlerSemantics::XorshiftBlockDecrypt {
            start_col,
            len_col,
            seed_source,
            ..
        } => {
            col == *start_col
                || col == *len_col
                || matches!(
                    seed_source,
                    crate::vm::SeedSource::Col(c) | crate::vm::SeedSource::ColXorKey { col: c, .. }
                        if *c == col
                )
        }
        VmHandlerSemantics::LazyBufferXor {
            const_id_col,
            key_source,
            ..
        } => {
            col == *const_id_col
                || matches!(
                    key_source,
                    crate::vm::SeedSource::Col(c) | crate::vm::SeedSource::ColXorKey { col: c, .. }
                        if *c == col
                )
        }
        VmHandlerSemantics::DynamicOpUnpack { .. } | VmHandlerSemantics::Unlifted(_) => true,
        VmHandlerSemantics::Generic { ops, term, .. } => {
            let in_ops = ops.iter().any(|op| match op {
                TmplOp::Move { dst, src } => {
                    tmpl_val_reads_col(dst, col) || tmpl_val_reads_col(src, col)
                }
                TmplOp::MoveDyn {
                    dst_base,
                    dst_off,
                    src,
                } => {
                    tmpl_val_reads_col(dst_base, col)
                        || tmpl_val_reads_col(dst_off, col)
                        || tmpl_val_reads_col(src, col)
                }
                TmplOp::LoadGlobal { dst, key } => {
                    tmpl_val_reads_col(dst, col) || tmpl_val_reads_col(key, col)
                }
                TmplOp::SetGlobal { key, val } => {
                    tmpl_val_reads_col(key, col) || tmpl_val_reads_col(val, col)
                }
                TmplOp::GetTable { dst, tbl, key } => {
                    tmpl_val_reads_col(dst, col)
                        || tmpl_val_reads_col(tbl, col)
                        || tmpl_val_reads_col(key, col)
                }
                TmplOp::SetTable { tbl, key, val } => {
                    tmpl_val_reads_col(tbl, col)
                        || tmpl_val_reads_col(key, col)
                        || tmpl_val_reads_col(val, col)
                }
                TmplOp::NewTable { dst }
                | TmplOp::ForNumPrep { base_reg: dst }
                | TmplOp::GetKey { dst, .. } => tmpl_val_reads_col(dst, col),
                TmplOp::SetList {
                    tbl_reg,
                    start_reg,
                    count,
                    offset,
                    vararg_reg,
                } => {
                    tmpl_val_reads_col(tbl_reg, col)
                        || tmpl_val_reads_col(start_reg, col)
                        || tmpl_val_reads_col(count, col)
                        || tmpl_val_reads_col(offset, col)
                        || vararg_reg
                            .as_ref()
                            .map_or(false, |v| tmpl_val_reads_col(v, col))
                }
                TmplOp::BinOp { dst, lhs, rhs, .. } => {
                    tmpl_val_reads_col(dst, col)
                        || tmpl_val_reads_col(lhs, col)
                        || tmpl_val_reads_col(rhs, col)
                }
                TmplOp::UnOp { dst, val, .. } => {
                    tmpl_val_reads_col(dst, col) || tmpl_val_reads_col(val, col)
                }
                TmplOp::BuiltinCall { dst, args, .. } => {
                    dst.as_ref().map_or(false, |v| tmpl_val_reads_col(v, col))
                        || args.iter().any(|a| tmpl_val_reads_col(a, col))
                }
                TmplOp::MethodPrep {
                    dst_base,
                    obj,
                    method,
                } => {
                    tmpl_val_reads_col(dst_base, col)
                        || tmpl_val_reads_col(obj, col)
                        || tmpl_val_reads_col(method, col)
                }
                TmplOp::Call { func, args, rets } => {
                    tmpl_val_reads_col(func, col)
                        || tmpl_call_args_reads_col(args, col)
                        || tmpl_call_rets_reads_col(rets, col)
                }
                TmplOp::PackRange {
                    dst,
                    start_reg,
                    end_reg,
                } => {
                    tmpl_val_reads_col(dst, col)
                        || tmpl_val_reads_col(start_reg, col)
                        || tmpl_val_reads_col(end_reg, col)
                }
                TmplOp::PackSlice {
                    dst,
                    src_pack_reg,
                    start_idx,
                } => {
                    tmpl_val_reads_col(dst, col)
                        || tmpl_val_reads_col(src_pack_reg, col)
                        || tmpl_val_reads_col(start_idx, col)
                }
                TmplOp::VarargLoad {
                    base_reg, count, ..
                }
                | TmplOp::ForGenPrep {
                    base_reg,
                    var_count: count,
                } => tmpl_val_reads_col(base_reg, col) || tmpl_val_reads_col(count, col),
                TmplOp::GetUpval { dst, idx, .. } => {
                    tmpl_val_reads_col(dst, col) || tmpl_val_reads_col(idx, col)
                }
                TmplOp::SetUpval { idx, val, .. } => {
                    tmpl_val_reads_col(idx, col) || tmpl_val_reads_col(val, col)
                }
                TmplOp::GetUpvalTable { dst, idx, key, .. } => {
                    tmpl_val_reads_col(dst, col)
                        || tmpl_val_reads_col(idx, col)
                        || tmpl_val_reads_col(key, col)
                }
                TmplOp::SetUpvalTable { idx, key, val, .. } => {
                    tmpl_val_reads_col(idx, col)
                        || tmpl_val_reads_col(key, col)
                        || tmpl_val_reads_col(val, col)
                }
                TmplOp::NewClosure {
                    dst_col,
                    proto_col,
                    desc_col,
                    ..
                } => col == *dst_col || col == *proto_col || col == *desc_col,
                TmplOp::CloseUpvals { regs } => regs.iter().any(|r| tmpl_val_reads_col(r, col)),
                TmplOp::SetKey { val, .. } => tmpl_val_reads_col(val, col),
                TmplOp::ForPop => false,
                TmplOp::ClearRegs { start, end } => {
                    tmpl_val_reads_col(start, col) || tmpl_val_reads_col(end, col)
                }
                TmplOp::UnpackToRegs {
                    src_reg,
                    start_idx,
                    end_idx,
                    dst_base,
                } => {
                    tmpl_val_reads_col(src_reg, col)
                        || tmpl_val_reads_col(start_idx, col)
                        || tmpl_val_reads_col(end_idx, col)
                        || tmpl_val_reads_col(dst_base, col)
                }
            });
            if in_ops {
                return true;
            }
            match term {
                TmplTerm::Fallthrough => false,
                TmplTerm::Jump(v) | TmplTerm::JumpReg(v) => tmpl_val_reads_col(v, col),
                TmplTerm::CondJump {
                    cond,
                    then_target,
                    else_target,
                } => {
                    tmpl_cond_reads_col(cond, col)
                        || then_target
                            .as_ref()
                            .map_or(false, |v| tmpl_val_reads_col(v, col))
                        || else_target
                            .as_ref()
                            .map_or(false, |v| tmpl_val_reads_col(v, col))
                }
                TmplTerm::ForNumStep {
                    var_reg,
                    body_target,
                    exit_target,
                } => {
                    tmpl_val_reads_col(var_reg, col)
                        || tmpl_val_reads_col(body_target, col)
                        || tmpl_val_reads_col(exit_target, col)
                }
                TmplTerm::ForGenStep {
                    base_reg,
                    body_target,
                    exit_target,
                    ..
                } => {
                    tmpl_val_reads_col(base_reg, col)
                        || tmpl_val_reads_col(body_target, col)
                        || tmpl_val_reads_col(exit_target, col)
                }
                TmplTerm::Return(rv) => tmpl_ret_vals_reads_col(rv, col),
                TmplTerm::TailCall { func, args } => {
                    tmpl_val_reads_col(func, col) || tmpl_call_args_reads_col(args, col)
                }
            }
        }
    }
}

fn has_unresolved_salts_or_disps(lifted_factories: &HashMap<String, LiftedVmFactory>) -> bool {
    for fac in lifted_factories.values() {
        if fac.dispatchers.contains_key(&crate::vm::UNRESOLVED_DISP_ID) {
            return true;
        }
        for disp in fac.dispatchers.values() {
            for h in disp.handlers.values() {
                if let VmHandlerSemantics::DynamicOpUnpack { patches, .. } = h {
                    if patches.iter().any(|p| p.salt_const_id.is_some()) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn collect_salt_locs(
    lifted_factories: &HashMap<String, LiftedVmFactory>,
    cid: i64,
) -> Vec<(String, u32, u32, usize)> {
    let mut locs = Vec::new();
    for (fk, fac) in lifted_factories {
        for (&did, disp) in &fac.dispatchers {
            for (&op, h) in &disp.handlers {
                if let VmHandlerSemantics::DynamicOpUnpack { patches, .. } = h {
                    for (pi, p) in patches.iter().enumerate() {
                        if p.salt_const_id == Some(cid) {
                            locs.push((fk.clone(), did, op, pi));
                        }
                    }
                }
            }
        }
    }
    locs
}

fn set_salt_at_locs(
    lifted_factories: &mut HashMap<String, LiftedVmFactory>,
    locs: &[(String, u32, u32, usize)],
    salt: u32,
    marker: Option<i64>,
) {
    for (fk, did, op, pi) in locs {
        if let Some(fac) = lifted_factories.get_mut(fk) {
            if let Some(disp) = fac.dispatchers.get_mut(did) {
                if let Some(VmHandlerSemantics::DynamicOpUnpack { patches, .. }) =
                    disp.handlers.get_mut(op)
                {
                    if let Some(p) = patches.get_mut(*pi) {
                        p.const_xor = salt;
                        p.salt_const_id = marker;
                    }
                }
                disp.rebuild_fast_handlers();
            }
        }
    }
}

fn apply_disp_aliases(
    lifted_factories: &mut HashMap<String, LiftedVmFactory>,
    aliases: &HashMap<String, u32>,
) {
    for (fk, &real_id) in aliases {
        if let Some(fac) = lifted_factories.get_mut(fk) {
            if !fac.dispatchers.contains_key(&real_id) {
                if let Some(mut disp) = fac.dispatchers.remove(&crate::vm::UNRESOLVED_DISP_ID) {
                    disp.disp_id = real_id;
                    fac.dispatchers.insert(real_id, disp);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeOutcome {
    GoalReached,
    NextSalt(i64),
    StepLimit,
    Finished,
    Error,
}

impl ProbeOutcome {
    fn rank(self) -> u8 {
        match self {
            ProbeOutcome::GoalReached => 3,
            ProbeOutcome::NextSalt(_) => 2,
            ProbeOutcome::StepLimit => 1,
            // Do NOT rank a premature `Finished` (accidental `return` opcode!) above `Error`:
            // break ties between `Finished` and `Error` strictly by `distinct_pcs` & `steps`!
            ProbeOutcome::Finished | ProbeOutcome::Error => 0,
        }
    }
}

fn infer_deferred_rt_builtin(args: &[Val], unassigned: &[BuiltinId]) -> Option<BuiltinId> {
    if args.len() == 1 && matches!(args[0], Val::Thread(..)) {
        if unassigned.contains(&BuiltinId::CoroutineStatus) {
            return Some(BuiltinId::CoroutineStatus);
        }
    }
    if args.len() == 1 && matches!(args[0], Val::Table(..)) {
        if unassigned.contains(&BuiltinId::Pairs) {
            return Some(BuiltinId::Pairs);
        }
        if unassigned.contains(&BuiltinId::Ipairs) {
            return Some(BuiltinId::Ipairs);
        }
    }
    if unassigned.contains(&BuiltinId::Assert)
        && ((args.len() >= 2 && matches!(args[1], Val::Str(..)))
            || matches!(
                args.first(),
                Some(Val::Builtin(_) | Val::Closure(_) | Val::HostFn(_, _) | Val::Bool(_) | Val::Nil)
            ))
    {
        return Some(BuiltinId::Assert);
    }
    if unassigned.len() == 1 {
        return Some(unassigned[0]);
    }
    None
}

fn run_salt_probe_once(
    pristine: &Stage2Session,
    lifted_factories: &HashMap<String, LiftedVmFactory>,
    max_vm_steps: u64,
    executor_globals: bool,
) -> (
    ProbeOutcome,
    usize,
    u64,
    HashMap<String, u32>,
    HashMap<i64, BuiltinId>,
    String,
) {
    let mut session = pristine.deep_clone();
    let Some(root_pid) = session.root_proto_id else {
        return (
            ProbeOutcome::Error,
            0,
            0,
            HashMap::new(),
            HashMap::new(),
            String::new(),
        );
    };
    let Some(Val::Closure(root_c)) = session.root_closure.clone() else {
        return (
            ProbeOutcome::Error,
            0,
            0,
            HashMap::new(),
            HashMap::new(),
            String::new(),
        );
    };
    let chunk1_id = {
        let Some(cap) = session.evaluator.captured_protos.get(root_pid) else {
            return (
                ProbeOutcome::Error,
                0,
                0,
                HashMap::new(),
                HashMap::new(),
                String::new(),
            );
        };
        let Some(fac) = lifted_factories.get(&cap.factory_key) else {
            return (
                ProbeOutcome::Error,
                0,
                0,
                HashMap::new(),
                HashMap::new(),
                String::new(),
            );
        };
        let Some(cidx) = fac.roles.chunk_arg_idx else {
            return (
                ProbeOutcome::Error,
                0,
                0,
                HashMap::new(),
                HashMap::new(),
                String::new(),
            );
        };
        match cap.factory_args.get(cidx) {
            Some(Val::Table(t)) => t.borrow().id,
            _ => {
                return (
                    ProbeOutcome::Error,
                    0,
                    0,
                    HashMap::new(),
                    HashMap::new(),
                    String::new(),
                )
            }
        }
    };

    let mut vm = BootstrapVm::new(&mut session, lifted_factories, chunk1_id);
    if executor_globals {
        vm.env.enable_executor_globals(&mut session.evaluator);
    }
    vm.max_vm_steps = max_vm_steps;
    vm.probe_unknown_salt = true;
    vm.visited_pcs = Some(FxHashSet::default());
    session.evaluator.max_steps = session.evaluator.steps.saturating_add(4_000_000);

    let res = match vm.push_vm_frame(&mut session.evaluator, root_c, root_pid, Vec::new(), 0) {
        Ok(()) => vm.run_vm_until(&mut session.evaluator, 0),
        Err(e) => Err(e),
    };

    let distinct = vm.visited_pcs.as_ref().map_or(0, FxHashSet::len);
    let steps = vm.vm_steps;
    let aliases = vm.observed_disp_aliases;
    let resolved_rt = vm.resolved_rt_builtins;
    let nil_ctx = if vm.recent_nil_lookups.is_empty() {
        String::new()
    } else {
        format!(" nil=[{}]", vm.recent_nil_lookups.join(","))
    };
    let mut err_diag = String::new();
    let outcome = match res {
        Err(EvalError::UserEntryReached(_)) => ProbeOutcome::GoalReached,
        Err(EvalError::StepLimitExceeded) => ProbeOutcome::StepLimit,
        Ok(_) => ProbeOutcome::Finished,
        Err(EvalError::Runtime(ref msg)) => {
            if let Some(rest) = msg.strip_prefix("__PROBE_DYN_SALT__:") {
                if let Ok(cid) = rest.parse::<i64>() {
                    ProbeOutcome::NextSalt(cid)
                } else {
                    err_diag = format!("{}{}", msg, nil_ctx);
                    ProbeOutcome::Error
                }
            } else if msg.starts_with("remote HTTP request blocked (") && !msg.contains("<unknown>")
            {
                ProbeOutcome::GoalReached
            } else {
                err_diag = format!("{}{}", msg, nil_ctx);
                ProbeOutcome::Error
            }
        }
        Err(e) => {
            err_diag = format!("{}{}", e, nil_ctx);
            ProbeOutcome::Error
        }
    };
    (outcome, distinct, steps, aliases, resolved_rt, err_diag)
}

fn apply_resolved_rt_builtins(
    session: &mut Stage2Session,
    resolved: &HashMap<i64, BuiltinId>,
) {
    for (&slot, &bid) in resolved {
        let _ = session
            .outer_table
            .borrow_mut()
            .raw_set(Val::Num(slot as f64), Val::Builtin(bid));
        session
            .outer_roles
            .insert(slot.to_string(), crate::deser::OuterEntryRole::Builtin(bid));
    }
}

/// Automatically resolves any `UNRESOLVED_DISP_ID` selector (`if disp == consts[k]`),
/// any synthetic deferred outer-table builtin slot (`m[87] -> assert`), and any
/// 7-bit `DynamicOpUnpack` XOR salt (`consts[k]` in `0..=127`) left over from external hoisted
/// constant tables, using fast bounded probes on `Stage2Session::deep_clone()`.
/// Zero cost on normal files without unresolved salts/dispatchers/builtins.
pub fn resolve_unknown_dyn_salts_and_disps(
    pristine: &mut Stage2Session,
    lifted_factories: &mut HashMap<String, LiftedVmFactory>,
) {
    let has_synth_builtins = pristine.outer_table.borrow().entries.iter().any(|(hk, _, v)| {
        matches!((hk, v), (TableKeyVal::Int(k), Val::Builtin(_)) if *k <= -1000 && *k >= -2000)
    });
    if !has_unresolved_salts_or_disps(lifted_factories) && !has_synth_builtins {
        return;
    }
    let mut use_exec = false;

    for _round in 0..8 {
        let (mut outcome, distinct, mut steps, mut aliases, mut rt_bi, diag) =
            run_salt_probe_once(pristine, lifted_factories, 200_000, use_exec);
        if !aliases.is_empty() {
            apply_disp_aliases(lifted_factories, &aliases);
        }
        if !rt_bi.is_empty() {
            apply_resolved_rt_builtins(pristine, &rt_bi);
        }
        // If we stopped after touching an executor global (e.g. `assert(identifyexecutor)` or `getgenv()`),
        // flip `use_exec = true` and retry so any later unknown salt (e.g. `consts[188]`) is also reached!
        if outcome == ProbeOutcome::Error
            && !use_exec
            && (diag.contains("attempt to call a nil value")
                || diag.contains("G[identifyexecutor]")
                || diag.contains("G[getgenv]")
                || diag.contains("G[clonefunction]")
                || diag.contains("assertion failed"))
        {
            let (o2, d2, s2, a2, r2, _dg2) =
                run_salt_probe_once(pristine, lifted_factories, 200_000, true);
            if o2.rank() > outcome.rank() || d2 > distinct {
                use_exec = true;
                outcome = o2;
                steps = s2;
                aliases = a2;
                rt_bi = r2;
                if !aliases.is_empty() {
                    apply_disp_aliases(lifted_factories, &aliases);
                }
                if !rt_bi.is_empty() {
                    apply_resolved_rt_builtins(pristine, &rt_bi);
                }
            }
        }
        let ProbeOutcome::NextSalt(cid) = outcome else {
            break;
        };

        let locs = collect_salt_locs(lifted_factories, cid);
        if locs.is_empty() {
            break;
        }

        // Phase 1: fast probe across all 128 possible 7-bit salts!
        let probe_budget = steps.saturating_add(4_000);
        let mut results: Vec<(u32, ProbeOutcome, usize, u64, String)> = Vec::with_capacity(128);
        let mut instant_win: Option<u32> = None;
        for cand in 0..=127u32 {
            set_salt_at_locs(lifted_factories, &locs, cand, None);
            let (out, dpcs, st, al, _, dg) =
                run_salt_probe_once(pristine, lifted_factories, probe_budget, use_exec);
            if !al.is_empty() {
                apply_disp_aliases(lifted_factories, &al);
            }
            set_salt_at_locs(lifted_factories, &locs, 0, Some(cid));
            results.push((cand, out, dpcs, st, dg));
            if out == ProbeOutcome::GoalReached {
                instant_win = Some(cand);
                break;
            }
        }

        let winner = if let Some(w) = instant_win {
            w
        } else {
            results.sort_by(|a, b| {
                b.1.rank()
                    .cmp(&a.1.rank())
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| b.3.cmp(&a.3))
            });
            let top_rank = results.first().map_or(0, |r| r.1.rank());
            let close_count = results
                .iter()
                .take(12)
                .filter(|r| r.1.rank() == top_rank && r.2 + 20 >= results[0].2)
                .count();
            if close_count > 1 && top_rank > 0 {
                let cands: Vec<u32> = results.iter().take(close_count).map(|r| r.0).collect();
                let mut res2: Vec<(u32, ProbeOutcome, usize, u64, String)> =
                    Vec::with_capacity(cands.len());
                let esc_budget = steps.saturating_add(40_000);
                for cand in cands {
                    set_salt_at_locs(lifted_factories, &locs, cand, None);
                    let (out, dpcs, st, _, _, dg) =
                        run_salt_probe_once(pristine, lifted_factories, esc_budget, use_exec);
                    set_salt_at_locs(lifted_factories, &locs, 0, Some(cid));
                    res2.push((cand, out, dpcs, st, dg));
                    if out == ProbeOutcome::GoalReached {
                        break;
                    }
                }
                res2.sort_by(|a, b| {
                    b.1.rank()
                        .cmp(&a.1.rank())
                        .then_with(|| b.2.cmp(&a.2))
                        .then_with(|| b.3.cmp(&a.3))
                });
                res2.first().map_or(0, |r| r.0)
            } else {
                results.first().map_or(0, |r| r.0)
            }
        };

        set_salt_at_locs(lifted_factories, &locs, winner, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deser::deserialize_stage2;
    use crate::luau::parse;
    use crate::stage1::{classify_and_unpack, SampleKind};
    use crate::vm::analyze_all_vm_factories;
    use std::path::Path;

    #[test]
    fn test_sandbox_halt_err_classification() {
        assert!(is_sandbox_halt_err(&EvalError::UserEntryReached(44)));
        assert!(is_sandbox_halt_err(&EvalError::StepLimitExceeded));
        assert!(is_sandbox_halt_err(&EvalError::Runtime(
            "remote HTTP request blocked (POST https://example.invalid/gate)".into()
        )));
        assert!(!is_sandbox_halt_err(&EvalError::Runtime(
            "remote HTTP request blocked (GET <unknown>)".into()
        )));
        assert!(is_sandbox_halt_err(&EvalError::Runtime(format!(
            "{}VM bytecode wiper",
            SELF_WIPE_ERR_PREFIX
        ))));
        assert!(!is_sandbox_halt_err(&EvalError::Runtime(
            "[string \"luraph\"]:1: attempt to index nil".into()
        )));
        assert!(!is_sandbox_halt_err(&EvalError::StackOverflow));
    }

    #[test]
    fn test_fallback_hints_merge_dedup() {
        let mut a = FallbackHints::default();
        assert!(a.is_empty());
        a.jump_regs
            .entry((0, 1, 10))
            .or_default()
            .push((42, [Some(1), Some(2), None]));
        a.dyn_keys.insert((0, 10), [Some(1), Some(2), None]);

        let mut b = FallbackHints::default();
        b.jump_regs
            .entry((0, 1, 10))
            .or_default()
            .push((42, [Some(1), Some(2), None]));
        b.jump_regs
            .entry((0, 1, 10))
            .or_default()
            .push((99, [Some(1), Some(2), None]));
        b.dyn_keys.insert((0, 20), [Some(3), None, None]);

        a.merge(b);
        assert!(!a.is_empty());
        assert_eq!(a.jump_regs.get(&(0, 1, 10)).map(Vec::len), Some(2));
        assert_eq!(a.dyn_keys.len(), 2);
    }

    #[test]
    fn test_pendonym_ac01_fast_self_destruct_detection() {
        let path = Path::new("samples/luraph_v15.2/pendonym_ac01aec489bd7431.luau");
        let Ok(bytes) = std::fs::read(path) else {
            return;
        };
        let Ok(chunk) = parse(&bytes) else {
            panic!("failed to parse pendonym_ac01");
        };
        let Ok(SampleKind::Stage1Compressed {
            stage2_source,
            bytecode,
            ..
        }) = classify_and_unpack(&chunk)
        else {
            panic!("expected Stage1Compressed for pendonym_ac01");
        };
        let Ok(stage2_chunk) = parse(&stage2_source) else {
            panic!("failed to parse Stage-2 of pendonym_ac01");
        };
        let Ok(mut session) = deserialize_stage2(&stage2_chunk, Some(&bytecode)) else {
            panic!("failed to deserialize Stage-2 of pendonym_ac01");
        };
        let lifted = analyze_all_vm_factories(&session.vm_factories, &session.outer_roles);
        match unpack_user_chunk_detailed(&mut session, &lifted, false) {
            Err((UnpackError::TamperDetected(msg), hints)) => {
                assert!(
                    msg.contains("LUAW_DATA") || msg.contains("script_key"),
                    "expected key-gate diagnostic, got: {}",
                    msg
                );
                assert!(
                    !hints.is_empty(),
                    "expected FallbackHints preserved on self-destruct halt"
                );
            }
            Err((other, _)) => panic!("expected TamperDetected, got: {}", other),
            Ok(_) => panic!("unexpected Chunk-2 unpack without external LUAW_DATA key"),
        }
    }

    #[test]
    fn test_xorshift_self_patch_sync_outside_decrypted_slice() {
        // XorshiftBlockDecrypt at pc=1 decrypts slice [4..7) and patches cols[0][1] = 999 (NOP).
        // Because pc=1 lies outside [4..7), syncing both [s..e) and [pc..pc+1) is required so
        // the backing LuaTable reflects the self-patched NOP opcode for subsequent static reads.
        let mut cols: [Vec<i64>; 4] = [
            vec![0, 70, 0, 0, 10, 20, 30], // col 0: op at pc=1, slice at 4..7
            vec![0, 4, 0, 0, 1, 2, 3],     // col 1: start_col = 4
            vec![0, 3, 0, 0, 4, 5, 6],     // col 2: len_col = 3
            vec![0, 12345, 0, 0, 7, 8, 9], // col 3: seed
        ];
        let tbls: [Option<Rc<RefCell<LuaTable>>>; 4] = std::array::from_fn(|c| {
            let t = Rc::new(RefCell::new(LuaTable::new(100 + c as u64)));
            {
                let mut tb = t.borrow_mut();
                for (i, &v) in cols[c].iter().enumerate() {
                    tb.raw_set_int(i as i64, Val::Num(v as f64));
                }
            }
            Some(t)
        });
        let res = apply_xorshift29(
            &mut cols,
            1,
            1,
            0,
            2,
            0,
            0,
            crate::vm::SeedSource::Col(3),
            &[(0, 0), (1, 7), (2, 14), (3, 21)],
            0,
            999,
            [None, None, None],
        );
        let Ok((s, e)) = res else {
            panic!("apply_xorshift29 failed: {:?}", res);
        };
        assert_eq!((s, e), (4, 7));
        assert_eq!(cols[0][1], 999, "self-patch must overwrite cols[0][pc] with nop_val");

        // Syncing only [s..e) leaves tbls[0][1] stale at 70; syncing [pc..pc+1) fixes it.
        sync_cols_to_tables(&cols, &tbls, s, e);
        if let Some(ref t0) = tbls[0] {
            assert_eq!(t0.borrow().raw_get_int(1).as_i64(), Some(70));
        }
        sync_cols_to_tables(&cols, &tbls, 1, 2);
        if let Some(ref t0) = tbls[0] {
            assert_eq!(
                t0.borrow().raw_get_int(1).as_i64(),
                Some(999),
                "sync_cols_to_tables(pc..pc+1) must propagate self-patched NOP into LuaTable"
            );
            assert_eq!(t0.borrow().raw_get_int(4).as_i64(), Some(cols[0][4]));
        }
    }

    #[test]
    fn test_bindable_deep_copy_isolation_and_cycle_guard() {
        let mut ev = Evaluator::new(1000);
        let inner = Rc::new(RefCell::new(LuaTable::new(ev.next_id())));
        let _ = inner
            .borrow_mut()
            .raw_set(Val::str_from(b"k".to_vec()), Val::Num(42.0));
        let mt = Rc::new(RefCell::new(LuaTable::new(ev.next_id())));
        inner.borrow_mut().metatable = Some(mt);

        let outer = Rc::new(RefCell::new(LuaTable::new(ev.next_id())));
        let buf = Val::Buf(ev.next_id(), Rc::new(RefCell::new(vec![1u8, 2, 3])));
        let _ = outer
            .borrow_mut()
            .raw_set(Val::str_from(b"nested".to_vec()), Val::Table(inner.clone()));
        let _ = outer
            .borrow_mut()
            .raw_set(Val::str_from(b"buf".to_vec()), buf.clone());
        let _ = outer.borrow_mut().raw_set(
            Val::str_from(b"fn".to_vec()),
            Val::Builtin(crate::deser::value::BuiltinId::Type),
        );
        let _ = outer
            .borrow_mut()
            .raw_set(Val::str_from(b"self_cycle".to_vec()), Val::Table(outer.clone()));

        let mut anc = Vec::new();
        let copied = deep_copy_bindable_val(&mut ev, &Val::Table(outer.clone()), &mut anc, 0);
        let Val::Table(ref ct) = copied else {
            panic!("expected copied table");
        };
        // Mutating original nested table and buffer must not affect the Bindable deep copy.
        let _ = inner
            .borrow_mut()
            .raw_set(Val::str_from(b"k".to_vec()), Val::Num(99.0));
        if let Val::Buf(_, ref b) = buf {
            b.borrow_mut()[0] = 9;
        }
        let Val::Table(ref c_nested) = ct.borrow().raw_get_str(b"nested") else {
            panic!("expected copied nested table");
        };
        assert!(matches!(c_nested.borrow().raw_get_str(b"k"), Val::Num(n) if n == 42.0));
        assert!(c_nested.borrow().metatable.is_none());
        let Val::Buf(_, ref c_buf) = ct.borrow().raw_get_str(b"buf") else {
            panic!("expected cloned buffer");
        };
        assert_eq!(c_buf.borrow().as_slice(), &[1u8, 2, 3]);
        assert!(matches!(ct.borrow().raw_get_str(b"fn"), Val::Nil));
        assert!(matches!(ct.borrow().raw_get_str(b"self_cycle"), Val::Nil));
    }
}

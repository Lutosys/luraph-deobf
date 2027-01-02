use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::deser::value::{TableKeyVal, TableSnapshot};
use crate::deser::{BuiltinId, ClosureTag, LuaTable, OuterEntryRole, ProtoId, RawProtoKind, Stage2Session, Val};
use crate::fast_hash::{FxHashMap, FxHashSet};
use crate::ir::{
    BasicBlock, BlockId, CallArgs, CallRets, ConstVal, IrBinOp, IrCond, IrFunc, IrModule, IrOp,
    IrUnOp, IrVal, ReturnVals, Terminator, UpvalCaptureSpec,
};
use crate::vm::{
    LiftedVmFactory, TmplCallArgs, TmplCallRets, TmplCond, TmplOp, TmplReturnVals, TmplTerm,
    TmplVal, UpvalKindMap, VmHandlerSemantics,
};
use crate::vm_exec::{BootstrapVm, FallbackHints, UnpackReport};

use super::smc::{
    apply_dynamic_unpack, apply_lazy_buf_xor, apply_xorshift29, resolve_seed,
};
use super::unicode_norm::{nfc_normalize, nfd_normalize};

mod stack;

const MAX_DYNAMIC_UNPACK_ITERS: usize = 8;
const MAX_INSTRS_PER_PROTO: usize = 45_000;
const MAX_VISITS_PER_PC: usize = 4;
const MAX_FORWARD_DEPTH: u16 = 2048;
const MAX_PROTOS_PER_MODULE: usize = 8192;
const MAX_SINGLE_CONST_EVAL_STEPS: u64 = 400_000;
const MAX_CONST_EVAL_STEPS_PER_MODULE: u64 = 120_000_000;

pub(super) struct ConstPoolCache {
    map: FxHashMap<(u64, i64), Vec<(Option<TableKeyVal>, Option<Val>)>>,
}

impl ConstPoolCache {
    fn new() -> Self {
        Self {
            map: FxHashMap::default(),
        }
    }

    #[inline]
    pub(super) fn get(&self, key: &(u64, i64, Option<TableKeyVal>)) -> Option<&Option<Val>> {
        let bucket = self.map.get(&(key.0, key.1))?;
        bucket.iter().find(|(t, _)| t == &key.2).map(|(_, v)| v)
    }

    #[inline]
    pub(super) fn insert(&mut self, key: (u64, i64, Option<TableKeyVal>), val: Option<Val>) {
        let bucket = self.map.entry((key.0, key.1)).or_default();
        if let Some(entry) = bucket.iter_mut().find(|(t, _)| t == &key.2) {
            entry.1 = val;
        } else {
            bucket.push((key.2, val));
        }
    }

    #[inline]
    pub(super) fn invalidate_cid(&mut self, chunk_id: u64, cid: i64) {
        self.map.remove(&(chunk_id, cid));
    }
}

#[derive(Debug, Clone)]
pub struct CfgBuildStats {
    pub protos_lifted: usize,
    pub vm_protos_lifted: usize,
    pub native_protos_discovered: usize,
    pub total_blocks: usize,
    pub total_instrs: usize,
    pub unlifted_instrs: usize,
    pub smc_xorshifts: usize,
    pub smc_dyn_unpacks: usize,
    pub smc_lazy_xors: usize,
    pub const_ok: usize,
    pub const_err: usize,
    pub const_timeout: usize,
    pub const_eval_steps: u64,
    pub unpacked_chunk2: bool,
    pub unpack_vm_steps: u64,
    pub unpack_note: Option<String>,
    pub smc_errors: Vec<String>,
    pub unlifted_details: Vec<String>,
}

impl Default for CfgBuildStats {
    fn default() -> Self {
        Self {
            protos_lifted: 0,
            vm_protos_lifted: 0,
            native_protos_discovered: 0,
            total_blocks: 0,
            total_instrs: 0,
            unlifted_instrs: 0,
            smc_xorshifts: 0,
            smc_dyn_unpacks: 0,
            smc_lazy_xors: 0,
            const_ok: 0,
            const_err: 0,
            const_timeout: 0,
            const_eval_steps: 0,
            unpacked_chunk2: false,
            unpack_vm_steps: 0,
            unpack_note: None,
            smc_errors: Vec::new(),
            unlifted_details: Vec::new(),
        }
    }
}

impl CfgBuildStats {
    /// Merge stats from an extra incremental module-only lift into this accumulator.
    pub fn merge_from(&mut self, other: &Self) {
        self.protos_lifted += other.protos_lifted;
        self.vm_protos_lifted += other.vm_protos_lifted;
        self.native_protos_discovered += other.native_protos_discovered;
        self.total_blocks += other.total_blocks;
        self.total_instrs += other.total_instrs;
        self.unlifted_instrs += other.unlifted_instrs;
        self.smc_xorshifts += other.smc_xorshifts;
        self.smc_dyn_unpacks += other.smc_dyn_unpacks;
        self.smc_lazy_xors += other.smc_lazy_xors;
        self.const_ok += other.const_ok;
        self.const_err += other.const_err;
        self.const_timeout += other.const_timeout;
        self.const_eval_steps += other.const_eval_steps;
        self.smc_errors.extend(other.smc_errors.iter().cloned());
        self.unlifted_details.extend(other.unlifted_details.iter().cloned());
    }
}

/// List still-encoded `0x94` prototype descriptor const-ids in the user chunk's lazy offset
/// table. A non-empty list after Stage-4 means some user prototypes were never instantiated by
/// the static CFG (hidden branches / runtime-gated closures).
pub fn remaining_proto_descriptor_cids(
    session: &Stage2Session,
    lifted_factories: &HashMap<String, LiftedVmFactory>,
    root_pid: ProtoId,
) -> Vec<i64> {
    let mut out = Vec::new();
    let Some(cap) = session.evaluator.captured_protos.get(root_pid) else { return out; };
    let Some(fac) = lifted_factories.get(&cap.factory_key) else { return out; };
    let Some(chunk_idx) = fac.roles.chunk_arg_idx else { return out; };
    let mut cfg: Option<(i64, i64, u32)> = None;
    'outer: for d in fac.dispatchers.values() {
        for h in d.handlers.values() {
            if let VmHandlerSemantics::LazyBufferXor { off_slot, buf_slot, magic_xor, .. } = h {
                cfg = Some((*off_slot, *buf_slot, *magic_xor));
                break 'outer;
            }
        }
        if let Some(h) = &d.default_handler {
            if let VmHandlerSemantics::LazyBufferXor { off_slot, buf_slot, magic_xor, .. } = h {
                cfg = Some((*off_slot, *buf_slot, *magic_xor));
                break 'outer;
            }
        }
    }
    let Some((off_slot, buf_slot, magic_xor)) = cfg else { return out; };
    let Some(Val::Table(chunk)) = cap.factory_args.get(chunk_idx) else { return out; };
    let cb = chunk.borrow();
    let ob = match cb.raw_get_int(off_slot) { Val::Table(t) => t, _ => return out };
    let bb = match cb.raw_get_int(buf_slot) { Val::Buf(_, b) => b, _ => return out };
    let buflen = bb.borrow().len();
    let ob = ob.borrow();
    let buf = bb.borrow();
    for (i, v) in ob.array.iter().enumerate() {
        if let Some(raw) = v.as_i64() {
            if raw >= buflen as i64 {
                let dec = (raw as u32 ^ magic_xor) as usize;
                if dec < buf.len() && buf[dec] == 0x94 {
                    out.push((i + 1) as i64);
                }
            }
        }
    }
    out
}

/// Pristine snapshot of the user chunk lazy buffer / offset table / decoder closure, taken
/// before Stage-4 SMC mutates the buffer. Used to brute-force XOR seeds for descriptor entries
/// that no runtime path reached.
pub struct PristineChunkSnapshot {
    pub chunk_tbl: Rc<RefCell<LuaTable>>,
    pub off_tbl: Rc<RefCell<LuaTable>>,
    pub buf_id: u64,
    pub buf_rc: Rc<RefCell<Vec<u8>>>,
    pub div: Val,
    pub magic_xor: u32,
    pub cids: Vec<usize>,
    pub off_snap: TableSnapshot,
    pub buf_bytes: Vec<u8>,
}

fn find_root_lazy_cfg(
    session: &Stage2Session,
    lifted_factories: &HashMap<String, LiftedVmFactory>,
    root_pid: ProtoId,
) -> Option<(i64, i64, u32)> {
    let cap = session.evaluator.captured_protos.get(root_pid)?;
    let fac = lifted_factories.get(&cap.factory_key)?;
    for d in fac.dispatchers.values() {
        for h in d.handlers.values() {
            if let VmHandlerSemantics::LazyBufferXor { off_slot, buf_slot, magic_xor, .. } = h {
                return Some((*off_slot, *buf_slot, *magic_xor));
            }
        }
        if let Some(h) = &d.default_handler {
            if let VmHandlerSemantics::LazyBufferXor { off_slot, buf_slot, magic_xor, .. } = h {
                return Some((*off_slot, *buf_slot, *magic_xor));
            }
        }
    }
    None
}

pub fn snapshot_pristine_chunk(
    session: &Stage2Session,
    lifted_factories: &HashMap<String, LiftedVmFactory>,
    root_pid: ProtoId,
) -> Option<PristineChunkSnapshot> {
    let cap = session.evaluator.captured_protos.get(root_pid)?;
    let fac = lifted_factories.get(&cap.factory_key)?;
    let chunk_idx = fac.roles.chunk_arg_idx?;
    let (off_slot, buf_slot, magic_xor) = find_root_lazy_cfg(session, lifted_factories, root_pid)?;
    let Val::Table(chunk) = cap.factory_args.get(chunk_idx)? else { return None; };
    let (off_tbl, buf_id, buf_rc, div) = {
        let cb = chunk.borrow();
        let off = match cb.raw_get_int(off_slot) { Val::Table(t) => t, _ => return None };
        let (bid, buf) = match cb.raw_get_int(buf_slot) { Val::Buf(id, b) => (id, b), _ => return None };
        let mt = cb.raw_get_int(4);
        let div = if let Val::Table(mt) = mt {
            let mb = mt.borrow();
            mb.entries
                .iter()
                .find(|(k, _, _)| matches!(k, TableKeyVal::Str(b) if b == b"__index"))
                .map(|(_, _, v)| v.clone())
                .unwrap_or(Val::Nil)
        } else {
            Val::Nil
        };
        (off, bid, buf, div)
    };
    if !matches!(div, Val::Closure(_)) {
        return None;
    }
    let off_snap = off_tbl.borrow().snapshot();
    let buf_bytes = buf_rc.borrow().clone();
    let buflen = buf_bytes.len();
    let mut cids = Vec::new();
    for (i, v) in off_snap.array.iter().enumerate() {
        if let Some(raw) = v.as_i64() {
            if raw >= buflen as i64 {
                let dec = (raw as u32 ^ magic_xor) as usize;
                if dec < buf_bytes.len() && buf_bytes[dec] == 0x94 {
                    cids.push(i + 1);
                }
            }
        }
    }
    Some(PristineChunkSnapshot {
        chunk_tbl: chunk.clone(),
        off_tbl,
        buf_id,
        buf_rc,
        div,
        magic_xor,
        cids,
        off_snap,
        buf_bytes,
    })
}

fn decode_varint_78(buf: &[u8], pos: usize) -> Option<(usize, usize)> {
    let b0 = *buf.get(pos)? as u64;
    if b0 < 128 {
        return Some((b0 as usize, pos + 1));
    }
    let b1 = *buf.get(pos + 1)? as u64;
    if b1 < 128 {
        return Some((((b0 - 128) + b1 * 128) as usize, pos + 2));
    }
    let b2 = *buf.get(pos + 2)? as u64;
    if b2 < 128 {
        return Some((((b0 - 128) + (b1 - 128) * 16384 + b2 * 128) as usize, pos + 3));
    }
    let b3 = *buf.get(pos + 3)? as u64;
    let lo = b3 % 128;
    let hi = b3 - lo;
    Some((
        ((b0 - 128) * 16384 + (b1 - 128) + (b2 - 128) * 128 + lo * 2097152 + hi * 2097152) as usize,
        pos + 4,
    ))
}

fn pick_const_id_table(tbl: &Rc<RefCell<LuaTable>>) -> Option<Rc<RefCell<LuaTable>>> {
    let tb = tbl.borrow();
    let mut best: Option<Rc<RefCell<LuaTable>>> = None;
    let mut best_len = 0usize;
    for neg in [-1i64, -2] {
        if let Val::Table(m) = tb.raw_get_int(neg) {
            let mb = m.borrow();
            let numeric = mb
                .array
                .iter()
                .take(64)
                .filter(|v| v.as_i64().is_some())
                .count();
            let len = mb.array.len() + mb.entries.len();
            if numeric > 0 && len > best_len {
                best_len = len;
                best = Some(m.clone());
            }
        }
    }
    best
}

fn pristine_cid_byte(pristine: &PristineChunkSnapshot, cid: i64) -> Option<u8> {
    if cid < 1 {
        return None;
    }
    let raw = pristine.off_snap.array.get((cid - 1) as usize)?.as_i64()?;
    let buflen = pristine.buf_bytes.len() as i64;
    let off = if raw >= buflen {
        (raw as u32 ^ pristine.magic_xor) as usize
    } else {
        raw as usize
    };
    pristine.buf_bytes.get(off).copied()
}

fn scan_id_table_missing(
    idt: &Rc<RefCell<LuaTable>>,
    missing: &HashSet<i64>,
) -> Vec<(usize, i64)> {
    let tb = idt.borrow();
    let mut out = Vec::new();
    for (i, v) in tb.array.iter().enumerate() {
        if let Some(cid) = v.as_i64() {
            if missing.contains(&cid) {
                out.push((i + 1, cid));
            }
        }
    }
    for (k, _, v) in &tb.entries {
        if let TableKeyVal::Int(i) = k {
            if *i >= 1 {
                if let Some(cid) = v.as_i64() {
                    if missing.contains(&cid) {
                        out.push((*i as usize, cid));
                    }
                }
            }
        }
    }
    out
}

/// Build P-cid (0x94 closure constant) -> T-cid (0xE6 descriptor table constant) pairs for the
/// requested missing P cids by scanning every captured proto's constant-column `idx -> chunk cid`
/// tables. VM `NewClosure` reads both columns at the same `pc + pc_off`, so the two cids share a
/// row index. Only missing cids are retained, keeping memory bounded.
fn build_p_to_t_cid_pairs_for(
    session: &Stage2Session,
    lifted_factories: &HashMap<String, LiftedVmFactory>,
    pristine: &PristineChunkSnapshot,
    missing_p_cids: &HashSet<i64>,
) -> HashMap<i64, i64> {
    let mut scan_cache: HashMap<u64, Vec<(usize, i64)>> = HashMap::new();
    let mut pairs: HashMap<i64, i64> = HashMap::new();
    for cap in &session.evaluator.captured_protos {
        let Some(fac) = lifted_factories.get(&cap.factory_key) else { continue; };
        let mut col_tables: [Option<Rc<RefCell<LuaTable>>>; 4] = [None, None, None, None];
        let mut any_candidate = false;
        for c in 0..4 {
            let Some(aidx) = fac.roles.const_col_arg_idx[c] else { continue; };
            let Some(Val::Table(tbl)) = cap.factory_args.get(aidx) else { continue; };
            let Some(idt) = pick_const_id_table(tbl) else { continue; };
            let id = idt.borrow().id;
            let entries = scan_cache
                .entry(id)
                .or_insert_with(|| scan_id_table_missing(&idt, missing_p_cids));
            if !entries.is_empty() {
                any_candidate = true;
            }
            col_tables[c] = Some(idt);
        }
        if !any_candidate {
            continue;
        }
        let mut cand_rows: HashSet<usize> = HashSet::new();
        for c in 0..4 {
            if let Some(idt) = &col_tables[c] {
                let id = idt.borrow().id;
                if let Some(entries) = scan_cache.get(&id) {
                    for &(idx, _) in entries {
                        cand_rows.insert(idx);
                    }
                }
            }
        }
        for idx in cand_rows {
            let mut ps: Vec<i64> = Vec::new();
            let mut ts: Vec<i64> = Vec::new();
            for c in 0..4 {
                let Some(idt) = &col_tables[c] else { continue; };
                let raw = idt.borrow().raw_get_int(idx as i64);
                let Some(cid) = raw.as_i64() else { continue; };
                match pristine_cid_byte(pristine, cid) {
                    Some(0x94) => {
                        if missing_p_cids.contains(&cid) && !ps.contains(&cid) {
                            ps.push(cid);
                        }
                    }
                    Some(0xE6) => {
                        if !ts.contains(&cid) {
                            ts.push(cid);
                        }
                    }
                    _ => {}
                }
            }
            if ps.len() == 1 && ts.len() == 1 {
                pairs.entry(ps[0]).or_insert(ts[0]);
            }
        }
    }
    pairs
}

const PROTO_HDR_PREFIX: usize = 16;

#[derive(Clone, Copy)]
enum StreamIdxMode {
    CidPlusK,
    CidMinusK,
    CidOnly,
}

struct StreamXorCal {
    xd: [u32; 256],
    k: u8,
    mode: StreamIdxMode,
    seen_b0: [u64; 4],
    distinct_b0: u16,
    min_b0: u8,
    min_v0: usize,
    max_v0: usize,
}

impl StreamXorCal {
    #[inline]
    fn idx(&self, cid: usize) -> usize {
        match self.mode {
            StreamIdxMode::CidPlusK => cid.wrapping_add(self.k as usize) & 255,
            StreamIdxMode::CidMinusK => cid.wrapping_sub(self.k as usize) & 255,
            StreamIdxMode::CidOnly => cid & 255,
        }
    }

    #[inline]
    fn contains_b0(&self, b: u8) -> bool {
        (self.seen_b0[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }
}

fn collect_brute_cache_tables(
    session: &Stage2Session,
    pristine: &PristineChunkSnapshot,
) -> Vec<Rc<RefCell<LuaTable>>> {
    let off_id = pristine.off_tbl.borrow().id;
    let outer_id = session.outer_table.borrow().id;
    let mut out: Vec<Rc<RefCell<LuaTable>>> = Vec::new();
    let mut seen_tbls: FxHashSet<u64> = FxHashSet::default();
    let mut seen_cls: FxHashSet<u64> = FxHashSet::default();
    let mut queue: VecDeque<(Val, u8)> = VecDeque::new();
    queue.push_back((Val::Table(pristine.chunk_tbl.clone()), 0));
    queue.push_back((pristine.div.clone(), 0));
    while let Some((val, depth)) = queue.pop_front() {
        if out.len() >= 256 {
            break;
        }
        match val {
            Val::Table(t) => {
                let tid = t.borrow().id;
                if !seen_tbls.insert(tid) {
                    continue;
                }
                if tid != off_id && tid != outer_id {
                    out.push(t.clone());
                }
                if depth < 3 {
                    let tb = t.borrow();
                    for v in tb.array.iter().take(64) {
                        if matches!(v, Val::Table(_) | Val::Closure(_)) {
                            queue.push_back((v.clone(), depth + 1));
                        }
                    }
                    for (_, _, v) in tb.entries.iter().take(128) {
                        if matches!(v, Val::Table(_) | Val::Closure(_)) {
                            queue.push_back((v.clone(), depth + 1));
                        }
                    }
                }
            }
            Val::Closure(c) => {
                if !seen_cls.insert(c.id) {
                    continue;
                }
                if depth < 3 {
                    for (_, cell) in &c.upvals {
                        let v = cell.borrow().clone();
                        if matches!(v, Val::Table(_) | Val::Closure(_)) {
                            queue.push_back((v, depth + 1));
                        }
                    }
                    if let Some(&pid) = session.evaluator.closure_to_proto.get(&c.id) {
                        if let Some(cap) = session.evaluator.captured_protos.get(pid) {
                            for v in &cap.factory_args {
                                if matches!(v, Val::Table(_) | Val::Closure(_)) {
                                    queue.push_back((v.clone(), depth + 1));
                                }
                            }
                            if let Some(ref ua) = cap.upval_args {
                                for v in ua {
                                    if matches!(v, Val::Table(_) | Val::Closure(_)) {
                                        queue.push_back((v.clone(), depth + 1));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn find_stream_xor_tables(
    session: &Stage2Session,
    pristine: &PristineChunkSnapshot,
) -> Vec<[u32; 256]> {
    let mut xd_cands: Vec<[u32; 256]> = Vec::new();
    let mut seen_tbls: FxHashSet<u64> = FxHashSet::default();
    let mut seen_cls: FxHashSet<u64> = FxHashSet::default();
    let mut queue: VecDeque<(Val, u8)> = VecDeque::new();
    queue.push_back((Val::Table(session.outer_table.clone()), 0));
    queue.push_back((Val::Table(pristine.chunk_tbl.clone()), 0));
    queue.push_back((pristine.div.clone(), 0));
    if let Val::Closure(ref c) = pristine.div {
        if let Some(&pid) = session.evaluator.closure_to_proto.get(&c.id) {
            if let Some(cap) = session.evaluator.captured_protos.get(pid) {
                for v in &cap.factory_args {
                    queue.push_back((v.clone(), 0));
                }
                if let Some(ref ua) = cap.upval_args {
                    for v in ua {
                        queue.push_back((v.clone(), 0));
                    }
                }
            }
        }
    }
    let mut visited_nodes = 0usize;
    while let Some((val, depth)) = queue.pop_front() {
        if visited_nodes >= 1024 {
            break;
        }
        match val {
            Val::Table(t) => {
                let tid = t.borrow().id;
                if !seen_tbls.insert(tid) {
                    continue;
                }
                visited_nodes += 1;
                let tb = t.borrow();
                let total = tb.array.len() + tb.entries.len();
                if (256..=300).contains(&total) {
                    let mut arr32 = [0u32; 256];
                    let mut max_val: u64 = 0;
                    let mut ok0 = true;
                    for i in 0..256usize {
                        match tb.raw_get_int(i as i64).as_i64() {
                            Some(n) if n >= 0 && n <= u32::MAX as i64 => {
                                let u = n as u32;
                                arr32[i] = u;
                                if u as u64 > max_val {
                                    max_val = u as u64;
                                }
                            }
                            _ => {
                                ok0 = false;
                                break;
                            }
                        }
                    }
                    if ok0 && max_val > 65_535 {
                        xd_cands.push(arr32);
                        continue;
                    }
                    // Also check 1-based 256-entry tables (1..=256).
                    let mut arr1 = [0u32; 256];
                    let mut max_val1: u64 = 0;
                    let mut ok1 = true;
                    for i in 0..256usize {
                        match tb.raw_get_int((i + 1) as i64).as_i64() {
                            Some(n) if n >= 0 && n <= u32::MAX as i64 => {
                                let u = n as u32;
                                arr1[i] = u;
                                if u as u64 > max_val1 {
                                    max_val1 = u as u64;
                                }
                            }
                            _ => {
                                ok1 = false;
                                break;
                            }
                        }
                    }
                    if ok1 && max_val1 > 65_535 {
                        xd_cands.push(arr1);
                        continue;
                    }
                }
                if depth < 5 {
                    for v in tb.array.iter().take(128) {
                        if matches!(v, Val::Table(_) | Val::Closure(_)) {
                            queue.push_back((v.clone(), depth + 1));
                        }
                    }
                    for (_, _, v) in tb.entries.iter().take(256) {
                        if matches!(v, Val::Table(_) | Val::Closure(_)) {
                            queue.push_back((v.clone(), depth + 1));
                        }
                    }
                }
            }
            Val::Closure(c) => {
                if !seen_cls.insert(c.id) {
                    continue;
                }
                visited_nodes += 1;
                if depth < 5 {
                    for (_, cell) in &c.upvals {
                        let v = cell.borrow().clone();
                        if matches!(v, Val::Table(_) | Val::Closure(_)) {
                            queue.push_back((v, depth + 1));
                        }
                    }
                    if let Some(&pid) = session.evaluator.closure_to_proto.get(&c.id) {
                        if let Some(cap) = session.evaluator.captured_protos.get(pid) {
                            for v in &cap.factory_args {
                                if matches!(v, Val::Table(_) | Val::Closure(_)) {
                                    queue.push_back((v.clone(), depth + 1));
                                }
                            }
                            if let Some(ref ua) = cap.upval_args {
                                for v in ua {
                                    if matches!(v, Val::Table(_) | Val::Closure(_)) {
                                        queue.push_back((v.clone(), depth + 1));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    xd_cands
}

struct ProtoHeaderProfile {
    sample_count: usize,
    max_sample_len: usize,
    pos_count: [usize; PROTO_HDR_PREFIX],
    seen: [[u64; 4]; PROTO_HDR_PREFIX],
    distinct: [u16; PROTO_HDR_PREFIX],
    min_byte: [u8; PROTO_HDR_PREFIX],
    max_byte: [u8; PROTO_HDR_PREFIX],
    varint0_bounded: bool,
    max_varint0: usize,
    varint1_bounded: bool,
    max_varint1: usize,
    stream_cal: Option<StreamXorCal>,
}

impl ProtoHeaderProfile {
    fn from_live_buf(
        session: &Stage2Session,
        pristine: &PristineChunkSnapshot,
        saved_live_buf: &[u8],
        saved_live_off: &TableSnapshot,
        raw_cids: &HashSet<usize>,
    ) -> Self {
        let mut prof = Self {
            sample_count: 0,
            max_sample_len: 0,
            pos_count: [0; PROTO_HDR_PREFIX],
            seen: [[0; 4]; PROTO_HDR_PREFIX],
            distinct: [0; PROTO_HDR_PREFIX],
            min_byte: [u8::MAX; PROTO_HDR_PREFIX],
            max_byte: [0; PROTO_HDR_PREFIX],
            varint0_bounded: true,
            max_varint0: 0,
            varint1_bounded: true,
            max_varint1: 0,
            stream_cal: None,
        };
        let buflen = pristine.buf_bytes.len() as i64;
        // Collect already-decrypted 0x94 prototype descriptors (both non-lazy entries already plain
        // in pristine.buf_bytes and lazy entries already decrypted in saved_live_buf).
        let mut samples: Vec<(usize, usize, u32)> = Vec::with_capacity(256);
        let mut record_sample = |cid: usize, len: usize, slice: &[u8]| {
            if slice.len() < 4 {
                return;
            }
            prof.sample_count += 1;
            prof.max_sample_len = prof.max_sample_len.max(len);
            if samples.len() < 512 {
                let w0 = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                samples.push((cid, len, w0));
            }
            let n = slice.len().min(PROTO_HDR_PREFIX);
            for (k, &b) in slice[..n].iter().enumerate() {
                prof.pos_count[k] += 1;
                let word = (b >> 6) as usize;
                let mask = 1u64 << (b & 63);
                if (prof.seen[k][word] & mask) == 0 {
                    prof.seen[k][word] |= mask;
                    prof.distinct[k] += 1;
                }
                if b < prof.min_byte[k] {
                    prof.min_byte[k] = b;
                }
                if b > prof.max_byte[k] {
                    prof.max_byte[k] = b;
                }
            }
            let bound = len.saturating_mul(4).max(4096);
            match decode_varint_78(slice, 0) {
                Some((v0, p1)) if v0 <= bound => {
                    prof.max_varint0 = prof.max_varint0.max(v0);
                    match decode_varint_78(slice, p1) {
                        Some((v1, _)) if v1 <= bound => {
                            prof.max_varint1 = prof.max_varint1.max(v1);
                        }
                        _ => prof.varint1_bounded = false,
                    }
                }
                _ => {
                    prof.varint0_bounded = false;
                    prof.varint1_bounded = false;
                }
            }
        };
        // 1. Non-lazy 0x94 descriptors already decrypted in pristine.buf_bytes.
        let mut nonlazy_added = 0usize;
        for (i, v) in pristine.off_snap.array.iter().enumerate() {
            if nonlazy_added >= 512 {
                break;
            }
            let Some(raw) = v.as_i64() else { continue; };
            if raw < 0 || raw >= buflen {
                continue;
            }
            let off = raw as usize;
            if pristine.buf_bytes.get(off) != Some(&0x94) {
                continue;
            }
            let Some((len, data_start)) = decode_varint_78(&pristine.buf_bytes, off + 1) else {
                continue;
            };
            let data_end = data_start.saturating_add(len);
            if len < 4 || data_end > pristine.buf_bytes.len() {
                continue;
            }
            record_sample(i + 1, len, &pristine.buf_bytes[data_start..data_end]);
            nonlazy_added += 1;
        }
        // 2. Lazy 0x94 descriptors already decrypted in saved_live_buf.
        for &cid in &pristine.cids {
            if raw_cids.contains(&cid) {
                continue;
            }
            let raw_off = pristine
                .off_snap
                .array
                .get(cid - 1)
                .and_then(|v| v.as_i64())
                .unwrap_or(-1);
            if raw_off < buflen {
                continue;
            }
            let dec_off = (raw_off as u32 ^ pristine.magic_xor) as usize;
            let live_off = saved_live_off
                .array
                .get(cid - 1)
                .and_then(|v| v.as_i64())
                .or_else(|| {
                    saved_live_off.entries.iter().find_map(|(k, _, v)| {
                        if matches!(k, TableKeyVal::Int(i) if *i == cid as i64) {
                            v.as_i64()
                        } else {
                            None
                        }
                    })
                });
            if live_off != Some(dec_off as i64) {
                continue;
            }
            let Some((len, data_start)) = decode_varint_78(&pristine.buf_bytes, dec_off + 1) else {
                continue;
            };
            let data_end = data_start.saturating_add(len);
            if len < 4 || data_end > saved_live_buf.len() || data_end > pristine.buf_bytes.len() {
                continue;
            }
            let s0 = saved_live_buf[data_start] ^ pristine.buf_bytes[data_start];
            if s0 == 0
                || (saved_live_buf[data_start + 1] ^ pristine.buf_bytes[data_start + 1]) != s0
                || (saved_live_buf[data_start + len / 2]
                    ^ pristine.buf_bytes[data_start + len / 2])
                    != s0
                || (saved_live_buf[data_end - 1] ^ pristine.buf_bytes[data_end - 1]) != s0
            {
                continue;
            }
            record_sample(cid, len, &saved_live_buf[data_start..data_end]);
        }
        if prof.sample_count == 0 {
            prof.varint0_bounded = false;
            prof.varint1_bounded = false;
            return prof;
        }
        // Auto-calibrate Luraph's cid-dependent stream XOR table (W.XD[(cid + k) & 255] ^ k*0x01010101)
        // against the collected decrypted 0x94 samples: on the true (xd, k), the first decoded
        // varint (instruction/section count + fixed bias) clusters tightly across every sample.
        if samples.len() >= 8 {
            let xd_cands = find_stream_xor_tables(session, pristine);
            let probe_n = samples.len().min(64);
            let max_allowed_span = prof.max_sample_len.saturating_mul(4).max(65_536);
            let mut best: Option<((u16, usize), StreamXorCal)> = None;
            let modes = [
                StreamIdxMode::CidPlusK,
                StreamIdxMode::CidMinusK,
                StreamIdxMode::CidOnly,
            ];
            for xd in xd_cands {
                for mode in modes {
                    for k in 0..=255u8 {
                        let k32 = (k as u32).wrapping_mul(0x0101_0101);
                        let mut min_v0 = usize::MAX;
                        let mut max_v0 = 0usize;
                        let mut ok = true;
                        for &(cid, _, w0) in &samples[..probe_n] {
                            let d0 = match mode {
                                StreamIdxMode::CidPlusK => cid.wrapping_add(k as usize) & 255,
                                StreamIdxMode::CidMinusK => cid.wrapping_sub(k as usize) & 255,
                                StreamIdxMode::CidOnly => cid & 255,
                            };
                            let x0 = (w0 ^ k32 ^ xd[d0]).to_le_bytes();
                            let Some((v0, _)) = decode_varint_78(&x0, 0) else {
                                ok = false;
                                break;
                            };
                            if v0 < min_v0 {
                                min_v0 = v0;
                            }
                            if v0 > max_v0 {
                                max_v0 = v0;
                            }
                            if max_v0.saturating_sub(min_v0) > max_allowed_span {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            continue;
                        }
                        let mut all_min = usize::MAX;
                        let mut all_max = 0usize;
                        let mut seen_b0 = [0u64; 4];
                        let mut distinct_b0: u16 = 0;
                        let mut min_b0: u8 = u8::MAX;
                        for &(cid, _, w0) in &samples {
                            let d0 = match mode {
                                StreamIdxMode::CidPlusK => cid.wrapping_add(k as usize) & 255,
                                StreamIdxMode::CidMinusK => cid.wrapping_sub(k as usize) & 255,
                                StreamIdxMode::CidOnly => cid & 255,
                            };
                            let x0 = (w0 ^ k32 ^ xd[d0]).to_le_bytes();
                            let Some((v0, _)) = decode_varint_78(&x0, 0) else {
                                ok = false;
                                break;
                            };
                            let b0 = x0[0];
                            let word = (b0 >> 6) as usize;
                            let mask = 1u64 << (b0 & 63);
                            if (seen_b0[word] & mask) == 0 {
                                seen_b0[word] |= mask;
                                distinct_b0 += 1;
                            }
                            if b0 < min_b0 {
                                min_b0 = b0;
                            }
                            if v0 < all_min {
                                all_min = v0;
                            }
                            if v0 > all_max {
                                all_max = v0;
                            }
                        }
                        if !ok {
                            continue;
                        }
                        let span = all_max.saturating_sub(all_min);
                        let key = (distinct_b0, span);
                        if span <= max_allowed_span
                            && best.as_ref().map_or(true, |(bk, _)| key < *bk)
                        {
                            best = Some((
                                key,
                                StreamXorCal {
                                    xd,
                                    k,
                                    mode,
                                    seen_b0,
                                    distinct_b0,
                                    min_b0,
                                    min_v0: all_min,
                                    max_v0: all_max,
                                },
                            ));
                        }
                    }
                }
            }
            if let Some((_, cal)) = best {
                prof.stream_cal = Some(cal);
            }
        }
        prof
    }

    #[inline]
    fn contains(&self, k: usize, b: u8) -> bool {
        (self.seen[k][(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    /// Classify a candidate XOR seed against the calibrated header profile.
    /// Returns `None` if the decoded prefix is structurally invalid, or `Some((tier, misses))`
    /// where `tier == 0` is an exact tight-domain match and `tier == 1` is a structurally valid
    /// fallback sorted by ascending `misses`.
    fn score_seed(
        &self,
        cid: usize,
        orig_prefix: &[u8],
        full_len: usize,
        seed: u8,
    ) -> Option<(u8, u8)> {
        if let Some(ref cal) = self.stream_cal {
            if orig_prefix.len() >= 4 {
                let w0 = u32::from_le_bytes([
                    orig_prefix[0],
                    orig_prefix[1],
                    orig_prefix[2],
                    orig_prefix[3],
                ]);
                let s32 = (seed as u32).wrapping_mul(0x0101_0101);
                let k32 = (cal.k as u32).wrapping_mul(0x0101_0101);
                let d0 = cal.idx(cid);
                let x0 = (w0 ^ s32 ^ k32 ^ cal.xd[d0]).to_le_bytes();
                let (v0, _) = decode_varint_78(&x0, 0)?;
                let lo = cal.min_v0.saturating_sub(256);
                let span_hi = cal
                    .max_v0
                    .saturating_sub(cal.min_v0)
                    .saturating_mul(4)
                    .max(full_len.saturating_mul(4))
                    .max(4096);
                let hi = cal.min_v0.saturating_add(span_hi);
                if v0 < lo || v0 > hi {
                    return None;
                }
                let tight_lo = cal.min_v0.saturating_sub(16);
                let tight_hi = cal
                    .max_v0
                    .saturating_add(full_len.saturating_mul(2).max(256));
                let exact_b0 = cal.contains_b0(x0[0]);
                let (tier, misses) = if exact_b0 && v0 >= tight_lo && v0 <= tight_hi {
                    (0, 0)
                } else if v0 >= tight_lo && v0 <= tight_hi {
                    (1, x0[0].abs_diff(cal.min_b0))
                } else {
                    (2, x0[0].abs_diff(cal.min_b0))
                };
                return Some((tier, misses));
            }
        }
        if self.sample_count < 8 {
            return Some((0, 0));
        }
        let n = orig_prefix.len().min(PROTO_HDR_PREFIX);
        let mut hdr = [0u8; PROTO_HDR_PREFIX];
        for i in 0..n {
            hdr[i] = orig_prefix[i] ^ seed;
        }
        if self.varint0_bounded {
            let max_v0 = self
                .max_varint0
                .saturating_mul(8)
                .max(full_len.saturating_mul(8))
                .max(65_536);
            let (v0, p1) = decode_varint_78(&hdr[..n], 0)?;
            if v0 > max_v0 {
                return None;
            }
            if self.varint1_bounded && p1 < n {
                let max_v1 = self
                    .max_varint1
                    .saturating_mul(8)
                    .max(full_len.saturating_mul(8))
                    .max(65_536);
                let (v1, _) = decode_varint_78(&hdr[..n], p1)?;
                if v1 > max_v1 {
                    return None;
                }
            }
        }
        let mut narrow_total: u8 = 0;
        let mut narrow_miss: u8 = 0;
        let mut tight_miss = false;
        if self.sample_count >= 16 {
            let larger_than_seen = full_len > self.max_sample_len;
            let inv_tol: u8 = if larger_than_seen { 15 } else { 3 };
            for k in 0..n {
                let cnt = self.pos_count[k];
                if cnt < 16 {
                    continue;
                }
                let b = hdr[k];
                let dist = self.distinct[k];
                if dist == 1 {
                    let c = self.min_byte[k];
                    if b != c && b.wrapping_sub(c) > inv_tol && (b ^ c) > inv_tol {
                        return None;
                    }
                } else if cnt >= 32
                    && dist <= 8
                    && self.max_byte[k] < 128
                    && b >= 128
                    && full_len <= self.max_sample_len.saturating_mul(2)
                {
                    return None;
                }
                if cnt >= 32 && dist <= 32 {
                    narrow_total += 1;
                    if !self.contains(k, b) {
                        narrow_miss += 1;
                    }
                }
                if dist <= 64 && !self.contains(k, b) {
                    tight_miss = true;
                }
            }
            if narrow_total >= 4 && (narrow_miss as u16) * 2 > narrow_total as u16 {
                return None;
            }
        }
        let tier = if !tight_miss && narrow_miss == 0 { 0 } else { 1 };
        Some((tier, narrow_miss))
    }
}

/// Try to brute-force the 8-bit lazy XOR seed for every descriptor cid that is still raw in the
/// current offset table, then invoke the chunk decoder to instantiate its prototype closure.
/// Returns the newly captured proto ids and writes descriptor slot tables into `upval_args`.
pub fn brute_instantiate_raw_descriptors<'a>(
    session: &mut Stage2Session,
    lifted_factories: &HashMap<String, LiftedVmFactory>,
    pristine: &PristineChunkSnapshot,
    mut vm: Option<&mut BootstrapVm<'a>>,
) -> Vec<ProtoId> {
    let mut out = Vec::new();
    let buflen = pristine.buf_bytes.len() as i64;
    // Cids whose offset-table entry still holds raw (encrypted) offset.
    let mut raw_cids: HashSet<usize> = HashSet::new();
    let mut raw_list: Vec<usize> = Vec::new();
    {
        let ob = pristine.off_tbl.borrow();
        for &cid in &pristine.cids {
            if let Some(raw) = ob.raw_get_int(cid as i64).as_i64() {
                if raw >= buflen {
                    if raw_cids.insert(cid) {
                        raw_list.push(cid);
                    }
                }
            }
        }
    }
    if raw_list.is_empty() {
        return out;
    }
    let dbg = std::env::var("LURAPH_DBG_MISSING").is_ok();
    let missing_p_cids: HashSet<i64> = raw_cids.iter().map(|&c| c as i64).collect();
    let p_to_t = build_p_to_t_cid_pairs_for(session, lifted_factories, pristine, &missing_p_cids);
    if dbg {
        eprintln!("[DBG BRUTE] p_to_t_pairs={}", p_to_t.len());
    }
    // Run seed attempts against the pristine chunk buffer/offset table (wrong seeds occasionally
    // trigger huge transient allocations when the buffer is already partially SMC-mutated).
    let saved_live_buf = pristine.buf_rc.borrow().clone();
    let saved_live_off = pristine.off_tbl.borrow().snapshot();
    let hdr_profile = ProtoHeaderProfile::from_live_buf(
        session,
        pristine,
        &saved_live_buf,
        &saved_live_off,
        &raw_cids,
    );
    let cache_tbls = collect_brute_cache_tables(session, pristine);
    pristine.off_tbl.borrow_mut().restore(&pristine.off_snap);
    pristine.buf_rc.borrow_mut().copy_from_slice(&pristine.buf_bytes);
    let mut successes: Vec<(usize, usize, usize, usize, Vec<u8>)> = Vec::new();
    let saved_ev_max = session.evaluator.max_steps;
    let saved_vm_max = vm.as_ref().map(|v| v.max_vm_steps);
    let saved_guard_buf = vm.as_ref().and_then(|v| v.brute_guard_buf_id);
    if let Some(v) = vm.as_mut() {
        v.brute_guard_buf_id = Some(pristine.buf_id);
    }
    let brute_ev_start = session.evaluator.steps;
    let brute_vm_start = vm.as_ref().map(|v| v.vm_steps).unwrap_or(0);
    let brute_t0 = Instant::now();
    let brute_max_ev_steps: u64 = std::env::var("LURAPH_BRUTE_MAX_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40_000_000);
    let brute_max_vm_steps: u64 = std::env::var("LURAPH_BRUTE_MAX_VM_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8_000_000);
    let brute_max_wall = Duration::from_secs(
        std::env::var("LURAPH_BRUTE_MAX_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(15),
    );
    let mut total_seeds_rejected: usize = 0;
    let mut total_seeds_tried: usize = 0;
    let mut total_seeds_timed_out: usize = 0;
    let mut budget_hit = false;
    let seed_hints: HashMap<i64, u32> = std::env::var("LURAPH_SEED_FILE")
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .map(|raw| {
            let txt = if raw.len() >= 2 && raw[0] == 0xFF && raw[1] == 0xFE {
                let mut s = String::new();
                for pair in raw[2..].chunks_exact(2) {
                    let u = u16::from_le_bytes([pair[0], pair[1]]);
                    if let Some(ch) = char::from_u32(u as u32) {
                        s.push(ch);
                    }
                }
                s
            } else {
                String::from_utf8_lossy(&raw).into_owned()
            };
            let mut m = HashMap::new();
            for line in txt.lines() {
                let mut cid = None;
                let mut seed = None;
                for tok in line.split_whitespace() {
                    if let Some(v) = tok.strip_prefix("cid=") {
                        cid = v.parse::<i64>().ok();
                    } else if let Some(v) = tok.strip_prefix("seed=") {
                        seed = v.parse::<u32>().ok();
                    }
                }
                if let (Some(c), Some(s)) = (cid, seed) {
                    m.insert(c, s);
                }
            }
            m
        })
        .unwrap_or_default();
    let total_cids = raw_list.len().max(1);
    for (cid_idx, &cid) in raw_list.iter().enumerate() {
        let ev_used = session.evaluator.steps.saturating_sub(brute_ev_start);
        let vm_used = vm
            .as_ref()
            .map(|v| v.vm_steps.saturating_sub(brute_vm_start))
            .unwrap_or(0);
        if ev_used >= brute_max_ev_steps
            || vm_used >= brute_max_vm_steps
            || brute_t0.elapsed() >= brute_max_wall
        {
            budget_hit = true;
            break;
        }
        if crate::progress::is_enabled() {
            let pct = 80u8.saturating_add(((2 * (cid_idx + 1)) / total_cids).min(2) as u8);
            crate::progress::emit_stage(
                pct,
                &format!(
                    "Stage 4: Brute-forcing descriptor {}/{} (cid {}, {} recovered)",
                    cid_idx + 1,
                    total_cids,
                    cid,
                    out.len()
                ),
            );
        }
        let raw_off = pristine
            .off_snap
            .array
            .get(cid - 1)
            .and_then(|v| v.as_i64())
            .unwrap_or(-1);
        if raw_off < buflen {
            continue;
        }
        let dec_off = (raw_off as u32 ^ pristine.magic_xor) as usize;
        let Some((len, data_start)) = decode_varint_78(&pristine.buf_bytes, dec_off + 1) else {
            continue;
        };
        let data_end = data_start.saturating_add(len);
        if len == 0 || data_end > pristine.buf_bytes.len() {
            continue;
        }
        let orig_slice = pristine.buf_bytes[data_start..data_end].to_vec();
        let end_u32 = data_end - (len % 4);
        let nil_cache_tbls: Vec<Rc<RefCell<LuaTable>>> = cache_tbls
            .iter()
            .filter(|t| matches!(t.borrow().raw_get_int(cid as i64), Val::Nil))
            .cloned()
            .collect();
        let mut ok = false;
        let seeds: Vec<(u8, u32)> = match seed_hints.get(&(cid as i64)) {
            Some(&s) if (1..=255).contains(&s) => vec![(0, s)],
            _ => {
                let prefix = &orig_slice[..len.min(PROTO_HDR_PREFIX)];
                let mut scored: Vec<(u8, u8, u32)> = Vec::with_capacity(16);
                for s in 1..=255u32 {
                    if let Some((tier, misses)) =
                        hdr_profile.score_seed(cid, prefix, len, s as u8)
                    {
                        scored.push((tier, misses, s));
                    } else {
                        total_seeds_rejected += 1;
                    }
                }
                scored.sort_unstable();
                scored.into_iter().map(|(t, _, s)| (t, s)).collect()
            }
        };
        let mut cid_timeouts: usize = 0;
        for (tier, seed) in seeds {
            if tier > 0 && cid_timeouts >= 4 {
                break;
            }
            let seed_ev_budget: u64 = if tier == 0 {
                (250_000u64)
                    .saturating_add((len as u64).saturating_mul(256))
                    .min(2_000_000)
            } else {
                (250_000u64)
                    .saturating_add((len as u64).saturating_mul(128))
                    .min(1_000_000)
            };
            let seed_vm_budget: u64 = if tier == 0 {
                (50_000u64)
                    .saturating_add((len as u64).saturating_mul(64))
                    .min(500_000)
            } else {
                (50_000u64)
                    .saturating_add((len as u64).saturating_mul(32))
                    .min(200_000)
            };
            let ev_used = session.evaluator.steps.saturating_sub(brute_ev_start);
            let vm_used = vm
                .as_ref()
                .map(|v| v.vm_steps.saturating_sub(brute_vm_start))
                .unwrap_or(0);
            if ev_used >= brute_max_ev_steps
                || vm_used >= brute_max_vm_steps
                || brute_t0.elapsed() >= brute_max_wall
            {
                budget_hit = true;
                break;
            }
            total_seeds_tried += 1;
            {
                let mut bb = pristine.buf_rc.borrow_mut();
                let e32 = seed.wrapping_mul(16_843_009);
                let s8 = (seed & 0xFF) as u8;
                let mut pos = data_start;
                while pos < end_u32 {
                    let q = pos - data_start;
                    let w = u32::from_le_bytes([
                        orig_slice[q],
                        orig_slice[q + 1],
                        orig_slice[q + 2],
                        orig_slice[q + 3],
                    ]);
                    let d = (w ^ e32).to_le_bytes();
                    bb[pos..pos + 4].copy_from_slice(&d);
                    pos += 4;
                }
                for p in end_u32..data_end {
                    bb[p] = orig_slice[p - data_start] ^ s8;
                }
            }
            pristine
                .off_tbl
                .borrow_mut()
                .raw_set_int(cid as i64, Val::Num(dec_off as f64));
            let rem_ev = brute_max_ev_steps.saturating_sub(ev_used);
            let rem_vm = brute_max_vm_steps.saturating_sub(vm_used);
            session.evaluator.max_steps = session
                .evaluator
                .steps
                .saturating_add(seed_ev_budget.min(rem_ev).max(1));
            if let Some(v) = vm.as_mut() {
                v.max_vm_steps = v
                    .vm_steps
                    .saturating_add(seed_vm_budget.min(rem_vm).max(1));
            }
            let idmap_id = session.evaluator.next_id();
            let mut idmap = LuaTable::new(idmap_id);
            idmap.raw_set_int(1, Val::Num(cid as f64));
            let idmap_rc = Rc::new(RefCell::new(idmap));
            let fake_id = session.evaluator.next_id();
            let mut fake = LuaTable::new(fake_id);
            fake.raw_set_int(-1, Val::Table(idmap_rc));
            let cache_rc = Rc::new(RefCell::new(LuaTable::new(session.evaluator.next_id())));
            fake.raw_set_int(-2, Val::Table(cache_rc.clone()));
            let fake_rc = Rc::new(RefCell::new(fake));
            let cap0 = session.evaluator.captured_protos.len();
            let call_res = match vm.as_mut() {
                Some(v) => session.evaluator.call_val_hosted(
                    pristine.div.clone(),
                    vec![Val::Table(fake_rc), Val::Num(1.0)],
                    Some(&mut **v),
                ),
                None => session.evaluator.call_val_hosted(
                    pristine.div.clone(),
                    vec![Val::Table(fake_rc), Val::Num(1.0)],
                    None,
                ),
            };
            if matches!(call_res, Err(crate::deser::EvalError::StepLimitExceeded)) {
                total_seeds_timed_out += 1;
                cid_timeouts += 1;
            }
            let got_closure = matches!(call_res, Ok(ref vals) if matches!(vals.first(), Some(Val::Closure(_))));
            if !got_closure {
                if session.evaluator.captured_protos.len() > cap0 {
                    session.evaluator.captured_protos.truncate(cap0);
                }
                // Roll back any cid cache slot poisoned by a wrong seed that decoded a non-closure.
                for tbl in &nil_cache_tbls {
                    let poisoned = !matches!(tbl.borrow().raw_get_int(cid as i64), Val::Nil);
                    if poisoned {
                        tbl.borrow_mut().raw_set_int(cid as i64, Val::Nil);
                    }
                }
            }
            if got_closure && session.evaluator.captured_protos.len() > cap0 {
                // Pair with the 0xE6 descriptor table via the parent proto's shared const-column
                // row, then decode that table to recover the L2 slot template.
                let mut l2 = vec![Val::Nil, Val::Nil, Val::Nil, Val::Nil];
                let mut paired_t: Option<i64> = None;
                if let Some(&tcid) = p_to_t.get(&(cid as i64)) {
                    let traw = pristine
                        .off_snap
                        .array
                        .get((tcid - 1) as usize)
                        .and_then(|v| v.as_i64())
                        .unwrap_or(-1);
                    if traw >= 0 && traw < buflen {
                        let _ = pristine
                            .off_tbl
                            .borrow_mut()
                            .raw_set(Val::Num(tcid as f64), Val::Num(traw as f64));
                        session.evaluator.max_steps =
                            session.evaluator.steps.saturating_add(500_000);
                        if let Some(v) = vm.as_mut() {
                            v.max_vm_steps = v.vm_steps.saturating_add(100_000);
                        }
                        let t_idmap_rc = Rc::new(RefCell::new({
                            let mut m = LuaTable::new(session.evaluator.next_id());
                            let _ = m.raw_set(Val::Num(1.0), Val::Num(tcid as f64));
                            m
                        }));
                        let t_fake_rc = Rc::new(RefCell::new({
                            let mut f = LuaTable::new(session.evaluator.next_id());
                            let _ = f.raw_set(Val::Num(-1.0), Val::Table(t_idmap_rc));
                            let cache = Rc::new(RefCell::new(LuaTable::new(session.evaluator.next_id())));
                            let _ = f.raw_set(Val::Num(-2.0), Val::Table(cache));
                            f
                        }));
                        let t_res = match vm.as_mut() {
                            Some(v) => session.evaluator.call_val_hosted(
                                pristine.div.clone(),
                                vec![Val::Table(t_fake_rc), Val::Num(1.0)],
                                Some(&mut **v),
                            ),
                            None => session.evaluator.call_val_hosted(
                                pristine.div.clone(),
                                vec![Val::Table(t_fake_rc), Val::Num(1.0)],
                                None,
                            ),
                        };
                        if let Ok(vals) = t_res {
                            if let Some(Val::Table(tbl)) = vals.first() {
                                let tb = tbl.borrow();
                                for i in 0..4 {
                                    l2[i] = tb.raw_get_int((i + 1) as i64);
                                }
                                paired_t = Some(tcid);
                            }
                        }
                    }
                }
                // Pair any newly captured proto from this decode with the descriptor's L2 slots.
                let new_pid = {
                    let closure_id = match &call_res {
                        Ok(vals) => match vals.first() {
                            Some(Val::Closure(c)) => Some(c.id),
                            _ => None,
                        },
                        _ => None,
                    };
                    closure_id.and_then(|id| {
                        session
                            .evaluator
                            .captured_protos
                            .iter()
                            .rposition(|c| c.curried_closure_id == id)
                    })
                }
                .or_else(|| Some(session.evaluator.captured_protos.len() - 1));
                if let Some(pid) = new_pid {
                    if let Some(cap) = session.evaluator.captured_protos.get_mut(pid) {
                        if cap.upval_args.is_none() {
                            cap.upval_args = Some(l2.clone());
                        }
                    }
                    out.push(pid);
                }
                {
                    let bb = pristine.buf_rc.borrow();
                    successes.push((
                        cid,
                        dec_off,
                        data_start,
                        data_end,
                        bb[data_start..data_end].to_vec(),
                    ));
                }
                if dbg {
                    eprintln!(
                        "[DBG BRUTE] cid={} seed={} pid={:?} tcid={:?} l2={:?}",
                        cid,
                        seed,
                        new_pid,
                        paired_t,
                        l2.iter().map(|v| format!("{:?}", v)).collect::<Vec<_>>()
                    );
                }
                ok = true;
                break;
            }
        }
        if !ok {
            // Restore ciphertext slice and raw offset so other descriptor tests remain valid.
            let mut bb = pristine.buf_rc.borrow_mut();
            bb[data_start..data_end].copy_from_slice(&orig_slice);
            let _ = pristine
                .off_tbl
                .borrow_mut()
                .raw_set(Val::Num(cid as f64), Val::Num(raw_off as f64));
        }
        if budget_hit {
            break;
        }
    }
    pristine.off_tbl.borrow_mut().restore_owned(saved_live_off);
    *pristine.buf_rc.borrow_mut() = saved_live_buf;
    for (cid, dec_off, ds, de, slice) in successes {
        let _ = pristine
            .off_tbl
            .borrow_mut()
            .raw_set(Val::Num(cid as f64), Val::Num(dec_off as f64));
        let mut bb = pristine.buf_rc.borrow_mut();
        if de <= bb.len() && slice.len() == de.saturating_sub(ds) {
            bb[ds..de].copy_from_slice(&slice);
        }
    }
    session.evaluator.max_steps = saved_ev_max;
    if let Some(v) = vm.as_mut() {
        if let Some(m) = saved_vm_max {
            v.max_vm_steps = m;
        }
        v.brute_guard_buf_id = saved_guard_buf;
    }
    if dbg {
        let ev_used = session.evaluator.steps.saturating_sub(brute_ev_start);
        let vm_used = vm
            .as_ref()
            .map(|v| v.vm_steps.saturating_sub(brute_vm_start))
            .unwrap_or(0);
        let cal_info = match &hdr_profile.stream_cal {
            Some(c) => format!(
                "k={} b0_dist={} v0=[{}..{}]",
                c.k, c.distinct_b0, c.min_v0, c.max_v0
            ),
            None => "none".to_string(),
        };
        eprintln!(
            "[DBG BRUTE SUMMARY] cids={} recovered={} hdr_samples={} stream_cal=({}) rejected={} tried={} timeouts={} ev_steps={} vm_steps={} elapsed_ms={:.1} budget_hit={}",
            raw_list.len(),
            out.len(),
            hdr_profile.sample_count,
            cal_info,
            total_seeds_rejected,
            total_seeds_tried,
            total_seeds_timed_out,
            ev_used,
            vm_used,
            brute_t0.elapsed().as_secs_f64() * 1000.0,
            budget_hit,
        );
    }
    out
}

/// Count still-encoded `0x94` prototype descriptor entries in the user chunk's lazy offset table.
pub fn count_remaining_proto_descriptors(
    session: &Stage2Session,
    lifted_factories: &HashMap<String, LiftedVmFactory>,
    root_pid: ProtoId,
) -> usize {
    remaining_proto_descriptor_cids(session, lifted_factories, root_pid).len()
}

#[derive(Debug, Clone)]
enum RawEdgeTerm {
    Fallthrough(u32, usize),
    Jump(u32, usize),
    CondJump {
        cond: IrCond,
        then_target: (u32, usize),
        else_target: (u32, usize),
    },
    ForNumStep {
        var_reg: u32,
        body_target: (u32, usize),
        exit_target: (u32, usize),
    },
    ForGenStep {
        base_reg: u32,
        var_regs: Vec<u32>,
        body_target: (u32, usize),
        exit_target: (u32, usize),
    },
    Return(ReturnVals),
    TailCall {
        func: IrVal,
        args: CallArgs,
    },
    IndirectJump {
        reg: u32,
        targets: Vec<(i64, u32, usize)>,
    },
    Unreachable,
}

#[derive(Debug, Clone)]
struct DecodedSite {
    ops: Vec<IrOp>,
    term: RawEdgeTerm,
    is_unlifted: bool,
    is_nop: bool,
}

/// Build the full `IrModule` starting from `session.root_proto_id` (and every reachable child
/// VM prototype discovered via `NewClosure` or constant tables).
pub fn build_module_cfg(
    session: &mut Stage2Session,
    lifted_factories: &HashMap<String, LiftedVmFactory>,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    build_module_cfg_with_vm(session, lifted_factories, None, false)
}

/// Build the full `IrModule` on fallback using runtime-resolved `JumpReg` and dynamic-unpack hints recorded during Stage-2.5.
pub fn build_module_cfg_with_hints<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    fallback_hints: Option<&FallbackHints>,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    build_module_cfg_inner(session, lifted_factories, None, false, fallback_hints, None, false)
}

/// Build the full `IrModule`, optionally anchored at a Stage-2.5 unpacked Chunk #2 user entry
/// and routing lazy constant decoding through the live `BootstrapVm`.
pub fn build_module_cfg_with_vm<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    unpacked: Option<(&mut BootstrapVm<'a>, &UnpackReport)>,
    keep_bootstrap: bool,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    build_module_cfg_inner(session, lifted_factories, unpacked, keep_bootstrap, None, None, false)
}

/// Like `build_module_cfg_with_vm`, but with runtime key/jump-reg hints supplied to static SMC.
pub fn build_module_cfg_with_vm_and_hints<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    unpacked: Option<(&mut BootstrapVm<'a>, &UnpackReport)>,
    keep_bootstrap: bool,
    fallback_hints: Option<&FallbackHints>,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    build_module_cfg_inner(
        session,
        lifted_factories,
        unpacked,
        keep_bootstrap,
        fallback_hints,
        None,
        false,
    )
}

/// Lift only the root user proto (no child queueing) with runtime key hints. Used to re-decode
/// the main module after a dynamic probe observed keys for previously-stalled SMC blocks.
pub fn build_root_only_cfg_with_vm_hints<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    unpacked: Option<(&mut BootstrapVm<'a>, &UnpackReport)>,
    fallback_hints: Option<&FallbackHints>,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    build_module_cfg_inner(
        session,
        lifted_factories,
        unpacked,
        false,
        fallback_hints,
        None,
        true,
    )
}

/// Build an extra module-only pass over specific newly-captured prototypes (e.g. prototypes
/// instantiated by the dynamic user-chunk probe), without re-lifting the already-built main
/// module. Discovered child prototypes are still followed recursively.
pub fn build_extra_module_cfg<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    unpacked: Option<(&mut BootstrapVm<'a>, &UnpackReport)>,
    extra_pids: &[ProtoId],
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    build_extra_module_cfg_with_hints(session, lifted_factories, unpacked, extra_pids, None)
}

/// Extra incremental lift over specific new prototypes, with runtime key hints.
pub fn build_extra_module_cfg_with_hints<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    unpacked: Option<(&mut BootstrapVm<'a>, &UnpackReport)>,
    extra_pids: &[ProtoId],
    fallback_hints: Option<&FallbackHints>,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    build_module_cfg_inner(
        session,
        lifted_factories,
        unpacked,
        false,
        fallback_hints,
        Some(extra_pids),
        false,
    )
}

fn build_module_cfg_inner<'a>(
    session: &mut Stage2Session,
    lifted_factories: &'a HashMap<String, LiftedVmFactory>,
    unpacked: Option<(&mut BootstrapVm<'a>, &UnpackReport)>,
    keep_bootstrap: bool,
    fallback_hints: Option<&FallbackHints>,
    extra_pids: Option<&[ProtoId]>,
    root_only: bool,
) -> (IrModule, Vec<ProtoId>, CfgBuildStats) {
    let outer_consts = snapshot_outer_consts(session);
    let mut stats = CfgBuildStats::default();
    let mut worklist: VecDeque<ProtoId> = VecDeque::new();
    let mut queued: HashSet<ProtoId> = HashSet::new();
    let mut proto_l2_args: HashMap<ProtoId, Vec<Val>> = HashMap::new();
    let mut init_keys_override: HashMap<ProtoId, [Option<u32>; 3]> = HashMap::new();
    let mut decrypted_consts: FxHashSet<(u64, i64)> = FxHashSet::default();
    // Map `(tbl_id, idx) -> is_timeout`: non-timeout errors may retry after SMC/relift,
    // while timeouts (`true`) are preserved across relift passes so huge/looping slots never stall twice.
    let mut failed_consts: FxHashMap<(u64, usize), bool> = FxHashMap::default();
    // Memoize M:cO(chunk, const_id, tag) across all PCs & protos sharing the same chunk;
    // `None` records a StepLimitExceeded timeout so sibling PCs sharing the same `const_id` skip it too.
    let mut const_pool_cache = ConstPoolCache::new();

    let mut root_seed_upvals: HashMap<ProtoId, HashMap<u32, UpvalKnown>> = HashMap::new();
    let mut root_seed_cells: HashMap<(ProtoId, u32), (u64, i64)> = HashMap::new();
    let mut root_seed_params: HashMap<ProtoId, HashMap<usize, i64>> = HashMap::new();
    let (mut vm_opt, bootstrap_ids, root_pid) = match unpacked {
        Some((vm, rep)) => {
            stats.unpacked_chunk2 = true;
            stats.unpack_vm_steps = rep.vm_steps;
            let rpid = rep.user_root_proto_id;
            for (pid, args) in vm.all_inst_l2_args(&session.evaluator) {
                proto_l2_args.insert(pid, args);
            }
            let root_l2_args =
                vm.extract_closure_l2_args(&session.evaluator, &rep.user_root_closure, rpid);
            if let Some(ref args) = root_l2_args {
                proto_l2_args.insert(rpid, args.clone());
            }
            let rkeys =
                vm.resolve_closure_init_keys(&session.evaluator, &rep.user_root_closure, rpid);
            if rkeys[0].is_some() || rkeys[1].is_some() {
                init_keys_override.insert(rpid, rkeys);
            }
            // Seed VM-frame upvalue constants from runtime closure Level-2 upvals tables
            // (cells -> storage[index]). Static state tracking normally learns upvalue values
            // from parent `NewClosure` captures, but the root proto has no in-module parent and
            // dynamically probed closures carry their own L2 upvals table; without these seeds
            // runtime key updates like `key0 = key0 | upval[2]` invalidate the key.
            for cap in &session.evaluator.captured_protos {
                let l2_opt: Option<&[Val]> = if cap.id == rpid {
                    root_l2_args
                        .as_deref()
                        .or_else(|| proto_l2_args.get(&cap.id).map(|v| v.as_slice()))
                        .or(cap.upval_args.as_deref())
                } else {
                    proto_l2_args
                        .get(&cap.id)
                        .map(|v| v.as_slice())
                        .or(cap.upval_args.as_deref())
                };
                static DBG_UV_PID: OnceLock<Option<usize>> = OnceLock::new();
                let dbg_uv = *DBG_UV_PID.get_or_init(|| {
                    std::env::var("LURAPH_DBG_UV").ok().and_then(|s| s.parse().ok())
                });
                if dbg_uv == Some(cap.id) {
                    eprintln!(
                        "[DBG UV] cap={} in_proto_l2={} cap_uv_args={} l2_len={}",
                        cap.id,
                        proto_l2_args.contains_key(&cap.id),
                        cap.upval_args.is_some(),
                        l2_opt.map(|s| s.len()).unwrap_or(0)
                    );
                }
                let Some(l2) = l2_opt else { continue; };
                let Some(fac) = lifted_factories.get(&cap.factory_key) else { continue; };
                let (upmap, cellmap) = extract_cap_upval_consts(cap, l2, fac);
                if dbg_uv == Some(cap.id) {
                    eprintln!(
                        "[DBG UV] cap={} uidx={:?} upmap={:?} cells={}",
                        cap.id,
                        fac.roles.upvals_l2_arg_idx,
                        upmap,
                        cellmap.len()
                    );
                }
                if !upmap.is_empty() {
                    root_seed_upvals.insert(cap.id, upmap);
                }
                for (s1, ck) in cellmap {
                    root_seed_cells.insert((cap.id, s1), ck);
                }
            }
            // Seed fixed entry parameter constants from the actual runtime call arguments,
            // so key-mixing prologues like `key0 = key0 - (arg3 ^ upval1)` stay statically known.
            let mut pmap: HashMap<usize, i64> = HashMap::new();
            for (i, v) in rep.user_root_args.iter().enumerate() {
                if let Some(n) = v.as_i64() {
                    pmap.insert(i, n);
                }
            }
            if !pmap.is_empty() {
                root_seed_params.insert(rpid, pmap);
            }
            let mut bset = rep.bootstrap_proto_ids.clone();
            if let Some(c1_root) = session.root_proto_id {
                if c1_root != rpid {
                    bset.insert(c1_root);
                }
            }
            (Some(vm), bset, rpid)
        }
        None => (None, HashSet::new(), session.root_proto_id.unwrap_or(0)),
    };
    if let Some(ref vm) = vm_opt {
        decrypted_consts.extend(vm.decrypted_consts.iter().copied());
    }

    if let Some(extra) = extra_pids {
        for &pid in extra {
            if (pid as usize) < session.evaluator.captured_protos.len() && queued.insert(pid) {
                worklist.push_back(pid);
            }
        }
    } else if root_only {
        if root_pid < session.evaluator.captured_protos.len() {
            worklist.push_back(root_pid);
            queued.insert(root_pid);
        }
    } else {
        if root_pid < session.evaluator.captured_protos.len() {
            worklist.push_back(root_pid);
            queued.insert(root_pid);
        }
        // Queue every non-bootstrap VM capture already present in the session (e.g. closures
        // instantiated by the dynamic user-chunk probe) even when no decoded NewClosure site
        // references them yet. Dynamically-created captures carry Level-2 args/keys and can be lifted
        // immediately; their bodies may reveal further nested prototypes.
        for cap in &session.evaluator.captured_protos {
            if cap.kind != RawProtoKind::Vm || cap.id == root_pid || bootstrap_ids.contains(&cap.id) {
                continue;
            }
            if queued.insert(cap.id) {
                worklist.push_back(cap.id);
            }
        }
        if keep_bootstrap {
            if let Some(c1_root) = session.root_proto_id {
                if c1_root < session.evaluator.captured_protos.len() && queued.insert(c1_root) {
                    worklist.push_back(c1_root);
                }
            }
        }
        static DBG_LIFT_PID: OnceLock<Option<usize>> = OnceLock::new();
        if let Some(dpid) = *DBG_LIFT_PID.get_or_init(|| {
            std::env::var("LURAPH_DBG_LIFT_PID")
                .ok()
                .and_then(|s| s.parse().ok())
        }) {
            if dpid < session.evaluator.captured_protos.len() && queued.insert(dpid) {
                worklist.push_back(dpid);
            }
        }
    }

    let mut funcs: Vec<IrFunc> = Vec::new();
    let mut native_pids: Vec<ProtoId> = Vec::new();
    let mut proto_summaries: HashMap<ProtoId, ProtoReturnSummary> = HashMap::new();
    let mut proto_called_children: HashMap<ProtoId, HashSet<ProtoId>> = HashMap::new();
    let mut func_idx_by_pid: HashMap<ProtoId, usize> = HashMap::new();
    // Upvalue constant & ProtoRef tracking for read-only captured keys/helpers (stored per-parent
    // so Pass-2+ re-lifts cleanly overwrite stale Pass-1 `None` observations!):
    // Tuple: `(child_pid, slot_1based, safe_val, open_cell_id: Option<(reg, cell_id)>)`
    let mut proto_upval_obs_by_parent: HashMap<
        ProtoId,
        Vec<(ProtoId, u32, Option<UpvalKnown>, Option<(u32, u32)>)>,
    > = HashMap::new();
    let mut proto_upval_mutated_by_proto: HashMap<ProtoId, HashSet<u32>> = HashMap::new();
    let mut proto_parent_uv_links_by_parent: HashMap<ProtoId, Vec<(ProtoId, u32, u32)>> =
        HashMap::new(); // parent -> [(child, child_s1, parent_u1)]
    let mut proto_upval_known: HashMap<ProtoId, HashMap<u32, UpvalKnown>> = HashMap::new();
    // Sound inductive-invariant verification for self-only dead-branch `SetUpval`:
    // if tentative seed `(cpid, s1)` still reaches a `SetUpval(s1)` after re-lifting, reject it!
    let mut tentative_uv_active: HashSet<(ProtoId, u32)> = HashSet::new();
    let mut tentative_uv_rejected: HashSet<(ProtoId, u32)> = HashSet::new();
    // Constant call-argument tracking (stored per-caller so Pass-2+ re-lifts overwrite Pass-1 `None`s):
    let mut proto_param_obs_by_caller: HashMap<ProtoId, Vec<(ProtoId, usize, Option<i64>)>> =
        HashMap::new();
    let mut proto_param_known: HashMap<ProtoId, HashMap<usize, i64>> = HashMap::new();
    // Pristine pre-Pass-1 integer column snapshots so refinement passes never read corrupted SMC state!
    let mut pristine_cols: FxHashMap<ProtoId, [Vec<i64>; 4]> = FxHashMap::default();
    let mut prev_relift_summaries: HashMap<ProtoId, ProtoReturnSummary> = HashMap::new();

    for (&seed_pid, seed_map) in &root_seed_upvals {
        proto_upval_known.insert(seed_pid, seed_map.clone());
    }
    for (&seed_pid, seed_map) in &root_seed_params {
        proto_param_known.insert(seed_pid, seed_map.clone());
    }
    let mut prev_relift_upvals = proto_upval_known.clone();
    let mut prev_relift_params = proto_param_known.clone();

    // Helper: run CFG construction for every queued VM proto using current summaries & known upvalues.
    let report_main_progress = crate::progress::is_enabled() && extra_pids.is_none() && !root_only;
    let mut pass = 0usize;
    let mut pass_total = worklist.len().max(1);
    let mut pass_done = 0usize;
    loop {
        while let Some(pid) = worklist.pop_front() {
            if stats.protos_lifted >= MAX_PROTOS_PER_MODULE && !func_idx_by_pid.contains_key(&pid) {
                break;
            }
            static DBG_LIFT_PID_2: OnceLock<Option<usize>> = OnceLock::new();
            let dbg_lift = *DBG_LIFT_PID_2.get_or_init(|| {
                std::env::var("LURAPH_DBG_LIFT_PID")
                    .ok()
                    .and_then(|s| s.parse().ok())
            });
            if !keep_bootstrap && pid != root_pid && dbg_lift != Some(pid) && bootstrap_ids.contains(&pid) {
                continue;
            }
            if report_main_progress {
                if pass == 0 {
                    let done = func_idx_by_pid.len();
                    let total = (done + worklist.len() + 1).max(1);
                    let pct = 64u8.saturating_add(((12 * done) / total).min(12) as u8);
                    crate::progress::emit(
                        pct,
                        &format!("Stage 4: Building CFG & SMC ({}/{} protos)", done, total),
                    );
                } else {
                    pass_done += 1;
                    let pct = if pass == 1 && pass_done.saturating_mul(2) < pass_total {
                        77
                    } else {
                        78
                    };
                    crate::progress::emit(
                        pct,
                        &format!(
                            "Stage 4: Refinement pass {} ({}/{} protos)",
                            pass, pass_done, pass_total
                        ),
                    );
                }
            }
            let Some(cap) = session.evaluator.captured_protos.get(pid).cloned() else {
                continue;
            };
            match cap.kind {
                RawProtoKind::Vm => {
                    let Some(factory) = lifted_factories.get(&cap.factory_key) else {
                        stats.smc_errors.push(format!(
                            "proto#{}: missing lifted VM factory '{}'",
                            pid, cap.factory_key
                        ));
                        continue;
                    };
                    let cur_uv_map = proto_upval_known.get(&pid);
                    let cur_param_map = proto_param_known.get(&pid);
                    let mut observed_captures = CaptureObs::default();
                    let dbg_lift_err0 = stats.smc_errors.len();
                    let dbg_slow = std::env::var("LURAPH_DBG_SLOW").is_ok();
                    let t_proto = if dbg_slow {
                        eprintln!("[SLOW START] pass={} pid={} fk={} is_stack={}", pass, pid, cap.factory_key, factory.roles.is_stack_vm);
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    let (mut func, discovered) = build_vm_proto_cfg(
                        pid,
                        root_pid,
                        &cap,
                        factory,
                        &outer_consts,
                        session,
                        vm_opt.as_deref_mut(),
                        init_keys_override.get(&pid).copied(),
                        fallback_hints,
                        &proto_summaries,
                        cur_uv_map,
                        cur_param_map,
                        &mut observed_captures,
                        &mut pristine_cols,
                        &mut proto_l2_args,
                        &mut decrypted_consts,
                        &mut failed_consts,
                        &mut const_pool_cache,
                        &mut stats,
                    );
                    if let Some(ref vm) = vm_opt {
                        if vm.decrypted_consts.len() > decrypted_consts.len() {
                            decrypted_consts.extend(vm.decrypted_consts.iter().copied());
                        }
                    }
                    if let Some(t0) = t_proto {
                        let ms = t0.elapsed().as_millis();
                        if ms >= 50 {
                            eprintln!("[SLOW END] pass={} pid={} ms={} blocks={} lifted={} const_steps={}", pass, pid, ms, func.blocks.len(), func.total_instrs_lifted, stats.const_eval_steps);
                        }
                    }
                    static DBG_LIFT: OnceLock<bool> = OnceLock::new();
                    if *DBG_LIFT.get_or_init(|| std::env::var("LURAPH_DBG_LIFT").is_ok()) && (pid == root_pid || stats.smc_errors.len() != dbg_lift_err0) {
                        eprintln!("[DBG LIFT] pass={} pid={} new_errs={} blocks={} lifted={} discovered={}", pass, pid, stats.smc_errors.len().saturating_sub(dbg_lift_err0), func.blocks.len(), func.total_instrs_lifted, discovered.len());
                    }
                    if pid != root_pid && bootstrap_ids.contains(&pid) {
                        func.is_bootstrap = true;
                    }

                    // Track SetUpval mutations & register write counts in `func` so only truly
                    // read-only (or finalized-before-close) captured upvalue values propagate!
                    let mut reg_writes: HashMap<u32, usize> = HashMap::new();
                    let mut has_zero_uv = false;
                    for bb in &func.blocks {
                        for (_, op) in &bb.ops {
                            for wr in crate::opt::op_written_regs(op) {
                                *reg_writes.entry(wr).or_insert(0) += 1;
                            }
                            match op {
                                IrOp::GetUpval { idx: 0, .. }
                                | IrOp::SetUpval { idx: 0, .. }
                                | IrOp::GetUpvalTable { idx: 0, .. }
                                | IrOp::SetUpvalTable { idx: 0, .. } => has_zero_uv = true,
                                _ => {}
                            }
                        }
                    }
                    let mut direct_mutated: HashSet<u32> = HashSet::new();
                    let mut parent_links: Vec<(ProtoId, u32, u32)> = Vec::new();
                    for bb in &func.blocks {
                        for (_, op) in &bb.ops {
                            match op {
                                IrOp::SetUpval { idx, .. } => {
                                    let norm = if has_zero_uv { idx + 1 } else { *idx };
                                    direct_mutated.insert(norm);
                                }
                                IrOp::NewClosure {
                                    proto_id: cpid,
                                    upvals,
                                    ..
                                } => {
                                    for (s0, spec) in upvals.iter().enumerate() {
                                        if let UpvalCaptureSpec::ParentUpval(pu) = spec {
                                            let p_norm = if has_zero_uv { pu + 1 } else { *pu };
                                            parent_links.push((*cpid, (s0 as u32) + 1, p_norm));
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    // Verify any active tentative self-only upvalue seeds on `pid`:
                    // if `SetUpval(s1)` is STILL reachable under the seed, reject it permanently!
                    for &s1 in &direct_mutated {
                        if tentative_uv_active.remove(&(pid, s1)) {
                            tentative_uv_rejected.insert((pid, s1));
                        }
                    }
                    proto_upval_mutated_by_proto.insert(pid, direct_mutated);
                    proto_parent_uv_links_by_parent.insert(pid, parent_links);
                    let mut parent_uv_obs: Vec<(
                        ProtoId,
                        u32,
                        Option<UpvalKnown>,
                        Option<(u32, u32)>,
                    )> = Vec::new();
                    for (cpid, s1, known_opt, open_info) in observed_captures.immediate {
                        let open_cell = open_info.map(|(r, _, ep)| (r, ep));
                        let safe_val = match open_info {
                            None => known_opt,
                            Some((r, pre_writes, _)) => {
                                // 1. Explicit `CloseUpvals(r)` observed: exact Luau upvalue final value.
                                if let Some(&closed_val) =
                                    observed_captures.explicit_closed.get(&(cpid, s1))
                                {
                                    closed_val
                                } else if let Some(&Some(ret_val)) =
                                    observed_captures.return_closed.get(&(cpid, s1))
                                {
                                    // 2. Reached Return/TailCall with a single consistent constant.
                                    Some(ret_val)
                                } else if let Some(&(pr, post_cnt, Some(post_val))) =
                                    observed_captures.post_writes.get(&(cpid, s1))
                                {
                                    // 3. Post-NewClosure key finalization (e.g. `r = r ^ k` right
                                    //    after NewClosure) with all writes to `r` accounted for.
                                    if pr == r
                                        && (reg_writes.get(&r).copied().unwrap_or(0)
                                            <= pre_writes.saturating_add(post_cnt)
                                            || count_open_reg_writes_after(&func, cpid, r)
                                                .map_or(false, |cnt| cnt > 0 && cnt <= post_cnt))
                                    {
                                        Some(post_val)
                                    } else {
                                        None
                                    }
                                } else if open_reg_never_written_after(&func, cpid, r) {
                                    // 4. OpenReg is provably never written on any path reachable
                                    //    after NewClosure before CloseUpvals(r).
                                    known_opt
                                } else {
                                    None
                                }
                            }
                        };
                        parent_uv_obs.push((cpid, s1, safe_val, open_cell));
                    }
                    proto_upval_obs_by_parent.insert(pid, parent_uv_obs);
                    proto_param_obs_by_caller.insert(pid, observed_captures.call_args);

                    let t_sum = std::time::Instant::now();
                    let summary = extract_proto_return_summary(&func, cur_uv_map, cur_param_map);
                    if dbg_slow && t_sum.elapsed().as_millis() >= 50 {
                        eprintln!("[SLOW SUMMARY] pass={} pid={} ms={}", pass, pid, t_sum.elapsed().as_millis());
                    }
                    if summary.is_empty() {
                        proto_summaries.remove(&pid);
                    } else {
                        proto_summaries.insert(pid, summary);
                    }
                    let mut called_set = HashSet::new();
                    for &c in &discovered {
                        called_set.insert(c);
                    }
                    proto_called_children.insert(pid, called_set);

                    if let Some(&old_idx) = func_idx_by_pid.get(&pid) {
                        let old = &funcs[old_idx];
                        stats.total_blocks = stats
                            .total_blocks
                            .saturating_sub(old.blocks.len())
                            + func.blocks.len();
                        stats.total_instrs = stats
                            .total_instrs
                            .saturating_sub(old.total_instrs_lifted)
                            + func.total_instrs_lifted;
                        stats.unlifted_instrs = stats
                            .unlifted_instrs
                            .saturating_sub(old.unlifted_instrs)
                            + func.unlifted_instrs;
                        funcs[old_idx] = func;
                    } else {
                        stats.protos_lifted += 1;
                        stats.vm_protos_lifted += 1;
                        stats.total_blocks += func.blocks.len();
                        stats.total_instrs += func.total_instrs_lifted;
                        stats.unlifted_instrs += func.unlifted_instrs;
                        func_idx_by_pid.insert(pid, funcs.len());
                        funcs.push(func);
                    }

                    if !root_only {
                        for child in discovered {
                            if !keep_bootstrap && child != root_pid && bootstrap_ids.contains(&child) {
                                continue;
                            }
                            if queued.insert(child) {
                                worklist.push_back(child);
                            }
                        }
                    }
                }
                RawProtoKind::NativeJit => {
                    if !native_pids.contains(&pid) {
                        stats.native_protos_discovered += 1;
                        native_pids.push(pid);
                    }
                }
            }
        }

        // Propagate SetUpval mutations transitively up `ParentUpval` chains and rebuild
        // the read-only `proto_upval_known` map (with sound inductive-invariant check for
        // self-only dead-branch `SetUpval`).
        let mut proto_upval_mutated: HashSet<(ProtoId, u32)> = HashSet::new();
        let mut child_mutated: HashSet<(ProtoId, u32)> = HashSet::new();
        for (&p, sset) in &proto_upval_mutated_by_proto {
            for &s1 in sset {
                proto_upval_mutated.insert((p, s1));
            }
        }
        for _ in 0..8 {
            let mut m_changed = false;
            for (&parent, links) in &proto_parent_uv_links_by_parent {
                for &(child, cs1, pu1) in links {
                    if proto_upval_mutated.contains(&(child, cs1)) {
                        child_mutated.insert((parent, pu1));
                        if proto_upval_mutated.insert((parent, pu1)) {
                            m_changed = true;
                        }
                    }
                }
            }
            if !m_changed {
                break;
            }
        }
        // Track which `(parent, reg, cell_id)` open cells are mutated by any child closure.
        // `cell_id` uniquely identifies each open upvalue cell allocated along a path (separated
        // across `CloseUpvals(r)` and disjoint CFG branches!).
        let mut open_reg_mutators: HashMap<(ProtoId, u32, u32), HashSet<(ProtoId, u32)>> =
            HashMap::new();
        let mut merged_uv_obs: HashMap<(ProtoId, u32), Option<UpvalKnown>> = HashMap::new();
        let mut uv_open_source: HashMap<(ProtoId, u32), Option<(ProtoId, u32, u32)>> =
            HashMap::new();
        for (&parent, obs_list) in &proto_upval_obs_by_parent {
            for &(cpid, s1, val_opt, open_cell) in obs_list {
                if let Some((r, ep)) = open_cell {
                    if proto_upval_mutated.contains(&(cpid, s1)) {
                        open_reg_mutators
                            .entry((parent, r, ep))
                            .or_default()
                            .insert((cpid, s1));
                    }
                }
                uv_open_source
                    .entry((cpid, s1))
                    .and_modify(|prev| {
                        if *prev != open_cell.map(|(r, ep)| (parent, r, ep)) {
                            *prev = None;
                        }
                    })
                    .or_insert_with(|| open_cell.map(|(r, ep)| (parent, r, ep)));
                match merged_uv_obs.get_mut(&(cpid, s1)) {
                    None => {
                        merged_uv_obs.insert((cpid, s1), val_opt);
                    }
                    Some(slot) => {
                        if *slot != val_opt {
                            *slot = None;
                        }
                    }
                }
            }
        }
        proto_upval_known.clear();
        for (&(cpid, s1), val_opt) in &merged_uv_obs {
            if let Some(v) = val_opt {
                // Check that no OTHER sibling closure mutates the same shared open cell.
                let shared_mutated_by_other = uv_open_source
                    .get(&(cpid, s1))
                    .and_then(|x| *x)
                    .and_then(|pr| open_reg_mutators.get(&pr))
                    .map_or(false, |muts| muts.iter().any(|&m| m != (cpid, s1)));
                if shared_mutated_by_other {
                    continue;
                }
                if !proto_upval_mutated.contains(&(cpid, s1)) {
                    proto_upval_known.entry(cpid).or_default().insert(s1, *v);
                } else if !tentative_uv_rejected.contains(&(cpid, s1))
                    && !child_mutated.contains(&(cpid, s1))
                {
                    tentative_uv_active.insert((cpid, s1));
                    proto_upval_known.entry(cpid).or_default().insert(s1, *v);
                }
            }
        }
        // Re-apply root-proto / dynamically-captured upvalue seeds from runtime closures,
        // EXCLUDING any upvalue slot mutated by `SetUpval` (either in this proto or in any
        // sibling proto sharing the same runtime upvalue cell `(storage_id, index)`), and
        // never overriding an in-module parent's static observation.
        let mut mutated_runtime_cells: HashSet<(u64, i64)> = HashSet::new();
        for &(mpid, ms1) in &proto_upval_mutated {
            if let Some(&ck) = root_seed_cells.get(&(mpid, ms1)) {
                mutated_runtime_cells.insert(ck);
            }
        }
        for (&seed_pid, seed_map) in &root_seed_upvals {
            for (&s1, &v) in seed_map {
                if proto_upval_mutated.contains(&(seed_pid, s1)) {
                    continue;
                }
                if let Some(ck) = root_seed_cells.get(&(seed_pid, s1)) {
                    if mutated_runtime_cells.contains(ck) {
                        continue;
                    }
                }
                if merged_uv_obs.contains_key(&(seed_pid, s1)) {
                    continue;
                }
                proto_upval_known
                    .entry(seed_pid)
                    .or_default()
                    .entry(s1)
                    .or_insert(v);
            }
        }
        let mut merged_param_obs: HashMap<(ProtoId, usize), Option<i64>> = HashMap::new();
        for obs_list in proto_param_obs_by_caller.values() {
            for &(cpid, aidx, val_opt) in obs_list {
                match merged_param_obs.get_mut(&(cpid, aidx)) {
                    None => {
                        merged_param_obs.insert((cpid, aidx), val_opt);
                    }
                    Some(slot) => {
                        if *slot != val_opt {
                            *slot = None;
                        }
                    }
                }
            }
        }
        proto_param_known.clear();
        for (&(cpid, aidx), val_opt) in &merged_param_obs {
            if let Some(v) = val_opt {
                proto_param_known.entry(cpid).or_default().insert(aidx, *v);
            }
        }
        for (&seed_pid, seed_map) in &root_seed_params {
            let ent = proto_param_known.entry(seed_pid).or_default();
            for (&aidx, &v) in seed_map {
                ent.entry(aidx).or_insert(v);
            }
        }

        // Interprocedural key-weaving, upvalue-key & constant-arg refinement pass (at most 6 passes):
        pass += 1;
        if pass > 6 {
            break;
        }
        let mut to_relift_set: HashSet<ProtoId> = HashSet::new();
        for (&caller_pid, children) in &proto_called_children {
            let child_summary_changed = children
                .iter()
                .any(|c| proto_summaries.get(c) != prev_relift_summaries.get(c));
            if child_summary_changed {
                to_relift_set.insert(caller_pid);
            }
        }
        for (&cpid, uv_map) in &proto_upval_known {
            if prev_relift_upvals.get(&cpid) != Some(uv_map) && func_idx_by_pid.contains_key(&cpid)
            {
                to_relift_set.insert(cpid);
            }
        }
        for &cpid in prev_relift_upvals.keys() {
            if !proto_upval_known.contains_key(&cpid) && func_idx_by_pid.contains_key(&cpid) {
                to_relift_set.insert(cpid);
            }
        }
        for (&cpid, pm_map) in &proto_param_known {
            if prev_relift_params.get(&cpid) != Some(pm_map) && func_idx_by_pid.contains_key(&cpid)
            {
                to_relift_set.insert(cpid);
            }
        }
        for &cpid in prev_relift_params.keys() {
            if !proto_param_known.contains_key(&cpid) && func_idx_by_pid.contains_key(&cpid) {
                to_relift_set.insert(cpid);
            }
        }
        if to_relift_set.is_empty() {
            break;
        }
        prev_relift_summaries = proto_summaries.clone();
        prev_relift_upvals = proto_upval_known.clone();
        prev_relift_params = proto_param_known.clone();
        failed_consts.retain(|_, is_timeout| *is_timeout);
        // Order callees/children BEFORE callers/parents so re-lifted children refresh their
        // `proto_summaries` (and verify tentative `SetUpval` seeds) before parents consume them.
        let mut to_relift: Vec<ProtoId> = to_relift_set.iter().copied().collect();
        to_relift.sort_unstable_by(|a, b| {
            let a_calls_other = proto_called_children
                .get(a)
                .map_or(false, |cs| cs.iter().any(|c| c != a && to_relift_set.contains(c)));
            let b_calls_other = proto_called_children
                .get(b)
                .map_or(false, |cs| cs.iter().any(|c| c != b && to_relift_set.contains(c)));
            a_calls_other.cmp(&b_calls_other).then_with(|| b.cmp(a))
        });
        pass_total = to_relift.len().max(1);
        pass_done = 0;
        if report_main_progress {
            let pct = if pass == 1 { 77 } else { 78 };
            crate::progress::emit_stage(
                pct,
                &format!(
                    "Stage 4: Refinement pass {} ({} protos)",
                    pass,
                    to_relift.len()
                ),
            );
        }
        for pid in to_relift {
            worklist.push_back(pid);
        }
    }

    // Deduplicate unreferenced runtime-captured VM prototypes that share identical
    // bytecode (`factory_key`, `chunk_id`, `num_params`, `is_vararg`, entry `(disp, pc)`,
    // and exact pristine `int_cols`) with a referenced or cleaner lifted copy.
    // Stage-2.5 captures closures mid-execution (often missing parent key/param context),
    // while Stage-4 static `NewClosure` decoding later captures the exact same descriptor
    // cleanly; dropping only unreferenced duplicates avoids duplicate/corrupted orphans
    // while preserving every referenced proto and every unique dynamically-captured proto.
    if funcs.len() > 1 {
        let mut referenced_pids: HashSet<ProtoId> = HashSet::new();
        referenced_pids.insert(root_pid);
        let mark_val = |v: &IrVal, refs: &mut HashSet<ProtoId>| {
            if let IrVal::Const(ConstVal::ProtoRef(pid)) = v {
                refs.insert(*pid);
            }
        };
        for f in &funcs {
            for bb in &f.blocks {
                for (_, op) in &bb.ops {
                    match op {
                        IrOp::NewClosure { proto_id, .. } => {
                            referenced_pids.insert(*proto_id);
                        }
                        IrOp::Move { src, .. }
                        | IrOp::UnOp { val: src, .. }
                        | IrOp::SetUpval { val: src, .. }
                        | IrOp::SetKey { val: src, .. } => mark_val(src, &mut referenced_pids),
                        IrOp::BinOp { lhs, rhs, .. }
                        | IrOp::SetGlobal { key: lhs, val: rhs }
                        | IrOp::GetTable { tbl: lhs, key: rhs, .. } => {
                            mark_val(lhs, &mut referenced_pids);
                            mark_val(rhs, &mut referenced_pids);
                        }
                        IrOp::GetUpvalTable { key: lhs, .. }
                        | IrOp::LoadGlobal { key: lhs, .. } => {
                            mark_val(lhs, &mut referenced_pids);
                        }
                        IrOp::SetTable { tbl, key, val } => {
                            mark_val(tbl, &mut referenced_pids);
                            mark_val(key, &mut referenced_pids);
                            mark_val(val, &mut referenced_pids);
                        }
                        IrOp::SetUpvalTable { key, val, .. } => {
                            mark_val(key, &mut referenced_pids);
                            mark_val(val, &mut referenced_pids);
                        }
                        IrOp::Call { func, args, .. } => {
                            mark_val(func, &mut referenced_pids);
                            match args {
                                CallArgs::Fixed(vs) | CallArgs::RangeWithPack { fixed: vs, .. } => {
                                    for v in vs {
                                        mark_val(v, &mut referenced_pids);
                                    }
                                }
                                _ => {}
                            }
                        }
                        IrOp::MethodCall { obj, args, .. } => {
                            mark_val(obj, &mut referenced_pids);
                            match args {
                                CallArgs::Fixed(vs) | CallArgs::RangeWithPack { fixed: vs, .. } => {
                                    for v in vs {
                                        mark_val(v, &mut referenced_pids);
                                    }
                                }
                                _ => {}
                            }
                        }
                        IrOp::BuiltinCall { args, .. } => {
                            for v in args {
                                mark_val(v, &mut referenced_pids);
                            }
                        }
                        IrOp::SetListFixed { elems, .. } => {
                            for v in elems {
                                mark_val(v, &mut referenced_pids);
                            }
                        }
                        _ => {}
                    }
                }
                match &bb.term {
                    Terminator::Return(ReturnVals::Fixed(vs))
                    | Terminator::Return(ReturnVals::FixedPlusPack { fixed: vs, .. }) => {
                        for v in vs {
                            mark_val(v, &mut referenced_pids);
                        }
                    }
                    Terminator::TailCall { func, args } => {
                        mark_val(func, &mut referenced_pids);
                        match args {
                            CallArgs::Fixed(vs) | CallArgs::RangeWithPack { fixed: vs, .. } => {
                                for v in vs {
                                    mark_val(v, &mut referenced_pids);
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }

        type DupSig = (String, u64, u32, bool, u32, usize, [usize; 4], u64);
        let mut by_sig: HashMap<DupSig, Vec<usize>> = HashMap::new();
        for (idx, f) in funcs.iter().enumerate() {
            if f.is_native_jit {
                continue;
            }
            let Some(cap) = session.evaluator.captured_protos.get(f.proto_id) else {
                continue;
            };
            let Some(pcols) = pristine_cols.get(&f.proto_id) else {
                continue;
            };
            let Some(bb0) = f.blocks.first() else {
                continue;
            };
            let chunk_id: u64 = lifted_factories
                .get(&cap.factory_key)
                .and_then(|fac| fac.roles.chunk_arg_idx)
                .and_then(|aidx| match cap.factory_args.get(aidx) {
                    Some(Val::Table(t)) => Some(t.borrow().id),
                    _ => None,
                })
                .unwrap_or(0);
            let lens = [pcols[0].len(), pcols[1].len(), pcols[2].len(), pcols[3].len()];
            let mut h: u64 = 0xcbf29ce484222325;
            for col in pcols {
                h = (h ^ (col.len() as u64)).wrapping_mul(0x100000001b3);
                for &x in col {
                    h = (h ^ (x as u64)).wrapping_mul(0x100000001b3);
                }
            }
            let sig = (
                cap.factory_key.clone(),
                chunk_id,
                f.num_params,
                f.is_vararg,
                bb0.disp_id,
                bb0.start_pc,
                lens,
                h,
            );
            by_sig.entry(sig).or_default().push(idx);
        }

        let unresolved_ij_count = |f: &IrFunc| -> usize {
            f.blocks
                .iter()
                .filter(|b| {
                    matches!(&b.term, Terminator::IndirectJump { targets, .. } if targets.is_empty())
                })
                .count()
        };
        let mut drop_indices: HashSet<usize> = HashSet::new();
        for group in by_sig.values() {
            if group.len() <= 1 {
                continue;
            }
            for &i in group {
                let fi = &funcs[i];
                if referenced_pids.contains(&fi.proto_id) {
                    continue;
                }
                let Some(ci) = pristine_cols.get(&fi.proto_id) else {
                    continue;
                };
                let i_ij = unresolved_ij_count(fi);
                let i_ul = fi.unlifted_instrs;
                let i_lifted = fi.total_instrs_lifted;
                let dominated = group.iter().any(|&j| {
                    if j == i || drop_indices.contains(&j) {
                        return false;
                    }
                    let fj = &funcs[j];
                    let Some(cj) = pristine_cols.get(&fj.proto_id) else {
                        return false;
                    };
                    if ci != cj {
                        return false;
                    }
                    if referenced_pids.contains(&fj.proto_id) {
                        return true;
                    }
                    let j_ij = unresolved_ij_count(fj);
                    let j_ul = fj.unlifted_instrs;
                    let j_lifted = fj.total_instrs_lifted;
                    (j_ij < i_ij)
                        || (j_ij == i_ij && j_ul < i_ul)
                        || (j_ij == i_ij && j_ul == i_ul && j_lifted > i_lifted)
                        || (j_ij == i_ij
                            && j_ul == i_ul
                            && j_lifted == i_lifted
                            && fj.proto_id < fi.proto_id)
                });
                if dominated {
                    drop_indices.insert(i);
                }
            }
        }
        if !drop_indices.is_empty() {
            let mut kept = Vec::with_capacity(funcs.len().saturating_sub(drop_indices.len()));
            for (idx, f) in funcs.into_iter().enumerate() {
                if drop_indices.contains(&idx) {
                    stats.protos_lifted = stats.protos_lifted.saturating_sub(1);
                    stats.vm_protos_lifted = stats.vm_protos_lifted.saturating_sub(1);
                    stats.total_blocks = stats.total_blocks.saturating_sub(f.blocks.len());
                    stats.total_instrs = stats.total_instrs.saturating_sub(f.total_instrs_lifted);
                    stats.unlifted_instrs = stats.unlifted_instrs.saturating_sub(f.unlifted_instrs);
                } else {
                    kept.push(f);
                }
            }
            funcs = kept;
        }
    }

    // Also collect any captured UserJitFactory native protos that were created during deserialization
    // even if not yet queued (omitting Chunk-1 bootstrap JIT helpers unless `--keep-bootstrap`).
    for cap in &session.evaluator.captured_protos {
        if cap.kind == RawProtoKind::NativeJit
            && session.outer_roles.get(&cap.factory_key) == Some(&OuterEntryRole::UserJitFactory)
            && (keep_bootstrap || !bootstrap_ids.contains(&cap.id))
            && !native_pids.contains(&cap.id)
        {
            native_pids.push(cap.id);
        }
    }

    (
        IrModule {
            root_proto_id: root_pid,
            funcs,
        },
        native_pids,
        stats,
    )
}

fn extract_int_col(val: &Val) -> Vec<i64> {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PredEdge {
    Fallthrough(u32, usize),
    Jump(u32, usize),
    CondThen(u32, usize),
    CondElse(u32, usize),
    ForBody(u32, usize),
    ForExit(u32, usize),
}

impl PredEdge {
    fn site(self) -> (u32, usize) {
        match self {
            PredEdge::Fallthrough(d, p)
            | PredEdge::Jump(d, p)
            | PredEdge::CondThen(d, p)
            | PredEdge::CondElse(d, p)
            | PredEdge::ForBody(d, p)
            | PredEdge::ForExit(d, p) => (d, p),
        }
    }
}

struct FoldedCondRec {
    disp_id: u32,
    pc: usize,
    pred: Option<PredEdge>,
    regs: Vec<u32>,
    cond: IrCond,
    then_target: (u32, usize),
    else_target: (u32, usize),
    chosen: (u32, usize),
    keys: [Option<u32>; 3],
    ops: Vec<IrOp>,
    state_before: RegState,
    is_transparent: bool,
    unfolded: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum KeyRetExpr {
    Const(i64),
    Param(usize),
    BinOp(IrBinOp, Box<KeyRetExpr>, Box<KeyRetExpr>),
    UnOp(IrUnOp, Box<KeyRetExpr>),
}

impl KeyRetExpr {
    fn node_count(&self) -> usize {
        match self {
            KeyRetExpr::Const(_) | KeyRetExpr::Param(_) => 1,
            KeyRetExpr::UnOp(_, v) => 1 + v.node_count(),
            KeyRetExpr::BinOp(_, l, r) => 1 + l.node_count() + r.node_count(),
        }
    }

    fn make_binop(op: IrBinOp, l: KeyRetExpr, r: KeyRetExpr) -> Option<KeyRetExpr> {
        if let (KeyRetExpr::Const(a), KeyRetExpr::Const(b)) = (&l, &r) {
            return eval_binop_i64(op, *a, *b).map(KeyRetExpr::Const);
        }
        if 1 + l.node_count() + r.node_count() > 32 {
            return None;
        }
        Some(KeyRetExpr::BinOp(op, Box::new(l), Box::new(r)))
    }

    fn make_unop(op: IrUnOp, v: KeyRetExpr) -> Option<KeyRetExpr> {
        if let KeyRetExpr::Const(a) = &v {
            let res = match op {
                IrUnOp::Neg => Some(-*a),
                IrUnOp::BitNot => Some((!(*a as u32)) as i64),
                IrUnOp::ToU32 => Some((*a as u32) as i64),
                _ => None,
            };
            return res.map(KeyRetExpr::Const);
        }
        if 1 + v.node_count() > 32 {
            return None;
        }
        Some(KeyRetExpr::UnOp(op, Box::new(v)))
    }

    fn eval(&self, args: &[Option<i64>]) -> Option<i64> {
        match self {
            KeyRetExpr::Const(c) => Some(*c),
            KeyRetExpr::Param(i) => args.get(*i).copied().flatten(),
            KeyRetExpr::BinOp(op, l, r) => eval_binop_i64(*op, l.eval(args)?, r.eval(args)?),
            KeyRetExpr::UnOp(op, v) => {
                let a = v.eval(args)?;
                match op {
                    IrUnOp::Neg => Some(-a),
                    IrUnOp::BitNot => Some((!(a as u32)) as i64),
                    IrUnOp::ToU32 => Some((a as u32) as i64),
                    _ => None,
                }
            }
        }
    }
}

#[derive(Clone, Default, PartialEq, Eq)]
struct ProtoReturnSummary {
    /// Per-slot list of return expressions across all `Return` paths.
    /// A call site resolves `slot` to `v` iff EVERY expression in the list evaluates to `Some(v)`.
    slots: HashMap<usize, Vec<KeyRetExpr>>,
    /// Per-1-based-upval-slot list of side-effect `SetUpval` expressions executed on EVERY return path.
    upval_writes: HashMap<u32, Vec<KeyRetExpr>>,
    /// All 1-based upval slots written by any `SetUpval` in this proto (so callers invalidate mutated open cells).
    mutated_upvals: HashSet<u32>,
}

impl ProtoReturnSummary {
    fn is_empty(&self) -> bool {
        self.slots.is_empty() && self.upval_writes.is_empty() && self.mutated_upvals.is_empty()
    }

    fn eval_exprs(exprs: &[KeyRetExpr], args: &[Option<i64>]) -> Option<i64> {
        if exprs.is_empty() {
            return None;
        }
        let mut common: Option<i64> = None;
        for expr in exprs {
            let v = expr.eval(args)?;
            match common {
                None => common = Some(v),
                Some(prev) if prev != v => return None,
                Some(_) => {}
            }
        }
        common
    }

    fn eval_slot(&self, slot: usize, args: &[Option<i64>]) -> Option<i64> {
        Self::eval_exprs(self.slots.get(&slot)?, args)
    }

    fn eval_upval_write(&self, slot1: u32, args: &[Option<i64>]) -> Option<i64> {
        Self::eval_exprs(self.upval_writes.get(&slot1)?, args)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum UpvalKnown {
    Int(i64),
    Float(u64),
    Proto(ProtoId),
    Fn(KnownFn),
}

#[derive(Default)]
struct CaptureObs {
    /// Immediate captures at NewClosure: `(child_pid, slot_1based, known_now, open_reg_pre_writes_and_cell_id)`
    immediate: Vec<(ProtoId, u32, Option<UpvalKnown>, Option<(u32, usize, u32)>)>,
    /// Monotonic counter allocating a unique ID per live open upvalue cell `(reg -> cell_id)`
    next_open_cell_id: u32,
    /// Values observed at explicit `CloseUpvals(r)` for open-captured upvalues
    explicit_closed: HashMap<(ProtoId, u32), Option<UpvalKnown>>,
    /// Values observed at `Return` / `TailCall` for still-open captured upvalues
    return_closed: HashMap<(ProtoId, u32), Option<UpvalKnown>>,
    /// Post-NewClosure writes to captured `OpenReg(r)`: `(reg, write_count, last_known)`
    post_writes: HashMap<(ProtoId, u32), (u32, usize, Option<UpvalKnown>)>,
    /// Observed constant call arguments: `(callee_pid, arg_idx, val_opt)`
    call_args: Vec<(ProtoId, usize, Option<i64>)>,
    /// Set whenever `SetKey` clears a key to `None` due to an unknown register value
    had_unknown_setkey: bool,
}

impl CaptureObs {
    fn record_explicit_closed(&mut self, cpid: ProtoId, s1: u32, known: Option<UpvalKnown>) {
        match self.explicit_closed.get_mut(&(cpid, s1)) {
            None => {
                self.explicit_closed.insert((cpid, s1), known);
            }
            Some(prev) => {
                if *prev != known {
                    *prev = None;
                }
            }
        }
    }

    fn record_return_closed(&mut self, cpid: ProtoId, s1: u32, known: Option<UpvalKnown>) {
        match self.return_closed.get_mut(&(cpid, s1)) {
            None => {
                self.return_closed.insert((cpid, s1), known);
            }
            Some(prev) => {
                if *prev != known {
                    *prev = None;
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RegType {
    Str,
    Table,
    Func,
    Bool,
    Int,
    F32,
    UnitFloat,
    Obj,
    VecF32,
    UnitVec,
}

impl RegType {
    fn luau_type_tag(self) -> u8 {
        match self {
            RegType::Str => 1,
            RegType::Table => 2,
            RegType::Func => 3,
            RegType::Bool => 4,
            RegType::Int | RegType::F32 | RegType::UnitFloat => 5,
            RegType::Obj | RegType::VecF32 | RegType::UnitVec => 6,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum KnownFn {
    Utf8Lib,
    StringLib,
    TableLib,
    InstanceLib,
    UDim2Lib,
    Path2DCPLib,
    Utf8Nfd,
    Utf8Nfc,
    StringByte,
    TableCreate,
    TableMove,
    TablePack,
    TableArg0,
    PairsFn,
    Arg0Truthy,
    InstanceNew,
    UDim2New,
    Path2DCPNew,
    Path2DSetCP,
    Path2DGetLen,
    RandomNextInt,
    RandomNextNum,
    VecF32Ret,
    UnitVecRet,
    TypeFn,
    TostringFn,
    MathLib,
    Bit32Lib,
    BufferLib,
    OsLib,
    OsClock,
    HttpGet,
    GetService,
    MathFloor,
    MathCeil,
    MathAbs,
    MathRandom,
    MathMin,
    MathMax,
    MathClamp,
    ErrorFn,
    Bit32Band,
    Bit32Bxor,
    Bit32Bor,
    Bit32Bnot,
    Bit32Lshift,
    Bit32Rshift,
    Bit32Arshift,
    Bit32Lrotate,
    Bit32Rrotate,
    BufferReadu8,
    BufferReadi8,
    BufferReadu16,
    BufferReadi16,
    BufferReadu32,
    BufferReadi32,
    StringLen,
}

#[derive(Clone)]
enum RegObj {
    UDim2(f64, f64, f64, f64),
    Path2DCP {
        pos: (f64, f64, f64, f64),
        lt: (f64, f64, f64, f64),
        rt: (f64, f64, f64, f64),
    },
    Frame {
        w: f64,
        h: f64,
    },
    Path2D {
        parent_oid: Option<u32>,
        cps: Vec<((f64, f64, f64, f64), (f64, f64, f64, f64), (f64, f64, f64, f64))>,
    },
}

#[derive(Clone, Copy)]
enum TableElem {
    Int(i64),
    IntRange(i64, i64),
    Fabs(f64, f64),
    Obj(u32),
    Proto(ProtoId),
    Fn(KnownFn),
}

const MAX_ABS_SET: usize = 64;
const MAX_TARGET_ENUM: usize = 256;

/// Small abstract integer domain used to resolve `JumpReg` targets derived from loop
/// counters and byte reads: either an explicit finite set of values or a closed interval.
#[derive(Clone, Debug, PartialEq, Eq)]
enum IntAbs {
    Set(Vec<i64>),
    Range(i64, i64),
}

impl IntAbs {
    fn from_vec(mut v: Vec<i64>) -> Option<Self> {
        v.sort_unstable();
        v.dedup();
        if v.is_empty() {
            return None;
        }
        if v.len() <= MAX_ABS_SET {
            Some(IntAbs::Set(v))
        } else {
            Some(IntAbs::Range(v[0], *v.last().unwrap()))
        }
    }

    fn from_bounds(lo: i64, hi: i64) -> Option<Self> {
        if lo > hi {
            return None;
        }
        if lo == hi {
            return Some(IntAbs::Set(vec![lo]));
        }
        let width = hi as i128 - lo as i128;
        if width < MAX_ABS_SET as i128 {
            Some(IntAbs::Set((lo..=hi).collect()))
        } else {
            Some(IntAbs::Range(lo, hi))
        }
    }

    fn singleton(&self) -> Option<i64> {
        match self {
            IntAbs::Set(v) if v.len() == 1 => Some(v[0]),
            _ => None,
        }
    }

    fn lo(&self) -> i64 {
        match self {
            IntAbs::Set(v) => v[0],
            IntAbs::Range(lo, _) => *lo,
        }
    }

    fn hi(&self) -> i64 {
        match self {
            IntAbs::Set(v) => *v.last().unwrap(),
            IntAbs::Range(_, hi) => *hi,
        }
    }

    fn samples(&self, cap: usize) -> Option<Vec<i64>> {
        match self {
            IntAbs::Set(v) => {
                if v.len() <= cap {
                    Some(v.clone())
                } else {
                    None
                }
            }
            IntAbs::Range(lo, hi) => {
                let w = *hi as i128 - *lo as i128 + 1;
                if w <= cap as i128 {
                    Some((*lo..=*hi).collect())
                } else {
                    None
                }
            }
        }
    }
}

/// Compile-time snapshot of constant fields of the Stage-2 outer runtime table
/// (`RuntimeField("g")`, `RuntimeField("e")`, ...), used to resolve indexable constant arrays.
#[derive(Default)]
struct OuterConsts {
    fields: HashMap<String, OuterField>,
}

enum OuterField {
    Int(i64),
    Float(f64),
    Str(Vec<u8>),
    Bool(bool),
    IntTable(Vec<(i64, i64)>),
    Unknown,
}

fn snapshot_outer_consts(session: &Stage2Session) -> OuterConsts {
    let mut fields = HashMap::new();
    let tb = session.outer_table.borrow();
    for (k, _, v) in &tb.entries {
        let TableKeyVal::Str(bs) = k else { continue };
        let Ok(name) = std::str::from_utf8(bs) else { continue };
        let field = match v {
            Val::Num(n) if n.is_finite() => {
                if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                    OuterField::Int(*n as i64)
                } else {
                    OuterField::Float(*n)
                }
            }
            Val::Str(s) => OuterField::Str(s.to_vec()),
            Val::Bool(b) => OuterField::Bool(*b),
            Val::Table(t) => {
                let tt = t.borrow();
                if tt.metatable.is_none() && tt.entries.len() <= 64 && tt.array.len() <= 256 {
                    let mut ok = true;
                    let mut out = Vec::new();
                    for (i, elem) in tt.array.iter().enumerate() {
                        if let Val::Num(n) = elem {
                            if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                                out.push(((i + 1) as i64, *n as i64));
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok && !out.is_empty() && tt.entries.is_empty() {
                        OuterField::IntTable(out)
                    } else {
                        OuterField::Unknown
                    }
                } else {
                    OuterField::Unknown
                }
            }
            _ => OuterField::Unknown,
        };
        fields.insert(name.to_string(), field);
    }
    OuterConsts { fields }
}

fn apply_outer_field(state: &mut RegState, dst: u32, name: &str, outer: &OuterConsts) {
    state.invalidate(dst);
    match outer.fields.get(name) {
        Some(OuterField::Int(v)) => state.set_const(dst, *v),
        Some(OuterField::Float(f)) => state.set_float(dst, *f),
        Some(OuterField::Str(bs)) => state.set_str(dst, bs.clone()),
        Some(OuterField::Bool(b)) => {
            state.truthy.insert(dst, *b);
            state.val_type.insert(dst, RegType::Bool);
        }
        Some(OuterField::IntTable(entries)) => {
            let tid = state.alloc_table(dst);
            let mut max_k = 0i64;
            if let Some(map) = state.table_store.get_mut(&tid) {
                for &(k, v) in entries {
                    if map.len() < 4096 {
                        map.insert(k, TableElem::Int(v));
                    }
                    max_k = max_k.max(k);
                }
            }
            state.table_lens.insert(tid, max_k.max(0) as usize);
        }
        _ => {}
    }
}

fn abs_union(a: &IntAbs, b: &IntAbs) -> IntAbs {
    if let (IntAbs::Set(va), IntAbs::Set(vb)) = (a, b) {
        let mut v = va.clone();
        v.extend_from_slice(vb);
        if v.len() <= MAX_ABS_SET * 2 {
            if let Some(u) = IntAbs::from_vec(v) {
                return u;
            }
        }
    }
    IntAbs::Range(a.lo().min(b.lo()), a.hi().max(b.hi()))
}

/// Range of `init + k*step` loop counter values up to (and including) the first value
/// outside `limit`, used for CFF numeric-loop state tables.
fn loop_counter_abs(init: i64, limit: i64, step: i64) -> Option<IntAbs> {
    if step == 0 {
        return None;
    }
    let first = init as i128 + step as i128;
    let (lo, hi) = if step > 0 {
        if first > limit as i128 {
            return None;
        }
        let n = (limit as i128 - first) / step as i128 + 1;
        let exit_val = first + n * step as i128;
        (first, exit_val)
    } else {
        if first < limit as i128 {
            return None;
        }
        let s = -(step as i128);
        let n = (first - limit as i128) / s + 1;
        let exit_val = first - n * s;
        (exit_val, first)
    };
    if lo < i64::MIN as i128 || hi > i64::MAX as i128 {
        return None;
    }
    IntAbs::from_bounds(lo as i64, hi as i64)
}

/// Recognize a CFF loop counter computation `tbl[ka] + tbl[kb]` where the table is a
/// 5-slot CFF loop-state table holding constant initial/step/limit fields.
fn cff5_loop_counter_abs(
    fields: &FxHashMap<i64, IntAbs>,
    key_a: i64,
    val_a: &IntAbs,
    key_b: i64,
    val_b: &IntAbs,
) -> Option<IntAbs> {
    let va = val_a.singleton()?;
    let vb = val_b.singleton()?;
    let mut results: Vec<IntAbs> = Vec::new();
    for (ik, iv, sk, sv) in [(key_a, va, key_b, vb), (key_b, vb, key_a, va)] {
        if sv == 0 {
            continue;
        }
        for (&lk, lval) in fields.iter() {
            if lk == ik || lk == sk {
                continue;
            }
            let Some(lv) = lval.singleton() else { continue };
            let feasible = if sv > 0 {
                iv as i128 + sv as i128 <= lv as i128
            } else {
                iv as i128 + sv as i128 >= lv as i128
            };
            if feasible {
                if let Some(r) = loop_counter_abs(iv, lv, sv) {
                    results.push(r);
                }
            }
        }
    }
    if results.is_empty() {
        return None;
    }
    let mut acc = results[0].clone();
    for r in &results[1..] {
        acc = abs_union(&acc, r);
    }
    Some(acc)
}

#[derive(Clone, Default)]
struct RegState {
    consts: FxHashMap<u32, i64>,
    /// Non-constant abstract integer ranges/value-sets (disjoint from `consts`).
    abs: FxHashMap<u32, IntAbs>,
    /// Active numeric `for` loops on this path: (base_reg, loop-variable value set/range)
    /// captured at `ForNumPrep` (before the loop body can overwrite the limit/step slots).
    for_num_stack: Vec<(u32, Option<IntAbs>)>,
    /// `table.create(5)` CFF numeric-loop state tables: table_id -> field key -> value union.
    cff5_fields: FxHashMap<u32, FxHashMap<i64, IntAbs>>,
    /// Registers holding a load from a CFF loop-state table: reg -> (table_id, field key).
    cff5_reg_src: FxHashMap<u32, (u32, i64)>,
    /// Registers derived by `tbl[key_reg]` indexing: dst -> (table_id, key_reg).
    table_key_dep: FxHashMap<u32, (u32, u32)>,
    floats: FxHashMap<u32, f64>,
    /// Conservative real-valued intervals for results of float arithmetic on abstract ranges.
    fabs: FxHashMap<u32, (f64, f64)>,
    truthy: FxHashMap<u32, bool>,
    alias: FxHashMap<u32, u32>,
    negated: FxHashMap<u32, u32>,
    strs: FxHashMap<u32, Vec<u8>>,
    known_fn: FxHashMap<u32, KnownFn>,
    known_builtin: FxHashMap<u32, BuiltinId>,
    val_type: FxHashMap<u32, RegType>,
    proto_ref: FxHashMap<u32, ProtoId>,
    table_id: FxHashMap<u32, u32>,
    table_store: FxHashMap<u32, FxHashMap<i64, TableElem>>,
    table_str_store: FxHashMap<u32, FxHashMap<Vec<u8>, TableElem>>,
    table_lens: FxHashMap<u32, usize>,
    obj_id: FxHashMap<u32, u32>,
    obj_store: FxHashMap<u32, RegObj>,
    /// Registers known to hold a non-NaN value (safe for `r == r -> true` folding)
    non_nan: FxHashSet<u32>,
    /// Boolean result registers representing `(src_reg <op> const_val)` for comparison ops
    cmp_const: FxHashMap<u32, (u32, IrBinOp, ConstVal)>,
    /// Boolean result registers representing `(lhs_reg <op> rhs_reg)` for register comparisons
    cmp_reg: FxHashMap<u32, (u32, IrBinOp, u32)>,
    /// Proven pairwise relational facts `(lhs_reg, op, rhs_reg)` along the current path
    reg_rels: Vec<(u32, IrBinOp, u32)>,
    /// Registers holding `type(src_reg)` or `typeof(src_reg)` for branch narrowing
    type_of_reg: FxHashMap<u32, u32>,
    /// Upvalue slots proven non-nil/truthy via successful table indexing (`uv[k]`) or call
    upval_truthy: FxHashSet<u32>,
    /// Register -> upvalue slot index (1-based) loaded from `GetUpval`
    reg_upval_src: FxHashMap<u32, u32>,
    /// Open upvalue captures owned by closures in registers: `closure_reg -> [(uv_slot_1based, open_reg)]`
    closure_open_upvals: FxHashMap<u32, Vec<(u32, u32)>>,
    /// Registers currently open-captured by child closures along this path: `reg -> [(child_pid, s1)]`
    captured_open: FxHashMap<u32, Vec<(ProtoId, u32)>>,
    /// Active open upvalue cell ID per currently open-captured register along this path
    active_open_cell: FxHashMap<u32, u32>,
    /// Count of writes to each register observed along this path (for post-capture finalization checks)
    write_counts: FxHashMap<u32, usize>,
    /// True once the function's entry parameter `VarargLoad` has seeded `cur_param_consts`
    entry_params_seeded: bool,
    next_tid: u32,
}

impl RegState {
    fn invalidate(&mut self, r: u32) {
        if !self.consts.is_empty() { self.consts.remove(&r); }
        if !self.abs.is_empty() { self.abs.remove(&r); }
        if !self.cff5_reg_src.is_empty() { self.cff5_reg_src.remove(&r); }
        if !self.table_key_dep.is_empty() {
            self.table_key_dep.remove(&r);
            self.table_key_dep.retain(|_, &mut (_, kr)| kr != r);
        }
        if !self.floats.is_empty() { self.floats.remove(&r); }
        if !self.fabs.is_empty() { self.fabs.remove(&r); }
        if !self.truthy.is_empty() { self.truthy.remove(&r); }
        if !self.strs.is_empty() { self.strs.remove(&r); }
        if !self.known_fn.is_empty() { self.known_fn.remove(&r); }
        if !self.known_builtin.is_empty() { self.known_builtin.remove(&r); }
        if !self.val_type.is_empty() { self.val_type.remove(&r); }
        if !self.proto_ref.is_empty() { self.proto_ref.remove(&r); }
        if !self.table_id.is_empty() { self.table_id.remove(&r); }
        if !self.obj_id.is_empty() { self.obj_id.remove(&r); }
        if !self.alias.is_empty() {
            self.alias.remove(&r);
            self.alias.retain(|_, v| *v != r);
        }
        if !self.negated.is_empty() {
            self.negated.remove(&r);
            self.negated.retain(|_, v| *v != r);
        }
        if !self.non_nan.is_empty() { self.non_nan.remove(&r); }
        if !self.cmp_const.is_empty() {
            self.cmp_const.remove(&r);
            self.cmp_const.retain(|_, (src, _, _)| *src != r);
        }
        if !self.cmp_reg.is_empty() {
            self.cmp_reg.remove(&r);
            self.cmp_reg.retain(|_, (a, _, b)| *a != r && *b != r);
        }
        if !self.reg_rels.is_empty() {
            self.reg_rels.retain(|&(a, _, b)| a != r && b != r);
        }
        if !self.type_of_reg.is_empty() {
            self.type_of_reg.remove(&r);
            self.type_of_reg.retain(|_, src| *src != r);
        }
        if !self.reg_upval_src.is_empty() {
            self.reg_upval_src.remove(&r);
        }
        if !self.closure_open_upvals.is_empty() { self.closure_open_upvals.remove(&r); }
    }

    fn alloc_table(&mut self, r: u32) -> u32 {
        self.invalidate(r);
        let tid = self.next_tid;
        self.next_tid = self.next_tid.wrapping_add(1);
        if self.table_store.len() < 128 {
            self.table_id.insert(r, tid);
            self.table_store.insert(tid, FxHashMap::default());
            self.table_lens.insert(tid, 0);
        }
        self.truthy.insert(r, true);
        self.val_type.insert(r, RegType::Table);
        tid
    }

    fn alloc_obj(&mut self, r: u32, obj: RegObj) -> u32 {
        self.invalidate(r);
        let oid = self.next_tid;
        self.next_tid = self.next_tid.wrapping_add(1);
        if self.obj_store.len() < 128 {
            self.obj_id.insert(r, oid);
            self.obj_store.insert(oid, obj);
        }
        self.truthy.insert(r, true);
        self.val_type.insert(r, RegType::Obj);
        oid
    }

    fn set_const(&mut self, r: u32, v: i64) {
        self.invalidate(r);
        self.consts.insert(r, v);
        self.floats.insert(r, v as f64);
        self.truthy.insert(r, true); // numbers are always truthy in Luau
        self.val_type.insert(r, RegType::Int);
    }

    fn set_abs(&mut self, r: u32, v: IntAbs) {
        if let Some(c) = v.singleton() {
            self.set_const(r, c);
            return;
        }
        self.invalidate(r);
        self.abs.insert(r, v);
        self.floats.remove(&r);
        self.truthy.insert(r, true);
        self.val_type.insert(r, RegType::Int);
    }

    fn reg_abs(&self, r: u32) -> Option<IntAbs> {
        if let Some(&c) = self.consts.get(&r) {
            Some(IntAbs::Set(vec![c]))
        } else {
            self.abs.get(&r).cloned()
        }
    }

    fn set_float(&mut self, r: u32, f: f64) {
        self.invalidate(r);
        if f.is_finite() {
            self.floats.insert(r, f);
            if f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
                self.consts.insert(r, f as i64);
                self.val_type.insert(r, RegType::Int);
            }
        }
        self.truthy.insert(r, true);
    }

    fn set_str(&mut self, r: u32, bs: Vec<u8>) {
        self.invalidate(r);
        if bs.len() <= 4096 {
            self.strs.insert(r, bs);
        }
        self.truthy.insert(r, true);
        self.val_type.insert(r, RegType::Str);
    }

    fn set_fn(&mut self, r: u32, f: KnownFn) {
        self.invalidate(r);
        self.known_fn.insert(r, f);
        self.truthy.insert(r, true);
        let ty = match f {
            KnownFn::Utf8Lib
            | KnownFn::StringLib
            | KnownFn::TableLib
            | KnownFn::InstanceLib
            | KnownFn::UDim2Lib
            | KnownFn::Path2DCPLib
            | KnownFn::MathLib
            | KnownFn::Bit32Lib
            | KnownFn::BufferLib
            | KnownFn::OsLib => RegType::Table,
            _ => RegType::Func,
        };
        self.val_type.insert(r, ty);
    }

    fn set_truthy(&mut self, r: u32, b: bool) {
        self.invalidate(r);
        self.truthy.insert(r, b);
    }

    /// Follow `Move`-established register aliases to the canonical source register.
    fn resolve_alias(&self, mut r: u32) -> u32 {
        for _ in 0..32 {
            match self.alias.get(&r) {
                Some(&s) if s != r => r = s,
                _ => break,
            }
        }
        r
    }

    fn refine_truthy(&mut self, r: u32, b: bool) {
        self.truthy.insert(r, b);
        let aliases: Vec<u32> = self
            .alias
            .iter()
            .filter_map(|(&k, &v)| {
                if k == r {
                    Some(v)
                } else if v == r {
                    Some(k)
                } else {
                    None
                }
            })
            .collect();
        for a in aliases {
            self.truthy.insert(a, b);
        }
        let negs: Vec<u32> = self
            .negated
            .iter()
            .filter_map(|(&k, &v)| {
                if k == r {
                    Some(v)
                } else if v == r {
                    Some(k)
                } else {
                    None
                }
            })
            .collect();
        for n in negs {
            self.truthy.insert(n, !b);
        }
        // Propagate constant comparison refinements (e.g. `r9 = (r8 <= 1); if r9 then ...`)
        let cmp_facts: Vec<(u32, IrBinOp, ConstVal, bool)> = {
            let mut v = Vec::new();
            if let Some((src, op, c)) = self.cmp_const.get(&r) {
                v.push((*src, *op, c.clone(), b));
            }
            for (&k, &v_reg) in &self.alias {
                let other = if k == r {
                    Some(v_reg)
                } else if v_reg == r {
                    Some(k)
                } else {
                    None
                };
                if let Some(o) = other {
                    if let Some((src, op, c)) = self.cmp_const.get(&o) {
                        v.push((*src, *op, c.clone(), b));
                    }
                }
            }
            for (&k, &v_reg) in &self.negated {
                let other = if k == r {
                    Some(v_reg)
                } else if v_reg == r {
                    Some(k)
                } else {
                    None
                };
                if let Some(o) = other {
                    if let Some((src, op, c)) = self.cmp_const.get(&o) {
                        v.push((*src, *op, c.clone(), !b));
                    }
                }
            }
            v
        };
        for (src_r, op, c, eff_truth) in cmp_facts {
            match &c {
                ConstVal::Num(n) if n.is_finite() => {
                    let is_int = n.fract() == 0.0
                        && *n >= (i64::MIN as f64)
                        && *n <= (i64::MAX as f64);
                    if is_int && !self.fabs.contains_key(&src_r) {
                        refine_reg_cmp(self, src_r, op, &IntAbs::Set(vec![*n as i64]), eff_truth);
                    }
                    if self.fabs.contains_key(&src_r) || !is_int {
                        refine_reg_fabs_cmp(self, src_r, op, (*n, *n), eff_truth);
                    }
                }
                _ => {
                    let is_eq = (op == IrBinOp::Eq && eff_truth) || (op == IrBinOp::Ne && !eff_truth);
                    if is_eq {
                        self.refine_const_val(src_r, &c);
                    }
                }
            }
        }
        // Propagate register-to-register relational facts (e.g. `r7 = (r2 < r5); if r7 then ...`)
        let reg_cmp_facts: Vec<(u32, IrBinOp, u32, bool)> = {
            let mut v = Vec::new();
            if let Some(&(a, op, b_r)) = self.cmp_reg.get(&r) {
                v.push((a, op, b_r, b));
            }
            for (&k, &v_reg) in &self.alias {
                let other = if k == r {
                    Some(v_reg)
                } else if v_reg == r {
                    Some(k)
                } else {
                    None
                };
                if let Some(o) = other {
                    if let Some(&(a, op, b_r)) = self.cmp_reg.get(&o) {
                        v.push((a, op, b_r, b));
                    }
                }
            }
            for (&k, &v_reg) in &self.negated {
                let other = if k == r {
                    Some(v_reg)
                } else if v_reg == r {
                    Some(k)
                } else {
                    None
                };
                if let Some(o) = other {
                    if let Some(&(a, op, b_r)) = self.cmp_reg.get(&o) {
                        v.push((a, op, b_r, !b));
                    }
                }
            }
            v
        };
        for (a, op, b_r, eff_truth) in reg_cmp_facts {
            self.record_reg_rel(a, op, b_r, eff_truth);
        }
    }

    fn record_reg_rel(&mut self, a: u32, op: IrBinOp, b: u32, taken: bool) {
        let ra = self.resolve_alias(a);
        let rb = self.resolve_alias(b);
        if ra == rb {
            return;
        }
        let both_non_nan = self.non_nan.contains(&ra) && self.non_nan.contains(&rb);
        let eff = match (op, taken) {
            (IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge | IrBinOp::Eq | IrBinOp::Ne, true) => {
                Some(op)
            }
            (IrBinOp::Eq, false) => Some(IrBinOp::Ne),
            (IrBinOp::Ne, false) => Some(IrBinOp::Eq),
            (IrBinOp::Lt, false) if both_non_nan => Some(IrBinOp::Ge),
            (IrBinOp::Le, false) if both_non_nan => Some(IrBinOp::Gt),
            (IrBinOp::Gt, false) if both_non_nan => Some(IrBinOp::Le),
            (IrBinOp::Ge, false) if both_non_nan => Some(IrBinOp::Lt),
            _ => None,
        };
        if let Some(fop) = eff {
            if matches!(fop, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge) {
                self.non_nan.insert(ra);
                self.non_nan.insert(rb);
            }
            if !self.reg_rels.contains(&(ra, fop, rb)) && self.reg_rels.len() < 32 {
                self.reg_rels.push((ra, fop, rb));
            }
        }
    }

    fn eval_reg_rel(&self, query: IrBinOp, a: u32, b: u32) -> Option<bool> {
        if self.reg_rels.is_empty() {
            return None;
        }
        let ra = self.resolve_alias(a);
        let rb = self.resolve_alias(b);
        let implies = |fact: IrBinOp, q: IrBinOp| -> Option<bool> {
            match fact {
                IrBinOp::Lt => match q {
                    IrBinOp::Lt | IrBinOp::Le | IrBinOp::Ne => Some(true),
                    IrBinOp::Eq | IrBinOp::Ge | IrBinOp::Gt => Some(false),
                    _ => None,
                },
                IrBinOp::Gt => match q {
                    IrBinOp::Gt | IrBinOp::Ge | IrBinOp::Ne => Some(true),
                    IrBinOp::Eq | IrBinOp::Le | IrBinOp::Lt => Some(false),
                    _ => None,
                },
                IrBinOp::Le => match q {
                    IrBinOp::Le => Some(true),
                    IrBinOp::Gt => Some(false),
                    _ => None,
                },
                IrBinOp::Ge => match q {
                    IrBinOp::Ge => Some(true),
                    IrBinOp::Lt => Some(false),
                    _ => None,
                },
                IrBinOp::Eq => match q {
                    IrBinOp::Eq | IrBinOp::Le | IrBinOp::Ge => Some(true),
                    IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Gt => Some(false),
                    _ => None,
                },
                IrBinOp::Ne => match q {
                    IrBinOp::Ne => Some(true),
                    IrBinOp::Eq => Some(false),
                    _ => None,
                },
                _ => None,
            }
        };
        for &(fx, fop, fy) in &self.reg_rels {
            if fx == ra && fy == rb {
                if let Some(res) = implies(fop, query) {
                    return Some(res);
                }
            } else if fx == rb && fy == ra {
                if let Some(res) = implies(flip_cmp_op(fop), query) {
                    return Some(res);
                }
            }
        }
        None
    }

    fn refine_const_val(&mut self, r: u32, c: &ConstVal) {
        let type_src = self.type_of_reg.get(&r).copied();
        match c {
            ConstVal::Num(n) => self.set_float(r, *n),
            ConstVal::Str(bs) => {
                self.set_str(r, bs.clone());
                if let Some(sx) = type_src {
                    match bs.as_slice() {
                        b"string" => {
                            self.truthy.insert(sx, true);
                            self.val_type.insert(sx, RegType::Str);
                        }
                        b"number" => {
                            self.truthy.insert(sx, true);
                        }
                        b"table" => {
                            self.truthy.insert(sx, true);
                            self.val_type.insert(sx, RegType::Table);
                            self.non_nan.insert(sx);
                        }
                        b"function" => {
                            self.truthy.insert(sx, true);
                            self.val_type.insert(sx, RegType::Func);
                        }
                        b"boolean" => {
                            self.val_type.insert(sx, RegType::Bool);
                        }
                        b"nil" => {
                            self.truthy.insert(sx, false);
                        }
                        _ => {}
                    }
                }
            }
            ConstVal::Bool(bv) => self.set_truthy(r, *bv),
            _ => {}
        }
    }
}

#[derive(Clone)]
struct WorkItem {
    disp_id: u32,
    pc: usize,
    keys: [Option<u32>; 3],
    state: RegState,
    pred: Option<PredEdge>,
    forward_depth: u16,
}

#[allow(clippy::too_many_arguments)]
/// Extract integer upvalue constants and runtime upvalue cell identities
/// `(storage_table_id, index_key)` from a VM proto's Level-2 upvals table
/// (`cells -> storage[index]`) for Stage-4 state tracking.
fn extract_cap_upval_consts(
    _cap: &crate::deser::RawProtoCapture,
    l2: &[Val],
    fac: &LiftedVmFactory,
) -> (HashMap<u32, UpvalKnown>, HashMap<u32, (u64, i64)>) {
    let mut upmap: HashMap<u32, UpvalKnown> = HashMap::new();
    let mut cellmap: HashMap<u32, (u64, i64)> = HashMap::new();
    let Some(uidx) = fac.roles.upvals_l2_arg_idx else { return (upmap, cellmap); };
    let Some(Val::Table(uvt)) = l2.get(uidx) else { return (upmap, cellmap); };
    let slots = fac.roles.upval_cell_slots;
    let tb = uvt.borrow();
    // Collect all positive 1-based integer slots (dense array + sparse hash `int_index`)
    // so nil holes in the upvalue table never truncate higher slots (e.g. `uv20`, `uv25`).
    let mut keys_1based: BTreeSet<usize> = BTreeSet::new();
    for i in 1..=tb.array.len() {
        if !matches!(tb.array[i - 1], Val::Nil) {
            keys_1based.insert(i);
        }
    }
    for (&k, &pos) in &tb.int_index {
        if k >= 1 && k <= 4096 && !matches!(tb.entries[pos].2, Val::Nil) {
            keys_1based.insert(k as usize);
        }
    }
    for i in keys_1based {
        let entry = tb.raw_get_int(i as i64);
        let val = match &entry {
            Val::Table(cell) => {
                let cb = cell.borrow();
                let cell_id = cb.id;
                let storage = cb.raw_get_int(slots.storage_field);
                let key = cb.raw_get_int(slots.index_field);
                if let Val::Table(st) = storage {
                    let st_id = st.borrow().id;
                    let idx_key = key.as_i64().unwrap_or(-1);
                    cellmap.insert(i as u32, (st_id, idx_key));
                    let v = st.borrow().raw_get(&key);
                    if matches!(v, Val::Nil) {
                        cb.raw_get_int(slots.closed_field)
                    } else {
                        v
                    }
                } else {
                    cellmap.insert(i as u32, (cell_id, -1));
                    cb.raw_get_int(slots.closed_field)
                }
            }
            other => other.clone(),
        };
        if let Some(v) = val.as_i64() {
            upmap.insert(i as u32, UpvalKnown::Int(v));
        } else if let Val::Num(f) = val {
            if f.is_finite() {
                upmap.insert(i as u32, UpvalKnown::Float(f.to_bits()));
            }
        } else if let Val::Builtin(b) = val {
            if let Some(kf) = resolve_known_fn(&IrVal::Const(ConstVal::Builtin(b)), &RegState::default()) {
                upmap.insert(i as u32, UpvalKnown::Fn(kf));
            }
        }
    }
    (upmap, cellmap)
}

fn val_summary_dbg(v: &Val) -> String {
    match v {
        Val::Nil => "nil".into(),
        Val::Bool(b) => format!("bool({})", b),
        Val::Num(n) => format!("num({})", n),
        Val::Str(s) => format!("str(len={},head={:?})", s.len(), String::from_utf8_lossy(&s[..s.len().min(16)])),
        Val::Table(t) => { let tb = t.borrow(); format!("table(id={},arr={},entries={})", tb.id, tb.array.len(), tb.entries.len()) }
        Val::Buf(id, b) => format!("buf(id={},len={})", id, b.borrow().len()),
        Val::Closure(c) => format!("closure(id={})", c.id),
        other => other.type_name().to_string(),
    }
}

/// Harvest plausible place-id candidates from large integer table keys paired with small sea indices
/// (e.g. `tbl[2753915549] = 1`). These are useful dynamic-probe profiles because scripts branch on
/// `game.PlaceId` to enable sea-specific feature modules.
pub fn collect_probe_place_ids(module: &IrModule) -> Vec<u64> {
    let mut pairs: Vec<(u64, u64)> = Vec::new();
    for f in &module.funcs {
        for bb in &f.blocks {
            for (_, op) in &bb.ops {
                if let IrOp::SetTable {
                    key: IrVal::Const(ConstVal::Num(k)),
                    val: IrVal::Const(ConstVal::Num(v)),
                    ..
                } = op
                {
                    if k.is_finite()
                        && k.fract() == 0.0
                        && *k >= 1_000_000_000.0
                        && *k <= 1.0e14
                        && v.is_finite()
                        && v.fract() == 0.0
                        && *v >= 1.0
                        && *v <= 4.0
                    {
                        let u = *k as u64;
                        let idx = *v as u64;
                        if !pairs.iter().any(|(id, _)| *id == u) {
                            pairs.push((u, idx));
                        }
                    }
                }
            }
        }
    }
    // Prefer the highest sea/phase index first (e.g. Sea 3), keeping appearance order for ties.
    pairs.sort_by(|a, b| b.1.cmp(&a.1));
    pairs.into_iter().take(12).map(|(id, _)| id).collect()
}

/// Harvest plausible game-id / place-id candidates from `Cmp` conditions in the main module.
/// Obfuscated scripts commonly gate initialization on equality/inequality against their game's
/// DataModel id; those literal constants make useful dynamic-probe profiles.
pub fn collect_probe_game_ids(module: &IrModule) -> Vec<u64> {
    let mut ids: Vec<u64> = Vec::new();
    let Some(main) = module
        .funcs
        .iter()
        .find(|f| f.proto_id == module.root_proto_id)
        .or_else(|| module.funcs.first())
    else {
        return ids;
    };
    let mut push_val = |v: &IrVal| {
        if let IrVal::Const(ConstVal::Num(n)) = v {
            if n.is_finite() && n.fract() == 0.0 && *n >= 1_000_000.0 && *n <= 1.0e13 {
                let u = *n as u64;
                if !ids.contains(&u) {
                    ids.push(u);
                }
            }
        }
    };
    for bb in &main.blocks {
        if let Terminator::CondJump { cond, .. } = &bb.term {
            if let IrCond::Cmp { op, lhs, rhs } = cond {
                if matches!(
                    op,
                    IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
                ) {
                    push_val(lhs);
                    push_val(rhs);
                }
            }
        }
    }
    // Prefer ids that look like 32-bit game ids over huge 64-bit place ids? Keep order of
    // appearance (main's early GameId comparison appears before later data tables).
    ids.truncate(12);
    ids
}

fn build_vm_proto_cfg<'b>(
    proto_id: ProtoId,
    root_pid: ProtoId,
    cap: &crate::deser::RawProtoCapture,
    factory: &LiftedVmFactory,
    outer: &OuterConsts,
    session: &mut Stage2Session,
    mut vm: Option<&mut BootstrapVm<'b>>,
    init_keys_override: Option<[Option<u32>; 3]>,
    fallback_hints: Option<&FallbackHints>,
    proto_summaries: &HashMap<ProtoId, ProtoReturnSummary>,
    cur_upvals: Option<&HashMap<u32, UpvalKnown>>,
    cur_param_consts: Option<&HashMap<usize, i64>>,
    observed_captures: &mut CaptureObs,
    pristine_cols: &mut FxHashMap<ProtoId, [Vec<i64>; 4]>,
    proto_l2_args: &mut HashMap<ProtoId, Vec<Val>>,
    decrypted_consts: &mut FxHashSet<(u64, i64)>,
    failed_consts: &mut FxHashMap<(u64, usize), bool>,
    const_pool_cache: &mut ConstPoolCache,
    stats: &mut CfgBuildStats,
) -> (IrFunc, Vec<ProtoId>) {
    let roles = &factory.roles;
    if roles.is_stack_vm {
        return stack::build_stack_vm_proto_cfg(
            proto_id,
            root_pid,
            cap,
            factory,
            outer,
            session,
            vm,
            init_keys_override,
            fallback_hints,
            proto_summaries,
            cur_upvals,
            cur_param_consts,
            observed_captures,
            pristine_cols,
            proto_l2_args,
            decrypted_consts,
            failed_consts,
            const_pool_cache,
            stats,
        );
    }
    static DBG_CFG: OnceLock<bool> = OnceLock::new();
    let dbg_cfg = *DBG_CFG.get_or_init(|| std::env::var("LURAPH_DBG_CFG").is_ok()) && proto_id == 45;
    let dbg_err0 = stats.smc_errors.len();
    let mut dbg_folded = 0usize;

    // 1. Extract the 4 integer columns (plus live LuaTable handles so SMC syncs back for `Q[-1][pc]`!),
    //    and the 4 lazy constant column tables. Snapshot pristine pre-Pass-1 columns once per proto
    //    so refinement passes never re-read stale/corrupted SMC mutations from an earlier pass!
    let mut cols: [Vec<i64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut int_col_tables: [Option<Rc<RefCell<LuaTable>>>; 4] = [None, None, None, None];
    for c in 0..4 {
        if let Some(aidx) = roles.int_col_arg_idx[c] {
            if let Some(v) = cap.factory_args.get(aidx) {
                cols[c] = extract_int_col(v);
                if let Val::Table(t) = v {
                    int_col_tables[c] = Some(t.clone());
                }
            }
        }
    }
    let is_relift = pristine_cols.contains_key(&proto_id);
    if !is_relift {
        pristine_cols.insert(proto_id, cols.clone());
    }
    let mut const_cols: [Option<Rc<RefCell<LuaTable>>>; 4] = [None, None, None, None];
    for c in 0..4 {
        if let Some(aidx) = roles.const_col_arg_idx[c] {
            if let Some(Val::Table(t)) = cap.factory_args.get(aidx) {
                const_cols[c] = Some(t.clone());
            }
        }
    }

    // 2. Extract chunk table
    let chunk_tbl: Option<Rc<RefCell<LuaTable>>> = roles.chunk_arg_idx.and_then(|aidx| {
        if let Some(Val::Table(t)) = cap.factory_args.get(aidx) {
            Some(t.clone())
        } else {
            None
        }
    });
    let chunk_id: u64 = chunk_tbl.as_ref().map(|t| t.borrow().id).unwrap_or(0);

    // 3. Determine initial dispatcher ID and entry PC
    let entry_pc: usize = roles
        .entry_pc_arg_idx
        .and_then(|aidx| cap.factory_args.get(aidx)?.as_i64())
        .map(|n| n.max(1) as usize)
        .unwrap_or(1);

    let init_disp: u32 = {
        let from_arg = roles
            .init_disp_arg_idx
            .and_then(|aidx| cap.factory_args.get(aidx)?.as_i64())
            .map(|n| n as u32);
        if let Some(d) = from_arg {
            if factory.dispatchers.contains_key(&d) {
                d
            } else if factory.dispatchers.contains_key(&0) {
                0
            } else {
                factory.dispatchers.keys().copied().next().unwrap_or(0)
            }
        } else if factory.dispatchers.contains_key(&0) {
            0
        } else {
            factory.dispatchers.keys().copied().next().unwrap_or(0)
        }
    };

    if std::env::var("LURAPH_DBG_C2_ERR").is_ok() && proto_id == 168 {
        eprintln!("[DBG PID168 BUILD] init_disp={} entry_pc={} raw_init={:?} raw_entry={:?} disps={:?}", init_disp, entry_pc, roles.init_disp_arg_idx.and_then(|i| cap.factory_args.get(i)), roles.entry_pc_arg_idx.and_then(|i| cap.factory_args.get(i)), factory.dispatchers.keys().collect::<Vec<_>>());
    }
    // 4. Determine initial KeyH / KeyL from either Style A (`keys` table) or Style B (Level-2 args)
    let mut init_keys: [Option<u32>; 3] = init_keys_override.unwrap_or([None, None, None]);
    if let Some(karg) = roles.keys_arg_idx {
        if let Some(Val::Table(kt)) = cap.factory_args.get(karg) {
            let kb = kt.borrow();
            if init_keys[0].is_none() {
                if let Some(v0) = kb.raw_get_int(1).as_i64() {
                    init_keys[0] = Some(v0 as u32);
                }
            }
            if init_keys[1].is_none() {
                if let Some(v1) = kb.raw_get_int(2).as_i64() {
                    init_keys[1] = Some(v1 as u32);
                }
            }
        }
    }
    let mut disp_shadow_init_keys: Vec<(u32, u32)> = Vec::new();
    {
        let l2_args_opt = cap
            .upval_args
            .as_deref()
            .or_else(|| proto_l2_args.get(&proto_id).map(|v| v.as_slice()));
        if let Some(l2_args) = l2_args_opt {
            for kidx in 0..3 {
                if init_keys[kidx].is_none() {
                    if let Some(aidx) = roles.key_l2_arg_idx[kidx] {
                        if let Some(v) = l2_args.get(aidx).and_then(|x| x.as_i64()) {
                            init_keys[kidx] = Some(v as u32);
                        }
                    }
                }
            }
            for sh in &roles.disp_shadow_keys {
                if let Some(v) = l2_args.get(sh.l2_arg_idx).and_then(|x| x.as_i64()) {
                    disp_shadow_init_keys.push((sh.disp_id, v as u32));
                    if sh.disp_id == init_disp && init_keys[0].is_none() {
                        init_keys[0] = Some(v as u32);
                    }
                }
            }
        }
    }
    // 5. Phase A: Key-aware multi-dispatcher worklist decode & static SMC execution.
    //    Iterates a bounded local fixed point (up to 5 passes) ONLY when a proto has `For*Step`
    //    loops and unresolved keys/unlifted ops, preserving loop-invariant (and inductively
    //    constant) registers across sequentially unlocked `ForNumStep`/`ForGenStep` loops.
    let mut for_loop_written: FxHashMap<(u32, usize), (FxHashSet<u32>, bool)> = FxHashMap::default();
    let mut prev_decoded_for: FxHashMap<(u32, usize), DecodedSite> = FxHashMap::default();
    let mut decoded: FxHashMap<(u32, usize), DecodedSite> = FxHashMap::default();
    let mut jump_targets: BTreeSet<(u32, usize)> = BTreeSet::new();
    let mut discovered_protos: Vec<ProtoId> = Vec::new();
    let mut actual_entry: (u32, usize) = (init_disp, entry_pc);

    for local_pass in 0..5 {
        if is_relift || local_pass > 0 {
            if let Some(pcols) = pristine_cols.get(&proto_id) {
                cols = pcols.clone();
            }
            let max_len = cols.iter().map(|c| c.len()).max().unwrap_or(0);
            if max_len > 1 {
                sync_int_cols_to_tables(&cols, &int_col_tables, 1, max_len);
            }
        }
        if local_pass > 0 {
            *observed_captures = CaptureObs::default();
        }
        decoded.clear();
        jump_targets.clear();
        discovered_protos.clear();
        actual_entry = (init_disp, entry_pc);

        let mut visited_states: FxHashSet<(u32, usize, [Option<u32>; 3])> = FxHashSet::default();
        let mut indirect_targets: FxHashMap<(u32, usize), Vec<(i64, u32, usize)>> = FxHashMap::default();
        let mut unresolved_ij_sites: FxHashSet<(u32, usize)> = FxHashSet::default();
        let mut reprop_counts: FxHashMap<(u32, usize), u8> = FxHashMap::default();
        let mut deferred_merges: Vec<(u32, usize, [Option<u32>; 3], RegState)> = Vec::new();
        let mut deferred_counts: FxHashMap<(u32, usize), u8> = FxHashMap::default();
        let mut site_entry_consts: FxHashMap<(u32, usize), Vec<(u32, i64)>> = FxHashMap::default();
        let mut site_entry_truthy: FxHashMap<(u32, usize), Vec<(u32, bool)>> = FxHashMap::default();
        let mut folded_cond_sites: Vec<FoldedCondRec> = Vec::new();
        let mut folded_cond_regs: FxHashSet<u32> = FxHashSet::default();
        let mut visit_counts: FxHashMap<(u32, usize), usize> = FxHashMap::default();
        let mut xorshift_done: FxHashSet<usize> = FxHashSet::default();
        let mut xorshift_ranges: Vec<(usize, usize, usize, i32)> = Vec::new();
        let mut xorshift_orig: FxHashMap<(usize, usize), [Vec<i64>; 4]> = FxHashMap::default();
        let mut next_temp_reg: u32 = 100_000;
        let mut entry_locked = false;
        let mut had_for_step = false;
        let mut had_missing_key = false;
        let mut had_uncomputed_for = false;

        let mut queue: VecDeque<WorkItem> = VecDeque::new();
        jump_targets.insert((init_disp, entry_pc));
        queue.push_back(WorkItem {
            disp_id: init_disp,
            pc: entry_pc,
            keys: init_keys,
            state: RegState::default(),
            pred: None,
            forward_depth: 0,
        });

        let mut total_steps = 0usize;
        let dbg_slow_proto = std::env::var("LURAPH_DBG_SLOW").is_ok();
        let t_pass = std::time::Instant::now();

        while let Some(mut item) = queue.pop_front() {
        // Straight-line run along fallthrough edges for optimal SMC ordering & constant propagation
        loop {
            total_steps += 1;
            if dbg_slow_proto && total_steps % 2000 == 0 {
                eprintln!("[SLOW REG] pid={} pass={} steps={} q={} vis={} dec={} tbls={} const_steps={} ms={}", proto_id, local_pass, total_steps, queue.len(), visited_states.len(), decoded.len(), item.state.table_store.len(), stats.const_eval_steps, t_pass.elapsed().as_millis());
            }
            if total_steps > MAX_INSTRS_PER_PROTO {
                break;
            }
            let disp_id = item.disp_id;
            let pc = item.pc;
            if let Some(hk) = fallback_hints.and_then(|h| h.dyn_keys.get(&(proto_id, pc))) {
                for k in 0..3 {
                    if item.keys[k].is_none() {
                        item.keys[k] = hk[k];
                    }
                }
            }

            let Some(disp) = factory
                .dispatchers
                .get(&disp_id)
                .or_else(|| factory.dispatchers.get(&crate::vm::UNRESOLVED_DISP_ID))
            else {
                stats.smc_errors.push(format!(
                    "proto#{}: unknown dispatcher {} at pc {}",
                    proto_id, disp_id, pc
                ));
                break;
            };
            let op_col = disp.op_col as usize;
            if pc == 0 || pc >= cols[op_col].len() {
                stats.smc_errors.push(format!(
                    "proto#{} disp={}: pc={} out of range (len={})",
                    proto_id, disp_id, pc, cols[op_col].len()
                ));
                break;
            }
            if item.forward_depth >= MAX_FORWARD_DEPTH {
                stats.smc_errors.push(format!(
                    "proto#{} disp={}: forward_depth limit hit at pc={}",
                    proto_id, disp_id, pc
                ));
                break;
            }

            // Resolve DynamicOpUnpack loop in-place at `pc` before reading final handler
            let mut unpack_iters = 0usize;
            let mut smc_halted = false;
            loop {
                let raw_op = cols[op_col][pc] as u32;
                let Some(sem) = disp.get_handler(raw_op) else {
                    break;
                };
                if let VmHandlerSemantics::DynamicOpUnpack {
                    key_idx,
                    key_init_disp,
                    packed_col,
                    split_mode,
                    patches,
                } = sem
                {
                    if unpack_iters >= MAX_DYNAMIC_UNPACK_ITERS {
                        stats.smc_errors.push(format!(
                            "proto#{}: dynamic unpack exceeded {} iters at disp={} pc={}",
                            proto_id, MAX_DYNAMIC_UNPACK_ITERS, disp_id, pc
                        ));
                        smc_halted = true;
                        break;
                    }
                    if item.keys[*key_idx as usize].is_none() {
                        if let Some(&hk) =
                            fallback_hints.and_then(|h| h.dyn_keys.get(&(proto_id, pc)))
                        {
                            if item.keys[0].is_none() {
                                item.keys[0] = hk[0];
                            }
                            if item.keys[1].is_none() {
                                item.keys[1] = hk[1];
                            }
                        }
                    }
                    let mut eff_keys = item.keys;
                    let eff_key_idx = if *key_init_disp {
                        eff_keys[0] = Some(init_disp as u32);
                        0
                    } else {
                        *key_idx
                    };
                    match apply_dynamic_unpack(
                        &mut cols,
                        pc,
                        eff_key_idx,
                        *packed_col,
                        *split_mode,
                        patches,
                        eff_keys,
                    ) {
                        Ok(()) => {
                            sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                            stats.smc_dyn_unpacks += 1;
                            unpack_iters += 1;
                            continue;
                        }
                        Err(e) => {
                            had_missing_key = true;
                            stats.smc_errors.push(format!(
                                "proto#{} disp={} pc={}: {}",
                                proto_id, disp_id, pc, e
                            ));
                            smc_halted = true;
                            break;
                        }
                    }
                }
                break;
            }
            if smc_halted {
                if item.forward_depth > 0 {
                    if let Some(pred) = item.pred {
                        retarget_pred_edge(&mut decoded, pred, (disp_id, pc));
                    } else if !entry_locked {
                        actual_entry = (disp_id, pc);
                        entry_locked = true;
                    }
                    jump_targets.insert((disp_id, pc));
                }
                // DynamicOpUnpack with a runtime-only key cannot be decoded statically (these are
                // key-gated anti-tamper paths whose key derives from external/runtime values).
                // Represent the site as an opaque block end instead of an unlifted handler op;
                // never clobber a site that another path already decoded successfully.
                if decoded
                    .get(&(disp_id, pc))
                    .map_or(true, |site| site.is_unlifted)
                {
                    decoded.insert(
                        (disp_id, pc),
                        DecodedSite {
                            ops: Vec::new(),
                            term: RawEdgeTerm::Unreachable,
                            is_unlifted: false,
                            is_nop: true,
                        },
                    );
                }
                break;
            }

            let opcode = cols[op_col][pc] as u32;
            let Some(sem) = disp.get_handler(opcode) else {
                if item.forward_depth > 0 {
                    if let Some(pred) = item.pred {
                        retarget_pred_edge(&mut decoded, pred, (disp_id, pc));
                    } else if !entry_locked {
                        actual_entry = (disp_id, pc);
                        entry_locked = true;
                    }
                    jump_targets.insert((disp_id, pc));
                    item.forward_depth = 0;
                }
                if !visited_states.insert((disp_id, pc, item.keys)) {
                    break;
                }
                let note = format!("no handler for disp={} op={}", disp_id, opcode);
                stats.smc_errors.push(format!(
                    "proto#{} disp={} pc={}: {}",
                    proto_id, disp_id, pc, note
                ));
                // The opcode is outside the dispatcher's handler table. For xorshift/SMC-gated
                // blocks this is a runtime-key mismatch rather than a missing lift. Keep the CFG
                // flowing as an opaque no-op site instead of emitting an unlifted handler marker;
                // preserve any site another path already decoded successfully.
                if decoded
                    .get(&(disp_id, pc))
                    .map_or(true, |site| site.is_unlifted)
                {
                    decoded.insert(
                        (disp_id, pc),
                        DecodedSite {
                            ops: Vec::new(),
                            term: RawEdgeTerm::Fallthrough(disp_id, pc + 1),
                            is_unlifted: false,
                            is_nop: true,
                        },
                    );
                }
                item.pred = Some(PredEdge::Fallthrough(disp_id, pc));
                item.pc = pc + 1;
                continue;
            };

            match sem {
                VmHandlerSemantics::DynamicOpUnpack { .. } => break,
                // ---- Transparent forwarders: NEVER blocked by `visited_states`, carry `item.pred` straight through! ----
                VmHandlerSemantics::Nop => {
                    item.forward_depth += 1;
                    item.pc = pc + 1;
                }
                VmHandlerSemantics::DispatchSwitch {
                    disp_col,
                    pc_col,
                    pc_add,
                } => {
                    let new_disp = *cols[*disp_col as usize].get(pc).unwrap_or(&0) as u32;
                    let new_pc = (*cols[*pc_col as usize].get(pc).unwrap_or(&0) + *pc_add).max(0) as usize;
                    if let Some(&(_, k0)) = disp_shadow_init_keys.iter().find(|&&(d, _)| d == new_disp) {
                        item.keys[0] = Some(k0);
                    }
                    item.forward_depth += 1;
                    item.disp_id = new_disp;
                    item.pc = new_pc;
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
                    let dbg_bxs = std::env::var("LURAPH_DBG_C2_ERR").is_ok() && proto_id == 168;
                    if dbg_bxs {
                        eprintln!("[DBG BXS] pid={} disp={} pc={} keys={:?} start_col={} start_add={} len_col={} len_off={} seed_off={} seed={:?} shifts={:?} before789={:?}", proto_id, disp_id, pc, item.keys, start_col, start_add, len_col, len_off, seed_off, seed_source, col_shifts, cols[3].get(789));
                    }
                    if !xorshift_done.contains(&pc) {
                        if let Err(e) = resolve_seed(*seed_source, &cols, pc, item.keys) {
                            static DBG_KEYS_XS: OnceLock<bool> = OnceLock::new();
                            if *DBG_KEYS_XS.get_or_init(|| std::env::var("LURAPH_DBG_KEYS").is_ok()) && proto_id == 45 {
                                let regs: Vec<(u32, i64)> = item.state.consts.iter().map(|(&r, &v)| (r, v)).filter(|(r, _)| *r <= 24).collect();
                                eprintln!("[DBG XS-FAIL] disp={} pc={} keys={:?} seed={:?} regs={:?}", disp_id, pc, item.keys, seed_source, regs);
                            }
                            had_missing_key = true;
                            stats.smc_errors.push(format!(
                                "proto#{} disp={} pc={}: {}",
                                proto_id, disp_id, pc, e
                            ));
                            break;
                        }
                        let start_raw = cols[*start_col as usize].get(pc).copied().unwrap_or(-1);
                        let len_raw = cols[*len_col as usize].get(pc).copied().unwrap_or(-1);
                        let max_col_len = cols.iter().map(|c| c.len()).max().unwrap_or(0);
                        let preview_range = if start_raw >= 0 && len_raw >= 0 {
                            let s = (start_raw + *start_add).max(0) as usize;
                            let l = len_raw as usize;
                            if s < max_col_len && l <= max_col_len {
                                Some((s, s.saturating_add(l).min(max_col_len)))
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        // Guard against double-XORing an ALREADY-decrypted exact same range from a
                        // dead sibling opaque-predicate branch, while STILL allowing nested inner
                        // XorshiftBlockDecrypt on proper sub-ranges and true double-layer stacking!
                        let exact_idx = preview_range.and_then(|(ps, pe)| {
                            if pe <= ps {
                                return None;
                            }
                            xorshift_ranges
                                .iter()
                                .position(|&(os, oe, op_pc, _)| op_pc != pc && os == ps && oe == pe)
                        });

                        if let Some(oidx) = exact_idx {
                            let (os, oe, _, _) = xorshift_ranges[oidx];
                            let cur_score = score_decrypted_slice(&cols, os, oe, factory);
                            let mut best_choice: Option<([Vec<i64>; 4], i32)> = None;

                            // Candidate A: Replace prior decryption starting from original snapshot
                            if let Some(orig_slice) = xorshift_orig.get(&(os, oe)) {
                                let mut cand_replace = cols.clone();
                                for c in 0..4 {
                                    if oe <= cand_replace[c].len() && orig_slice[c].len() == oe - os {
                                        cand_replace[c][os..oe].copy_from_slice(&orig_slice[c]);
                                    }
                                }
                                match apply_xorshift29(
                                    &mut cand_replace,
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
                                    item.keys,
                                ) {
                                    Ok((s, e)) => {
                                        xorshift_done.insert(pc);
                                        let sc = score_decrypted_slice(&cand_replace, s, e, factory);
                                        if sc > cur_score {
                                            best_choice = Some((cand_replace, sc));
                                        }
                                    }
                                    Err(e) => {
                                        if e.contains("missing KeyReg") {
                                            had_missing_key = true;
                                        }
                                    }
                                }
                            }

                            // Candidate B: Stack second Xorshift layer on top of current `cols`
                            {
                                let mut cand_stack = cols.clone();
                                if let Ok((s, e)) = apply_xorshift29(
                                    &mut cand_stack,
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
                                    item.keys,
                                ) {
                                    xorshift_done.insert(pc);
                                    let sc = score_decrypted_slice(&cand_stack, s, e, factory);
                                    let best_sc = best_choice.as_ref().map(|x| x.1).unwrap_or(cur_score);
                                    if sc > best_sc {
                                        best_choice = Some((cand_stack, sc));
                                    }
                                }
                            }

                            if let Some((winner_cols, winner_sc)) = best_choice {
                                cols = winner_cols;
                                xorshift_ranges[oidx] = (os, oe, pc, winner_sc);
                                sync_int_cols_to_tables(&cols, &int_col_tables, os, oe);
                                sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                                stats.smc_xorshifts += 1;
                                for ctbl in const_cols.iter().flatten() {
                                    let mut tb = ctbl.borrow_mut();
                                    let tbl_id = tb.id;
                                    let is_lazy = tb.metatable.is_some()
                                        && matches!(tb.raw_get_int(-1), Val::Table(_));
                                    for target_pc in os..oe {
                                        failed_consts.remove(&(tbl_id, target_pc));
                                        if is_lazy
                                            && !matches!(
                                                tb.raw_get_int(target_pc as i64),
                                                Val::Nil | Val::Closure(_) | Val::Table(_)
                                            )
                                        {
                                            let _ = tb.raw_set(Val::Num(target_pc as f64), Val::Nil);
                                        }
                                    }
                                }
                                let keys_to_drop: Vec<(u32, usize)> = decoded
                                    .keys()
                                    .copied()
                                    .filter(|&(_, p)| p >= os && p < oe)
                                    .collect();
                                if !keys_to_drop.is_empty() {
                                    for k in keys_to_drop {
                                        decoded.remove(&k);
                                        visit_counts.remove(&k);
                                    }
                                    visited_states.retain(|&(_, p, _)| !(p >= os && p < oe));
                                }
                            }
                        } else {
                            let (orig_snap, before_sc_opt): (Option<[Vec<i64>; 4]>, Option<i32>) =
                                preview_range
                                    .and_then(|(ps, pe)| {
                                        if pe > ps {
                                            let bsc = score_decrypted_slice(&cols, ps, pe, factory);
                                            let snap = std::array::from_fn(|c| {
                                                if pe <= cols[c].len() {
                                                    cols[c][ps..pe].to_vec()
                                                } else {
                                                    Vec::new()
                                                }
                                            });
                                            Some((Some(snap), Some(bsc)))
                                        } else {
                                            None
                                        }
                                    })
                                    .unwrap_or((None, None));
                            match apply_xorshift29(
                                &mut cols,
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
                                item.keys,
                            ) {
                                Ok((s, e)) => {
                                    xorshift_done.insert(pc);
                                    let already_valid_decoded = decoded
                                        .iter()
                                        .any(|(&(_, p), site)| p >= s && p < e && !site.is_unlifted);
                                    let after_sc = if e > s {
                                        score_decrypted_slice(&cols, s, e, factory)
                                    } else {
                                        0
                                    };
                                    static DBG_PID_XS: OnceLock<Option<usize>> = OnceLock::new();
                                    if *DBG_PID_XS.get_or_init(|| {
                                        std::env::var("LURAPH_DBG_PID").ok().and_then(|x| x.parse().ok())
                                    }) == Some(proto_id) {
                                        let lim = e.min(s + 6);
                                        let after_cols: Vec<[i64; 4]> = (s..lim)
                                            .map(|p| [
                                                cols[0].get(p).copied().unwrap_or(0),
                                                cols[1].get(p).copied().unwrap_or(0),
                                                cols[2].get(p).copied().unwrap_or(0),
                                                cols[3].get(p).copied().unwrap_or(0),
                                            ])
                                            .collect();
                                        let before_cols: Vec<[i64; 4]> = orig_snap
                                            .as_ref()
                                            .map(|sn| {
                                                (0..(lim - s))
                                                    .map(|i| [
                                                        sn[0].get(i).copied().unwrap_or(0),
                                                        sn[1].get(i).copied().unwrap_or(0),
                                                        sn[2].get(i).copied().unwrap_or(0),
                                                        sn[3].get(i).copied().unwrap_or(0),
                                                    ])
                                                    .collect()
                                            })
                                            .unwrap_or_default();
                                        eprintln!(
                                            "[DBG XS] pid={} disp={} pc={} range={}..{} keys={:?} before_sc={:?} after_sc={} already_valid={} before={:?} after={:?}",
                                            proto_id, disp_id, pc, s, e, item.keys, before_sc_opt, after_sc, already_valid_decoded, before_cols, after_cols
                                        );
                                    }
                                    if e > s
                                        && already_valid_decoded
                                        && before_sc_opt.map_or(false, |bsc| after_sc < bsc)
                                    {
                                        if let Some(ref snap) = orig_snap {
                                            for c in 0..4 {
                                                if e <= cols[c].len() && snap[c].len() == e - s {
                                                    cols[c][s..e].copy_from_slice(&snap[c]);
                                                }
                                            }
                                        }
                                        sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                                    } else {
                                        sync_int_cols_to_tables(&cols, &int_col_tables, s, e);
                                        sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                                        stats.smc_xorshifts += 1;
                                        if e > s {
                                            if let Some(snap) = orig_snap {
                                                xorshift_orig.entry((s, e)).or_insert(snap);
                                            }
                                            xorshift_ranges.push((s, e, pc, after_sc));
                                            // Clear any stale cached lazy primitives decoded prior to Xorshift
                                            // decryption (NEVER wipe pre-populated Val::Closure / Val::Table!)
                                            for ctbl in const_cols.iter().flatten() {
                                                let mut tb = ctbl.borrow_mut();
                                                let tbl_id = tb.id;
                                                let is_lazy = tb.metatable.is_some()
                                                    && matches!(tb.raw_get_int(-1), Val::Table(_));
                                                for target_pc in s..e {
                                                    failed_consts.remove(&(tbl_id, target_pc));
                                                    if is_lazy
                                                        && !matches!(
                                                            tb.raw_get_int(target_pc as i64),
                                                            Val::Nil | Val::Closure(_) | Val::Table(_)
                                                        )
                                                    {
                                                        let _ = tb.raw_set(
                                                            Val::Num(target_pc as f64),
                                                            Val::Nil,
                                                        );
                                                    }
                                                }
                                            }
                                            let mut any_prev = false;
                                            let keys_to_drop: Vec<(u32, usize)> = decoded
                                                .keys()
                                                .copied()
                                                .filter(|&(_, p)| p >= s && p < e)
                                                .collect();
                                            for k in keys_to_drop {
                                                decoded.remove(&k);
                                                visit_counts.remove(&k);
                                                any_prev = true;
                                            }
                                            if any_prev {
                                                visited_states
                                                    .retain(|&(_, p, _)| !(p >= s && p < e));
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    let is_miss = e.contains("missing KeyReg");
                                    if is_miss {
                                        had_missing_key = true;
                                    }
                                    stats.smc_errors.push(format!(
                                        "proto#{} disp={} pc={}: {}",
                                        proto_id, disp_id, pc, e
                                    ));
                                    // If `pc + 1` itself sits inside the still-encrypted block, halt
                                    // this path instead of decoding encrypted bytes as garbage ops!
                                    if is_miss
                                        && preview_range
                                            .map_or(false, |(s, e)| pc + 1 >= s && pc + 1 < e)
                                    {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    item.forward_depth += 1;
                    item.pc = ((pc as i64) + 1 + (*pc_extra_advance as i64)).max(0) as usize;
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
                    let prev_dec_len = decrypted_consts.len();
                    match apply_lazy_buf_xor(
                        &mut cols,
                        pc,
                        chunk_tbl.as_ref(),
                        *const_id_col,
                        *key_source,
                        *packed_shift8,
                        *off_slot,
                        *buf_slot,
                        *magic_xor,
                        *varint,
                        patches,
                        item.keys,
                        decrypted_consts,
                    ) {
                        Err(e) => {
                            stats.smc_errors.push(format!(
                                "proto#{} disp={} pc={}: {}",
                                proto_id, disp_id, pc, e
                            ));
                        }
                        Ok(cid) => {
                            const_pool_cache.invalidate_cid(chunk_id, cid);
                            if let Some(ref mut vm) = vm {
                                vm.decrypted_consts.insert((chunk_id, cid));
                            }
                            if decrypted_consts.len() > prev_dec_len {
                                failed_consts.clear();
                            }
                            sync_int_cols_to_tables(&cols, &int_col_tables, pc, pc + 1);
                            stats.smc_lazy_xors += 1;
                        }
                    }
                    item.forward_depth += 1;
                    item.pc = pc + 1;
                }
                VmHandlerSemantics::Unlifted(note) => {
                    if note.starts_with("unsupported if inside handler") {
                        if decoded
                            .get(&(disp_id, pc))
                            .map_or(true, |site| site.is_unlifted)
                        {
                            decoded.insert(
                                (disp_id, pc),
                                DecodedSite {
                                    ops: Vec::new(),
                                    term: RawEdgeTerm::Fallthrough(disp_id, pc + 1),
                                    is_unlifted: false,
                                    is_nop: true,
                                },
                            );
                        }
                        item.pred = Some(PredEdge::Fallthrough(disp_id, pc));
                        item.pc = pc + 1;
                        continue;
                    }
                    if item.forward_depth > 0 {
                        if let Some(pred) = item.pred {
                            retarget_pred_edge(&mut decoded, pred, (disp_id, pc));
                        } else if !entry_locked {
                            actual_entry = (disp_id, pc);
                            entry_locked = true;
                        }
                        jump_targets.insert((disp_id, pc));
                        item.forward_depth = 0;
                    }
                    if !visited_states.insert((disp_id, pc, item.keys)) {
                        break;
                    }
                    if stats.unlifted_details.len() < 32 {
                        stats.unlifted_details.push(format!(
                            "proto#{} [{}] disp={} op={} pc={}: {}",
                            proto_id, cap.factory_key, disp_id, opcode, pc, note
                        ));
                    }
                    decoded.insert(
                        (disp_id, pc),
                        DecodedSite {
                            ops: vec![IrOp::Unlifted {
                                disp: disp_id,
                                opcode,
                                pc,
                                note: note.clone(),
                            }],
                            term: RawEdgeTerm::Fallthrough(disp_id, pc + 1),
                            is_unlifted: true,
                            is_nop: false,
                        },
                    );
                    item.pred = Some(PredEdge::Fallthrough(disp_id, pc));
                    item.pc = pc + 1;
                }
                VmHandlerSemantics::Generic {
                    ops: tmpl_ops,
                    term: tmpl_term,
                    pc_extra_advance,
                } => {
                    // Fast transparent check BEFORE touching `visited_states`:
                    // 1) Pure unconditional `Jump` (no ops) -> forward directly!
                    if tmpl_ops.is_empty() {
                        if let TmplTerm::Jump(ref tgt_tv) = tmpl_term {
                            let tgt_pc = {
                                let mut dummy = Vec::new();
                                let mut c2 = InstCtx {
                                    pc,
                                    chunk_id,
                                    cols: &cols,
                                    const_cols: &const_cols,
                                    session,
                                    vm: vm.as_deref_mut(),
                                    proto_l2_args,
                                    failed_consts,
                                    const_pool_cache,
                                    stats,
                                    discovered_protos: &mut discovered_protos,
                                    next_temp_reg: &mut next_temp_reg,
                                    out_ops: &mut dummy,
                                };
                                (c2.eval_const_i64(tgt_tv).unwrap_or(-1) + 1).max(0) as usize
                            };
                            item.forward_depth += 1;
                            item.pc = tgt_pc;
                            continue;
                        }
                        // 2) Pure `JumpReg(reg)` with known constant register -> forward directly
                        //    ONLY when this site has not already been recorded in `decoded` (e.g. as an
                        //    unresolved IndirectJump waiting for a later path/deferred merge to wire it).
                        if !decoded.contains_key(&(disp_id, pc)) {
                            if let TmplTerm::JumpReg(ref r_tv) = tmpl_term {
                                let reg = {
                                    let mut dummy = Vec::new();
                                    let mut c2 = InstCtx {
                                        pc,
                                        chunk_id,
                                        cols: &cols,
                                        const_cols: &const_cols,
                                        session,
                                        vm: vm.as_deref_mut(),
                                        proto_l2_args,
                                        failed_consts,
                                        const_pool_cache,
                                        stats,
                                        discovered_protos: &mut discovered_protos,
                                        next_temp_reg: &mut next_temp_reg,
                                        out_ops: &mut dummy,
                                    };
                                    c2.eval_u32(r_tv)
                                };
                                if let Some(tgts) =
                                    resolve_jump_reg_targets(reg, &item.state, &item.keys)
                                {
                                    if tgts.len() == 1 {
                                        let tgt_pc = (tgts[0] + 1).max(0) as usize;
                                        item.forward_depth += 1;
                                        item.pc = tgt_pc;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    // Instantiate ops and terminator
                    let mut out_ops = Vec::with_capacity(tmpl_ops.len());
                    let mut ctx = InstCtx {
                        pc,
                        chunk_id,
                        cols: &cols,
                        const_cols: &const_cols,
                        session,
                        vm: vm.as_deref_mut(),
                        proto_l2_args,
                        failed_consts,
                        const_pool_cache,
                        stats,
                        discovered_protos: &mut discovered_protos,
                        next_temp_reg: &mut next_temp_reg,
                        out_ops: &mut out_ops,
                    };
                    for top in tmpl_ops {
                        ctx.inst_op(top);
                    }
                    let fallthrough_pc = ((pc as i64) + 1 + (*pc_extra_advance as i64)).max(0) as usize;
                    let raw_term = ctx.inst_term(
                        tmpl_term,
                        disp_id,
                        fallthrough_pc,
                        &item.state.consts,
                    );

                    // 3) Pure CondJump with statically decidable condition (CFF dispatch tree or opaque predicate!) -> forward directly!
                    if out_ops.is_empty() {
                        if let RawEdgeTerm::CondJump {
                            ref cond,
                            then_target,
                            else_target,
                        } = raw_term
                        {
                            if cond_is_luau_noreturn(cond, &item.state) {
                                decoded.insert(
                                    (disp_id, pc),
                                    DecodedSite {
                                        ops: Vec::new(),
                                        term: RawEdgeTerm::Unreachable,
                                        is_unlifted: false,
                                        is_nop: false,
                                    },
                                );
                                break;
                            }
                            if let Some(const_branch) = eval_const_cond(cond, &item.state, &item.keys) {
                                dbg_folded += 1;
                                static DBG_FOLD_PID: OnceLock<Option<usize>> = OnceLock::new();
                                let dbg_fold = *DBG_FOLD_PID.get_or_init(|| {
                                    std::env::var("LURAPH_DBG_FOLD_PID").ok().and_then(|s| s.parse().ok())
                                }) == Some(proto_id);
                                if (dbg_cfg && dbg_folded <= 120) || dbg_fold {
                                    let regs: Vec<(u32, i64)> = item.state.consts.iter().map(|(&r, &v)| (r, v)).filter(|(r, _)| *r <= 24).collect();
                                    eprintln!("[DBG FOLD] pid={} disp={} pc={} cond={:?} branch={} then={:?} else={:?} keys={:?} regs={:?}", proto_id, disp_id, pc, cond, const_branch, then_target, else_target, item.keys, regs);
                                }
                                let chosen = if const_branch { then_target } else { else_target };
                                if folded_cond_sites.len() < 256 {
                                    let cregs = collect_cond_dep_regs(cond, &[], &item.state);
                                    if !cregs.is_empty() {
                                        for &r in &cregs {
                                            folded_cond_regs.insert(r);
                                        }
                                        folded_cond_sites.push(FoldedCondRec {
                                            disp_id,
                                            pc,
                                            pred: item.pred,
                                            regs: cregs,
                                            cond: cond.clone(),
                                            then_target,
                                            else_target,
                                            chosen,
                                            keys: item.keys,
                                            ops: Vec::new(),
                                            state_before: item.state.clone(),
                                            is_transparent: true,
                                            unfolded: false,
                                        });
                                    }
                                }
                                item.forward_depth += 1;
                                item.disp_id = chosen.0;
                                item.pc = chosen.1;
                                continue;
                            }
                        }
                    }

                    // 4) Obfuscated unconditional jump stub: `Move { dst: r, src: Const(Num(tgt)) }`
                    // immediately followed (via 0..4 Nop/Jump steps) by `JumpReg(r)`!
                    // Treat as a transparent forwarder straight to `tgt + 1` so CFF state trees
                    // routed through `r86 = NEXT; goto r86` never block distinct CFF state values!
                    if out_ops.len() == 1 {
                        if let IrOp::Move {
                            dst: jreg,
                            src: IrVal::Const(ConstVal::Num(n)),
                        } = &out_ops[0]
                        {
                            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 {
                                let next_after = match raw_term {
                                    RawEdgeTerm::Fallthrough(nd, np) | RawEdgeTerm::Jump(nd, np)
                                        if nd == disp_id =>
                                    {
                                        Some(np)
                                    }
                                    _ => None,
                                };
                                if let Some(np) = next_after {
                                    if peek_reaches_jump_reg(disp, &cols, np, *jreg, 6) {
                                        let tgt_raw = *n as i64;
                                        item.state.set_const(*jreg, tgt_raw);
                                        item.forward_depth += 1;
                                        item.pc = (tgt_raw + 1).max(0) as usize;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    // We have landed on a REAL non-forwarding instruction!
                    // Retarget our predecessor straight across any forwarded Nop/Jump/CFF/JumpReg chain!
                    if item.forward_depth > 0 {
                        if let Some(pred) = item.pred {
                            retarget_pred_edge(&mut decoded, pred, (disp_id, pc));
                        } else if !entry_locked {
                            actual_entry = (disp_id, pc);
                            entry_locked = true;
                        }
                        jump_targets.insert((disp_id, pc));
                        item.forward_depth = 0;
                    } else if item.pred.is_none() && !entry_locked {
                        actual_entry = (disp_id, pc);
                        entry_locked = true;
                    }

                    // Handle multi-target JumpReg and multi-path CondJump BEFORE `visited_states` drops a second path!
                    let already_visited = !visited_states.insert((disp_id, pc, item.keys));
                    if !already_visited {
                        let ec: Vec<(u32, i64)> = item
                            .state
                            .consts
                            .iter()
                            .filter(|&(&r, _)| r < 100_000)
                            .map(|(&r, &v)| (r, v))
                            .collect();
                        if !ec.is_empty() {
                            site_entry_consts.insert((disp_id, pc), ec);
                        }
                        let et: Vec<(u32, bool)> = item
                            .state
                            .truthy
                            .iter()
                            .filter(|&(&r, _)| r < 100_000)
                            .map(|(&r, &b)| (r, b))
                            .collect();
                        if !et.is_empty() {
                            site_entry_truthy.insert((disp_id, pc), et);
                        }
                    }
                    if already_visited {
                        // 0) Loop-header / merge widening: if a second path (e.g. a loop back-edge
                        //    incrementing a counter `r = r + 1`) arrives at `(disp_id, pc)` with a
                        //    conflicting value for a register that was used to fold a reachable
                        //    `CondJump`, soundly widen those conflicting registers and unfold any
                        //    reachable folded `CondJump` whose condition is no longer constant!
                        if !folded_cond_regs.is_empty() {
                            let mut changed_regs: Vec<u32> = Vec::new();
                            if let Some(ec) = site_entry_consts.get_mut(&(disp_id, pc)) {
                                ec.retain(|&(r, v0)| {
                                    if item.state.consts.get(&r) != Some(&v0) {
                                        changed_regs.push(r);
                                        false
                                    } else {
                                        true
                                    }
                                });
                            }
                            if let Some(et) = site_entry_truthy.get_mut(&(disp_id, pc)) {
                                et.retain(|&(r, b0)| {
                                    if item.state.truthy.get(&r) != Some(&b0) {
                                        if !changed_regs.contains(&r) {
                                            changed_regs.push(r);
                                        }
                                        false
                                    } else {
                                        true
                                    }
                                });
                            }
                            if changed_regs.iter().any(|r| folded_cond_regs.contains(r)) {
                                let reachable = collect_reachable_sites(&decoded, (disp_id, pc), 256);
                                let mut retargeted_preds: FxHashSet<PredEdge> = FxHashSet::default();
                                for fc in &mut folded_cond_sites {
                                    if fc.unfolded {
                                        continue;
                                    }
                                    if !fc.regs.iter().any(|r| changed_regs.contains(r)) {
                                        continue;
                                    }
                                    let is_reach = reachable.contains(&(fc.disp_id, fc.pc))
                                        || fc
                                            .pred
                                            .map_or(false, |pe| reachable.contains(&pe.site()))
                                        || reachable.contains(&fc.chosen);
                                    if !is_reach {
                                        continue;
                                    }
                                    let mut wst = fc.state_before.clone();
                                    for &r in &changed_regs {
                                        wst.invalidate(r);
                                    }
                                    let mut wkeys = fc.keys;
                                    for op in &fc.ops {
                                        step_const_prop(
                                            op,
                                            &mut wst,
                                            &mut wkeys,
                                            proto_summaries,
                                            cur_upvals,
                                            cur_param_consts,
                                            observed_captures,
                                            outer,
                                        );
                                    }
                                    if eval_const_cond(&fc.cond, &wst, &wkeys).is_some() {
                                        continue;
                                    }
                                    fc.unfolded = true;
                                    if fc.is_transparent {
                                        if let Some(pe) = fc.pred {
                                            if retargeted_preds.insert(pe) {
                                                retarget_pred_edge(
                                                    &mut decoded,
                                                    pe,
                                                    (fc.disp_id, fc.pc),
                                                );
                                                jump_targets.insert((fc.disp_id, fc.pc));
                                                queue.push_back(WorkItem {
                                                    disp_id: fc.disp_id,
                                                    pc: fc.pc,
                                                    keys: wkeys,
                                                    state: wst,
                                                    pred: Some(pe),
                                                    forward_depth: 0,
                                                });
                                            }
                                        }
                                    } else {
                                        let other = if fc.chosen == fc.then_target {
                                            fc.else_target
                                        } else {
                                            fc.then_target
                                        };
                                        if let Some(site) = decoded.get_mut(&(fc.disp_id, fc.pc)) {
                                            site.term = RawEdgeTerm::CondJump {
                                                cond: fc.cond.clone(),
                                                then_target: fc.then_target,
                                                else_target: fc.else_target,
                                            };
                                        }
                                        jump_targets.insert(fc.then_target);
                                        jump_targets.insert(fc.else_target);
                                        let is_then = other == fc.then_target;
                                        refine_branch_cond(&mut wst, &fc.cond, is_then);
                                        queue.push_back(WorkItem {
                                            disp_id: other.0,
                                            pc: other.1,
                                            keys: wkeys,
                                            state: wst,
                                            pred: Some(if is_then {
                                                PredEdge::CondThen(fc.disp_id, fc.pc)
                                            } else {
                                                PredEdge::CondElse(fc.disp_id, fc.pc)
                                            }),
                                            forward_depth: 0,
                                        });
                                    }
                                }
                            }
                        }
                        // 1) If this site is a JumpReg and this path brings a NEW resolved target, add & explore it!
                        if let TmplTerm::JumpReg(ref r_tv) = tmpl_term {
                            for op in &out_ops {
                                step_const_prop(
                                    op,
                                    &mut item.state,
                                    &mut item.keys,
                                    proto_summaries,
                                    cur_upvals,
                                    cur_param_consts,
                                    observed_captures,
                                    outer,
                                );
                            }
                            let reg = {
                                let mut dummy = Vec::new();
                                let mut c2 = InstCtx {
                                    pc,
                                    chunk_id,
                                    cols: &cols,
                                    const_cols: &const_cols,
                                    session,
                                    vm: vm.as_deref_mut(),
                                    proto_l2_args,
                                    failed_consts,
                                    const_pool_cache,
                                    stats,
                                    discovered_protos: &mut discovered_protos,
                                    next_temp_reg: &mut next_temp_reg,
                                    out_ops: &mut dummy,
                                };
                                c2.eval_u32(r_tv)
                            };
                            if let Some(tgts) =
                                resolve_jump_reg_targets(reg, &item.state, &item.keys)
                            {
                                for tgt_raw in tgts {
                                    let tgt_pc = (tgt_raw + 1).max(0) as usize;
                                    let ent = indirect_targets.entry((disp_id, pc)).or_default();
                                    if ent.len() >= 512 {
                                        break;
                                    }
                                    if ent
                                        .iter()
                                        .any(|&(k, d, p)| k == tgt_raw && d == disp_id && p == tgt_pc)
                                    {
                                        continue;
                                    }
                                    ent.push((tgt_raw, disp_id, tgt_pc));
                                    unresolved_ij_sites.remove(&(disp_id, pc));
                                    let targets_snapshot = ent.clone();
                                    if let Some(site) = decoded.get_mut(&(disp_id, pc)) {
                                        site.term = if targets_snapshot.len() == 1 {
                                            RawEdgeTerm::Jump(disp_id, tgt_pc)
                                        } else {
                                            RawEdgeTerm::IndirectJump {
                                                reg,
                                                targets: targets_snapshot,
                                            }
                                        };
                                    }
                                    jump_targets.insert((disp_id, tgt_pc));
                                    queue.push_back(WorkItem {
                                        disp_id,
                                        pc: tgt_pc,
                                        keys: item.keys,
                                        state: item.state.clone(),
                                        pred: Some(PredEdge::Jump(disp_id, pc)),
                                        forward_depth: 0,
                                    });
                                }
                            } else if let Some(hints) = fallback_hints
                                .and_then(|h| h.jump_regs.get(&(proto_id, disp_id, pc)))
                                .filter(|h| !h.is_empty())
                            {
                                let ent = indirect_targets.entry((disp_id, pc)).or_default();
                                let mut added = Vec::new();
                                for &(tgt_raw, hint_keys) in hints {
                                    let tgt_pc = (tgt_raw + 1).max(0) as usize;
                                    if !ent
                                        .iter()
                                        .any(|&(k, d, p)| k == tgt_raw && d == disp_id && p == tgt_pc)
                                        && ent.len() < 512
                                    {
                                        ent.push((tgt_raw, disp_id, tgt_pc));
                                        added.push((tgt_pc, hint_keys));
                                    }
                                }
                                if !added.is_empty() {
                                    unresolved_ij_sites.remove(&(disp_id, pc));
                                    let targets_snapshot = ent.clone();
                                    if let Some(site) = decoded.get_mut(&(disp_id, pc)) {
                                        site.term = if targets_snapshot.len() == 1 {
                                            RawEdgeTerm::Jump(disp_id, targets_snapshot[0].2)
                                        } else {
                                            RawEdgeTerm::IndirectJump {
                                                reg,
                                                targets: targets_snapshot,
                                            }
                                        };
                                    }
                                    for (tgt_pc, hint_keys) in added {
                                        jump_targets.insert((disp_id, tgt_pc));
                                        let merged_keys = [
                                            hint_keys[0].or(item.keys[0]),
                                            hint_keys[1].or(item.keys[1]),
                                            hint_keys[2].or(item.keys[2]),
                                        ];
                                        queue.push_back(WorkItem {
                                            disp_id,
                                            pc: tgt_pc,
                                            keys: merged_keys,
                                            state: item.state.clone(),
                                            pred: Some(PredEdge::Jump(disp_id, pc)),
                                            forward_depth: 0,
                                        });
                                    }
                                }
                            }
                        } else {
                            let mut widened_other: Option<(u32, usize)> = None;
                            if let RawEdgeTerm::CondJump {
                                ref cond,
                                then_target,
                                else_target,
                            } = raw_term
                            {
                                // 2) If a previous path folded this CondJump to Jump(A), and this path takes B != A,
                                //    widen it back to CondJump and explore B!
                                if let Some(RawEdgeTerm::Jump(prev_d, prev_p)) =
                                    decoded.get(&(disp_id, pc)).map(|s| s.term.clone())
                                {
                                    let mut c2_state = item.state.clone();
                                    let mut c2_keys = item.keys;
                                    for op in &out_ops {
                                        step_const_prop(
                                            op,
                                            &mut c2_state,
                                            &mut c2_keys,
                                            proto_summaries,
                                            cur_upvals,
                                            cur_param_consts,
                                            observed_captures,
                                            outer,
                                        );
                                    }
                                    let new_choice = eval_const_cond(cond, &c2_state, &c2_keys);
                                    let other_target = match new_choice {
                                        Some(true) if then_target != (prev_d, prev_p) => Some(then_target),
                                        Some(false) if else_target != (prev_d, prev_p) => Some(else_target),
                                        None => {
                                            if then_target != (prev_d, prev_p) {
                                                Some(then_target)
                                            } else if else_target != (prev_d, prev_p) {
                                                Some(else_target)
                                            } else {
                                                None
                                            }
                                        }
                                        _ => None,
                                    };
                                    if let Some(ot) = other_target {
                                        widened_other = Some(ot);
                                        if let Some(site) = decoded.get_mut(&(disp_id, pc)) {
                                            site.term = raw_term.clone();
                                        }
                                        jump_targets.insert(then_target);
                                        jump_targets.insert(else_target);
                                        let is_then = ot == then_target;
                                        refine_branch_cond(&mut c2_state, cond, is_then);
                                        queue.push_back(WorkItem {
                                            disp_id: ot.0,
                                            pc: ot.1,
                                            keys: c2_keys,
                                            state: c2_state,
                                            pred: Some(if is_then {
                                                PredEdge::CondThen(disp_id, pc)
                                            } else {
                                                PredEdge::CondElse(disp_id, pc)
                                            }),
                                            forward_depth: 0,
                                        });
                                    }
                                }
                            }
                            // 3) If this already-visited site can reach a still-unresolved JumpReg
                            //    (e.g. a merge block or ForNumPrep/ForNumStep where branch A arrived
                            //    first with unknown registers and branch B now brings concrete values),
                            //    propagate this path's state through (bounded per site) so the JumpReg resolves!
                            if !unresolved_ij_sites.is_empty()
                                && *reprop_counts.get(&(disp_id, pc)).unwrap_or(&0) < 6
                                && reaches_unresolved_ij(&decoded, (disp_id, pc), &unresolved_ij_sites, 64)
                            {
                                *reprop_counts.entry((disp_id, pc)).or_insert(0) += 1;
                                let mut reprop_noreturn = false;
                                for op in &out_ops {
                                    if op_is_luau_noreturn(op, &item.state) {
                                        reprop_noreturn = true;
                                        break;
                                    }
                                    step_const_prop(
                                        op,
                                        &mut item.state,
                                        &mut item.keys,
                                        proto_summaries,
                                        cur_upvals,
                                        cur_param_consts,
                                        observed_captures,
                                        outer,
                                    );
                                }
                                if !reprop_noreturn {
                                    if let Some(term) = decoded.get(&(disp_id, pc)).map(|s| s.term.clone()) {
                                        match term {
                                            RawEdgeTerm::Fallthrough(nd, np) => {
                                                item.pred = None;
                                                item.forward_depth = 0;
                                                item.disp_id = nd;
                                                item.pc = np;
                                                continue;
                                            }
                                            RawEdgeTerm::Jump(nd, np) => {
                                                queue.push_back(WorkItem {
                                                    disp_id: nd,
                                                    pc: np,
                                                    keys: item.keys,
                                                    state: item.state,
                                                    pred: None,
                                                    forward_depth: 0,
                                                });
                                            }
                                            RawEdgeTerm::CondJump {
                                                ref cond,
                                                then_target,
                                                else_target,
                                            } => {
                                                if !cond_is_luau_noreturn(cond, &item.state) {
                                                    let choice = eval_const_cond(cond, &item.state, &item.keys);
                                                    let push_then = choice != Some(false)
                                                        && widened_other != Some(then_target)
                                                        && reaches_unresolved_ij(&decoded, then_target, &unresolved_ij_sites, 64);
                                                    let push_else = choice != Some(true)
                                                        && widened_other != Some(else_target)
                                                        && reaches_unresolved_ij(&decoded, else_target, &unresolved_ij_sites, 64);
                                                    if push_then {
                                                        let mut st = item.state.clone();
                                                        refine_branch_cond(&mut st, cond, true);
                                                        queue.push_back(WorkItem {
                                                            disp_id: then_target.0,
                                                            pc: then_target.1,
                                                            keys: item.keys,
                                                            state: st,
                                                            pred: None,
                                                            forward_depth: 0,
                                                        });
                                                    }
                                                    if push_else {
                                                        let mut st = item.state;
                                                        refine_branch_cond(&mut st, cond, false);
                                                        queue.push_back(WorkItem {
                                                            disp_id: else_target.0,
                                                            pc: else_target.1,
                                                            keys: item.keys,
                                                            state: st,
                                                            pred: None,
                                                            forward_depth: 0,
                                                        });
                                                    }
                                                }
                                            }
                                            RawEdgeTerm::ForNumStep {
                                                var_reg,
                                                body_target,
                                                exit_target,
                                            } => {
                                                let mut body_state = if let Some((written, has_tbl_write)) =
                                                    for_loop_written.get(&(disp_id, pc))
                                                {
                                                    let mut s = item.state.clone();
                                                    for &r in written {
                                                        if r != var_reg {
                                                            if let Some(&c) = item.state.consts.get(&r) {
                                                                if is_for_loop_inductive_const(
                                                                    (disp_id, pc),
                                                                    body_target,
                                                                    exit_target,
                                                                    r,
                                                                    c,
                                                                    written,
                                                                    *has_tbl_write,
                                                                    &item.state,
                                                                    &item.keys,
                                                                    &prev_decoded_for,
                                                                    proto_summaries,
                                                                    cur_upvals,
                                                                    cur_param_consts,
                                                                    outer,
                                                                ) {
                                                                    continue;
                                                                }
                                                            }
                                                        }
                                                        s.invalidate(r);
                                                    }
                                                    if *has_tbl_write {
                                                        s.table_store.clear();
                                                        s.table_str_store.clear();
                                                        s.table_lens.clear();
                                                        s.obj_store.clear();
                                                    }
                                                    s
                                                } else {
                                                    RegState::default()
                                                };
                                                if let Some((_, Some(la))) = item.state.for_num_stack.last() {
                                                    body_state.set_abs(var_reg, la.clone());
                                                } else {
                                                    body_state.invalidate(var_reg);
                                                }
                                                let mut exit_state = body_state.clone();
                                                exit_state.invalidate(var_reg);
                                                exit_state.for_num_stack.pop();
                                                if reaches_unresolved_ij(&decoded, body_target, &unresolved_ij_sites, 64) {
                                                    queue.push_back(WorkItem {
                                                        disp_id: body_target.0,
                                                        pc: body_target.1,
                                                        keys: item.keys,
                                                        state: body_state,
                                                        pred: None,
                                                        forward_depth: 0,
                                                    });
                                                }
                                                if reaches_unresolved_ij(&decoded, exit_target, &unresolved_ij_sites, 64) {
                                                    queue.push_back(WorkItem {
                                                        disp_id: exit_target.0,
                                                        pc: exit_target.1,
                                                        keys: item.keys,
                                                        state: exit_state,
                                                        pred: None,
                                                        forward_depth: 0,
                                                    });
                                                }
                                            }
                                            RawEdgeTerm::ForGenStep {
                                                base_reg,
                                                ref var_regs,
                                                body_target,
                                                exit_target,
                                            } => {
                                                let next_state = if let Some((written, has_tbl_write)) =
                                                    for_loop_written.get(&(disp_id, pc))
                                                {
                                                    let mut s = item.state.clone();
                                                    for &r in written {
                                                        let is_ctrl = r == base_reg
                                                            || r == base_reg.saturating_add(1)
                                                            || r == base_reg.saturating_add(2)
                                                            || var_regs.contains(&r);
                                                        if !is_ctrl {
                                                            if let Some(&c) = item.state.consts.get(&r) {
                                                                if is_for_loop_inductive_const(
                                                                    (disp_id, pc),
                                                                    body_target,
                                                                    exit_target,
                                                                    r,
                                                                    c,
                                                                    written,
                                                                    *has_tbl_write,
                                                                    &item.state,
                                                                    &item.keys,
                                                                    &prev_decoded_for,
                                                                    proto_summaries,
                                                                    cur_upvals,
                                                                    cur_param_consts,
                                                                    outer,
                                                                ) {
                                                                    continue;
                                                                }
                                                            }
                                                        }
                                                        s.invalidate(r);
                                                    }
                                                    if *has_tbl_write {
                                                        s.table_store.clear();
                                                        s.table_str_store.clear();
                                                        s.table_lens.clear();
                                                        s.obj_store.clear();
                                                    }
                                                    s
                                                } else {
                                                    RegState::default()
                                                };
                                                if reaches_unresolved_ij(&decoded, body_target, &unresolved_ij_sites, 64) {
                                                    queue.push_back(WorkItem {
                                                        disp_id: body_target.0,
                                                        pc: body_target.1,
                                                        keys: item.keys,
                                                        state: next_state.clone(),
                                                        pred: None,
                                                        forward_depth: 0,
                                                    });
                                                }
                                                if reaches_unresolved_ij(&decoded, exit_target, &unresolved_ij_sites, 64) {
                                                    queue.push_back(WorkItem {
                                                        disp_id: exit_target.0,
                                                        pc: exit_target.1,
                                                        keys: item.keys,
                                                        state: next_state,
                                                        pred: None,
                                                        forward_depth: 0,
                                                    });
                                                }
                                            }
                                            RawEdgeTerm::IndirectJump { ref targets, .. } => {
                                                for &(_, td, tp) in targets {
                                                    if reaches_unresolved_ij(&decoded, (td, tp), &unresolved_ij_sites, 64) {
                                                        queue.push_back(WorkItem {
                                                            disp_id: td,
                                                            pc: tp,
                                                            keys: item.keys,
                                                            state: item.state.clone(),
                                                            pred: None,
                                                            forward_depth: 0,
                                                        });
                                                    }
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            } else if deferred_merges.len() < 256
                                && *deferred_counts.get(&(disp_id, pc)).unwrap_or(&0) < 3
                                && (!item.state.consts.is_empty()
                                    || !item.state.abs.is_empty()
                                    || !item.state.fabs.is_empty()
                                    || !item.state.for_num_stack.is_empty()
                                    || !item.state.table_store.is_empty()
                                    || !item.state.cff5_fields.is_empty())
                            {
                                // Downstream JumpReg may still be queued behind this branch in BFS order;
                                // retain the concrete merge state and replay it once `queue` drains if any
                                // JumpReg remains unresolved.
                                *deferred_counts.entry((disp_id, pc)).or_insert(0) += 1;
                                deferred_merges.push((disp_id, pc, item.keys, item.state));
                            }
                        }
                        break;
                    }
                    let vc = visit_counts.entry((disp_id, pc)).or_insert(0);
                    if *vc >= MAX_VISITS_PER_PC {
                        break;
                    }
                    *vc += 1;

                    // Update lightweight constant, truthiness & key tracking from emitted ops
                    let state_before_ops = if matches!(raw_term, RawEdgeTerm::CondJump { .. })
                        && folded_cond_sites.len() < 256
                    {
                        Some(item.state.clone())
                    } else {
                        None
                    };
                    let mut hit_noreturn = false;
                    for op in &out_ops {
                        if op_is_luau_noreturn(op, &item.state) {
                            static DBG_NORET_PID: OnceLock<Option<usize>> = OnceLock::new();
                            if *DBG_NORET_PID.get_or_init(|| {
                                std::env::var("LURAPH_DBG_FOLD_PID").ok().and_then(|s| s.parse().ok())
                            }) == Some(proto_id)
                            {
                                eprintln!(
                                    "[DBG NORET] pid={} disp={} pc={} op={:?}",
                                    proto_id, disp_id, pc, op
                                );
                            }
                            hit_noreturn = true;
                        }
                        step_const_prop(
                            op,
                            &mut item.state,
                            &mut item.keys,
                            proto_summaries,
                            cur_upvals,
                            cur_param_consts,
                            observed_captures,
                            outer,
                        );
                        static DBG_KEYS_SK: OnceLock<bool> = OnceLock::new();
                        static DBG_PID: OnceLock<Option<u32>> = OnceLock::new();
                        let dbg_pid = *DBG_PID.get_or_init(|| std::env::var("LURAPH_DBG_PID").ok().and_then(|x| x.parse().ok()));
                        if (*DBG_KEYS_SK.get_or_init(|| std::env::var("LURAPH_DBG_KEYS").is_ok()) && proto_id == 45) || dbg_pid == Some(proto_id as u32) {
                            if let IrOp::SetKey { key_idx, val } = op {
                                let regs: Vec<(u32, i64)> = item.state.consts.iter().map(|(&r, &v)| (r, v)).filter(|(r, _)| *r <= 24).collect();
                                eprintln!("[DBG BUILDER KEY] pid={} disp={} pc={} key={} val={:?} -> keys={:?} regs={:?}", proto_id, disp_id, pc, key_idx, val, item.keys, regs);
                            }
                            if crate::opt::op_written_regs(op).contains(&7) {
                                eprintln!("[DBG REG7] disp={} pc={} op={:?} -> reg7={:?} keys={:?}", disp_id, pc, op, item.state.consts.get(&7), item.keys);
                            }
                        }
                    }

                    if hit_noreturn {
                        decoded.insert(
                            (disp_id, pc),
                            DecodedSite {
                                ops: out_ops,
                                term: RawEdgeTerm::Unreachable,
                                is_unlifted: false,
                                is_nop: false,
                            },
                        );
                        break;
                    }

                    // Handle JumpReg with non-empty ops OR unresolved target
                    if let TmplTerm::JumpReg(ref r_tv) = tmpl_term {
                        let reg = {
                            let mut dummy = Vec::new();
                            let mut c2 = InstCtx {
                                pc,
                                chunk_id,
                                cols: &cols,
                                const_cols: &const_cols,
                                session,
                                vm: vm.as_deref_mut(),
                                proto_l2_args,
                                failed_consts,
                                const_pool_cache,
                                stats,
                                discovered_protos: &mut discovered_protos,
                                next_temp_reg: &mut next_temp_reg,
                                out_ops: &mut dummy,
                            };
                            c2.eval_u32(r_tv)
                        };
                        if let Some(tgts) =
                            resolve_jump_reg_targets(reg, &item.state, &item.keys)
                        {
                            {
                                let ent = indirect_targets.entry((disp_id, pc)).or_default();
                                for tgt_raw in tgts {
                                    let tgt_pc = (tgt_raw + 1).max(0) as usize;
                                    if ent.len() >= 512 {
                                        break;
                                    }
                                    if !ent
                                        .iter()
                                        .any(|&(k, d, p)| k == tgt_raw && d == disp_id && p == tgt_pc)
                                    {
                                        ent.push((tgt_raw, disp_id, tgt_pc));
                                    }
                                }
                            }
                            let targets_snapshot =
                                indirect_targets.get(&(disp_id, pc)).cloned().unwrap_or_default();
                            if !targets_snapshot.is_empty() {
                                unresolved_ij_sites.remove(&(disp_id, pc));
                            }
                            if targets_snapshot.len() == 1 {
                                let tgt_pc = targets_snapshot[0].2;
                                decoded.insert(
                                    (disp_id, pc),
                                    DecodedSite {
                                        ops: out_ops,
                                        term: RawEdgeTerm::Jump(disp_id, tgt_pc),
                                        is_unlifted: false,
                                        is_nop: false,
                                    },
                                );
                                jump_targets.insert((disp_id, tgt_pc));
                                queue.push_back(WorkItem {
                                    disp_id,
                                    pc: tgt_pc,
                                    keys: item.keys,
                                    state: item.state,
                                    pred: Some(PredEdge::Jump(disp_id, pc)),
                                    forward_depth: 0,
                                });
                            } else {
                                for &(_, _, tgt_pc) in &targets_snapshot {
                                    jump_targets.insert((disp_id, tgt_pc));
                                    queue.push_back(WorkItem {
                                        disp_id,
                                        pc: tgt_pc,
                                        keys: item.keys,
                                        state: item.state.clone(),
                                        pred: Some(PredEdge::Jump(disp_id, pc)),
                                        forward_depth: 0,
                                    });
                                }
                                decoded.insert(
                                    (disp_id, pc),
                                    DecodedSite {
                                        ops: out_ops,
                                        term: RawEdgeTerm::IndirectJump {
                                            reg,
                                            targets: targets_snapshot,
                                        },
                                        is_unlifted: false,
                                        is_nop: false,
                                    },
                                );
                            }
                            break;
                        } else if let Some(hints) = fallback_hints
                            .and_then(|h| h.jump_regs.get(&(proto_id, disp_id, pc)))
                            .filter(|h| !h.is_empty())
                        {
                            let ent = indirect_targets.entry((disp_id, pc)).or_default();
                            for &(tgt_raw, hint_keys) in hints {
                                let tgt_pc = (tgt_raw + 1).max(0) as usize;
                                if !ent
                                    .iter()
                                    .any(|&(k, d, p)| k == tgt_raw && d == disp_id && p == tgt_pc)
                                {
                                    ent.push((tgt_raw, disp_id, tgt_pc));
                                }
                                jump_targets.insert((disp_id, tgt_pc));
                                let merged_keys = [
                                    hint_keys[0].or(item.keys[0]),
                                    hint_keys[1].or(item.keys[1]),
                                    hint_keys[2].or(item.keys[2]),
                                ];
                                queue.push_back(WorkItem {
                                    disp_id,
                                    pc: tgt_pc,
                                    keys: merged_keys,
                                    state: item.state.clone(),
                                    pred: Some(PredEdge::Jump(disp_id, pc)),
                                    forward_depth: 0,
                                });
                            }
                            let targets_snapshot = ent.clone();
                            if !targets_snapshot.is_empty() {
                                unresolved_ij_sites.remove(&(disp_id, pc));
                            }
                            decoded.insert(
                                (disp_id, pc),
                                DecodedSite {
                                    ops: out_ops,
                                    term: if targets_snapshot.len() == 1 {
                                        RawEdgeTerm::Jump(disp_id, targets_snapshot[0].2)
                                    } else {
                                        RawEdgeTerm::IndirectJump {
                                            reg,
                                            targets: targets_snapshot,
                                        }
                                    },
                                    is_unlifted: false,
                                    is_nop: false,
                                },
                            );
                            break;
                        } else {
                            let targets_snapshot =
                                indirect_targets.get(&(disp_id, pc)).cloned().unwrap_or_default();
                            if targets_snapshot.is_empty() {
                                unresolved_ij_sites.insert((disp_id, pc));
                            }
                            static DBG_IJ: OnceLock<bool> = OnceLock::new();
                            if targets_snapshot.is_empty()
                                && *DBG_IJ.get_or_init(|| std::env::var("LURAPH_DBG_IJ_TRACE").is_ok())
                            {
                                eprintln!(
                                    "[DBG IJ] pid={} disp={} pc={} reg={} keys={:?} consts_r={:?} abs_r={:?} alias_r={:?} vt_r={:?} out_ops={:?}",
                                    proto_id,
                                    disp_id,
                                    pc,
                                    reg,
                                    item.keys,
                                    item.state.consts.get(&reg),
                                    item.state.abs.get(&reg),
                                    item.state.alias.get(&reg),
                                    item.state.val_type.get(&reg),
                                    out_ops
                                );
                            }
                            decoded.insert(
                                (disp_id, pc),
                                DecodedSite {
                                    ops: out_ops,
                                    term: RawEdgeTerm::IndirectJump {
                                        reg,
                                        targets: targets_snapshot,
                                    },
                                    is_unlifted: false,
                                    is_nop: false,
                                },
                            );
                            break;
                        }
                    }

                    // Fold constant CondJump when ops were non-empty
                    let final_term = match raw_term {
                        RawEdgeTerm::CondJump {
                            ref cond,
                            then_target,
                            else_target,
                        } => {
                            if cond_is_luau_noreturn(cond, &item.state) {
                                RawEdgeTerm::Unreachable
                            } else if let Some(const_branch) =
                                eval_const_cond(cond, &item.state, &item.keys)
                            {
                                static DBG_FOLD_PID2: OnceLock<Option<usize>> = OnceLock::new();
                                if *DBG_FOLD_PID2.get_or_init(|| {
                                    std::env::var("LURAPH_DBG_FOLD_PID").ok().and_then(|s| s.parse().ok())
                                }) == Some(proto_id)
                                {
                                    eprintln!(
                                        "[DBG FOLD2] pid={} disp={} pc={} cond={:?} branch={} then={:?} else={:?}",
                                        proto_id, disp_id, pc, cond, const_branch, then_target, else_target
                                    );
                                }
                                let chosen = if const_branch { then_target } else { else_target };
                                if let Some(sb) = state_before_ops {
                                    let cregs = collect_cond_dep_regs(cond, &out_ops, &item.state);
                                    if !cregs.is_empty() {
                                        for &r in &cregs {
                                            folded_cond_regs.insert(r);
                                        }
                                        folded_cond_sites.push(FoldedCondRec {
                                            disp_id,
                                            pc,
                                            pred: item.pred,
                                            regs: cregs,
                                            cond: cond.clone(),
                                            then_target,
                                            else_target,
                                            chosen,
                                            keys: item.keys,
                                            ops: out_ops.clone(),
                                            state_before: sb,
                                            is_transparent: false,
                                            unfolded: false,
                                        });
                                    }
                                }
                                RawEdgeTerm::Jump(chosen.0, chosen.1)
                            } else {
                                raw_term
                            }
                        }
                        other => other,
                    };

                    let site = DecodedSite {
                        ops: out_ops,
                        term: final_term.clone(),
                        is_unlifted: false,
                        is_nop: false,
                    };
                    static DBG_PID_SITE: OnceLock<Option<usize>> = OnceLock::new();
                    static DBG_PID_SITE_CNT: std::sync::atomic::AtomicUsize =
                        std::sync::atomic::AtomicUsize::new(0);
                    if *DBG_PID_SITE.get_or_init(|| {
                        std::env::var("LURAPH_DBG_PID").ok().and_then(|x| x.parse().ok())
                    }) == Some(proto_id)
                        && DBG_PID_SITE_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 120
                    {
                        eprintln!(
                            "[DBG SITE] pid={} disp={} pc={} ops={:?} term={:?} rels={:?}",
                            proto_id, disp_id, pc, site.ops, site.term, item.state.reg_rels
                        );
                    }
                    decoded.insert((disp_id, pc), site);

                    match final_term {
                        RawEdgeTerm::Fallthrough(nd, np) => {
                            item.pred = Some(PredEdge::Fallthrough(disp_id, pc));
                            item.disp_id = nd;
                            item.pc = np;
                        }
                        RawEdgeTerm::Jump(nd, np) => {
                            jump_targets.insert((nd, np));
                            queue.push_back(WorkItem {
                                disp_id: nd,
                                pc: np,
                                keys: item.keys,
                                state: item.state,
                                pred: Some(PredEdge::Jump(disp_id, pc)),
                                forward_depth: 0,
                            });
                            break;
                        }
                        RawEdgeTerm::CondJump {
                            ref cond,
                            then_target,
                            else_target,
                        } => {
                            jump_targets.insert(then_target);
                            jump_targets.insert(else_target);
                            let mut then_state = item.state.clone();
                            refine_branch_cond(&mut then_state, cond, true);
                            let mut else_state = item.state;
                            refine_branch_cond(&mut else_state, cond, false);
                            queue.push_back(WorkItem {
                                disp_id: then_target.0,
                                pc: then_target.1,
                                keys: item.keys,
                                state: then_state,
                                pred: Some(PredEdge::CondThen(disp_id, pc)),
                                forward_depth: 0,
                            });
                            queue.push_back(WorkItem {
                                disp_id: else_target.0,
                                pc: else_target.1,
                                keys: item.keys,
                                state: else_state,
                                pred: Some(PredEdge::CondElse(disp_id, pc)),
                                forward_depth: 0,
                            });
                            break;
                        }
                        RawEdgeTerm::ForNumStep {
                            var_reg,
                            body_target,
                            exit_target,
                        } => {
                            had_for_step = true;
                            jump_targets.insert(body_target);
                            jump_targets.insert(exit_target);
                            let mut body_state = if let Some((written, has_tbl_write)) =
                                for_loop_written.get(&(disp_id, pc))
                            {
                                let mut s = item.state.clone();
                                if dbg_slow_proto && local_pass > 0 {
                    eprintln!("[SLOW FOR] pid={} pc={} written={} consts={}", proto_id, pc, written.len(), item.state.consts.len());
                }
                for &r in written {
                                    if r != var_reg {
                                        if let Some(&c) = item.state.consts.get(&r) {
                                            if is_for_loop_inductive_const(
                                                (disp_id, pc),
                                                body_target,
                                                exit_target,
                                                r,
                                                c,
                                                written,
                                                *has_tbl_write,
                                                &item.state,
                                                &item.keys,
                                                &prev_decoded_for,
                                                proto_summaries,
                                                cur_upvals,
                                                cur_param_consts,
                                                outer,
                                            ) {
                                                continue;
                                            }
                                        }
                                    }
                                    s.invalidate(r);
                                }
                                if *has_tbl_write {
                                    s.table_store.clear();
                                    s.table_str_store.clear();
                                    s.table_lens.clear();
                                    s.obj_store.clear();
                                }
                                s
                            } else {
                                let st = &item.state;
                                if !st.consts.is_empty()
                                    || !st.abs.is_empty()
                                    || !st.cff5_fields.is_empty()
                                    || !st.floats.is_empty()
                                    || !st.fabs.is_empty()
                                    || !st.strs.is_empty()
                                    || !st.truthy.is_empty()
                                    || !st.known_fn.is_empty()
                                    || !st.known_builtin.is_empty()
                                    || !st.proto_ref.is_empty()
                                    || !st.table_store.is_empty()
                                    || !st.table_id.is_empty()
                                    || !st.obj_store.is_empty()
                                    || !st.closure_open_upvals.is_empty()
                                    || !st.table_key_dep.is_empty()
                                    || !st.for_num_stack.is_empty()
                                {
                                    had_uncomputed_for = true;
                                }
                                RegState::default()
                            };
                            // Propagate the numeric loop variable's value set/range (captured at
                            // `ForNumPrep`) into the body so computed-jump targets like
                            // `(base + band(i // D, 16383)) % M` resolve.
                            if let Some((_, Some(la))) = item.state.for_num_stack.last() {
                                body_state.set_abs(var_reg, la.clone());
                            } else {
                                body_state.invalidate(var_reg);
                            }
                            *body_state.write_counts.entry(var_reg).or_insert(0) += 1;
                            let mut exit_state = body_state.clone();
                            exit_state.invalidate(var_reg);
                            exit_state.for_num_stack.pop();
                            queue.push_back(WorkItem {
                                disp_id: body_target.0,
                                pc: body_target.1,
                                keys: item.keys,
                                state: body_state,
                                pred: Some(PredEdge::ForBody(disp_id, pc)),
                                forward_depth: 0,
                            });
                            queue.push_back(WorkItem {
                                disp_id: exit_target.0,
                                pc: exit_target.1,
                                keys: item.keys,
                                state: exit_state,
                                pred: Some(PredEdge::ForExit(disp_id, pc)),
                                forward_depth: 0,
                            });
                            break;
                        }
                        RawEdgeTerm::ForGenStep {
                            base_reg,
                            ref var_regs,
                            body_target,
                            exit_target,
                        } => {
                            had_for_step = true;
                            jump_targets.insert(body_target);
                            jump_targets.insert(exit_target);
                            let next_state = if let Some((written, has_tbl_write)) =
                                for_loop_written.get(&(disp_id, pc))
                            {
                                let mut s = item.state.clone();
                                if dbg_slow_proto && local_pass > 0 {
                    eprintln!("[SLOW FOR] pid={} pc={} written={} consts={}", proto_id, pc, written.len(), item.state.consts.len());
                }
                for &r in written {
                                    let is_ctrl = r == base_reg
                                        || r == base_reg.saturating_add(1)
                                        || r == base_reg.saturating_add(2)
                                        || var_regs.contains(&r);
                                    if !is_ctrl {
                                        if let Some(&c) = item.state.consts.get(&r) {
                                            if is_for_loop_inductive_const(
                                                (disp_id, pc),
                                                body_target,
                                                exit_target,
                                                r,
                                                c,
                                                written,
                                                *has_tbl_write,
                                                &item.state,
                                                &item.keys,
                                                &prev_decoded_for,
                                                proto_summaries,
                                                cur_upvals,
                                                cur_param_consts,
                                                outer,
                                            ) {
                                                continue;
                                            }
                                        }
                                    }
                                    s.invalidate(r);
                                }
                                if *has_tbl_write {
                                    s.table_store.clear();
                                    s.table_str_store.clear();
                                    s.table_lens.clear();
                                    s.obj_store.clear();
                                }
                                s
                            } else {
                                let st = &item.state;
                                if !st.consts.is_empty()
                                    || !st.abs.is_empty()
                                    || !st.cff5_fields.is_empty()
                                    || !st.floats.is_empty()
                                    || !st.fabs.is_empty()
                                    || !st.strs.is_empty()
                                    || !st.truthy.is_empty()
                                    || !st.known_fn.is_empty()
                                    || !st.known_builtin.is_empty()
                                    || !st.proto_ref.is_empty()
                                    || !st.table_store.is_empty()
                                    || !st.table_id.is_empty()
                                    || !st.obj_store.is_empty()
                                    || !st.closure_open_upvals.is_empty()
                                    || !st.table_key_dep.is_empty()
                                    || !st.for_num_stack.is_empty()
                                {
                                    had_uncomputed_for = true;
                                }
                                RegState::default()
                            };
                            queue.push_back(WorkItem {
                                disp_id: body_target.0,
                                pc: body_target.1,
                                keys: item.keys,
                                state: next_state.clone(),
                                pred: Some(PredEdge::ForBody(disp_id, pc)),
                                forward_depth: 0,
                            });
                            queue.push_back(WorkItem {
                                disp_id: exit_target.0,
                                pc: exit_target.1,
                                keys: item.keys,
                                state: next_state,
                                pred: Some(PredEdge::ForExit(disp_id, pc)),
                                forward_depth: 0,
                            });
                            break;
                        }
                        RawEdgeTerm::IndirectJump { targets, .. } => {
                            for (_, td, tp) in targets {
                                jump_targets.insert((td, tp));
                                queue.push_back(WorkItem {
                                    disp_id: td,
                                    pc: tp,
                                    keys: item.keys,
                                    state: RegState::default(),
                                    pred: None,
                                    forward_depth: 0,
                                });
                            }
                            break;
                        }
                        RawEdgeTerm::Return(_) => {
                            for (&r, targets) in &item.state.captured_open {
                                let known = lookup_reg_known(&item.state, r);
                                for &(cpid, s1) in targets {
                                    observed_captures.record_return_closed(cpid, s1, known);
                                }
                            }
                            break;
                        }
                        RawEdgeTerm::TailCall { ref func, ref args } => {
                            let callee_pid = match func {
                                IrVal::Const(ConstVal::ProtoRef(p)) => Some(*p),
                                IrVal::Reg(r) => item.state.proto_ref.get(r).copied(),
                                _ => None,
                            };
                            if let Some(cpid) = callee_pid {
                                for aidx in 0..8 {
                                    if let Some(av) = resolve_call_arg_val(args, aidx) {
                                        let v = resolve_i64(&av, &item.state.consts, &item.keys);
                                        observed_captures.call_args.push((cpid, aidx, v));
                                    }
                                }
                            }
                            for (&r, targets) in &item.state.captured_open {
                                let known = lookup_reg_known(&item.state, r);
                                for &(cpid, s1) in targets {
                                    observed_captures.record_return_closed(cpid, s1, known);
                                }
                            }
                            break;
                        }
                        RawEdgeTerm::Unreachable => {
                            break;
                        }
                    }
                }
            }
        }
        if queue.is_empty() && !unresolved_ij_sites.is_empty() && !deferred_merges.is_empty() {
            let pending = std::mem::take(&mut deferred_merges);
            for (md, mpc, mkeys, mstate) in pending {
                if *reprop_counts.get(&(md, mpc)).unwrap_or(&0) < 6
                    && reaches_unresolved_ij(&decoded, (md, mpc), &unresolved_ij_sites, 64)
                {
                    queue.push_back(WorkItem {
                        disp_id: md,
                        pc: mpc,
                        keys: mkeys,
                        state: mstate,
                        pred: None,
                        forward_depth: 0,
                    });
                }
            }
        }
        }
        let had_unlifted = decoded
            .values()
            .any(|s| s.ops.iter().any(|op| matches!(op, IrOp::Unlifted { .. })));
        let had_unresolved_jump = decoded.values().any(|s| {
            matches!(&s.term, RawEdgeTerm::IndirectJump { targets, .. } if targets.is_empty())
        });
        if local_pass + 1 < 5
            && had_for_step
            && (had_uncomputed_for
                || had_missing_key
                || observed_captures.had_unknown_setkey
                || had_unlifted
                || had_unresolved_jump)
        {
            let next_written = compute_for_loop_written(&decoded);
            if !next_written.is_empty() && next_written != for_loop_written {
                for_loop_written = next_written;
                std::mem::swap(&mut prev_decoded_for, &mut decoded);
                continue;
            }
        }
        break;
    }

    // 6. Phase B: Partition decoded instructions into BasicBlocks at jump targets
    // Ensure entry block is ALWAYS BlockId(0)
    let mut block_starts: Vec<(u32, usize)> = Vec::new();
    let mut start_to_bb: FxHashMap<(u32, usize), BlockId> = FxHashMap::default();

    if decoded.contains_key(&actual_entry) {
        start_to_bb.insert(actual_entry, 0);
        block_starts.push(actual_entry);
    } else if decoded.contains_key(&(init_disp, entry_pc)) {
        start_to_bb.insert((init_disp, entry_pc), 0);
        block_starts.push((init_disp, entry_pc));
    }
    for &jt in &jump_targets {
        if decoded.contains_key(&jt) && !start_to_bb.contains_key(&jt) {
            let id = block_starts.len();
            start_to_bb.insert(jt, id);
            block_starts.push(jt);
        }
    }

    let mut blocks: Vec<BasicBlock> = Vec::with_capacity(block_starts.len());
    let mut total_lifted = 0usize;
    let mut unlifted_cnt = 0usize;

    for (bb_id, &(disp_id, start_pc)) in block_starts.iter().enumerate() {
        let mut bb_ops: Vec<(usize, IrOp)> = Vec::new();
        let mut cur = (disp_id, start_pc);
        let mut seen_in_bb: FxHashSet<(u32, usize)> = FxHashSet::default();

        let term = loop {
            if !seen_in_bb.insert(cur) {
                if let Some(&target_bb) = start_to_bb.get(&cur) {
                    break Terminator::Jump(target_bb);
                } else {
                    break Terminator::Unreachable;
                }
            }
            let Some(site) = decoded.get(&cur) else {
                break Terminator::Unreachable;
            };
            if site.is_unlifted {
                unlifted_cnt += 1;
            } else if !site.is_nop {
                total_lifted += 1;
            }
            for op in &site.ops {
                if !matches!(op, IrOp::Nop) {
                    bb_ops.push((cur.1, op.clone()));
                }
            }

            match &site.term {
                RawEdgeTerm::Fallthrough(nd, np) => {
                    let next = (*nd, *np);
                    if let Some(&target_bb) = start_to_bb.get(&next) {
                        break Terminator::Jump(target_bb);
                    }
                    if !decoded.contains_key(&next) {
                        break Terminator::Unreachable;
                    }
                    cur = next;
                }
                RawEdgeTerm::Jump(nd, np) => {
                    break start_to_bb
                        .get(&(*nd, *np))
                        .copied()
                        .map(Terminator::Jump)
                        .unwrap_or(Terminator::Unreachable);
                }
                RawEdgeTerm::CondJump {
                    cond,
                    then_target,
                    else_target,
                } => {
                    let t_bb = start_to_bb.get(then_target).copied();
                    let e_bb = start_to_bb.get(else_target).copied();
                    match (t_bb, e_bb) {
                        (Some(tb), Some(eb)) => {
                            break Terminator::CondJump {
                                cond: cond.clone(),
                                then_bb: tb,
                                else_bb: eb,
                            };
                        }
                        (Some(tb), None) => break Terminator::Jump(tb),
                        (None, Some(eb)) => break Terminator::Jump(eb),
                        (None, None) => break Terminator::Unreachable,
                    }
                }
                RawEdgeTerm::ForNumStep {
                    var_reg,
                    body_target,
                    exit_target,
                } => {
                    let b_bb = start_to_bb.get(body_target).copied().unwrap_or(bb_id);
                    let e_bb = start_to_bb.get(exit_target).copied().unwrap_or(bb_id);
                    break Terminator::ForNumStep {
                        var_reg: *var_reg,
                        body_bb: b_bb,
                        exit_bb: e_bb,
                    };
                }
                RawEdgeTerm::ForGenStep {
                    base_reg,
                    var_regs,
                    body_target,
                    exit_target,
                } => {
                    let b_bb = start_to_bb.get(body_target).copied().unwrap_or(bb_id);
                    let e_bb = start_to_bb.get(exit_target).copied().unwrap_or(bb_id);
                    break Terminator::ForGenStep {
                        base_reg: *base_reg,
                        var_regs: var_regs.clone(),
                        body_bb: b_bb,
                        exit_bb: e_bb,
                    };
                }
                RawEdgeTerm::Return(rv) => break Terminator::Return(rv.clone()),
                RawEdgeTerm::TailCall { func, args } => {
                    break Terminator::TailCall {
                        func: func.clone(),
                        args: args.clone(),
                    };
                }
                RawEdgeTerm::IndirectJump { reg, targets } => {
                    let mapped: Vec<(i64, BlockId)> = targets
                        .iter()
                        .filter_map(|&(k, td, tp)| start_to_bb.get(&(td, tp)).map(|&b| (k, b)))
                        .collect();
                    if mapped.is_empty() && !targets.is_empty() {
                        break Terminator::Unreachable;
                    }
                    if mapped.len() == 1 {
                        break Terminator::Jump(mapped[0].1);
                    }
                    break Terminator::IndirectJump {
                        reg: *reg,
                        targets: mapped,
                    };
                }
                RawEdgeTerm::Unreachable => break Terminator::Unreachable,
            }
        };

        blocks.push(BasicBlock {
            id: bb_id,
            start_pc,
            disp_id,
            ops: bb_ops,
            term,
        });
    }

    // Infer num_params & is_vararg from entry VarargLoad if present
    let (mut num_params, mut is_vararg) = (0u32, true);
    if let Some(entry_bb) = blocks.first() {
        for (_, op) in &entry_bb.ops {
            if let IrOp::VarargLoad {
                count, pack_rest, ..
            } = op
            {
                num_params = *count;
                is_vararg = *pack_rest;
                break;
            }
        }
    }

    // Deduplicate discovered child prototypes preserving discovery order
    let mut seen_child = HashSet::new();
    discovered_protos.retain(|p| seen_child.insert(*p));

    if dbg_cfg {
        let new_errs = stats.smc_errors.len().saturating_sub(dbg_err0);
        eprintln!("[DBG CFGDONE] proto#{} blocks={} lifted={} discovered={} new_errs={} folded={} total_errs={}", proto_id, blocks.len(), total_lifted, discovered_protos.len(), new_errs, dbg_folded, stats.smc_errors.len());
    }
    let func = IrFunc {
        proto_id,
        name: if proto_id == root_pid {
            "main".to_string()
        } else {
            format!("fn_{}", proto_id)
        },
        num_params,
        is_vararg,
        num_upvals: 0,
        is_bootstrap: false,
        is_native_jit: false,
        entry: 0,
        blocks,
        total_instrs_lifted: total_lifted,
        unlifted_instrs: unlifted_cnt,
    };

    (func, discovered_protos)
}

// ============================================================================
// Template -> Concrete IR instantiation
// ============================================================================

struct InstCtx<'a, 'b> {
    pc: usize,
    chunk_id: u64,
    cols: &'a [Vec<i64>; 4],
    const_cols: &'a [Option<Rc<RefCell<LuaTable>>>; 4],
    session: &'a mut Stage2Session,
    vm: Option<&'a mut BootstrapVm<'b>>,
    proto_l2_args: &'a mut HashMap<ProtoId, Vec<Val>>,
    failed_consts: &'a mut FxHashMap<(u64, usize), bool>,
    const_pool_cache: &'a mut ConstPoolCache,
    stats: &'a mut CfgBuildStats,
    discovered_protos: &'a mut Vec<ProtoId>,
    next_temp_reg: &'a mut u32,
    out_ops: &'a mut Vec<IrOp>,
}

impl<'a, 'b> InstCtx<'a, 'b> {
    fn alloc_tmp(&mut self) -> u32 {
        let r = *self.next_temp_reg;
        *self.next_temp_reg += 1;
        r
    }

    fn read_int_col(&self, col: u8, off: i32) -> i64 {
        let idx = (self.pc as i64 + off as i64).max(0) as usize;
        *self.cols[col as usize].get(idx).unwrap_or(&0)
    }

    fn decode_raw_const(&mut self, col: u8, off: i32) -> Val {
        let idx = (self.pc as i64 + off as i64).max(0) as usize;
        let Some(ref tbl) = self.const_cols[col as usize] else {
            return Val::Nil;
        };
        let tbl_clone = tbl.clone();
        let (tbl_id, existing, pool_key, missing_id_slot) = {
            let tb = tbl_clone.borrow();
            let ex = tb.raw_get_int(idx as i64);
            let mut missing_slot = false;
            let pk = if matches!(ex, Val::Nil) && self.chunk_id != 0 {
                // Luraph stores the `pc -> const_id` map in either `tbl[-1]` or `tbl[-2]`
                // and the per-column tag (or a shared cache table) in the other negative slot.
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
                    Some((self.chunk_id, cid, m2.to_table_key()))
                } else if let Some(cid) = cid_from(&m2) {
                    Some((self.chunk_id, cid, m1.to_table_key()))
                } else {
                    missing_slot = matches!(m1, Val::Table(_)) || matches!(m2, Val::Table(_));
                    None
                }
            } else {
                None
            };
            (tb.id, ex, pk, missing_slot)
        };
        if !matches!(existing, Val::Nil) {
            self.stats.const_ok += 1;
            return existing;
        }
        // Note: a nil `pc -> const_id` entry is NOT a reason to bail out. For protos unpacked from
        // Chunk #2, `tbl[-1]` is an empty shared runtime cache table (not a const-id map), and
        // constants are populated through the VM `__index` decoder via `decode_const_hosted`.
        let _ = missing_id_slot;
        if let Some(ref pk) = pool_key {
            if let Some(cached_opt) = self.const_pool_cache.get(pk) {
                match cached_opt {
                    Some(v) => {
                        self.stats.const_ok += 1;
                        return v.clone();
                    }
                    None => {
                        self.stats.const_timeout += 1;
                        return Val::Nil;
                    }
                }
            }
        }
        if self.failed_consts.contains_key(&(tbl_id, idx))
            || self.stats.const_eval_steps >= MAX_CONST_EVAL_STEPS_PER_MODULE
        {
            return Val::Nil;
        }
        // Cap per-constant decode steps so a corrupt/huge payload cannot stall!
        let before = self.session.evaluator.steps;
        let before_vm = self.vm.as_ref().map(|v| v.vm_steps).unwrap_or(0);
        let saved_max = self.session.evaluator.max_steps;
        self.session.evaluator.max_steps = before.saturating_add(MAX_SINGLE_CONST_EVAL_STEPS);
        let res = if let Some(ref mut vm) = self.vm {
            vm.decode_const_hosted(&mut self.session.evaluator, &tbl_clone, idx)
        } else {
            self.session.decode_const_at(&tbl_clone, idx)
        };
        self.session.evaluator.max_steps = saved_max;
        let dt_ev = self.session.evaluator.steps - before;
        let dt_vm = self
            .vm
            .as_ref()
            .map(|v| v.vm_steps.saturating_sub(before_vm))
            .unwrap_or(0);
        self.stats.const_eval_steps += dt_ev.saturating_add(dt_vm.saturating_mul(4));
        match res {
            Ok(v) => {
                self.stats.const_ok += 1;
                static DBG_PROTO_CONST: OnceLock<bool> = OnceLock::new();
                if *DBG_PROTO_CONST.get_or_init(|| std::env::var("LURAPH_DBG_PROTO_CONST").is_ok()) && matches!(&v, Val::Closure(_)) {
                    if let Some((_, cid, _)) = &pool_key {
                        eprintln!("[DBG PROTOCONST] tbl={} idx={} cid={}", tbl_id, idx, cid);
                    }
                }
                if let Some(pk) = pool_key {
                    self.const_pool_cache.insert(pk, Some(v.clone()));
                }
                v
            }
            Err(crate::deser::EvalError::StepLimitExceeded) => {
                self.stats.const_timeout += 1;
                static DBG_CONST: OnceLock<bool> = OnceLock::new();
                if *DBG_CONST.get_or_init(|| std::env::var("LURAPH_DBG_CONST").is_ok()) {
                    eprintln!(
                        "[DBG CONST TIMEOUT] pc={} tbl={} idx={} pk={:?} dt_ev={} dt_vm={} total={}",
                        self.pc, tbl_id, idx, pool_key, dt_ev, dt_vm, self.stats.const_eval_steps
                    );
                }
                self.failed_consts.insert((tbl_id, idx), true);
                if let Some(pk) = pool_key {
                    self.const_pool_cache.insert(pk, None);
                }
                Val::Nil
            }
            Err(e) => {
                self.stats.const_err += 1;
                static DBG_CONST_ERR: OnceLock<bool> = OnceLock::new();
                if *DBG_CONST_ERR.get_or_init(|| std::env::var("LURAPH_DBG_CONST").is_ok()) {
                    eprintln!(
                        "[DBG CONST ERR] pc={} tbl={} idx={} pk={:?} err={:?}",
                        self.pc, tbl_id, idx, pool_key, e
                    );
                }
                self.failed_consts.insert((tbl_id, idx), false);
                Val::Nil
            }
        }
    }

    fn val_to_const(&mut self, v: Val) -> ConstVal {
        match v {
            Val::Nil => ConstVal::Nil,
            Val::Bool(b) => ConstVal::Bool(b),
            Val::Num(n) => ConstVal::Num(n),
            Val::Str(s) => ConstVal::Str(s.into_vec()),
            Val::Roblox(r) => ConstVal::Roblox(r),
            Val::Builtin(b) => ConstVal::Builtin(b),
            Val::Closure(c) => {
                if let Some(pid) = self.closure_to_proto_id(&c) {
                    self.discovered_protos.push(pid);
                    ConstVal::ProtoRef(pid)
                } else {
                    ConstVal::RawOpaque(format!("closure_0x{:x}", c.id))
                }
            }
            Val::Table(t) => ConstVal::RawOpaque(format!("table_0x{:x}", t.borrow().id)),
            Val::Buf(id, _) => ConstVal::RawOpaque(format!("buf_0x{:x}", id)),
            Val::ForCoro(c) => ConstVal::RawOpaque(format!("coro_0x{:x}", c.borrow().id)),
            Val::HostFn(_, name) => ConstVal::RawOpaque(name.to_string()),
            Val::Thread(id, _) => ConstVal::RawOpaque(format!("thread_0x{:x}", id)),
            Val::Userdata(id, ty, _) => ConstVal::RawOpaque(format!("{}_0x{:x}", ty, id)),
            Val::EnvSentinel => ConstVal::RawOpaque("_ENV".into()),
        }
    }

    fn closure_to_proto_id(&self, c: &crate::deser::Closure) -> Option<ProtoId> {
        match &c.tag {
            Some(ClosureTag::ProtoCurried(pid))
            | Some(ClosureTag::ProtoInstance(pid))
            | Some(ClosureTag::NativeCurried { proto_id: pid, .. })
            | Some(ClosureTag::NativeInstance { proto_id: pid, .. }) => Some(*pid),
            _ => self.session.evaluator.closure_to_proto.get(&c.id).copied(),
        }
    }

    fn eval_const_i64(&mut self, tv: &TmplVal) -> Option<i64> {
        match tv {
            TmplVal::IntCol(c, off) => Some(self.read_int_col(*c, *off)),
            TmplVal::Lit(c) => c.as_i64(),
            TmplVal::Add(a, b) => Some(self.eval_const_i64(a)?.wrapping_add(self.eval_const_i64(b)?)),
            TmplVal::Sub(a, b) => Some(self.eval_const_i64(a)?.wrapping_sub(self.eval_const_i64(b)?)),
            TmplVal::ConstCol(c, off) => {
                let v = self.decode_raw_const(*c, *off);
                v.as_i64()
            }
            _ => None,
        }
    }

    fn eval_u32(&mut self, tv: &TmplVal) -> u32 {
        self.eval_const_i64(tv).unwrap_or(0).max(0) as u32
    }

    fn inst_val(&mut self, tv: &TmplVal) -> IrVal {
        match tv {
            TmplVal::IntCol(c, off) => IrVal::Const(ConstVal::Num(self.read_int_col(*c, *off) as f64)),
            TmplVal::ConstCol(c, off) => {
                let raw = self.decode_raw_const(*c, *off);
                let cv = self.val_to_const(raw);
                IrVal::Const(cv)
            }
            TmplVal::Reg(inner) => {
                if let Some(r) = self.eval_const_i64(inner) {
                    IrVal::Reg(r.max(0) as u32)
                } else if let TmplVal::Add(a, b) = inner.as_ref() {
                    let av = self.inst_val(a);
                    let bv = self.inst_val(b);
                    IrVal::DynReg(Box::new(av), Box::new(bv))
                } else {
                    let iv = self.inst_val(inner);
                    IrVal::DynReg(Box::new(IrVal::Const(ConstVal::Num(0.0))), Box::new(iv))
                }
            }
            TmplVal::Add(a, b) => {
                if let (Some(av), Some(bv)) = (self.eval_const_i64(a), self.eval_const_i64(b)) {
                    IrVal::Const(ConstVal::Num((av + bv) as f64))
                } else {
                    let lhs = self.inst_val(a);
                    let rhs = self.inst_val(b);
                    let tmp = self.alloc_tmp();
                    self.out_ops.push(IrOp::BinOp {
                        dst: tmp,
                        op: IrBinOp::Add,
                        lhs,
                        rhs,
                    });
                    IrVal::Reg(tmp)
                }
            }
            TmplVal::Sub(a, b) => {
                if let (Some(av), Some(bv)) = (self.eval_const_i64(a), self.eval_const_i64(b)) {
                    IrVal::Const(ConstVal::Num((av - bv) as f64))
                } else {
                    let lhs = self.inst_val(a);
                    let rhs = self.inst_val(b);
                    let tmp = self.alloc_tmp();
                    self.out_ops.push(IrOp::BinOp {
                        dst: tmp,
                        op: IrBinOp::Sub,
                        lhs,
                        rhs,
                    });
                    IrVal::Reg(tmp)
                }
            }
            TmplVal::Lit(c) => IrVal::Const(c.clone()),
            TmplVal::UpvalCell(inner) => IrVal::Upval {
                idx: self.eval_u32(inner),
                is_cell: true,
            },
            TmplVal::UpvalRaw(inner) => IrVal::Upval {
                idx: self.eval_u32(inner),
                is_cell: false,
            },
            TmplVal::Env => IrVal::Env,
            TmplVal::Chunk => IrVal::Chunk,
            TmplVal::VmInternal(s) => IrVal::VmInternal(s.clone()),
            TmplVal::RuntimeTable => IrVal::RuntimeTable,
            TmplVal::RuntimeIndex(key_tv) => {
                let kv = self.inst_val(key_tv);
                let key_str = match &kv {
                    IrVal::Const(ConstVal::Num(n)) => format!("{}", *n as i64),
                    IrVal::Const(ConstVal::Str(s)) => String::from_utf8_lossy(s).into_owned(),
                    _ => format!("{}", kv),
                };
                if let Some(OuterEntryRole::Builtin(bid)) = self.session.outer_roles.get(&key_str) {
                    IrVal::Const(ConstVal::Builtin(*bid))
                } else {
                    IrVal::RuntimeField(key_str)
                }
            }
            TmplVal::KeyReg(k) => IrVal::KeyReg(*k),
            TmplVal::Vararg => IrVal::Vararg,
            TmplVal::Index(tbl_tv, key_tv) => {
                let tbl = self.inst_val(tbl_tv);
                let key = self.inst_val(key_tv);
                let tmp = self.alloc_tmp();
                if matches!(tbl, IrVal::Env) {
                    self.out_ops.push(IrOp::LoadGlobal { dst: tmp, key });
                } else {
                    self.out_ops.push(IrOp::GetTable { dst: tmp, tbl, key });
                }
                IrVal::Reg(tmp)
            }
            TmplVal::BinOp(op, l, r) => {
                let lhs = self.inst_val(l);
                let rhs = self.inst_val(r);
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::BinOp {
                    dst: tmp,
                    op: *op,
                    lhs,
                    rhs,
                });
                IrVal::Reg(tmp)
            }
            TmplVal::UnOp(op, v) => {
                let val = self.inst_val(v);
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::UnOp {
                    dst: tmp,
                    op: *op,
                    val,
                });
                IrVal::Reg(tmp)
            }
            TmplVal::BuiltinCall(bid, args) => {
                let iargs: Vec<IrVal> = args.iter().map(|a| self.inst_val(a)).collect();
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::BuiltinCall {
                    dst: Some(tmp),
                    builtin: *bid,
                    args: iargs,
                });
                IrVal::Reg(tmp)
            }
            TmplVal::NewTable => {
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::NewTable { dst: tmp });
                IrVal::Reg(tmp)
            }
            TmplVal::CallResult { func, args, packed } => {
                let f = self.inst_val(func);
                let cargs = self.inst_call_args(args);
                let tmp = self.alloc_tmp();
                self.out_ops.push(IrOp::Call {
                    func: f,
                    args: cargs,
                    rets: if *packed {
                        CallRets::Pack(tmp)
                    } else {
                        CallRets::Single(tmp)
                    },
                });
                IrVal::Reg(tmp)
            }
            TmplVal::UnpackPack(r) => IrVal::Reg(self.eval_u32(r)),
            TmplVal::UnpackPackFrom(r, _) => IrVal::Reg(self.eval_u32(r)),
            TmplVal::UnpackRegRange(a, _) => IrVal::Reg(self.eval_u32(a)),
        }
    }

    fn inst_call_args(&mut self, args: &TmplCallArgs) -> CallArgs {
        match args {
            TmplCallArgs::Fixed(vs) => {
                CallArgs::Fixed(vs.iter().map(|v| self.inst_val(v)).collect())
            }
            TmplCallArgs::Range { base, count } => CallArgs::Range {
                base: self.eval_u32(base),
                count: self.eval_u32(count).min(256),
            },
            TmplCallArgs::RangeWithPack { fixed, pack_reg } => CallArgs::RangeWithPack {
                fixed: fixed.iter().map(|v| self.inst_val(v)).collect(),
                pack_reg: self.eval_u32(pack_reg),
            },
            TmplCallArgs::RangeOpen {
                base,
                fixed_count,
                pack_reg,
            } => CallArgs::RangeOpen {
                base: self.eval_u32(base),
                fixed_count: self.eval_u32(fixed_count).min(256),
                pack_reg: self.eval_u32(pack_reg),
            },
        }
    }

    fn inst_call_rets(&mut self, rets: &TmplCallRets) -> CallRets {
        match rets {
            TmplCallRets::None => CallRets::None,
            TmplCallRets::Single(r) => CallRets::Single(self.eval_u32(r)),
            TmplCallRets::Multi(rs) => {
                CallRets::Multi(rs.iter().map(|r| self.eval_u32(r)).collect())
            }
            TmplCallRets::Range { base, count } => CallRets::Range {
                base: self.eval_u32(base),
                count: self.eval_u32(count).min(256),
            },
            TmplCallRets::Pack(r) => CallRets::Pack(self.eval_u32(r)),
        }
    }

    fn inst_return_vals(&mut self, rv: &TmplReturnVals) -> ReturnVals {
        match rv {
            TmplReturnVals::Empty => ReturnVals::Empty,
            TmplReturnVals::Fixed(vs) => {
                ReturnVals::Fixed(vs.iter().map(|v| self.inst_val(v)).collect())
            }
            TmplReturnVals::Range { base, end } => {
                let b = self.eval_u32(base);
                let e = self.eval_u32(end).min(b.saturating_add(256));
                ReturnVals::Range { base: b, end: e }
            }
            TmplReturnVals::Pack(r) => ReturnVals::Pack(self.eval_u32(r)),
            TmplReturnVals::FixedPlusPack { fixed, pack_reg } => ReturnVals::FixedPlusPack {
                fixed: fixed.iter().map(|v| self.inst_val(v)).collect(),
                pack_reg: self.eval_u32(pack_reg),
            },
            TmplReturnVals::RangePlusPack {
                base,
                fixed_count,
                pack_reg,
            } => {
                let b = self.eval_u32(base);
                let fc = self.eval_u32(fixed_count).min(256);
                let fixed: Vec<IrVal> = (0..fc).map(|i| IrVal::Reg(b.saturating_add(i))).collect();
                ReturnVals::FixedPlusPack {
                    fixed,
                    pack_reg: self.eval_u32(pack_reg),
                }
            }
        }
    }

    fn inst_cond(&mut self, cond: &TmplCond) -> IrCond {
        match cond {
            TmplCond::Truthy(v) => IrCond::Truthy(self.inst_val(v)),
            TmplCond::Falsy(v) => IrCond::Falsy(self.inst_val(v)),
            TmplCond::Cmp { op, lhs, rhs } => IrCond::Cmp {
                op: *op,
                lhs: self.inst_val(lhs),
                rhs: self.inst_val(rhs),
            },
        }
    }

    fn inst_op(&mut self, op: &TmplOp) {
        match op {
            TmplOp::Move { dst, src } => {
                let dst_r = self.eval_u32(dst);
                let src_v = self.inst_val(src);
                self.out_ops.push(IrOp::Move {
                    dst: dst_r,
                    src: src_v,
                });
            }
            TmplOp::MoveDyn {
                dst_base,
                dst_off,
                src,
            } => {
                let b = self.inst_val(dst_base);
                let o = self.inst_val(dst_off);
                let s = self.inst_val(src);
                self.out_ops.push(IrOp::MoveDyn {
                    dst_base: b,
                    dst_off: o,
                    src: s,
                });
            }
            TmplOp::LoadGlobal { dst, key } => {
                let d = self.eval_u32(dst);
                let k = self.inst_val(key);
                self.out_ops.push(IrOp::LoadGlobal { dst: d, key: k });
            }
            TmplOp::SetGlobal { key, val } => {
                let k = self.inst_val(key);
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::SetGlobal { key: k, val: v });
            }
            TmplOp::GetTable { dst, tbl, key } => {
                let d = self.eval_u32(dst);
                let t = self.inst_val(tbl);
                let k = self.inst_val(key);
                self.out_ops.push(IrOp::GetTable {
                    dst: d,
                    tbl: t,
                    key: k,
                });
            }
            TmplOp::SetTable { tbl, key, val } => {
                let t = self.inst_val(tbl);
                let k = self.inst_val(key);
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::SetTable {
                    tbl: t,
                    key: k,
                    val: v,
                });
            }
            TmplOp::NewTable { dst } => {
                let d = self.eval_u32(dst);
                self.out_ops.push(IrOp::NewTable { dst: d });
            }
            TmplOp::SetList {
                tbl_reg,
                start_reg,
                count,
                offset,
                vararg_reg,
            } => {
                let tr = self.eval_u32(tbl_reg);
                let sr = self.eval_u32(start_reg);
                let raw_cnt = self.eval_u32(count);
                let cnt = if raw_cnt > 256 { 0 } else { raw_cnt };
                let off = self.eval_u32(offset);
                let vr = vararg_reg.as_ref().map(|r| self.eval_u32(r));
                self.out_ops.push(IrOp::SetList {
                    tbl_reg: tr,
                    start_reg: sr,
                    count: cnt,
                    offset: off,
                    vararg_reg: vr,
                });
            }
            TmplOp::BinOp { dst, op, lhs, rhs } => {
                let d = self.eval_u32(dst);
                let l = self.inst_val(lhs);
                let r = self.inst_val(rhs);
                self.out_ops.push(IrOp::BinOp {
                    dst: d,
                    op: *op,
                    lhs: l,
                    rhs: r,
                });
            }
            TmplOp::UnOp { dst, op, val } => {
                let d = self.eval_u32(dst);
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::UnOp {
                    dst: d,
                    op: *op,
                    val: v,
                });
            }
            TmplOp::BuiltinCall { dst, builtin, args } => {
                let d = dst.as_ref().map(|x| self.eval_u32(x));
                let iargs = args.iter().map(|a| self.inst_val(a)).collect();
                self.out_ops.push(IrOp::BuiltinCall {
                    dst: d,
                    builtin: *builtin,
                    args: iargs,
                });
            }
            TmplOp::MethodPrep {
                dst_base,
                obj,
                method,
            } => {
                let d = self.eval_u32(dst_base);
                let o = self.inst_val(obj);
                let m = self.inst_val(method);
                self.out_ops.push(IrOp::MethodPrep {
                    dst_base: d,
                    obj: o,
                    method: m,
                });
            }
            TmplOp::Call { func, args, rets } => {
                let f = self.inst_val(func);
                let a = self.inst_call_args(args);
                let r = self.inst_call_rets(rets);
                self.out_ops.push(IrOp::Call {
                    func: f,
                    args: a,
                    rets: r,
                });
            }
            TmplOp::PackRange {
                dst,
                start_reg,
                end_reg,
            } => {
                let d = self.eval_u32(dst);
                let s = self.eval_u32(start_reg);
                let e = self.eval_u32(end_reg).min(s.saturating_add(256));
                self.out_ops.push(IrOp::PackRange {
                    dst: d,
                    start_reg: s,
                    end_reg: e,
                });
            }
            TmplOp::PackSlice {
                dst,
                src_pack_reg,
                start_idx,
            } => {
                let d = self.eval_u32(dst);
                let s = self.eval_u32(src_pack_reg);
                let i = self.eval_u32(start_idx);
                self.out_ops.push(IrOp::PackSlice {
                    dst: d,
                    src_pack_reg: s,
                    start_idx: i,
                });
            }
            TmplOp::VarargLoad {
                base_reg,
                count,
                pack_rest,
            } => {
                let b = self.eval_u32(base_reg);
                let c = self.eval_u32(count).min(256);
                self.out_ops.push(IrOp::VarargLoad {
                    base_reg: b,
                    count: c,
                    pack_rest: *pack_rest,
                });
            }
            TmplOp::GetUpval { dst, idx, is_cell } => {
                let d = self.eval_u32(dst);
                let i = self.eval_u32(idx);
                self.out_ops.push(IrOp::GetUpval {
                    dst: d,
                    idx: i,
                    is_cell: *is_cell,
                });
            }
            TmplOp::SetUpval { idx, is_cell, val } => {
                let i = self.eval_u32(idx);
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::SetUpval {
                    idx: i,
                    is_cell: *is_cell,
                    val: v,
                });
            }
            TmplOp::GetUpvalTable {
                dst,
                idx,
                is_cell,
                key,
            } => {
                let d = self.eval_u32(dst);
                let i = self.eval_u32(idx);
                let k = self.inst_val(key);
                self.out_ops.push(IrOp::GetUpvalTable {
                    dst: d,
                    idx: i,
                    is_cell: *is_cell,
                    key: k,
                });
            }
            TmplOp::SetUpvalTable {
                idx,
                is_cell,
                key,
                val,
            } => {
                let i = self.eval_u32(idx);
                let k = self.inst_val(key);
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::SetUpvalTable {
                    idx: i,
                    is_cell: *is_cell,
                    key: k,
                    val: v,
                });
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
                let dst = self.read_int_col(*dst_col, *pc_off).max(0) as u32;
                if *proto_in_reg {
                    let preg = self.read_int_col(*proto_col, *pc_off).max(0) as u32;
                    if dst != preg {
                        self.out_ops.push(IrOp::Move {
                            dst,
                            src: IrVal::Reg(preg),
                        });
                    }
                } else {
                let proto_val = self.decode_raw_const(*proto_col, *pc_off);
                let desc_val = self.decode_raw_const(*desc_col, *pc_off);

                let child_pid = match &proto_val {
                    Val::Closure(c) => self.closure_to_proto_id(c),
                    _ => None,
                };
                static DBG_NC_ENV: OnceLock<Option<String>> = OnceLock::new();
                let dbg_nc_env = DBG_NC_ENV.get_or_init(|| std::env::var("LURAPH_DBG_NEWCLOSURE").ok());
                let dbg_nc_want: Option<ProtoId> = dbg_nc_env.as_deref().and_then(|v| v.parse().ok());
                let dbg_nc_all = dbg_nc_env.as_deref() == Some("ALL");
                if let Some(_cpid) = child_pid {
                    if dbg_nc_all || dbg_nc_want == child_pid {
                        let cid_of = |col: u8| -> Option<i64> {
                            let tbl = self.const_cols[col as usize].as_ref()?.clone();
                            let tb = tbl.borrow();
                            let idx = self.pc;
                            let idt = match tb.raw_get_int(-1) { Val::Table(t) => Some(t), _ => match tb.raw_get_int(-2) { Val::Table(t) => Some(t), _ => None } }?;
                            let raw = idt.borrow().raw_get_int(idx as i64);
                            raw.as_i64()
                        };
                        let p_cid = cid_of(*proto_col);
                        let d_cid = cid_of(*desc_col);
                        if dbg_nc_all {
                            eprintln!("[NC-PAIR] child={} proto_cid={:?} desc_cid={:?}", _cpid, p_cid, d_cid);
                        }
                        if dbg_nc_want == child_pid {
                            eprintln!("[DBG NEWCLOSURE] child={:?} pc={} proto_val={} desc_val={} proto_cid={:?} desc_cid={:?} is_args_table={} kinds={:?}", child_pid, self.pc, val_summary_dbg(&proto_val), val_summary_dbg(&desc_val), p_cid, d_cid, is_args_table, kinds);
                            if let Val::Table(dt) = &desc_val {
                                let db = dt.borrow();
                                let slots: Vec<String> = (1..=8i64).map(|i| format!("{}:{}", i, val_summary_dbg(&db.raw_get_int(i)))).collect();
                                eprintln!("  desc id={} arr={} entries={} slots=[{}] m2={} m1={} m0={}", db.id, db.array.len(), db.entries.len(), slots.join(", "), val_summary_dbg(&db.raw_get_int(-2)), val_summary_dbg(&db.raw_get_int(-1)), val_summary_dbg(&db.raw_get_int(0)));
                            }
                            if let Val::Closure(c) = &proto_val {
                                eprintln!("  closure id={} tag={:?}", c.id, c.tag);
                            }
                        }
                    }
                }
                let upval_desc = if *is_args_table {
                    if let Val::Table(ref args_tbl) = desc_val {
                        let ab = args_tbl.borrow();
                        let uv_m2 = ab.raw_get_int(-2);
                        let uv_m1 = ab.raw_get_int(-1);
                        let uv_0 = ab.raw_get_int(0);
                        let uv_tbl = if matches!(uv_m2, Val::Table(_)) {
                            uv_m2
                        } else if matches!(uv_m1, Val::Table(_)) {
                            uv_m1
                        } else if matches!(uv_0, Val::Table(_)) {
                            uv_0
                        } else {
                            Val::Nil
                        };
                        if let Some(cpid) = child_pid {
                            // Always scan slots 1..=16 (ignoring nil holes where the runtime upval table is plugged in,
                            // and ignoring whether length is stored in dL[0] vs dL[-2])!
                            let mut l2 = Vec::with_capacity(16);
                            for i in 1..=16i64 {
                                l2.push(ab.raw_get_int(i));
                            }
                            self.proto_l2_args.entry(cpid).or_insert(l2);
                        }
                        uv_tbl
                    } else {
                        Val::Nil
                    }
                } else {
                    desc_val
                };

                let upvals = parse_upval_specs(&upval_desc, *kinds);

                if let Some(cpid) = child_pid {
                    self.discovered_protos.push(cpid);
                    self.out_ops.push(IrOp::NewClosure {
                        dst,
                        proto_id: cpid,
                        upvals,
                    });
                } else {
                    let cv = self.val_to_const(proto_val);
                    self.out_ops.push(IrOp::Move {
                        dst,
                        src: IrVal::Const(cv),
                    });
                }
                }
            }
            TmplOp::CloseUpvals { regs } => {
                let rs = regs.iter().map(|r| self.eval_u32(r)).collect();
                self.out_ops.push(IrOp::CloseUpvals { regs: rs });
            }
            TmplOp::SetKey { key_idx, val } => {
                let v = self.inst_val(val);
                self.out_ops.push(IrOp::SetKey {
                    key_idx: *key_idx,
                    val: v,
                });
            }
            TmplOp::GetKey { dst, key_idx } => {
                let d = self.eval_u32(dst);
                self.out_ops.push(IrOp::GetKey {
                    dst: d,
                    key_idx: *key_idx,
                });
            }
            TmplOp::ForNumPrep { base_reg } => {
                let b = self.eval_u32(base_reg);
                self.out_ops.push(IrOp::ForNumPrep { base_reg: b });
            }
            TmplOp::ForGenPrep {
                base_reg,
                var_count,
            } => {
                let b = self.eval_u32(base_reg);
                let vc = self.eval_u32(var_count).min(64);
                self.out_ops.push(IrOp::ForGenPrep {
                    base_reg: b,
                    var_count: vc,
                });
            }
            TmplOp::ForPop => {
                self.out_ops.push(IrOp::ForPop);
            }
            TmplOp::ClearRegs { start, end } => {
                let s = self.eval_u32(start);
                let e = self.eval_u32(end).min(s.saturating_add(256));
                self.out_ops.push(IrOp::ClearRegs { start: s, end: e });
            }
            TmplOp::UnpackToRegs {
                src_reg,
                start_idx,
                end_idx,
                dst_base,
            } => {
                let sr = self.eval_u32(src_reg);
                let s = self.eval_const_i64(start_idx).unwrap_or(1).max(1);
                let e = self.eval_const_i64(end_idx).unwrap_or(0).min(s.saturating_add(63));
                let dst = self.eval_u32(dst_base);
                for i in s..=e {
                    let off = (i - s) as u32;
                    self.out_ops.push(IrOp::GetTable {
                        dst: dst.saturating_add(off),
                        tbl: IrVal::Reg(sr),
                        key: IrVal::Const(ConstVal::Num(i as f64)),
                    });
                }
            }
        }
    }

    fn inst_term(
        &mut self,
        term: &TmplTerm,
        disp_id: u32,
        fallthrough_pc: usize,
        reg_consts: &FxHashMap<u32, i64>,
    ) -> RawEdgeTerm {
        match term {
            TmplTerm::Fallthrough => RawEdgeTerm::Fallthrough(disp_id, fallthrough_pc),
            TmplTerm::Jump(tgt) => {
                let t = (self.eval_const_i64(tgt).unwrap_or(-1) + 1).max(0) as usize;
                RawEdgeTerm::Jump(disp_id, t)
            }
            TmplTerm::JumpReg(r) => {
                let reg = self.eval_u32(r);
                if let Some(&tgt_raw) = reg_consts.get(&reg) {
                    RawEdgeTerm::Jump(disp_id, (tgt_raw + 1).max(0) as usize)
                } else {
                    RawEdgeTerm::IndirectJump {
                        reg,
                        targets: Vec::new(),
                    }
                }
            }
            TmplTerm::CondJump {
                cond,
                then_target,
                else_target,
            } => {
                let ic = self.inst_cond(cond);
                let t_pc = match then_target {
                    Some(tv) => (self.eval_const_i64(tv).unwrap_or(-1) + 1).max(0) as usize,
                    None => fallthrough_pc,
                };
                let e_pc = match else_target {
                    Some(tv) => (self.eval_const_i64(tv).unwrap_or(-1) + 1).max(0) as usize,
                    None => fallthrough_pc,
                };
                RawEdgeTerm::CondJump {
                    cond: ic,
                    then_target: (disp_id, t_pc),
                    else_target: (disp_id, e_pc),
                }
            }
            TmplTerm::ForNumStep {
                var_reg,
                body_target,
                exit_target,
            } => {
                let vr = self.eval_u32(var_reg);
                let b_pc = (self.eval_const_i64(body_target).unwrap_or(-1) + 1).max(0) as usize;
                let e_pc = (self.eval_const_i64(exit_target).unwrap_or(-1) + 1).max(0) as usize;
                RawEdgeTerm::ForNumStep {
                    var_reg: vr,
                    body_target: (disp_id, b_pc),
                    exit_target: (disp_id, e_pc),
                }
            }
            TmplTerm::ForGenStep {
                base_reg,
                num_vars,
                body_target,
                exit_target,
            } => {
                let br = self.eval_u32(base_reg);
                let var_regs = (0..(*num_vars as u32).min(256))
                    .map(|i| br.saturating_add(i))
                    .collect();
                let b_pc = (self.eval_const_i64(body_target).unwrap_or(-1) + 1).max(0) as usize;
                let e_pc = (self.eval_const_i64(exit_target).unwrap_or(-1) + 1).max(0) as usize;
                RawEdgeTerm::ForGenStep {
                    base_reg: br,
                    var_regs,
                    body_target: (disp_id, b_pc),
                    exit_target: (disp_id, e_pc),
                }
            }
            TmplTerm::Return(rv) => RawEdgeTerm::Return(self.inst_return_vals(rv)),
            TmplTerm::TailCall { func, args } => RawEdgeTerm::TailCall {
                func: self.inst_val(func),
                args: self.inst_call_args(args),
            },
        }
    }
}

fn parse_upval_specs(desc: &Val, kinds: UpvalKindMap) -> Vec<UpvalCaptureSpec> {
    let Val::Table(t) = desc else {
        return Vec::new();
    };
    let tb = t.borrow();
    let count = tb.raw_len() / 3;
    let mut specs = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * 3;
        let slot = tb
            .raw_get_int((base + kinds.slot_off) as i64)
            .as_i64()
            .unwrap_or(0)
            .max(0) as u32;
        let kind = tb
            .raw_get_int((base + kinds.kind_off) as i64)
            .as_i64()
            .unwrap_or(-1);
        let len = tb
            .raw_get_int((base + kinds.len_off) as i64)
            .as_i64()
            .unwrap_or(0)
            .max(0) as u32;
        if kind == kinds.kind_open {
            specs.push(UpvalCaptureSpec::OpenReg(slot));
        } else if kind == kinds.kind_copy {
            specs.push(UpvalCaptureSpec::CopyReg(slot));
        } else if kind == kinds.kind_parent {
            specs.push(UpvalCaptureSpec::ParentUpval(slot));
        } else if kind == kinds.kind_vararg {
            specs.push(UpvalCaptureSpec::VarargRange { reg: slot, len });
        } else {
            specs.push(UpvalCaptureSpec::OpenReg(slot));
        }
    }
    specs
}

// ============================================================================
// Lightweight per-block constant propagation for KeyReg & JumpReg resolution
// ============================================================================

fn resolve_jump_reg_targets(
    reg: u32,
    state: &RegState,
    keys: &[Option<u32>; 3],
) -> Option<Vec<i64>> {
    if let Some(&c) = state.consts.get(&reg) {
        return Some(vec![c]);
    }
    if let Some(ab) = state.abs.get(&reg) {
        return ab.samples(MAX_TARGET_ENUM);
    }
    let _ = keys;
    None
}

/// Compute the exact value set (or conservative range for huge loops) of a numeric `for`
/// loop variable from the `start`, `limit` and `step` values captured at `ForNumPrep`.
fn for_num_values_abs(start: &IntAbs, limit: &IntAbs, step: &IntAbs) -> Option<IntAbs> {
    let s0 = start.singleton()?;
    let l0 = limit.singleton()?;
    let st0 = step.singleton()?;
    if st0 == 0 {
        return if s0 >= l0 {
            IntAbs::from_bounds(s0, s0)
        } else {
            None
        };
    }
    if st0 > 0 {
        if s0 > l0 {
            return None;
        }
        let count = (l0 as i128 - s0 as i128) / st0 as i128 + 1;
        let last = (s0 as i128 + (count - 1) * st0 as i128) as i64;
        if count <= MAX_ABS_SET as i128 {
            let mut vals = Vec::with_capacity(count as usize);
            for k in 0..count {
                vals.push((s0 as i128 + k * st0 as i128) as i64);
            }
            IntAbs::from_vec(vals)
        } else {
            IntAbs::from_bounds(s0, last)
        }
    } else {
        if s0 < l0 {
            return None;
        }
        let nstep = -(st0 as i128);
        let count = (s0 as i128 - l0 as i128) / nstep + 1;
        let last = (s0 as i128 - (count - 1) * nstep) as i64;
        if count <= MAX_ABS_SET as i128 {
            let mut vals = Vec::with_capacity(count as usize);
            for k in 0..count {
                vals.push((s0 as i128 - k * nstep) as i64);
            }
            IntAbs::from_vec(vals)
        } else {
            IntAbs::from_bounds(last, s0)
        }
    }
}

fn resolve_i64(val: &IrVal, regs: &FxHashMap<u32, i64>, keys: &[Option<u32>; 3]) -> Option<i64> {
    match val {
        IrVal::Const(c) => c.as_i64(),
        IrVal::Reg(r) => regs.get(r).copied(),
        IrVal::KeyReg(k) => keys[*k as usize].map(|v| v as i64),
        _ => None,
    }
}

fn eval_binop_i64(op: IrBinOp, a: i64, b: i64) -> Option<i64> {
    let au = a as u32;
    let bu = b as u32;
    Some(match op {
        IrBinOp::Add => a.wrapping_add(b),
        IrBinOp::Sub => a.wrapping_sub(b),
        IrBinOp::Mul => a.wrapping_mul(b),
        IrBinOp::FloorDiv if b != 0 => {
            if b > 0 {
                a.div_euclid(b)
            } else {
                ((a as f64) / (b as f64)).floor() as i64
            }
        }
        IrBinOp::Mod if b != 0 => {
            if b > 0 {
                a.rem_euclid(b)
            } else {
                let q = ((a as f64) / (b as f64)).floor() as i64;
                a.wrapping_sub(b.wrapping_mul(q))
            }
        }
        IrBinOp::BitXor => (au ^ bu) as i64,
        IrBinOp::BitAnd => (au & bu) as i64,
        IrBinOp::BitOr => (au | bu) as i64,
        IrBinOp::BitLshift => {
            if b < 0 {
                let s = (-b) as u32;
                if s >= 32 { 0 } else { (au >> s) as i64 }
            } else {
                let s = b as u32;
                if s >= 32 { 0 } else { (au << s) as i64 }
            }
        }
        IrBinOp::BitRshift => {
            if b < 0 {
                let s = (-b) as u32;
                if s >= 32 { 0 } else { (au << s) as i64 }
            } else {
                let s = b as u32;
                if s >= 32 { 0 } else { (au >> s) as i64 }
            }
        }
        IrBinOp::BitArshift => {
            let s = (b.clamp(0, 31)) as u32;
            (((au as i32) >> s) as u32) as i64
        }
        IrBinOp::BitLrotate => au.rotate_left((b.rem_euclid(32)) as u32) as i64,
        IrBinOp::BitRrotate => au.rotate_right((b.rem_euclid(32)) as u32) as i64,
        IrBinOp::Imul32 => au.wrapping_mul(bu) as i64,
        _ => return None,
    })
}

fn resolve_abs(
    val: &IrVal,
    state: &RegState,
    keys: &[Option<u32>; 3],
) -> Option<IntAbs> {
    match val {
        IrVal::Const(ConstVal::Num(n)) if n.is_finite() && n.fract() == 0.0 => {
            if *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                Some(IntAbs::Set(vec![*n as i64]))
            } else {
                None
            }
        }
        IrVal::Reg(r) => state.reg_abs(*r),
        IrVal::KeyReg(k) => keys[*k as usize].map(|v| IntAbs::Set(vec![v as i64])),
        _ => None,
    }
}

fn resolve_f64_range(
    val: &IrVal,
    state: &RegState,
    keys: &[Option<u32>; 3],
) -> Option<(f64, f64)> {
    match val {
        IrVal::Const(ConstVal::Num(n)) if n.is_finite() => Some((*n, *n)),
        IrVal::Reg(r) => {
            if let Some(&f) = state.floats.get(r) {
                Some((f, f))
            } else if let Some(&(a, b)) = state.fabs.get(r) {
                Some((a, b))
            } else if let Some(ab) = state.reg_abs(*r) {
                Some((ab.lo() as f64, ab.hi() as f64))
            } else {
                None
            }
        }
        IrVal::KeyReg(k) => keys[*k as usize].map(|v| {
            let f = v as f64;
            (f, f)
        }),
        _ => None,
    }
}

/// Conservative bounds of `floor(a / b)` for real intervals `a ∈ [al, ah]`, `b ∈ [bl, bh]`.
fn floor_div_interval(al: f64, ah: f64, bl: f64, bh: f64) -> Option<(f64, f64)> {
    let (ql, qh) = if bl > 0.0 {
        (al / bh, ah / bl)
    } else if bh < 0.0 {
        (ah / bh, al / bl)
    } else {
        return None;
    };
    if !ql.is_finite() || !qh.is_finite() {
        return None;
    }
    // Widen exact-integer quotients by one to stay robust against rounding at the boundary,
    // except `floor(a / b)` is always `>= 0` when `a >= 0` and `b > 0`.
    let mut lo = ql.floor();
    if ql == lo {
        lo -= 1.0;
    }
    if al >= 0.0 && bl > 0.0 && lo < 0.0 {
        lo = 0.0;
    }
    let mut hi = qh.floor();
    if qh == hi {
        hi += 1.0;
    }
    Some((lo, hi))
}

fn abs_binop(op: IrBinOp, a: &IntAbs, b: &IntAbs) -> Option<IntAbs> {
    // Exact finite-set evaluation when the Cartesian product stays tiny.
    if let (Some(sa), Some(sb)) = (a.samples(64), b.samples(64)) {
        if sa.len().saturating_mul(sb.len()) <= 512 {
            let mut out = Vec::with_capacity(sa.len().saturating_mul(sb.len()));
            for &x in &sa {
                for &y in &sb {
                    out.push(eval_binop_i64(op, x, y)?);
                }
            }
            return IntAbs::from_vec(out);
        }
    }
    let (alo, ahi, blo, bhi) = (a.lo(), a.hi(), b.lo(), b.hi());
    match op {
        IrBinOp::Add => {
            let lo = alo as i128 + blo as i128;
            let hi = ahi as i128 + bhi as i128;
            if lo < i64::MIN as i128 || hi > i64::MAX as i128 {
                return None;
            }
            IntAbs::from_bounds(lo as i64, hi as i64)
        }
        IrBinOp::Sub => {
            let lo = alo as i128 - bhi as i128;
            let hi = ahi as i128 - blo as i128;
            if lo < i64::MIN as i128 || hi > i64::MAX as i128 {
                return None;
            }
            IntAbs::from_bounds(lo as i64, hi as i64)
        }
        IrBinOp::Mul => {
            let ps = [
                alo as i128 * blo as i128,
                alo as i128 * bhi as i128,
                ahi as i128 * blo as i128,
                ahi as i128 * bhi as i128,
            ];
            let lo = ps.iter().min().copied().unwrap_or(0);
            let hi = ps.iter().max().copied().unwrap_or(0);
            if lo < i64::MIN as i128 || hi > i64::MAX as i128 {
                return None;
            }
            IntAbs::from_bounds(lo as i64, hi as i64)
        }
        IrBinOp::FloorDiv => {
            if blo == bhi && blo != 0 {
                let f = |x: i64| -> i64 {
                    if blo > 0 {
                        x.div_euclid(blo)
                    } else {
                        ((x as f64) / (blo as f64)).floor() as i64
                    }
                };
                let (x1, x2) = (f(alo), f(ahi));
                let (lo, hi) = if blo > 0 { (x1, x2) } else { (x2, x1) };
                IntAbs::from_bounds(lo, hi)
            } else if alo >= 0 && blo > 0 {
                let f = |x: i64, d: i64| x.div_euclid(d);
                IntAbs::from_bounds(f(alo, bhi), f(ahi, blo))
            } else {
                None
            }
        }
        IrBinOp::Mod => {
            if blo == bhi && blo != 0 {
                if blo == 1 || blo == -1 {
                    return IntAbs::from_bounds(0, 0);
                }
                if blo > 0 {
                    if alo >= 0 && ahi < blo {
                        return IntAbs::from_bounds(alo, ahi);
                    }
                    let hi = if alo >= 0 && ahi < blo * 2 {
                        (blo - 1).min(ahi)
                    } else {
                        blo - 1
                    };
                    return IntAbs::from_bounds(0, hi);
                }
                IntAbs::from_bounds(blo + 1, 0)
            } else {
                None
            }
        }
        IrBinOp::BitAnd => {
            if blo == bhi && blo >= 0 {
                let mask = blo as u32;
                if mask == 0 {
                    return IntAbs::from_bounds(0, 0);
                }
                if alo >= 0 && mask & mask.wrapping_add(1) == 0 && ahi <= mask as i64 {
                    return IntAbs::from_bounds(alo, ahi);
                }
                let hi = if alo >= 0 && ahi <= u32::MAX as i64 {
                    ahi.min(mask as i64)
                } else {
                    mask as i64
                };
                return IntAbs::from_bounds(0, hi);
            }
            if alo == ahi && alo >= 0 {
                let mask = alo as u32;
                if mask == 0 {
                    return IntAbs::from_bounds(0, 0);
                }
                if blo >= 0 && mask & mask.wrapping_add(1) == 0 && bhi <= mask as i64 {
                    return IntAbs::from_bounds(blo, bhi);
                }
                let hi = if blo >= 0 && bhi <= u32::MAX as i64 {
                    bhi.min(mask as i64)
                } else {
                    mask as i64
                };
                return IntAbs::from_bounds(0, hi);
            }
            IntAbs::from_bounds(0, u32::MAX as i64)
        }
        IrBinOp::BitOr | IrBinOp::BitXor => {
            if alo >= 0 && blo >= 0 && ahi <= u32::MAX as i64 && bhi <= u32::MAX as i64 {
                let max_bits = (ahi as u64 | bhi as u64).leading_zeros();
                let bits = 64 - max_bits.max(1);
                if bits <= 32 {
                    let hi = ((1u64 << bits) - 1) as i64;
                    return IntAbs::from_bounds(0, hi);
                }
            }
            IntAbs::from_bounds(0, u32::MAX as i64)
        }
        IrBinOp::BitRshift | IrBinOp::BitArshift => {
            if blo == bhi && (0..32).contains(&blo) && alo >= 0 && ahi <= u32::MAX as i64 {
                return IntAbs::from_bounds(alo >> (blo as u32), ahi >> (blo as u32));
            }
            if op == IrBinOp::BitRshift {
                IntAbs::from_bounds(0, u32::MAX as i64)
            } else {
                IntAbs::from_bounds(i32::MIN as i64, u32::MAX as i64)
            }
        }
        IrBinOp::BitLshift => {
            if blo == bhi && (0..32).contains(&blo) && alo >= 0 {
                let s = blo as u32;
                if let (Some(lo), Some(hi)) = ((alo as u64).checked_shl(s), (ahi as u64).checked_shl(s)) {
                    if hi <= u32::MAX as u64 && lo <= hi {
                        return IntAbs::from_bounds(lo as i64, hi as i64);
                    }
                }
            }
            IntAbs::from_bounds(0, u32::MAX as i64)
        }
        IrBinOp::BitLrotate | IrBinOp::BitRrotate => IntAbs::from_bounds(0, u32::MAX as i64),
        _ => None,
    }
}

fn abs_unop(op: IrUnOp, a: &IntAbs) -> Option<IntAbs> {
    if let Some(vals) = a.samples(64) {
        let mut out = Vec::with_capacity(vals.len());
        for x in vals {
            let r = match op {
                IrUnOp::Neg => x.checked_neg()?,
                IrUnOp::BitNot => (!(x as u32)) as i64,
                IrUnOp::ToU32 => (x as u32) as i64,
                _ => return None,
            };
            out.push(r);
        }
        return IntAbs::from_vec(out);
    }
    let (lo, hi) = (a.lo(), a.hi());
    match op {
        IrUnOp::Neg => {
            if lo == i64::MIN {
                None
            } else {
                IntAbs::from_bounds(-hi, -lo)
            }
        }
        IrUnOp::BitNot => {
            if lo >= 0 && hi <= u32::MAX as i64 {
                IntAbs::from_bounds(
                    (!(hi as u32)) as i64,
                    (!(lo as u32)) as i64,
                )
            } else {
                None
            }
        }
        IrUnOp::ToU32 => {
            if lo >= 0 && hi <= u32::MAX as i64 {
                IntAbs::from_bounds(lo, hi)
            } else if lo >= i32::MIN as i64 && hi < 0 {
                IntAbs::from_bounds(lo + (1i64 << 32), hi + (1i64 << 32))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn eval_builtin_i64_values(builtin: BuiltinId, vals: &[i64]) -> Option<i64> {
    let v = |i: usize| vals.get(i).copied();
    match builtin {
        BuiltinId::Bit32Band => {
            if vals.is_empty() {
                return None;
            }
            let mut acc = u32::MAX;
            for &x in vals {
                acc &= x as u32;
            }
            Some(acc as i64)
        }
        BuiltinId::Bit32Bor => {
            if vals.is_empty() {
                return None;
            }
            let mut acc = 0u32;
            for &x in vals {
                acc |= x as u32;
            }
            Some(acc as i64)
        }
        BuiltinId::Bit32Bxor => {
            if vals.is_empty() {
                return None;
            }
            let mut acc = 0u32;
            for &x in vals {
                acc ^= x as u32;
            }
            Some(acc as i64)
        }
        BuiltinId::Bit32Bnot => Some((!(v(0)? as u32)) as i64),
        BuiltinId::Bit32Lshift => {
            let a = v(0)? as u32;
            let b = v(1)?;
            if b >= 32 || b <= -32 {
                Some(0)
            } else if b < 0 {
                Some((a >> ((-b) as u32)) as i64)
            } else {
                Some((a.wrapping_shl(b as u32)) as i64)
            }
        }
        BuiltinId::Bit32Rshift => {
            let a = v(0)? as u32;
            let b = v(1)?;
            if b >= 32 || b <= -32 {
                Some(0)
            } else if b < 0 {
                Some(a.wrapping_shl((-b) as u32) as i64)
            } else {
                Some((a >> (b as u32)) as i64)
            }
        }
        BuiltinId::Bit32Arshift => {
            let a = v(0)? as i32;
            let b = v(1)?;
            if b < 0 {
                return None;
            }
            if b >= 32 {
                Some(if a < 0 { -1 } else { 0 })
            } else {
                Some((a >> (b as u32)) as i64)
            }
        }
        BuiltinId::Bit32Lrotate => {
            let a = v(0)? as u32;
            let b = v(1)?;
            Some(a.rotate_left(b.rem_euclid(32) as u32) as i64)
        }
        BuiltinId::Bit32Rrotate => {
            let a = v(0)? as u32;
            let b = v(1)?;
            Some(a.rotate_right(b.rem_euclid(32) as u32) as i64)
        }
        BuiltinId::Bit32Countlz => Some((v(0)? as u32).leading_zeros() as i64),
        BuiltinId::Bit32Countrz => Some((v(0)? as u32).trailing_zeros() as i64),
        BuiltinId::Bit32Byteswap => Some((v(0)? as u32).swap_bytes() as i64),
        BuiltinId::Bit32Extract => {
            let n = v(0)? as u32;
            let f = v(1)?;
            let w = v(2).unwrap_or(1);
            if f < 0 || w <= 0 || f + w > 32 {
                return None;
            }
            let mask = if w >= 32 { u32::MAX } else { (1u32 << (w as u32)) - 1 };
            Some(((n >> (f as u32)) & mask) as i64)
        }
        BuiltinId::MathFloor | BuiltinId::MathCeil => v(0),
        BuiltinId::MathAbs => v(0)?.checked_abs(),
        BuiltinId::MathMin => {
            if vals.is_empty() {
                return None;
            }
            Some(*vals.iter().min().unwrap())
        }
        BuiltinId::MathMax => {
            if vals.is_empty() {
                return None;
            }
            Some(*vals.iter().max().unwrap())
        }
        BuiltinId::MathSign => Some(v(0)?.signum()),
        _ => None,
    }
}

fn collect_call_arg_i64s(
    args: &CallArgs,
    state: &RegState,
    keys: &[Option<u32>; 3],
    max: usize,
) -> Option<Vec<i64>> {
    match args {
        CallArgs::Fixed(vs) => {
            if vs.len() > max {
                return None;
            }
            let mut out = Vec::with_capacity(vs.len());
            for v in vs {
                out.push(resolve_i64(v, &state.consts, keys)?);
            }
            Some(out)
        }
        CallArgs::Range { base, count } => {
            let c = (*count).min(max as u32);
            let mut out = Vec::with_capacity(c as usize);
            for i in 0..c {
                out.push(*state.consts.get(&base.saturating_add(i))?);
            }
            Some(out)
        }
        _ => None,
    }
}

fn builtin_abs(
    builtin: BuiltinId,
    args: &[IrVal],
    state: &RegState,
    keys: &[Option<u32>; 3],
) -> Option<IntAbs> {
    let a = |i: usize| args.get(i).and_then(|v| resolve_abs(v, state, keys));
    let fold_bit_variadic = |op: IrBinOp| -> Option<IntAbs> {
        if args.is_empty() {
            return None;
        }
        let mut acc_opt: Option<IntAbs> = None;
        let mut all_known = true;
        let mut min_u32_hi: i64 = u32::MAX as i64;
        for i in 0..args.len() {
            if let Some(x) = a(i) {
                if op == IrBinOp::BitAnd && x.lo() >= 0 && x.hi() <= u32::MAX as i64 {
                    min_u32_hi = min_u32_hi.min(x.hi());
                }
                acc_opt = match acc_opt {
                    None => Some(x),
                    Some(prev) => abs_binop(op, &prev, &x),
                };
            } else {
                all_known = false;
            }
        }
        if all_known {
            if let Some(res) = acc_opt {
                return Some(res);
            }
        }
        if op == IrBinOp::BitAnd {
            IntAbs::from_bounds(0, min_u32_hi)
        } else {
            IntAbs::from_bounds(0, u32::MAX as i64)
        }
    };
    let bit2 = |op: IrBinOp| -> Option<IntAbs> {
        if let (Some(x), Some(y)) = (a(0), a(1)) {
            if let Some(r) = abs_binop(op, &x, &y) {
                return Some(r);
            }
        }
        if op == IrBinOp::BitArshift {
            IntAbs::from_bounds(i32::MIN as i64, u32::MAX as i64)
        } else {
            IntAbs::from_bounds(0, u32::MAX as i64)
        }
    };
    match builtin {
        BuiltinId::Bit32Band => fold_bit_variadic(IrBinOp::BitAnd),
        BuiltinId::Bit32Bxor => fold_bit_variadic(IrBinOp::BitXor),
        BuiltinId::Bit32Bor => fold_bit_variadic(IrBinOp::BitOr),
        BuiltinId::Bit32Bnot => a(0)
            .and_then(|x| abs_unop(IrUnOp::BitNot, &x))
            .or_else(|| IntAbs::from_bounds(0, u32::MAX as i64)),
        BuiltinId::Bit32Lshift => bit2(IrBinOp::BitLshift),
        BuiltinId::Bit32Rshift => bit2(IrBinOp::BitRshift),
        BuiltinId::Bit32Arshift => bit2(IrBinOp::BitArshift),
        BuiltinId::Bit32Lrotate => bit2(IrBinOp::BitLrotate),
        BuiltinId::Bit32Rrotate => bit2(IrBinOp::BitRrotate),
        BuiltinId::Bit32Extract | BuiltinId::Bit32Replace | BuiltinId::Bit32Byteswap => {
            IntAbs::from_bounds(0, u32::MAX as i64)
        }
        BuiltinId::Bit32Countlz | BuiltinId::Bit32Countrz => IntAbs::from_bounds(0, 32),
        BuiltinId::MathAbs => match a(0) {
            Some(x) => {
                let m = x.lo().unsigned_abs().max(x.hi().unsigned_abs());
                if m > i64::MAX as u64 {
                    None
                } else {
                    IntAbs::from_bounds(0, m as i64)
                }
            }
            None => Some(IntAbs::Range(0, 9_007_199_254_740_992)),
        },
        BuiltinId::MathFloor | BuiltinId::MathCeil => a(0),
        BuiltinId::BufferReadu8 | BuiltinId::StringByte => IntAbs::from_bounds(0, 255),
        BuiltinId::BufferReadi8 => IntAbs::from_bounds(-128, 127),
        BuiltinId::BufferReadu16 => IntAbs::from_bounds(0, 65535),
        BuiltinId::BufferReadi16 => IntAbs::from_bounds(-32768, 32767),
        BuiltinId::BufferReadu32 => IntAbs::from_bounds(0, u32::MAX as i64),
        BuiltinId::BufferReadi32 => IntAbs::from_bounds(i32::MIN as i64, i32::MAX as i64),
        BuiltinId::MathMin => {
            if args.is_empty() {
                return None;
            }
            let mut lo = i64::MAX;
            let mut hi = i64::MAX;
            for i in 0..args.len() {
                let x = a(i)?;
                lo = lo.min(x.lo());
                hi = hi.min(x.hi());
            }
            IntAbs::from_bounds(lo, hi)
        }
        BuiltinId::MathMax => {
            if args.is_empty() {
                return None;
            }
            let mut lo = i64::MIN;
            let mut hi = i64::MIN;
            for i in 0..args.len() {
                let x = a(i)?;
                lo = lo.max(x.lo());
                hi = hi.max(x.hi());
            }
            IntAbs::from_bounds(lo, hi)
        }
        _ => None,
    }
}

fn known_fn_abs_call(
    kf: KnownFn,
    args: &CallArgs,
    state: &RegState,
    keys: &[Option<u32>; 3],
) -> Option<IntAbs> {
    let arg_len = match args {
        CallArgs::Fixed(vs) => vs.len(),
        CallArgs::Range { count, .. } => (*count).min(256) as usize,
        CallArgs::RangeWithPack { fixed, .. } => fixed.len(),
        CallArgs::RangeOpen { fixed_count, .. } => (*fixed_count).min(256) as usize,
    };
    let a = |i: usize| {
        resolve_call_arg_val(args, i).and_then(|v| resolve_abs(&v, state, keys))
    };
    let fold_bit_variadic = |op: IrBinOp| -> Option<IntAbs> {
        let is_exact_args = matches!(args, CallArgs::Fixed(_) | CallArgs::Range { .. }) && arg_len > 0;
        let mut acc_opt: Option<IntAbs> = None;
        let mut all_known = is_exact_args;
        let mut min_u32_hi: i64 = u32::MAX as i64;
        for i in 0..arg_len {
            if let Some(x) = a(i) {
                if op == IrBinOp::BitAnd && x.lo() >= 0 && x.hi() <= u32::MAX as i64 {
                    min_u32_hi = min_u32_hi.min(x.hi());
                }
                acc_opt = match acc_opt {
                    None => Some(x),
                    Some(prev) => abs_binop(op, &prev, &x),
                };
            } else {
                all_known = false;
            }
        }
        if all_known {
            if let Some(res) = acc_opt {
                return Some(res);
            }
        }
        if op == IrBinOp::BitAnd {
            IntAbs::from_bounds(0, min_u32_hi)
        } else {
            IntAbs::from_bounds(0, u32::MAX as i64)
        }
    };
    let bit2 = |op: IrBinOp| -> Option<IntAbs> {
        if let (Some(x), Some(y)) = (a(0), a(1)) {
            if let Some(r) = abs_binop(op, &x, &y) {
                return Some(r);
            }
        }
        if op == IrBinOp::BitArshift {
            IntAbs::from_bounds(i32::MIN as i64, u32::MAX as i64)
        } else {
            IntAbs::from_bounds(0, u32::MAX as i64)
        }
    };
    match kf {
        KnownFn::MathFloor | KnownFn::MathCeil => a(0),
        KnownFn::MathAbs => match a(0) {
            Some(x) => {
                let m = x.lo().unsigned_abs().max(x.hi().unsigned_abs());
                if m > i64::MAX as u64 {
                    None
                } else {
                    IntAbs::from_bounds(0, m as i64)
                }
            }
            None => Some(IntAbs::Range(0, 9_007_199_254_740_992)),
        },
        KnownFn::MathRandom => match (a(0), a(1)) {
            (Some(x), Some(y)) => {
                let lo = x.lo();
                let hi = y.hi();
                if lo <= hi {
                    IntAbs::from_bounds(lo, hi)
                } else {
                    None
                }
            }
            (Some(x), None) => {
                if x.hi() >= 1 {
                    IntAbs::from_bounds(1, x.hi())
                } else {
                    None
                }
            }
            _ => None,
        },
        KnownFn::MathMin => {
            if let CallArgs::Fixed(vs) = args {
                if vs.is_empty() {
                    return None;
                }
                let mut lo = i64::MAX;
                let mut hi = i64::MAX;
                for v in vs {
                    let x = resolve_abs(v, state, keys)?;
                    lo = lo.min(x.lo());
                    hi = hi.min(x.hi());
                }
                IntAbs::from_bounds(lo, hi)
            } else {
                None
            }
        }
        KnownFn::MathMax => {
            if let CallArgs::Fixed(vs) = args {
                if vs.is_empty() {
                    return None;
                }
                let mut lo = i64::MIN;
                let mut hi = i64::MIN;
                for v in vs {
                    let x = resolve_abs(v, state, keys)?;
                    lo = lo.max(x.lo());
                    hi = hi.max(x.hi());
                }
                IntAbs::from_bounds(lo, hi)
            } else {
                None
            }
        }
        KnownFn::Bit32Band => fold_bit_variadic(IrBinOp::BitAnd),
        KnownFn::Bit32Bxor => fold_bit_variadic(IrBinOp::BitXor),
        KnownFn::Bit32Bor => fold_bit_variadic(IrBinOp::BitOr),
        KnownFn::Bit32Bnot => a(0)
            .and_then(|x| abs_unop(IrUnOp::BitNot, &x))
            .or_else(|| IntAbs::from_bounds(0, u32::MAX as i64)),
        KnownFn::Bit32Lshift => bit2(IrBinOp::BitLshift),
        KnownFn::Bit32Rshift => bit2(IrBinOp::BitRshift),
        KnownFn::Bit32Arshift => bit2(IrBinOp::BitArshift),
        KnownFn::Bit32Lrotate => bit2(IrBinOp::BitLrotate),
        KnownFn::Bit32Rrotate => bit2(IrBinOp::BitRrotate),
        KnownFn::BufferReadu8 => IntAbs::from_bounds(0, 255),
        KnownFn::BufferReadi8 => IntAbs::from_bounds(-128, 127),
        KnownFn::BufferReadu16 => IntAbs::from_bounds(0, 65535),
        KnownFn::BufferReadi16 => IntAbs::from_bounds(-32768, 32767),
        KnownFn::BufferReadu32 => IntAbs::from_bounds(0, u32::MAX as i64),
        KnownFn::BufferReadi32 => IntAbs::from_bounds(i32::MIN as i64, i32::MAX as i64),
        KnownFn::StringByte => IntAbs::from_bounds(0, 255),
        KnownFn::StringLen => {
            if let Some(bs) =
                resolve_call_arg_val(args, 0).and_then(|v| resolve_bytes(&v, state))
            {
                IntAbs::from_bounds(bs.len() as i64, bs.len() as i64)
            } else {
                IntAbs::from_bounds(0, 0x7fff_ffff)
            }
        }
        _ => None,
    }
}

fn eval_abs_cmp(op: IrBinOp, a: &IntAbs, b: &IntAbs) -> Option<bool> {
    let (alo, ahi, blo, bhi) = (a.lo(), a.hi(), b.lo(), b.hi());
    match op {
        IrBinOp::Lt => {
            if ahi < blo {
                Some(true)
            } else if alo >= bhi {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Le => {
            if ahi <= blo {
                Some(true)
            } else if alo > bhi {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Gt => {
            if alo > bhi {
                Some(true)
            } else if ahi <= blo {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Ge => {
            if alo >= bhi {
                Some(true)
            } else if ahi < blo {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Eq | IrBinOp::Ne => {
            let disjoint = ahi < blo || bhi < alo;
            let eq = if disjoint {
                false
            } else if let (Some(x), Some(y)) = (a.singleton(), b.singleton()) {
                x == y
            } else {
                return None;
            };
            Some(if op == IrBinOp::Eq { eq } else { !eq })
        }
        _ => None,
    }
}

fn eval_fabs_cmp(op: IrBinOp, a: (f64, f64), b: (f64, f64)) -> Option<bool> {
    let (al, ah) = a;
    let (bl, bh) = b;
    if !(al.is_finite() && ah.is_finite() && bl.is_finite() && bh.is_finite()) {
        return None;
    }
    match op {
        IrBinOp::Lt => {
            if ah < bl {
                Some(true)
            } else if al >= bh {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Le => {
            if ah <= bl {
                Some(true)
            } else if al > bh {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Gt => {
            if al > bh {
                Some(true)
            } else if ah <= bl {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Ge => {
            if al >= bh {
                Some(true)
            } else if ah < bl {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Eq | IrBinOp::Ne => {
            if ah < bl || bh < al {
                Some(op == IrBinOp::Ne)
            } else if al == ah && bl == bh && al == bl {
                Some(op == IrBinOp::Eq)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn eval_val_truthy(val: &IrVal, state: &RegState, keys: &[Option<u32>; 3]) -> Option<bool> {
    match val {
        IrVal::Const(ConstVal::Nil) | IrVal::Const(ConstVal::Bool(false)) => Some(false),
        IrVal::Const(
            ConstVal::Bool(true)
            | ConstVal::Num(_)
            | ConstVal::Str(_)
            | ConstVal::Builtin(_)
            | ConstVal::ProtoRef(_)
            | ConstVal::Roblox(_),
        )
        | IrVal::VmInternal(_)
        | IrVal::RuntimeTable
        | IrVal::Env
        | IrVal::Chunk => Some(true),
        IrVal::Const(ConstVal::GlobalPath(parts)) => {
            let root = parts.first().map(|s| s.as_str()).unwrap_or("");
            if matches!(
                root,
                "type"
                    | "typeof"
                    | "tostring"
                    | "tonumber"
                    | "error"
                    | "pairs"
                    | "ipairs"
                    | "next"
                    | "pcall"
                    | "xpcall"
                    | "select"
                    | "unpack"
                    | "rawget"
                    | "rawset"
                    | "setmetatable"
                    | "getmetatable"
                    | "math"
                    | "string"
                    | "table"
                    | "bit32"
                    | "buffer"
                    | "os"
                    | "utf8"
                    | "coroutine"
                    | "task"
                    | "game"
                    | "workspace"
                    | "Instance"
                    | "UDim2"
                    | "Vector2"
                    | "Vector3"
                    | "CFrame"
                    | "Color3"
                    | "Enum"
                    | "tick"
            ) {
                Some(true)
            } else {
                None
            }
        }
        IrVal::Reg(r) => state
            .truthy
            .get(r)
            .copied()
            .or_else(|| state.consts.get(r).map(|_| true)),
        IrVal::KeyReg(k) => keys[*k as usize].map(|_| true),
        _ => None,
    }
}

fn resolve_f64(val: &IrVal, state: &RegState, keys: &[Option<u32>; 3]) -> Option<f64> {
    match val {
        IrVal::Const(ConstVal::Num(n)) if n.is_finite() => Some(*n),
        IrVal::Reg(r) => state
            .floats
            .get(r)
            .copied()
            .or_else(|| state.consts.get(r).map(|&v| v as f64)),
        IrVal::KeyReg(k) => keys[*k as usize].map(|v| v as f64),
        _ => None,
    }
}

fn resolve_obj<'a>(val: &IrVal, state: &'a RegState) -> Option<(u32, &'a RegObj)> {
    if let IrVal::Reg(r) = val {
        let oid = *state.obj_id.get(r)?;
        return Some((oid, state.obj_store.get(&oid)?));
    }
    None
}

fn resolve_call_arg_obj(args: &CallArgs, idx: usize, state: &RegState) -> Option<u32> {
    match args {
        CallArgs::RangeWithPack { fixed, pack_reg } if idx >= fixed.len() => {
            let p_idx = (idx - fixed.len() + 1) as i64;
            let tid = *state.table_id.get(pack_reg)?;
            match state.table_store.get(&tid)?.get(&p_idx) {
                Some(TableElem::Obj(oid)) => Some(*oid),
                _ => None,
            }
        }
        CallArgs::RangeOpen {
            base: _,
            fixed_count,
            pack_reg,
        } if idx >= (*fixed_count).min(256) as usize => {
            let p_idx = (idx - (*fixed_count).min(256) as usize + 1) as i64;
            let tid = *state.table_id.get(pack_reg)?;
            match state.table_store.get(&tid)?.get(&p_idx) {
                Some(TableElem::Obj(oid)) => Some(*oid),
                _ => None,
            }
        }
        _ => {
            let v = resolve_call_arg_val(args, idx)?;
            if let IrVal::Reg(r) = v {
                state.obj_id.get(&r).copied()
            } else {
                None
            }
        }
    }
}

fn eval_path2d_length(
    w: f64,
    h: f64,
    cps: &[((f64, f64, f64, f64), (f64, f64, f64, f64), (f64, f64, f64, f64))],
) -> f64 {
    let p_cps: Vec<crate::vm_exec::roblox_env::Path2DCP> = cps
        .iter()
        .map(|&(pos, lt, rt)| crate::vm_exec::roblox_env::Path2DCP { pos, lt, rt })
        .collect();
    crate::vm_exec::roblox_env::eval_path2d_bezier_length(w, h, &p_cps)
}

fn builtin_ret_type(b: BuiltinId) -> Option<RegType> {
    match b {
        BuiltinId::Type
        | BuiltinId::Typeof
        | BuiltinId::Tostring
        | BuiltinId::BufferTostring
        | BuiltinId::BufferReadstring
        | BuiltinId::TableConcat
        | BuiltinId::StringChar
        | BuiltinId::StringSub
        | BuiltinId::StringRep
        | BuiltinId::StringFormat
        | BuiltinId::StringPack
        | BuiltinId::StringLower
        | BuiltinId::StringUpper
        | BuiltinId::StringReverse
        | BuiltinId::CoroutineStatus => Some(RegType::Str),

        BuiltinId::Rawequal
        | BuiltinId::Bit32Btest
        | BuiltinId::CoroutineIsyieldable => Some(RegType::Bool),

        BuiltinId::Rawlen
        | BuiltinId::BufferLen
        | BuiltinId::BufferReadi8
        | BuiltinId::BufferReadu8
        | BuiltinId::BufferReadi16
        | BuiltinId::BufferReadu16
        | BuiltinId::BufferReadi32
        | BuiltinId::BufferReadu32
        | BuiltinId::BufferReadbits
        | BuiltinId::Bit32Bxor
        | BuiltinId::Bit32Band
        | BuiltinId::Bit32Bor
        | BuiltinId::Bit32Bnot
        | BuiltinId::Bit32Lshift
        | BuiltinId::Bit32Rshift
        | BuiltinId::Bit32Arshift
        | BuiltinId::Bit32Lrotate
        | BuiltinId::Bit32Rrotate
        | BuiltinId::Bit32Extract
        | BuiltinId::Bit32Replace
        | BuiltinId::Bit32Countlz
        | BuiltinId::Bit32Countrz
        | BuiltinId::Bit32Byteswap
        | BuiltinId::StringPacksize
        | BuiltinId::StringLen
        | BuiltinId::MathFloor
        | BuiltinId::MathCeil
        | BuiltinId::MathRound
        | BuiltinId::MathSign => Some(RegType::Int),

        BuiltinId::BufferReadf32 => Some(RegType::F32),

        BuiltinId::MathSin | BuiltinId::MathCos => Some(RegType::UnitFloat),

        BuiltinId::TableCreate
        | BuiltinId::TablePack
        | BuiltinId::TableClone
        | BuiltinId::StringSplit => Some(RegType::Table),

        BuiltinId::Vector2New
        | BuiltinId::Vector3New
        | BuiltinId::VectorCreate => Some(RegType::VecF32),

        BuiltinId::BufferCreate
        | BuiltinId::BufferFromstring
        | BuiltinId::CoroutineCreate
        | BuiltinId::CoroutineRunning
        | BuiltinId::Color3New
        | BuiltinId::Color3FromRgb
        | BuiltinId::Color3FromHsv
        | BuiltinId::UDimNew
        | BuiltinId::UDim2New
        | BuiltinId::RectNew
        | BuiltinId::CFrameNew => Some(RegType::Obj),

        BuiltinId::CoroutineWrap => Some(RegType::Func),
        _ => None,
    }
}

fn reg_type_cannot_equal_const(ty: RegType, c: &ConstVal) -> bool {
    match c {
        ConstVal::Num(n) => match ty {
            RegType::Str
            | RegType::Table
            | RegType::Func
            | RegType::Bool
            | RegType::Obj
            | RegType::VecF32
            | RegType::UnitVec => true,
            RegType::Int => n.is_finite() && n.fract() != 0.0,
            RegType::F32 => n.is_finite() && ((*n as f32) as f64) != *n,
            RegType::UnitFloat => n.is_finite() && n.abs() > 1.01,
        },
        ConstVal::Str(_) => ty != RegType::Str,
        ConstVal::Bool(_) => ty != RegType::Bool,
        ConstVal::Nil => true,
        ConstVal::ProtoRef(_) | ConstVal::Builtin(_) => ty != RegType::Func,
        _ => false,
    }
}

fn val_reg_type(val: &IrVal, state: &RegState) -> Option<RegType> {
    match val {
        IrVal::Reg(r) => state.val_type.get(r).copied(),
        IrVal::Const(ConstVal::Str(_)) => Some(RegType::Str),
        IrVal::Const(ConstVal::Bool(_)) => Some(RegType::Bool),
        IrVal::Const(ConstVal::ProtoRef(_)) | IrVal::Const(ConstVal::Builtin(_)) => {
            Some(RegType::Func)
        }
        IrVal::Const(ConstVal::Num(n)) if n.is_finite() && n.fract() == 0.0 => Some(RegType::Int),
        IrVal::KeyReg(_) => Some(RegType::Int),
        _ => None,
    }
}

fn vals_provably_unequal_by_type(lhs: &IrVal, rhs: &IrVal, state: &RegState) -> bool {
    match (lhs, rhs) {
        (IrVal::Reg(r), IrVal::Const(c)) | (IrVal::Const(c), IrVal::Reg(r)) => state
            .val_type
            .get(r)
            .map_or(false, |&ty| reg_type_cannot_equal_const(ty, c)),
        _ => match (val_reg_type(lhs, state), val_reg_type(rhs, state)) {
            (Some(ta), Some(tb)) => ta.luau_type_tag() != tb.luau_type_tag(),
            _ => false,
        },
    }
}

fn unpack_first_ret_type(fmt: &[u8]) -> Option<RegType> {
    let mut i = 0;
    while i < fmt.len() && matches!(fmt[i], b'<' | b'>' | b'=' | b' ' | b'!') {
        if fmt[i] == b'!' {
            i += 1;
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    if i >= fmt.len() {
        return None;
    }
    match fmt[i] {
        b'b' | b'B' | b'h' | b'H' | b'l' | b'L' | b'j' | b'J' | b'T' | b'i' | b'I' => {
            Some(RegType::Int)
        }
        b'f' => Some(RegType::F32),
        _ => None,
    }
}

fn resolve_bytes(val: &IrVal, state: &RegState) -> Option<Vec<u8>> {
    match val {
        IrVal::Const(ConstVal::Str(bs)) => Some(bs.clone()),
        IrVal::Reg(r) => state.strs.get(r).cloned(),
        _ => None,
    }
}

fn resolve_known_fn(val: &IrVal, state: &RegState) -> Option<KnownFn> {
    match val {
        IrVal::Const(ConstVal::Builtin(b)) => match b {
            BuiltinId::StringByte => Some(KnownFn::StringByte),
            BuiltinId::StringLen => Some(KnownFn::StringLen),
            BuiltinId::TableCreate => Some(KnownFn::TableCreate),
            BuiltinId::TableMove => Some(KnownFn::TableMove),
            BuiltinId::TablePack => Some(KnownFn::TablePack),
            BuiltinId::TableClear
            | BuiltinId::TableInsert
            | BuiltinId::TableRemove
            | BuiltinId::TableSort
            | BuiltinId::TableConcat
            | BuiltinId::TableClone
            | BuiltinId::TableFind
            | BuiltinId::TableMaxn
            | BuiltinId::TableGetn
            | BuiltinId::Rawget
            | BuiltinId::Rawset
            | BuiltinId::Next
            | BuiltinId::Ipairs
            | BuiltinId::Setmetatable => Some(KnownFn::TableArg0),
            BuiltinId::Pairs => Some(KnownFn::PairsFn),
            BuiltinId::StringSub
            | BuiltinId::StringGsub
            | BuiltinId::StringMatch
            | BuiltinId::StringGmatch
            | BuiltinId::StringFind
            | BuiltinId::StringRep
            | BuiltinId::StringFormat
            | BuiltinId::StringPack
            | BuiltinId::StringUnpack
            | BuiltinId::StringPacksize
            | BuiltinId::StringLower
            | BuiltinId::StringUpper
            | BuiltinId::StringReverse
            | BuiltinId::StringSplit
            | BuiltinId::BufferLen
            | BuiltinId::BufferTostring
            | BuiltinId::BufferReadf32
            | BuiltinId::BufferReadf64
            | BuiltinId::BufferWritei8
            | BuiltinId::BufferWriteu8
            | BuiltinId::BufferWritei16
            | BuiltinId::BufferWriteu16
            | BuiltinId::BufferWritei32
            | BuiltinId::BufferWriteu32
            | BuiltinId::BufferWritef32
            | BuiltinId::BufferWritef64
            | BuiltinId::BufferReadstring
            | BuiltinId::BufferWritestring
            | BuiltinId::BufferCopy
            | BuiltinId::BufferFill
            | BuiltinId::BufferReadbits
            | BuiltinId::BufferWritebits
            | BuiltinId::MathRound
            | BuiltinId::MathSign => Some(KnownFn::Arg0Truthy),
            BuiltinId::UDim2New => Some(KnownFn::UDim2New),
            BuiltinId::Type | BuiltinId::Typeof => Some(KnownFn::TypeFn),
            BuiltinId::Tostring => Some(KnownFn::TostringFn),
            BuiltinId::Error => Some(KnownFn::ErrorFn),
            BuiltinId::MathFloor => Some(KnownFn::MathFloor),
            BuiltinId::MathCeil => Some(KnownFn::MathCeil),
            BuiltinId::MathAbs => Some(KnownFn::MathAbs),
            BuiltinId::MathMin => Some(KnownFn::MathMin),
            BuiltinId::MathMax => Some(KnownFn::MathMax),
            BuiltinId::MathClamp => Some(KnownFn::MathClamp),
            BuiltinId::Bit32Band => Some(KnownFn::Bit32Band),
            BuiltinId::Bit32Bxor => Some(KnownFn::Bit32Bxor),
            BuiltinId::Bit32Bor => Some(KnownFn::Bit32Bor),
            BuiltinId::Bit32Bnot => Some(KnownFn::Bit32Bnot),
            BuiltinId::Bit32Lshift => Some(KnownFn::Bit32Lshift),
            BuiltinId::Bit32Rshift => Some(KnownFn::Bit32Rshift),
            BuiltinId::Bit32Arshift => Some(KnownFn::Bit32Arshift),
            BuiltinId::Bit32Lrotate => Some(KnownFn::Bit32Lrotate),
            BuiltinId::Bit32Rrotate => Some(KnownFn::Bit32Rrotate),
            BuiltinId::BufferReadu8 => Some(KnownFn::BufferReadu8),
            BuiltinId::BufferReadi8 => Some(KnownFn::BufferReadi8),
            BuiltinId::BufferReadu16 => Some(KnownFn::BufferReadu16),
            BuiltinId::BufferReadi16 => Some(KnownFn::BufferReadi16),
            BuiltinId::BufferReadu32 => Some(KnownFn::BufferReadu32),
            BuiltinId::BufferReadi32 => Some(KnownFn::BufferReadi32),
            _ => None,
        },
        IrVal::Const(ConstVal::GlobalPath(parts)) => {
            let slices: Vec<&[u8]> = parts.iter().map(|p| p.as_bytes()).collect();
            match slices.as_slice() {
                [b"type" | b"typeof"] => Some(KnownFn::TypeFn),
                [b"tostring"] => Some(KnownFn::TostringFn),
                [b"error"] => Some(KnownFn::ErrorFn),
                [b"pairs"] => Some(KnownFn::PairsFn),
                [b"ipairs" | b"next" | b"rawget" | b"rawset" | b"setmetatable"] => {
                    Some(KnownFn::TableArg0)
                }
                [b"utf8"] => Some(KnownFn::Utf8Lib),
                [b"utf8", b"nfdnormalize"] => Some(KnownFn::Utf8Nfd),
                [b"utf8", b"nfcnormalize"] => Some(KnownFn::Utf8Nfc),
                [b"string"] => Some(KnownFn::StringLib),
                [b"string", b"byte"] => Some(KnownFn::StringByte),
                [b"string", b"len"] => Some(KnownFn::StringLen),
                [b"string", b"sub" | b"gsub" | b"match" | b"gmatch" | b"find" | b"rep" | b"format" | b"pack" | b"unpack" | b"packsize" | b"lower" | b"upper" | b"reverse" | b"split"] => {
                    Some(KnownFn::Arg0Truthy)
                }
                [b"table"] => Some(KnownFn::TableLib),
                [b"table", b"create"] => Some(KnownFn::TableCreate),
                [b"table", b"move"] => Some(KnownFn::TableMove),
                [b"table", b"pack"] => Some(KnownFn::TablePack),
                [b"table", b"clear" | b"insert" | b"remove" | b"sort" | b"concat" | b"clone" | b"find" | b"freeze" | b"isfrozen" | b"maxn" | b"getn"] => {
                    Some(KnownFn::TableArg0)
                }
                [b"Instance"] => Some(KnownFn::InstanceLib),
                [b"Instance", b"new"] => Some(KnownFn::InstanceNew),
                [b"UDim2"] => Some(KnownFn::UDim2Lib),
                [b"UDim2", b"new"] => Some(KnownFn::UDim2New),
                [b"Path2DControlPoint"] => Some(KnownFn::Path2DCPLib),
                [b"Path2DControlPoint", b"new"] => Some(KnownFn::Path2DCPNew),
                [b"math"] => Some(KnownFn::MathLib),
                [b"math", b"floor"] => Some(KnownFn::MathFloor),
                [b"math", b"ceil"] => Some(KnownFn::MathCeil),
                [b"math", b"abs"] => Some(KnownFn::MathAbs),
                [b"math", b"random"] => Some(KnownFn::MathRandom),
                [b"math", b"min"] => Some(KnownFn::MathMin),
                [b"math", b"max"] => Some(KnownFn::MathMax),
                [b"math", b"clamp"] => Some(KnownFn::MathClamp),
                [b"bit32"] => Some(KnownFn::Bit32Lib),
                [b"bit32", b"band"] => Some(KnownFn::Bit32Band),
                [b"bit32", b"bxor"] => Some(KnownFn::Bit32Bxor),
                [b"bit32", b"bor"] => Some(KnownFn::Bit32Bor),
                [b"bit32", b"bnot"] => Some(KnownFn::Bit32Bnot),
                [b"bit32", b"lshift"] => Some(KnownFn::Bit32Lshift),
                [b"bit32", b"rshift"] => Some(KnownFn::Bit32Rshift),
                [b"bit32", b"arshift"] => Some(KnownFn::Bit32Arshift),
                [b"bit32", b"lrotate"] => Some(KnownFn::Bit32Lrotate),
                [b"bit32", b"rrotate"] => Some(KnownFn::Bit32Rrotate),
                [b"os"] => Some(KnownFn::OsLib),
                [b"os", b"clock" | b"time"] | [b"tick"] => Some(KnownFn::OsClock),
                [b"buffer"] => Some(KnownFn::BufferLib),
                [b"buffer", b"readu8"] => Some(KnownFn::BufferReadu8),
                [b"buffer", b"readi8"] => Some(KnownFn::BufferReadi8),
                [b"buffer", b"readu16"] => Some(KnownFn::BufferReadu16),
                [b"buffer", b"readi16"] => Some(KnownFn::BufferReadi16),
                [b"buffer", b"readu32"] => Some(KnownFn::BufferReadu32),
                [b"buffer", b"readi32"] => Some(KnownFn::BufferReadi32),
                _ => None,
            }
        }
        IrVal::Reg(r) => state.known_fn.get(r).copied(),
        _ => None,
    }
}

fn resolve_call_arg_val(args: &CallArgs, idx: usize) -> Option<IrVal> {
    match args {
        CallArgs::Fixed(vs) => vs.get(idx).cloned(),
        CallArgs::Range { base, count } => {
            if idx < (*count).min(256) as usize {
                Some(IrVal::Reg(base.saturating_add(idx as u32)))
            } else {
                None
            }
        }
        CallArgs::RangeWithPack { fixed, .. } => fixed.get(idx).cloned(),
        CallArgs::RangeOpen { base, fixed_count, .. } => {
            if idx < (*fixed_count).min(256) as usize {
                Some(IrVal::Reg(base.saturating_add(idx as u32)))
            } else {
                None
            }
        }
    }
}

fn eval_lua_string_byte(bs: &[u8], i_opt: Option<i64>, j_opt: Option<i64>) -> Vec<i64> {
    let len = bs.len() as i64;
    if len == 0 {
        return Vec::new();
    }
    let norm = |pos: i64| -> i64 {
        if pos < 0 {
            len + pos + 1
        } else {
            pos
        }
    };
    let i = norm(i_opt.unwrap_or(1)).max(1);
    let j = norm(j_opt.unwrap_or(i)).min(len);
    if i > j {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(((j - i + 1) as usize).min(4096));
    for p in i..=j {
        if out.len() >= 4096 {
            break;
        }
        out.push(bs[(p - 1) as usize] as i64);
    }
    out
}

fn extract_proto_return_summary(
    func: &IrFunc,
    cur_upvals: Option<&HashMap<u32, UpvalKnown>>,
    cur_param_consts: Option<&HashMap<usize, i64>>,
) -> ProtoReturnSummary {
    if func.blocks.is_empty() {
        return ProtoReturnSummary::default();
    }
    let param_base = crate::opt::find_param_base(func);
    let mut has_zero_uv = false;
    for bb in &func.blocks {
        for (_, op) in &bb.ops {
            match op {
                IrOp::GetUpval { idx: 0, .. }
                | IrOp::SetUpval { idx: 0, .. }
                | IrOp::GetUpvalTable { idx: 0, .. }
                | IrOp::SetUpvalTable { idx: 0, .. } => has_zero_uv = true,
                _ => {}
            }
        }
    }
    let mut entry_sym: HashMap<u32, KeyRetExpr> = HashMap::new();
    for i in 0..func.num_params {
        let idx = i as usize;
        if let Some(&c) = cur_param_consts.and_then(|m| m.get(&idx)) {
            entry_sym.insert(param_base + i, KeyRetExpr::Const(c));
        } else {
            entry_sym.insert(param_base + i, KeyRetExpr::Param(idx));
        }
    }

    let n = func.blocks.len();
    if n > 2048 {
        let mut mutated_upvals: HashSet<u32> = HashSet::new();
        for bb in &func.blocks {
            for (_, op) in &bb.ops {
                if let IrOp::SetUpval { idx, .. } = op {
                    let norm = if has_zero_uv { idx + 1 } else { *idx };
                    mutated_upvals.insert(norm);
                }
            }
        }
        return ProtoReturnSummary {
            slots: HashMap::new(),
            upval_writes: HashMap::new(),
            mutated_upvals,
        };
    }
    let mut in_states: Vec<Option<HashMap<u32, KeyRetExpr>>> = vec![None; n];
    let mut in_uv_writes: Vec<Option<HashMap<u32, Option<KeyRetExpr>>>> = vec![None; n];
    in_states[func.entry] = Some(entry_sym);
    in_uv_writes[func.entry] = Some(HashMap::new());
    let mut work: VecDeque<usize> = VecDeque::new();
    work.push_back(func.entry);
    let mut iters = 0usize;

    let mut return_maps: Vec<HashMap<usize, KeyRetExpr>> = Vec::new();
    let mut return_uv_maps: Vec<HashMap<u32, Option<KeyRetExpr>>> = Vec::new();
    let mut mutated_upvals: HashSet<u32> = HashSet::new();
    let mut has_unknown_return = false;

    while let Some(bid) = work.pop_front() {
        iters += 1;
        if iters > n.saturating_mul(6).max(32) {
            break;
        }
        let Some(mut st) = in_states[bid].clone() else {
            continue;
        };
        let mut uv_st = in_uv_writes[bid].clone().unwrap_or_default();
        let resolve_sym = |v: &IrVal, s: &HashMap<u32, KeyRetExpr>| -> Option<KeyRetExpr> {
            match v {
                IrVal::Const(c) => c.as_i64().map(KeyRetExpr::Const),
                IrVal::Reg(r) => s.get(r).cloned(),
                _ => None,
            }
        };
        for (_, op) in &func.blocks[bid].ops {
            match op {
                IrOp::Move { dst, src } => {
                    if let Some(e) = resolve_sym(src, &st) {
                        st.insert(*dst, e);
                    } else {
                        st.remove(dst);
                    }
                }
                IrOp::GetUpval { dst, idx, .. } => {
                    let norm = if has_zero_uv { idx + 1 } else { *idx };
                    if let Some(Some(e)) = uv_st.get(&norm) {
                        st.insert(*dst, e.clone());
                    } else if let Some(UpvalKnown::Int(v)) = cur_upvals.and_then(|m| m.get(idx)) {
                        st.insert(*dst, KeyRetExpr::Const(*v));
                    } else {
                        st.remove(dst);
                    }
                }
                IrOp::SetUpval { idx, val, .. } => {
                    let norm = if has_zero_uv { idx + 1 } else { *idx };
                    mutated_upvals.insert(norm);
                    uv_st.insert(norm, resolve_sym(val, &st));
                }
                IrOp::BinOp { dst, op, lhs, rhs } if !op.is_cmp() => {
                    if let (Some(l), Some(r)) = (resolve_sym(lhs, &st), resolve_sym(rhs, &st)) {
                        if let Some(expr) = KeyRetExpr::make_binop(*op, l, r) {
                            st.insert(*dst, expr);
                        } else {
                            st.remove(dst);
                        }
                    } else {
                        st.remove(dst);
                    }
                }
                IrOp::UnOp { dst, op, val }
                    if matches!(op, IrUnOp::Neg | IrUnOp::BitNot | IrUnOp::ToU32) =>
                {
                    if let Some(v) = resolve_sym(val, &st) {
                        if let Some(expr) = KeyRetExpr::make_unop(*op, v) {
                            st.insert(*dst, expr);
                        } else {
                            st.remove(dst);
                        }
                    } else {
                        st.remove(dst);
                    }
                }
                IrOp::BuiltinCall {
                    dst: Some(dst),
                    builtin,
                    args,
                } => {
                    if let Some(bop) = IrBinOp::from_bit32(*builtin) {
                        if args.len() == 2 {
                            if let (Some(l), Some(r)) =
                                (resolve_sym(&args[0], &st), resolve_sym(&args[1], &st))
                            {
                                if let Some(expr) = KeyRetExpr::make_binop(bop, l, r) {
                                    st.insert(*dst, expr);
                                } else {
                                    st.remove(dst);
                                }
                                continue;
                            }
                        }
                    } else if *builtin == BuiltinId::Bit32Bnot && args.len() == 1 {
                        if let Some(v) = resolve_sym(&args[0], &st) {
                            if let Some(expr) = KeyRetExpr::make_unop(IrUnOp::BitNot, v) {
                                st.insert(*dst, expr);
                            } else {
                                st.remove(dst);
                            }
                            continue;
                        }
                    }
                    st.remove(dst);
                }
                IrOp::VarargLoad { .. } => {}
                IrOp::Call { .. } | IrOp::MethodCall { .. } => {
                    // Soundness: an arbitrary call could mutate previously written upvalues.
                    for v in uv_st.values_mut() {
                        *v = None;
                    }
                    for w in crate::opt::op_written_regs(op) {
                        st.remove(&w);
                    }
                }
                other => {
                    for w in crate::opt::op_written_regs(other) {
                        st.remove(&w);
                    }
                }
            }
        }

        let term = &func.blocks[bid].term;
        match term {
            Terminator::Return(ReturnVals::Fixed(vs))
            | Terminator::Return(ReturnVals::FixedPlusPack { fixed: vs, .. }) => {
                let mut rmap = HashMap::new();
                for (slot, v) in vs.iter().enumerate() {
                    if let Some(e) = resolve_sym(v, &st) {
                        rmap.insert(slot, e);
                    }
                }
                return_maps.push(rmap);
                return_uv_maps.push(uv_st.clone());
            }
            Terminator::Return(ReturnVals::Range { base, end }) if base <= end => {
                let mut rmap = HashMap::new();
                let cap_end = (*end).min(base.saturating_add(32));
                for (slot, r) in (*base..=cap_end).enumerate() {
                    if let Some(e) = st.get(&r) {
                        rmap.insert(slot, e.clone());
                    }
                }
                return_maps.push(rmap);
                return_uv_maps.push(uv_st.clone());
            }
            Terminator::Return(ReturnVals::Empty) => {
                return_maps.push(HashMap::new());
                return_uv_maps.push(uv_st.clone());
            }
            Terminator::Return(_) | Terminator::TailCall { .. } => {
                has_unknown_return = true;
            }
            _ => {}
        }

        let succs = term.successors();
        for s in succs {
            if s >= n {
                continue;
            }
            let mut changed = false;
            match &mut in_states[s] {
                None => {
                    in_states[s] = Some(st.clone());
                    changed = true;
                }
                Some(existing) => {
                    let old_len = existing.len();
                    existing.retain(|k, v| st.get(k) == Some(v));
                    if existing.len() != old_len {
                        changed = true;
                    }
                }
            }
            match &mut in_uv_writes[s] {
                None => {
                    in_uv_writes[s] = Some(uv_st.clone());
                    changed = true;
                }
                Some(existing) => {
                    for (&k, v) in &uv_st {
                        match existing.get_mut(&k) {
                            None => {
                                // Written on only one incoming path -> unknown at merge
                                existing.insert(k, None);
                                changed = true;
                            }
                            Some(ev) => {
                                if ev != v && ev.is_some() {
                                    *ev = None;
                                    changed = true;
                                }
                            }
                        }
                    }
                    let keys_only_in_ex: Vec<u32> = existing
                        .iter()
                        .filter(|&(k, ev)| ev.is_some() && !uv_st.contains_key(k))
                        .map(|(&k, _)| k)
                        .collect();
                    for k in keys_only_in_ex {
                        existing.insert(k, None);
                        changed = true;
                    }
                }
            }
            if changed {
                work.push_back(s);
            }
        }
    }

    if has_unknown_return || return_maps.is_empty() {
        return ProtoReturnSummary {
            slots: HashMap::new(),
            upval_writes: HashMap::new(),
            mutated_upvals,
        };
    }
    let mut slots: HashMap<usize, Vec<KeyRetExpr>> = HashMap::new();
    for (&slot, expr0) in &return_maps[0] {
        let mut exprs = vec![expr0.clone()];
        let mut all_have = true;
        for rm in &return_maps[1..] {
            let Some(e) = rm.get(&slot) else {
                all_have = false;
                break;
            };
            if !exprs.contains(e) {
                if exprs.len() >= 8 {
                    all_have = false;
                    break;
                }
                exprs.push(e.clone());
            }
        }
        if all_have {
            slots.insert(slot, exprs);
        }
    }
    let mut upval_writes: HashMap<u32, Vec<KeyRetExpr>> = HashMap::new();
    if let Some(first_uv) = return_uv_maps.first() {
        for (&s1, opt_e0) in first_uv {
            let Some(e0) = opt_e0 else {
                continue;
            };
            let mut exprs = vec![e0.clone()];
            let mut all_have = true;
            for rm in &return_uv_maps[1..] {
                let Some(Some(e)) = rm.get(&s1) else {
                    all_have = false;
                    break;
                };
                if !exprs.contains(e) {
                    if exprs.len() >= 8 {
                        all_have = false;
                        break;
                    }
                    exprs.push(e.clone());
                }
            }
            if all_have {
                upval_writes.insert(s1, exprs);
            }
        }
    }
    ProtoReturnSummary {
        slots,
        upval_writes,
        mutated_upvals,
    }
}

fn lookup_reg_known(state: &RegState, r: u32) -> Option<UpvalKnown> {
    state
        .consts
        .get(&r)
        .map(|&v| UpvalKnown::Int(v))
        .or_else(|| {
            state
                .floats
                .get(&r)
                .filter(|f| f.is_finite())
                .map(|f| UpvalKnown::Float(f.to_bits()))
        })
        .or_else(|| state.proto_ref.get(&r).map(|&p| UpvalKnown::Proto(p)))
        .or_else(|| state.known_fn.get(&r).map(|&f| UpvalKnown::Fn(f)))
}

fn eval_type_of_val(val: &IrVal, state: &RegState, keys: &[Option<u32>; 3]) -> Option<&'static [u8]> {
    match val {
        IrVal::Const(ConstVal::Nil) => Some(b"nil"),
        IrVal::Const(ConstVal::Bool(_)) => Some(b"boolean"),
        IrVal::Const(ConstVal::Num(_)) => Some(b"number"),
        IrVal::Const(ConstVal::Str(_)) => Some(b"string"),
        IrVal::Const(ConstVal::Builtin(_) | ConstVal::ProtoRef(_)) => Some(b"function"),
        IrVal::KeyReg(k) => keys[*k as usize].map(|_| b"number".as_slice()),
        IrVal::Reg(r) => {
            if state.consts.contains_key(r)
                || state.floats.contains_key(r)
                || state.abs.contains_key(r)
                || state.fabs.contains_key(r)
            {
                Some(b"number")
            } else if state.strs.contains_key(r) {
                Some(b"string")
            } else if state.table_id.contains_key(r) {
                Some(b"table")
            } else if state.proto_ref.contains_key(r) || state.known_fn.contains_key(r) {
                Some(b"function")
            } else {
                match state.val_type.get(r) {
                    Some(RegType::Int | RegType::F32 | RegType::UnitFloat) => Some(b"number"),
                    Some(RegType::Str) => Some(b"string"),
                    Some(RegType::Bool) => Some(b"boolean"),
                    Some(RegType::Table) => Some(b"table"),
                    Some(RegType::Func) => Some(b"function"),
                    _ => None,
                }
            }
        }
        _ => None,
    }
}

fn set_call_ret_abs(rets: &CallRets, state: &mut RegState, ab: IntAbs) -> bool {
    if let CallRets::Pack(d) = rets {
        let el = if let Some(c) = ab.singleton() {
            TableElem::Int(c)
        } else {
            TableElem::IntRange(ab.lo(), ab.hi())
        };
        let tid = state.alloc_table(*d);
        if let Some(map) = state.table_store.get_mut(&tid) {
            map.insert(1, el);
        }
        state.table_lens.insert(tid, 1);
        state
            .table_str_store
            .entry(tid)
            .or_default()
            .insert(b"n".to_vec(), TableElem::Int(1));
        return true;
    }
    if let Some(d) = take_first_call_ret_reg(rets, state) {
        state.set_abs(d, ab);
        return true;
    }
    false
}

fn set_call_ret_fabs(rets: &CallRets, state: &mut RegState, bounds: (f64, f64)) -> bool {
    if let CallRets::Pack(d) = rets {
        let tid = state.alloc_table(*d);
        if let Some(map) = state.table_store.get_mut(&tid) {
            map.insert(1, TableElem::Fabs(bounds.0, bounds.1));
        }
        state.table_lens.insert(tid, 1);
        state
            .table_str_store
            .entry(tid)
            .or_default()
            .insert(b"n".to_vec(), TableElem::Int(1));
        return true;
    }
    if let Some(d) = take_first_call_ret_reg(rets, state) {
        state.invalidate(d);
        state.fabs.insert(d, bounds);
        state.truthy.insert(d, true);
        state.non_nan.insert(d);
        return true;
    }
    false
}

fn take_first_call_ret_reg(rets: &CallRets, state: &mut RegState) -> Option<u32> {
    match rets {
        CallRets::Single(d) => Some(*d),
        CallRets::Multi(ds) => {
            let (&first, rest) = ds.split_first()?;
            for &r in rest {
                state.invalidate(r);
            }
            Some(first)
        }
        CallRets::Range { base, count } if *count >= 1 => {
            let c = (*count).min(256);
            for r in base.saturating_add(1)..base.saturating_add(c) {
                state.invalidate(r);
            }
            Some(*base)
        }
        _ => None,
    }
}

/// Sound static reachability check: returns `true` iff every `NewClosure` of `cpid` capturing
/// `OpenReg(r)` in `func` has NO reachable instruction writing `r` before `CloseUpvals(r)`.
fn open_reg_never_written_after(func: &IrFunc, cpid: ProtoId, r: u32) -> bool {
    let op_may_write = |op: &IrOp| -> bool {
        match op {
            IrOp::MoveDyn { .. } => true,
            IrOp::ClearRegs { start, end } => r >= *start && r <= *end,
            other => crate::opt::op_written_regs(other).contains(&r),
        }
    };
    let term_writes = |term: &Terminator| -> bool {
        match term {
            Terminator::ForNumStep { var_reg, .. } => *var_reg == r,
            Terminator::ForGenStep {
                base_reg, var_regs, ..
            } => {
                r == *base_reg
                    || r == base_reg.saturating_add(1)
                    || r == base_reg.saturating_add(2)
                    || var_regs.contains(&r)
            }
            _ => false,
        }
    };

    let mut found_any = false;
    for bb in &func.blocks {
        for (op_idx, (_, op)) in bb.ops.iter().enumerate() {
            let IrOp::NewClosure {
                proto_id, upvals, ..
            } = op
            else {
                continue;
            };
            if *proto_id != cpid
                || !upvals
                    .iter()
                    .any(|u| matches!(u, UpvalCaptureSpec::OpenReg(ur) if *ur == r))
            {
                continue;
            }
            found_any = true;
            let mut closed_here = false;
            for (_, post_op) in &bb.ops[op_idx + 1..] {
                if let IrOp::CloseUpvals { regs } = post_op {
                    if regs.contains(&r) {
                        closed_here = true;
                        break;
                    }
                }
                if op_may_write(post_op) {
                    return false;
                }
            }
            if closed_here {
                continue;
            }
            if term_writes(&bb.term) {
                return false;
            }
            let mut visited: HashSet<usize> = HashSet::new();
            let mut work: VecDeque<usize> = VecDeque::new();
            for s in bb.term.successors() {
                if s < func.blocks.len() && visited.insert(s) {
                    work.push_back(s);
                }
            }
            while let Some(sb) = work.pop_front() {
                let sblk = &func.blocks[sb];
                let mut closed = false;
                for (_, sop) in &sblk.ops {
                    if let IrOp::CloseUpvals { regs } = sop {
                        if regs.contains(&r) {
                            closed = true;
                            break;
                        }
                    }
                    if op_may_write(sop) {
                        return false;
                    }
                }
                if closed {
                    continue;
                }
                if term_writes(&sblk.term) {
                    return false;
                }
                for ns in sblk.term.successors() {
                    if ns < func.blocks.len() && visited.insert(ns) {
                        work.push_back(ns);
                    }
                }
            }
        }
    }
    found_any
}

/// Returns `true` iff no observable operation (`Call`, `MethodCall`, `TailCall`, `Return`,
/// `SetGlobal`, `SetTable`, `SetUpval`, `SetUpvalTable`, `NewClosure`, `IndirectJump`, `MoveDyn`)
/// is reachable after `(start_bb, after_op_idx)` in `func` (e.g. an anti-tamper self-destruct
/// `ClearRegs` followed only by a pure arithmetic infinite trap loop).
fn tail_is_dead_trap(func: &IrFunc, start_bb: usize, after_op_idx: usize) -> bool {
    let op_is_observable = |op: &IrOp| -> bool {
        matches!(
            op,
            IrOp::Call { .. }
                | IrOp::MethodCall { .. }
                | IrOp::SetGlobal { .. }
                | IrOp::SetTable { .. }
                | IrOp::SetUpval { .. }
                | IrOp::SetUpvalTable { .. }
                | IrOp::NewClosure { .. }
                | IrOp::MoveDyn { .. }
        )
    };
    let term_is_observable = |term: &Terminator| -> bool {
        matches!(
            term,
            Terminator::Return(_) | Terminator::TailCall { .. } | Terminator::IndirectJump { .. }
        )
    };
    let Some(bb0) = func.blocks.get(start_bb) else {
        return false;
    };
    for (_, op) in bb0.ops.iter().skip(after_op_idx.saturating_add(1)) {
        if op_is_observable(op) {
            return false;
        }
    }
    if term_is_observable(&bb0.term) {
        return false;
    }
    let mut visited: HashSet<usize> = HashSet::new();
    let mut work: VecDeque<usize> = VecDeque::new();
    for s in bb0.term.successors() {
        if s < func.blocks.len() && visited.insert(s) {
            work.push_back(s);
        }
    }
    while let Some(sb) = work.pop_front() {
        let sblk = &func.blocks[sb];
        for (_, op) in &sblk.ops {
            if op_is_observable(op) {
                return false;
            }
        }
        if term_is_observable(&sblk.term) {
            return false;
        }
        for ns in sblk.term.successors() {
            if ns < func.blocks.len() && visited.insert(ns) {
                work.push_back(ns);
            }
        }
    }
    true
}

/// Sound static count of distinct post-`NewClosure` instructions writing `OpenReg(r)` along
/// non-trap paths reachable after any `NewClosure(cpid, ..., OpenReg(r), ...)` before
/// `CloseUpvals(r)`. Returns `None` if an unknown dynamic write, non-trap `ClearRegs(r)`,
/// for-loop induction write to `r`, or a cyclic write site is reachable.
fn count_open_reg_writes_after(func: &IrFunc, cpid: ProtoId, r: u32) -> Option<usize> {
    let term_writes = |term: &Terminator| -> bool {
        match term {
            Terminator::ForNumStep { var_reg, .. } => *var_reg == r,
            Terminator::ForGenStep {
                base_reg, var_regs, ..
            } => {
                r == *base_reg
                    || r == base_reg.saturating_add(1)
                    || r == base_reg.saturating_add(2)
                    || var_regs.contains(&r)
            }
            _ => false,
        }
    };
    let mut found_any = false;
    let mut write_sites: HashSet<(usize, usize)> = HashSet::new();
    let mut write_blocks: HashSet<usize> = HashSet::new();

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        for (op_idx, (_, op)) in bb.ops.iter().enumerate() {
            let IrOp::NewClosure {
                proto_id, upvals, ..
            } = op
            else {
                continue;
            };
            if *proto_id != cpid
                || !upvals
                    .iter()
                    .any(|u| matches!(u, UpvalCaptureSpec::OpenReg(ur) if *ur == r))
            {
                continue;
            }
            found_any = true;
            let mut stopped_here = false;
            for (post_rel, (_, post_op)) in bb.ops[op_idx + 1..].iter().enumerate() {
                let post_idx = op_idx + 1 + post_rel;
                match post_op {
                    IrOp::CloseUpvals { regs } if regs.contains(&r) => {
                        stopped_here = true;
                        break;
                    }
                    IrOp::MoveDyn { .. } => return None,
                    IrOp::ClearRegs { start, end } if r >= *start && r <= *end => {
                        if tail_is_dead_trap(func, bb_idx, post_idx) {
                            stopped_here = true;
                            break;
                        }
                        return None;
                    }
                    other => {
                        if crate::opt::op_written_regs(other).contains(&r) {
                            write_sites.insert((bb_idx, post_idx));
                            write_blocks.insert(bb_idx);
                        }
                    }
                }
            }
            if stopped_here {
                continue;
            }
            if term_writes(&bb.term) {
                return None;
            }
            let mut visited: HashSet<usize> = HashSet::new();
            let mut work: VecDeque<usize> = VecDeque::new();
            for s in bb.term.successors() {
                if s < func.blocks.len() && visited.insert(s) {
                    work.push_back(s);
                }
            }
            while let Some(sb) = work.pop_front() {
                let sblk = &func.blocks[sb];
                let mut stopped = false;
                for (si, (_, sop)) in sblk.ops.iter().enumerate() {
                    match sop {
                        IrOp::CloseUpvals { regs } if regs.contains(&r) => {
                            stopped = true;
                            break;
                        }
                        IrOp::MoveDyn { .. } => return None,
                        IrOp::ClearRegs { start, end } if r >= *start && r <= *end => {
                            if tail_is_dead_trap(func, sb, si) {
                                stopped = true;
                                break;
                            }
                            return None;
                        }
                        other => {
                            if crate::opt::op_written_regs(other).contains(&r) {
                                write_sites.insert((sb, si));
                                write_blocks.insert(sb);
                            }
                        }
                    }
                }
                if stopped {
                    continue;
                }
                if term_writes(&sblk.term) {
                    return None;
                }
                for ns in sblk.term.successors() {
                    if ns < func.blocks.len() && visited.insert(ns) {
                        work.push_back(ns);
                    }
                }
            }
        }
    }
    if !found_any {
        return None;
    }
    // Reject if any counted write block can reach itself without passing CloseUpvals(r),
    // since a loop could execute the write more times than statically observed.
    for &wb in &write_blocks {
        let mut seen: HashSet<usize> = HashSet::new();
        let mut q: VecDeque<usize> = VecDeque::new();
        for s in func.blocks[wb].term.successors() {
            if s < func.blocks.len() && seen.insert(s) {
                q.push_back(s);
            }
        }
        while let Some(cur) = q.pop_front() {
            if cur == wb {
                return None;
            }
            let cblk = &func.blocks[cur];
            let closed = cblk
                .ops
                .iter()
                .any(|(_, op)| matches!(op, IrOp::CloseUpvals { regs } if regs.contains(&r)));
            if closed {
                continue;
            }
            for ns in cblk.term.successors() {
                if ns < func.blocks.len() && seen.insert(ns) {
                    q.push_back(ns);
                }
            }
        }
    }
    Some(write_sites.len())
}

fn score_decrypted_slice(
    cols: &[Vec<i64>; 4],
    s: usize,
    e: usize,
    factory: &LiftedVmFactory,
) -> i32 {
    let mut score = 0i32;
    for p in s..e {
        let mut best_p = -6i32;
        for d in factory.dispatchers.values() {
            let col = d.op_col as usize;
            if let Some(&op) = cols[col].get(p) {
                if op >= 0 && op <= (u32::MAX as i64) {
                    let u = op as u32;
                    if d.handlers.contains_key(&u) || d.nop_opcodes.contains(&u) {
                        best_p = best_p.max(3);
                    } else if d.default_handler.is_some() && u < 1024 {
                        best_p = best_p.max(1);
                    }
                }
            }
        }
        score += best_p;
        // Decrypted Luraph tuples leave unused operand columns at 0 (~35-55% zero density),
        // whereas encrypted/re-wiped bytecode produces uniform non-zero noise (~0.4% zeros).
        for col in cols {
            if col.get(p) == Some(&0) {
                score += 1;
            }
        }
    }
    score
}

fn compute_for_loop_written(
    decoded: &FxHashMap<(u32, usize), DecodedSite>,
) -> FxHashMap<(u32, usize), (FxHashSet<u32>, bool)> {
    let mut out = FxHashMap::default();
    for (&hdr, site) in decoded {
        let (body_target, exit_target, seed_vars): ((u32, usize), (u32, usize), Vec<u32>) =
            match &site.term {
                RawEdgeTerm::ForNumStep {
                    var_reg,
                    body_target,
                    exit_target,
                } => (*body_target, *exit_target, vec![*var_reg]),
                RawEdgeTerm::ForGenStep {
                    base_reg,
                    var_regs,
                    body_target,
                    exit_target,
                } => {
                    let mut vs = var_regs.clone();
                    vs.push(*base_reg);
                    vs.push(base_reg.saturating_add(1));
                    vs.push(base_reg.saturating_add(2));
                    (*body_target, *exit_target, vs)
                }
                _ => continue,
            };
        let mut written: FxHashSet<u32> = seed_vars.into_iter().collect();
        let mut has_tbl_write = false;
        let mut visited: FxHashSet<(u32, usize)> = FxHashSet::default();
        let mut work: VecDeque<(u32, usize)> = VecDeque::new();
        if body_target != exit_target && body_target != hdr {
            visited.insert(body_target);
            work.push_back(body_target);
        }
        while let Some(node) = work.pop_front() {
            let Some(ns) = decoded.get(&node) else {
                continue;
            };
            for op in &ns.ops {
                for r in crate::opt::op_written_regs(op) {
                    written.insert(r);
                }
                if matches!(
                    op,
                    IrOp::SetTable { .. } | IrOp::SetList { .. } | IrOp::Call { .. }
                ) {
                    has_tbl_write = true;
                }
            }
            let mut nexts: Vec<(u32, usize)> = Vec::new();
            match &ns.term {
                RawEdgeTerm::Fallthrough(d, p) | RawEdgeTerm::Jump(d, p) => nexts.push((*d, *p)),
                RawEdgeTerm::CondJump {
                    then_target,
                    else_target,
                    ..
                } => {
                    nexts.push(*then_target);
                    nexts.push(*else_target);
                }
                RawEdgeTerm::ForNumStep {
                    var_reg,
                    body_target: bt,
                    exit_target: et,
                } => {
                    written.insert(*var_reg);
                    nexts.push(*bt);
                    nexts.push(*et);
                }
                RawEdgeTerm::ForGenStep {
                    base_reg,
                    var_regs,
                    body_target: bt,
                    exit_target: et,
                } => {
                    for &r in var_regs {
                        written.insert(r);
                    }
                    written.insert(*base_reg);
                    written.insert(base_reg.saturating_add(1));
                    written.insert(base_reg.saturating_add(2));
                    nexts.push(*bt);
                    nexts.push(*et);
                }
                RawEdgeTerm::IndirectJump { targets, .. } => {
                    for &(_, d, p) in targets {
                        nexts.push((d, p));
                    }
                }
                RawEdgeTerm::Return(_)
                | RawEdgeTerm::TailCall { .. }
                | RawEdgeTerm::Unreachable => {}
            }
            for nx in nexts {
                if nx != exit_target && nx != hdr && visited.insert(nx) {
                    work.push_back(nx);
                }
            }
        }
        out.insert(hdr, (written, has_tbl_write));
    }
    out
}

/// Sound 1-iteration inductive loop-invariance check for a constant register `r == c` that
/// appears in `written` of a `ForNumStep` / `ForGenStep` loop (e.g. Luraph's
/// `r = (r ^ Key0) ^ Key0` self-cancelling loop body).
/// Returns `true` ONLY when every execution path through the loop body starting from `r == c`
/// (with all other loop-written registers invalidated) finishes back at `hdr`/duplicate-step
/// with `r == c` and unchanged `keys`, AND finishes at `exit_target` with `r == c`.
#[allow(clippy::too_many_arguments)]
fn is_for_loop_inductive_const(
    hdr: (u32, usize),
    body_target: (u32, usize),
    exit_target: (u32, usize),
    target_reg: u32,
    expected_const: i64,
    written: &FxHashSet<u32>,
    has_tbl_write: bool,
    entry_state: &RegState,
    entry_keys: &[Option<u32>; 3],
    prev_decoded: &FxHashMap<(u32, usize), DecodedSite>,
    proto_summaries: &HashMap<ProtoId, ProtoReturnSummary>,
    cur_upvals: Option<&HashMap<u32, UpvalKnown>>,
    cur_param_consts: Option<&HashMap<usize, i64>>,
    outer: &OuterConsts,
) -> bool {
    if prev_decoded.is_empty() || body_target == exit_target || body_target == hdr {
        return false;
    }
    let mut seed = entry_state.clone();
    for &w in written {
        if w != target_reg {
            seed.invalidate(w);
        }
    }
    if has_tbl_write {
        seed.table_store.clear();
        seed.table_str_store.clear();
        seed.table_lens.clear();
        seed.obj_store.clear();
    }
    seed.set_const(target_reg, expected_const);

    let mut visited: HashSet<((u32, usize), Option<i64>, [Option<u32>; 3])> = HashSet::new();
    let mut work: VecDeque<((u32, usize), RegState, [Option<u32>; 3])> = VecDeque::new();
    work.push_back((body_target, seed, *entry_keys));
    visited.insert((body_target, Some(expected_const), *entry_keys));

    let mut dummy_obs = CaptureObs::default();
    let mut steps = 0usize;
    while let Some((node, mut st, mut k)) = work.pop_front() {
        steps += 1;
        if steps > 512 {
            return false;
        }
        if node == hdr {
            if st.consts.get(&target_reg) != Some(&expected_const) || k != *entry_keys {
                return false;
            }
            continue;
        }
        if node == exit_target {
            if st.consts.get(&target_reg) != Some(&expected_const) {
                return false;
            }
            continue;
        }
        let Some(site) = prev_decoded.get(&node) else {
            return false;
        };
        if site.is_unlifted {
            return false;
        }
        for op in &site.ops {
            step_const_prop(
                op,
                &mut st,
                &mut k,
                proto_summaries,
                cur_upvals,
                cur_param_consts,
                &mut dummy_obs,
                outer,
            );
        }
        match &site.term {
            RawEdgeTerm::Fallthrough(d, p) | RawEdgeTerm::Jump(d, p) => {
                let nx = (*d, *p);
                let vk = (nx, st.consts.get(&target_reg).copied(), k);
                if visited.insert(vk) {
                    work.push_back((nx, st, k));
                }
            }
            RawEdgeTerm::CondJump {
                cond,
                then_target,
                else_target,
            } => {
                let folded = eval_const_cond(cond, &st, &k);
                if folded != Some(false) {
                    let mut ts = st.clone();
                    refine_branch_cond(&mut ts, cond, true);
                    let vk = (*then_target, ts.consts.get(&target_reg).copied(), k);
                    if visited.insert(vk) {
                        work.push_back((*then_target, ts, k));
                    }
                }
                if folded != Some(true) {
                    let mut es = st;
                    refine_branch_cond(&mut es, cond, false);
                    let vk = (*else_target, es.consts.get(&target_reg).copied(), k);
                    if visited.insert(vk) {
                        work.push_back((*else_target, es, k));
                    }
                }
            }
            RawEdgeTerm::ForNumStep {
                body_target: bt,
                exit_target: et,
                ..
            }
            | RawEdgeTerm::ForGenStep {
                body_target: bt,
                exit_target: et,
                ..
            } => {
                if (*bt, *et) == (body_target, exit_target) {
                    // Duplicate step terminator for this same loop: verify inductive invariant!
                    if st.consts.get(&target_reg) != Some(&expected_const) || k != *entry_keys {
                        return false;
                    }
                } else {
                    // Nested inner loop inside body: be conservative.
                    return false;
                }
            }
            RawEdgeTerm::Return(_) | RawEdgeTerm::TailCall { .. } | RawEdgeTerm::Unreachable => {}
            RawEdgeTerm::IndirectJump { .. } => return false,
        }
    }
    true
}

fn step_const_prop(
    op: &IrOp,
    state: &mut RegState,
    keys: &mut [Option<u32>; 3],
    proto_summaries: &HashMap<ProtoId, ProtoReturnSummary>,
    cur_upvals: Option<&HashMap<u32, UpvalKnown>>,
    cur_param_consts: Option<&HashMap<usize, i64>>,
    observed_captures: &mut CaptureObs,
    outer: &OuterConsts,
) {
    apply_op_to_state_inner(
        op,
        state,
        keys,
        proto_summaries,
        cur_upvals,
        cur_param_consts,
        observed_captures,
        outer,
    );
    let new_closure_self = match op {
        IrOp::NewClosure { proto_id, .. } => Some(*proto_id),
        _ => None,
    };
    for wr in crate::opt::op_written_regs(op) {
        *state.write_counts.entry(wr).or_insert(0) += 1;
        if let Some(targets) = state.captured_open.get(&wr) {
            let known = lookup_reg_known(state, wr);
            for &(cpid, s1) in targets {
                if Some(cpid) == new_closure_self {
                    continue;
                }
                let ent = observed_captures
                    .post_writes
                    .entry((cpid, s1))
                    .or_insert((wr, 0, known));
                if ent.0 == wr {
                    ent.1 += 1;
                    ent.2 = known;
                }
            }
        }
    }
}

fn apply_op_to_state_inner(
    op: &IrOp,
    state: &mut RegState,
    keys: &mut [Option<u32>; 3],
    proto_summaries: &HashMap<ProtoId, ProtoReturnSummary>,
    cur_upvals: Option<&HashMap<u32, UpvalKnown>>,
    cur_param_consts: Option<&HashMap<usize, i64>>,
    observed_captures: &mut CaptureObs,
    outer: &OuterConsts,
) {
    match op {
        IrOp::Move { dst, src } => {
            if let IrVal::RuntimeField(name) = src {
                apply_outer_field(state, *dst, name, outer);
                return;
            }
            if let Some(v) = resolve_i64(src, &state.consts, keys) {
                let (c5, tkd) = if let IrVal::Reg(s) = src {
                    (
                        state.cff5_reg_src.get(s).copied(),
                        state.table_key_dep.get(s).copied(),
                    )
                } else {
                    (None, None)
                };
                state.set_const(*dst, v);
                if let Some(c5) = c5 {
                    state.cff5_reg_src.insert(*dst, c5);
                }
                if let Some(tkd) = tkd {
                    state.table_key_dep.insert(*dst, tkd);
                }
            } else if let Some(f) = resolve_f64(src, state, keys) {
                state.set_float(*dst, f);
            } else if let Some(bs) = resolve_bytes(src, state) {
                state.set_str(*dst, bs);
            } else if let Some(kf) = resolve_known_fn(src, state) {
                state.set_fn(*dst, kf);
                if let IrVal::Const(ConstVal::Builtin(b)) = src {
                    state.known_builtin.insert(*dst, *b);
                }
            } else if let IrVal::Const(ConstVal::Builtin(b)) = src {
                state.invalidate(*dst);
                state.known_builtin.insert(*dst, *b);
                state.val_type.insert(*dst, RegType::Func);
                state.truthy.insert(*dst, true);
            } else if let IrVal::Const(ConstVal::ProtoRef(pid)) = src {
                state.invalidate(*dst);
                state.proto_ref.insert(*dst, *pid);
                state.val_type.insert(*dst, RegType::Func);
                state.truthy.insert(*dst, true);
            } else if let IrVal::Reg(s) = src {
                if *s != *dst {
                    let tid = state.table_id.get(s).copied();
                    let oid = state.obj_id.get(s).copied();
                    let tr = state.truthy.get(s).copied();
                    let pr = state.proto_ref.get(s).copied();
                    let kb = state.known_builtin.get(s).copied();
                    let vt = state.val_type.get(s).copied();
                    let nn = state.non_nan.contains(s);
                    let cmpc = state.cmp_const.get(s).cloned();
                    let cmpr = state.cmp_reg.get(s).copied();
                    let cou = state.closure_open_upvals.get(s).cloned();
                    let ab = state.abs.get(s).cloned();
                    let fab = state.fabs.get(s).copied();
                    let c5 = state.cff5_reg_src.get(s).copied();
                    let tkd = state.table_key_dep.get(s).copied();
                    let tor = state.type_of_reg.get(s).copied();
                    let rus = state.reg_upval_src.get(s).copied();
                    let root_s = state.resolve_alias(*s);
                    state.invalidate(*dst);
                    if let Some(t) = tid {
                        state.table_id.insert(*dst, t);
                    }
                    if let Some(o) = oid {
                        state.obj_id.insert(*dst, o);
                    }
                    if let Some(b) = tr {
                        state.truthy.insert(*dst, b);
                    }
                    if let Some(pid) = pr {
                        state.proto_ref.insert(*dst, pid);
                    }
                    if let Some(bi) = kb {
                        state.known_builtin.insert(*dst, bi);
                    }
                    if let Some(ty) = vt {
                        state.val_type.insert(*dst, ty);
                    }
                    if nn {
                        state.non_nan.insert(*dst);
                    }
                    if let Some(e) = cmpc {
                        state.cmp_const.insert(*dst, e);
                    }
                    if let Some(er) = cmpr {
                        state.cmp_reg.insert(*dst, er);
                    }
                    if let Some(u) = cou {
                        state.closure_open_upvals.insert(*dst, u);
                    }
                    if let Some(a) = ab {
                        state.abs.insert(*dst, a);
                    }
                    if let Some(f) = fab {
                        state.fabs.insert(*dst, f);
                    }
                    if let Some(c5) = c5 {
                        state.cff5_reg_src.insert(*dst, c5);
                    }
                    if let Some(tkd) = tkd {
                        state.table_key_dep.insert(*dst, tkd);
                    }
                    if let Some(tor) = tor {
                        state.type_of_reg.insert(*dst, tor);
                    }
                    if let Some(us) = rus {
                        state.reg_upval_src.insert(*dst, us);
                    }
                    if root_s != *dst {
                        state.alias.insert(*dst, root_s);
                    }
                }
            } else if let Some(b) = eval_val_truthy(src, state, keys) {
                state.set_truthy(*dst, b);
                if matches!(src, IrVal::Const(ConstVal::Bool(_))) {
                    state.val_type.insert(*dst, RegType::Bool);
                }
            } else {
                state.invalidate(*dst);
            }
        }
        IrOp::LoadGlobal { dst, key } => {
            if let Some(bs) = resolve_bytes(key, state) {
                match bs.as_slice() {
                    b"utf8" => {
                        state.set_fn(*dst, KnownFn::Utf8Lib);
                        return;
                    }
                    b"string" => {
                        state.set_fn(*dst, KnownFn::StringLib);
                        return;
                    }
                    b"table" => {
                        state.set_fn(*dst, KnownFn::TableLib);
                        return;
                    }
                    b"Instance" => {
                        state.set_fn(*dst, KnownFn::InstanceLib);
                        return;
                    }
                    b"UDim2" => {
                        state.set_fn(*dst, KnownFn::UDim2Lib);
                        return;
                    }
                    b"Path2DControlPoint" => {
                        state.set_fn(*dst, KnownFn::Path2DCPLib);
                        return;
                    }
                    b"type" | b"typeof" => {
                        state.set_fn(*dst, KnownFn::TypeFn);
                        return;
                    }
                    b"tostring" => {
                        state.set_fn(*dst, KnownFn::TostringFn);
                        return;
                    }
                    b"error" => {
                        state.set_fn(*dst, KnownFn::ErrorFn);
                        return;
                    }
                    b"pairs" => {
                        state.set_fn(*dst, KnownFn::PairsFn);
                        return;
                    }
                    b"ipairs" | b"next" | b"rawget" | b"rawset" | b"setmetatable" => {
                        state.set_fn(*dst, KnownFn::TableArg0);
                        return;
                    }
                    b"math" => {
                        state.set_fn(*dst, KnownFn::MathLib);
                        return;
                    }
                    b"bit32" => {
                        state.set_fn(*dst, KnownFn::Bit32Lib);
                        return;
                    }
                    b"buffer" => {
                        state.set_fn(*dst, KnownFn::BufferLib);
                        return;
                    }
                    b"os" => {
                        state.set_fn(*dst, KnownFn::OsLib);
                        return;
                    }
                    b"tick" => {
                        state.set_fn(*dst, KnownFn::OsClock);
                        return;
                    }
                    b"coroutine" | b"debug" | b"task" => {
                        state.set_truthy(*dst, true);
                        state.val_type.insert(*dst, RegType::Table);
                        return;
                    }
                    _ => {}
                }
            }
            state.invalidate(*dst);
        }
        IrOp::NewTable { dst } => {
            state.alloc_table(*dst);
        }
        IrOp::SetTable { tbl, key, val } => {
            if let IrVal::Reg(tr) = tbl {
                // Surviving `tbl[key] = val` guarantees `tbl` is non-nil/truthy in Luau!
                state.truthy.insert(*tr, true);
                // Handle `frame.Size = udim2` and `path2d.Parent = frame`!
                if let (Some(&oid), Some(prop)) =
                    (state.obj_id.get(tr), resolve_bytes(key, state))
                {
                    if prop.as_slice() == b"Size" {
                        if let Some((_, RegObj::UDim2(_, xo, _, yo))) = resolve_obj(val, state) {
                            let (w, h) = (*xo, *yo);
                            if let Some(RegObj::Frame { w: fw, h: fh }) = state.obj_store.get_mut(&oid)
                            {
                                *fw = w;
                                *fh = h;
                            }
                        }
                    } else if prop.as_slice() == b"Parent" {
                        if let IrVal::Reg(pr) = val {
                            if let Some(&poid) = state.obj_id.get(pr) {
                                if let Some(RegObj::Path2D { parent_oid, .. }) =
                                    state.obj_store.get_mut(&oid)
                                {
                                    *parent_oid = Some(poid);
                                }
                            }
                        }
                    }
                }
                if let Some(&tid) = state.table_id.get(tr) {
                    if state.cff5_fields.contains_key(&tid) {
                        let k_opt = resolve_i64(key, &state.consts, keys);
                        let v_abs = resolve_abs(val, state, keys);
                        if let Some(fields) = state.cff5_fields.get_mut(&tid) {
                            match (k_opt, v_abs) {
                                (Some(k), Some(ab)) => {
                                    let merged = match fields.get(&k) {
                                        Some(prev) => abs_union(prev, &ab),
                                        None => ab,
                                    };
                                    fields.insert(k, merged);
                                }
                                (Some(k), None) => {
                                    fields.remove(&k);
                                }
                                (None, _) => {
                                    fields.clear();
                                }
                            }
                        }
                        return;
                    }
                    if let Some(k) = resolve_i64(key, &state.consts, keys) {
                        // Track sequential array length `#t` even when inserted values are closures/tables!
                        if let Some(cur_len) = state.table_lens.get_mut(&tid) {
                            if matches!(val, IrVal::Const(ConstVal::Nil)) {
                                if k >= 1 && (k as usize) <= *cur_len {
                                    *cur_len = (k - 1) as usize;
                                }
                            } else if k == (*cur_len as i64) + 1 {
                                *cur_len = k as usize;
                            }
                        }
                        let elem = if let Some(v) = resolve_i64(val, &state.consts, keys) {
                            Some(TableElem::Int(v))
                        } else if let Some(kf) = resolve_known_fn(val, state) {
                            Some(TableElem::Fn(kf))
                        } else if let IrVal::Const(ConstVal::ProtoRef(pid)) = val {
                            Some(TableElem::Proto(*pid))
                        } else if let IrVal::Reg(vr) = val {
                            if let Some(&pid) = state.proto_ref.get(vr) {
                                Some(TableElem::Proto(pid))
                            } else if let Some(&oid) = state.obj_id.get(vr) {
                                Some(TableElem::Obj(oid))
                            } else if let Some(ab) = state.abs.get(vr) {
                                Some(TableElem::IntRange(ab.lo(), ab.hi()))
                            } else {
                                state.fabs.get(vr).map(|&(l, h)| TableElem::Fabs(l, h))
                            }
                        } else {
                            None
                        };
                        if let Some(el) = elem {
                            if let Some(map) = state.table_store.get_mut(&tid) {
                                // Only track initial writes to a slot; overwriting an already-populated
                                // slot signals runtime mutation (e.g., loop counter update) -> invalidate!
                                if map.contains_key(&k) {
                                    map.remove(&k);
                                } else if map.len() < 4096 {
                                    map.insert(k, el);
                                }
                            }
                        } else if let Some(map) = state.table_store.get_mut(&tid) {
                            map.remove(&k);
                        }
                    } else if let Some(ks) = resolve_bytes(key, state) {
                        state.table_lens.remove(&tid);
                        if ks.len() <= 128 {
                            let elem = if let Some(v) = resolve_i64(val, &state.consts, keys) {
                                Some(TableElem::Int(v))
                            } else if let Some(kf) = resolve_known_fn(val, state) {
                                Some(TableElem::Fn(kf))
                            } else if let IrVal::Const(ConstVal::ProtoRef(pid)) = val {
                                Some(TableElem::Proto(*pid))
                            } else if let IrVal::Reg(vr) = val {
                                state.proto_ref.get(vr).copied().map(TableElem::Proto)
                            } else {
                                None
                            };
                            let smap = state.table_str_store.entry(tid).or_default();
                            if let Some(el) = elem {
                                if smap.contains_key(&ks) {
                                    smap.remove(&ks);
                                } else if smap.len() < 256 {
                                    smap.insert(ks, el);
                                }
                            } else {
                                smap.remove(&ks);
                            }
                        }
                    } else {
                        state.table_lens.remove(&tid);
                    }
                }
            }
        }
        IrOp::SetList {
            tbl_reg,
            start_reg,
            count,
            offset,
            vararg_reg,
        } => {
            if let Some(&dst_tid) = state.table_id.get(tbl_reg) {
                let c = (*count).min(256);
                if state.cff5_fields.contains_key(&dst_tid) {
                    let mut updates: Vec<(i64, Option<IntAbs>)> = Vec::with_capacity(c as usize);
                    for k in 0..c {
                        let sr = start_reg.saturating_add(k);
                        let ab = resolve_abs(&IrVal::Reg(sr), state, keys);
                        updates.push(((*offset + k + 1) as i64, ab));
                    }
                    if let Some(fields) = state.cff5_fields.get_mut(&dst_tid) {
                        for (k, ab_opt) in updates {
                            match ab_opt {
                                Some(ab) => {
                                    let merged = match fields.get(&k) {
                                        Some(prev) => abs_union(prev, &ab),
                                        None => ab,
                                    };
                                    fields.insert(k, merged);
                                }
                                None => {
                                    fields.remove(&k);
                                }
                            }
                        }
                    }
                    return;
                }
                let mut writes: Vec<(i64, TableElem)> = Vec::new();
                for k in 0..c {
                    let sr = start_reg.saturating_add(k);
                    if let Some(&v) = state.consts.get(&sr) {
                        writes.push(((*offset + k + 1) as i64, TableElem::Int(v)));
                    } else if let Some(&oid) = state.obj_id.get(&sr) {
                        writes.push(((*offset + k + 1) as i64, TableElem::Obj(oid)));
                    } else if let Some(&pid) = state.proto_ref.get(&sr) {
                        writes.push(((*offset + k + 1) as i64, TableElem::Proto(pid)));
                    }
                }
                let mut extra_len = 0usize;
                if let Some(vr) = vararg_reg {
                    if let Some(&src_tid) = state.table_id.get(vr) {
                        let slen = state.table_lens.get(&src_tid).copied().unwrap_or(0);
                        extra_len = slen;
                        if let Some(src_map) = state.table_store.get(&src_tid) {
                            for idx in 1..=(slen as i64) {
                                if let Some(&v) = src_map.get(&idx) {
                                    writes.push(((*offset + c) as i64 + idx, v));
                                }
                            }
                        }
                    }
                }
                let end_len = (*offset as usize)
                    .saturating_add(c as usize)
                    .saturating_add(extra_len);
                if let Some(cur_len) = state.table_lens.get_mut(&dst_tid) {
                    if (*offset as usize) <= *cur_len && end_len > *cur_len {
                        *cur_len = end_len;
                    }
                }
                if let Some(dst_map) = state.table_store.get_mut(&dst_tid) {
                    for (k, v) in writes {
                        if dst_map.len() < 4096 {
                            dst_map.insert(k, v);
                        }
                    }
                }
            }
        }
        IrOp::SetListFixed {
            tbl,
            offset,
            elems,
            vararg_reg,
        } => {
            if let IrVal::Reg(tbl_reg) = tbl {
                if let Some(&dst_tid) = state.table_id.get(tbl_reg) {
                    // 5-slot table literal `{ ..., init, step, limit, ... }` is Luraph's Stack-VM
                    // CFF numeric-loop state table: register in `cff5_fields` just like `table.create(5)`.
                    if *offset == 0 && elems.len() == 5 && vararg_reg.is_none() {
                        let mut cff_map = state.cff5_fields.remove(&dst_tid).unwrap_or_default();
                        let mut int_cnt = 0usize;
                        for (k, elem) in elems.iter().enumerate() {
                            if let Some(ab) = resolve_abs(elem, state, keys) {
                                int_cnt += 1;
                                let key = (k + 1) as i64;
                                let merged = match cff_map.get(&key) {
                                    Some(prev) => abs_union(prev, &ab),
                                    None => ab,
                                };
                                cff_map.insert(key, merged);
                            }
                        }
                        if int_cnt >= 3 {
                            state.cff5_fields.insert(dst_tid, cff_map);
                            return;
                        }
                    }
                    if state.cff5_fields.contains_key(&dst_tid) {
                        let mut updates: Vec<(i64, Option<IntAbs>)> =
                            Vec::with_capacity(elems.len());
                        for (k, elem) in elems.iter().enumerate() {
                            let ab = resolve_abs(elem, state, keys);
                            updates.push(((*offset as usize + k + 1) as i64, ab));
                        }
                        if let Some(fields) = state.cff5_fields.get_mut(&dst_tid) {
                            for (k, ab_opt) in updates {
                                match ab_opt {
                                    Some(ab) => {
                                        let merged = match fields.get(&k) {
                                            Some(prev) => abs_union(prev, &ab),
                                            None => ab,
                                        };
                                        fields.insert(k, merged);
                                    }
                                    None => {
                                        fields.remove(&k);
                                    }
                                }
                            }
                        }
                        return;
                    }
                    let mut writes: Vec<(i64, TableElem)> = Vec::new();
                    for (k, elem) in elems.iter().enumerate() {
                        let slot = (*offset as usize + k + 1) as i64;
                        let te = if let Some(v) = resolve_i64(elem, &state.consts, keys) {
                            Some(TableElem::Int(v))
                        } else if let Some(kf) = resolve_known_fn(elem, state) {
                            Some(TableElem::Fn(kf))
                        } else if let IrVal::Const(ConstVal::ProtoRef(pid)) = elem {
                            Some(TableElem::Proto(*pid))
                        } else if let IrVal::Reg(sr) = elem {
                            if let Some(&oid) = state.obj_id.get(sr) {
                                Some(TableElem::Obj(oid))
                            } else if let Some(&pid) = state.proto_ref.get(sr) {
                                Some(TableElem::Proto(pid))
                            } else if let Some(ab) = state.abs.get(sr) {
                                Some(TableElem::IntRange(ab.lo(), ab.hi()))
                            } else {
                                state.fabs.get(sr).map(|&(l, h)| TableElem::Fabs(l, h))
                            }
                        } else {
                            None
                        };
                        if let Some(e) = te {
                            writes.push((slot, e));
                        }
                    }
                    let mut extra_len = 0usize;
                    if let Some(vr) = vararg_reg {
                        if let Some(&src_tid) = state.table_id.get(vr) {
                            let slen = state.table_lens.get(&src_tid).copied().unwrap_or(0);
                            extra_len = slen;
                            if let Some(src_map) = state.table_store.get(&src_tid) {
                                for idx in 1..=(slen as i64) {
                                    if let Some(&v) = src_map.get(&idx) {
                                        writes.push(((*offset as usize + elems.len()) as i64 + idx, v));
                                    }
                                }
                            }
                        }
                    }
                    let end_len = (*offset as usize)
                        .saturating_add(elems.len())
                        .saturating_add(extra_len);
                    if let Some(cur_len) = state.table_lens.get_mut(&dst_tid) {
                        if (*offset as usize) <= *cur_len && end_len > *cur_len {
                            *cur_len = end_len;
                        }
                    }
                    if let Some(dst_map) = state.table_store.get_mut(&dst_tid) {
                        for (k, v) in writes {
                            if dst_map.len() < 4096 {
                                dst_map.insert(k, v);
                            }
                        }
                    }
                }
            }
        }
        IrOp::GetTable { dst, tbl, key } => {
            if let IrVal::Reg(tr) = tbl {
                // Surviving `tbl[key]` guarantees `tbl` is non-nil/truthy in Luau!
                state.truthy.insert(*tr, true);
            }
            if let IrVal::Reg(tr) = tbl {
                if let Some(&tid) = state.table_id.get(tr) {
                    if state.cff5_fields.contains_key(&tid) {
                        let k_opt = resolve_i64(key, &state.consts, keys);
                        if let Some(k) = k_opt {
                            let ab = state
                                .cff5_fields
                                .get(&tid)
                                .and_then(|f| f.get(&k).cloned());
                            if let Some(ab) = ab {
                                state.set_abs(*dst, ab);
                            } else {
                                state.invalidate(*dst);
                            }
                            state.cff5_reg_src.insert(*dst, (tid, k));
                        } else {
                            state.invalidate(*dst);
                        }
                        return;
                    }
                }
            }
            let key_bytes = resolve_bytes(key, state);
            if let Some(ref bs) = key_bytes {
                match (resolve_known_fn(tbl, state), bs.as_slice()) {
                    (Some(KnownFn::Utf8Lib), b"nfdnormalize") => {
                        state.set_fn(*dst, KnownFn::Utf8Nfd);
                        return;
                    }
                    (Some(KnownFn::Utf8Lib), b"nfcnormalize") => {
                        state.set_fn(*dst, KnownFn::Utf8Nfc);
                        return;
                    }
                    (Some(KnownFn::StringLib), b"byte") => {
                        state.set_fn(*dst, KnownFn::StringByte);
                        return;
                    }
                    (Some(KnownFn::TableLib), b"create") => {
                        state.set_fn(*dst, KnownFn::TableCreate);
                        return;
                    }
                    (Some(KnownFn::TableLib), b"move") => {
                        state.set_fn(*dst, KnownFn::TableMove);
                        return;
                    }
                    (Some(KnownFn::TableLib), b"pack") => {
                        state.set_fn(*dst, KnownFn::TablePack);
                        return;
                    }
                    (Some(KnownFn::TableLib), b"clear" | b"insert" | b"remove" | b"sort" | b"concat" | b"clone" | b"find" | b"freeze" | b"isfrozen" | b"maxn" | b"getn") => {
                        state.set_fn(*dst, KnownFn::TableArg0);
                        return;
                    }
                    (Some(KnownFn::InstanceLib), b"new") => {
                        state.set_fn(*dst, KnownFn::InstanceNew);
                        return;
                    }
                    (Some(KnownFn::UDim2Lib), b"new") => {
                        state.set_fn(*dst, KnownFn::UDim2New);
                        return;
                    }
                    (Some(KnownFn::Path2DCPLib), b"new") => {
                        state.set_fn(*dst, KnownFn::Path2DCPNew);
                        return;
                    }
                    (Some(KnownFn::MathLib), b"floor") => {
                        state.set_fn(*dst, KnownFn::MathFloor);
                        return;
                    }
                    (Some(KnownFn::MathLib), b"ceil") => {
                        state.set_fn(*dst, KnownFn::MathCeil);
                        return;
                    }
                    (Some(KnownFn::MathLib), b"abs") => {
                        state.set_fn(*dst, KnownFn::MathAbs);
                        return;
                    }
                    (Some(KnownFn::MathLib), b"random") => {
                        state.set_fn(*dst, KnownFn::MathRandom);
                        return;
                    }
                    (Some(KnownFn::MathLib), b"min") => {
                        state.set_fn(*dst, KnownFn::MathMin);
                        return;
                    }
                    (Some(KnownFn::MathLib), b"max") => {
                        state.set_fn(*dst, KnownFn::MathMax);
                        return;
                    }
                    (Some(KnownFn::MathLib), b"clamp") => {
                        state.set_fn(*dst, KnownFn::MathClamp);
                        return;
                    }
                    (Some(KnownFn::Bit32Lib), b"band") => {
                        state.set_fn(*dst, KnownFn::Bit32Band);
                        return;
                    }
                    (Some(KnownFn::Bit32Lib), b"bxor") => {
                        state.set_fn(*dst, KnownFn::Bit32Bxor);
                        return;
                    }
                    (Some(KnownFn::Bit32Lib), b"bor") => {
                        state.set_fn(*dst, KnownFn::Bit32Bor);
                        return;
                    }
                    (Some(KnownFn::Bit32Lib), b"bnot") => {
                        state.set_fn(*dst, KnownFn::Bit32Bnot);
                        return;
                    }
                    (Some(KnownFn::Bit32Lib), b"lshift") => {
                        state.set_fn(*dst, KnownFn::Bit32Lshift);
                        return;
                    }
                    (Some(KnownFn::Bit32Lib), b"rshift") => {
                        state.set_fn(*dst, KnownFn::Bit32Rshift);
                        return;
                    }
                    (Some(KnownFn::Bit32Lib), b"arshift") => {
                        state.set_fn(*dst, KnownFn::Bit32Arshift);
                        return;
                    }
                    (Some(KnownFn::Bit32Lib), b"lrotate") => {
                        state.set_fn(*dst, KnownFn::Bit32Lrotate);
                        return;
                    }
                    (Some(KnownFn::Bit32Lib), b"rrotate") => {
                        state.set_fn(*dst, KnownFn::Bit32Rrotate);
                        return;
                    }
                    (Some(KnownFn::BufferLib), b"readu8") => {
                        state.set_fn(*dst, KnownFn::BufferReadu8);
                        return;
                    }
                    (Some(KnownFn::BufferLib), b"readi8") => {
                        state.set_fn(*dst, KnownFn::BufferReadi8);
                        return;
                    }
                    (Some(KnownFn::BufferLib), b"readu16") => {
                        state.set_fn(*dst, KnownFn::BufferReadu16);
                        return;
                    }
                    (Some(KnownFn::BufferLib), b"readi16") => {
                        state.set_fn(*dst, KnownFn::BufferReadi16);
                        return;
                    }
                    (Some(KnownFn::BufferLib), b"readu32") => {
                        state.set_fn(*dst, KnownFn::BufferReadu32);
                        return;
                    }
                    (Some(KnownFn::BufferLib), b"readi32") => {
                        state.set_fn(*dst, KnownFn::BufferReadi32);
                        return;
                    }
                    (Some(KnownFn::StringLib), b"len") => {
                        state.set_fn(*dst, KnownFn::StringLen);
                        return;
                    }
                    (Some(KnownFn::StringLib), b"sub" | b"gsub" | b"match" | b"gmatch" | b"find" | b"rep" | b"format" | b"pack" | b"unpack" | b"packsize" | b"lower" | b"upper" | b"reverse" | b"split") => {
                        state.set_fn(*dst, KnownFn::Arg0Truthy);
                        return;
                    }
                    (Some(KnownFn::BufferLib), b"len" | b"tostring" | b"readf32" | b"readf64" | b"writei8" | b"writeu8" | b"writei16" | b"writeu16" | b"writei32" | b"writeu32" | b"writef32" | b"writef64" | b"readstring" | b"writestring" | b"copy" | b"fill" | b"readbits" | b"writebits") => {
                        state.set_fn(*dst, KnownFn::Arg0Truthy);
                        return;
                    }
                    (Some(KnownFn::MathLib), b"round" | b"sign" | b"sqrt" | b"sin" | b"cos" | b"tan") => {
                        state.set_fn(*dst, KnownFn::Arg0Truthy);
                        return;
                    }
                    (Some(KnownFn::OsLib), b"clock" | b"time") => {
                        state.set_fn(*dst, KnownFn::OsClock);
                        return;
                    }
                    (_, b"HttpGet") => {
                        state.set_fn(*dst, KnownFn::HttpGet);
                        return;
                    }
                    _ => {}
                }
            }
            if let IrVal::Reg(tr) = tbl {
                if let Some(&tid) = state.table_id.get(tr) {
                    if let Some(k) = resolve_i64(key, &state.consts, keys) {
                        if let Some(&el) = state.table_store.get(&tid).and_then(|m| m.get(&k)) {
                            match el {
                                TableElem::Int(v) => state.set_const(*dst, v),
                                TableElem::IntRange(lo, hi) => {
                                    if let Some(ab) = IntAbs::from_bounds(lo, hi) {
                                        state.set_abs(*dst, ab);
                                    } else {
                                        state.invalidate(*dst);
                                    }
                                }
                                TableElem::Fabs(lo, hi) => {
                                    state.invalidate(*dst);
                                    state.fabs.insert(*dst, (lo, hi));
                                    state.truthy.insert(*dst, true);
                                    state.non_nan.insert(*dst);
                                }
                                TableElem::Fn(kf) => state.set_fn(*dst, kf),
                                TableElem::Obj(oid) => {
                                    state.invalidate(*dst);
                                    state.obj_id.insert(*dst, oid);
                                    state.truthy.insert(*dst, true);
                                    state.val_type.insert(*dst, RegType::Obj);
                                }
                                TableElem::Proto(pid) => {
                                    state.invalidate(*dst);
                                    state.proto_ref.insert(*dst, pid);
                                    state.truthy.insert(*dst, true);
                                    state.val_type.insert(*dst, RegType::Func);
                                }
                            }
                            return;
                        }
                    } else if let Some(ref ks) = key_bytes {
                        if let Some(&el) = state.table_str_store.get(&tid).and_then(|m| m.get(ks)) {
                            match el {
                                TableElem::Int(v) => state.set_const(*dst, v),
                                TableElem::IntRange(lo, hi) => {
                                    if let Some(ab) = IntAbs::from_bounds(lo, hi) {
                                        state.set_abs(*dst, ab);
                                    } else {
                                        state.invalidate(*dst);
                                    }
                                }
                                TableElem::Fabs(lo, hi) => {
                                    state.invalidate(*dst);
                                    state.fabs.insert(*dst, (lo, hi));
                                    state.truthy.insert(*dst, true);
                                    state.non_nan.insert(*dst);
                                }
                                TableElem::Fn(kf) => state.set_fn(*dst, kf),
                                TableElem::Proto(pid) => {
                                    state.invalidate(*dst);
                                    state.proto_ref.insert(*dst, pid);
                                    state.truthy.insert(*dst, true);
                                    state.val_type.insert(*dst, RegType::Func);
                                }
                                TableElem::Obj(oid) => {
                                    state.invalidate(*dst);
                                    state.obj_id.insert(*dst, oid);
                                    state.truthy.insert(*dst, true);
                                    state.val_type.insert(*dst, RegType::Obj);
                                }
                            }
                            return;
                        }
                    } else if let IrVal::Reg(kr) = key {
                        // Dynamic numeric index into a known constant table.
                        if let Some(kabs) = state.abs.get(kr).cloned() {
                            if let Some(samples) = kabs.samples(64) {
                                let mut out = Vec::new();
                                let mut ok = true;
                                for k in &samples {
                                    match state.table_store.get(&tid).and_then(|m| m.get(k)) {
                                        Some(TableElem::Int(v)) => out.push(*v),
                                        _ => {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if ok && !out.is_empty() {
                                    if let Some(ab) = IntAbs::from_vec(out) {
                                        state.set_abs(*dst, ab);
                                        return;
                                    }
                                }
                            }
                        }
                        if state.table_store.get(&tid).map_or(false, |m| !m.is_empty()) {
                            state.invalidate(*dst);
                            state.table_key_dep.insert(*dst, (tid, *kr));
                            return;
                        }
                    }
                }
            }
            let tbl_ty = match tbl {
                IrVal::Reg(tr) => state.val_type.get(tr).copied(),
                _ => None,
            };
            let is_comp = matches!(
                key_bytes.as_deref(),
                Some(b"X" | b"Y" | b"Z")
            );
            state.invalidate(*dst);
            if is_comp {
                match tbl_ty {
                    Some(RegType::UnitVec) => {
                        state.val_type.insert(*dst, RegType::UnitFloat);
                        state.truthy.insert(*dst, true);
                        state.non_nan.insert(*dst);
                    }
                    Some(RegType::VecF32) => {
                        state.val_type.insert(*dst, RegType::F32);
                        state.truthy.insert(*dst, true);
                        state.non_nan.insert(*dst);
                    }
                    _ => {}
                }
            }
            if key_bytes.as_deref() == Some(b"Magnitude") {
                state.non_nan.insert(*dst);
                state.fabs.insert(*dst, (0.0, 1.0e300));
                state.truthy.insert(*dst, true);
                if matches!(tbl_ty, Some(RegType::VecF32 | RegType::UnitVec)) {
                    state.val_type.insert(*dst, RegType::F32);
                }
            }
        }
        IrOp::GetKey { dst, key_idx } => {
            if let Some(k) = keys[*key_idx as usize] {
                state.set_const(*dst, k as i64);
            } else {
                state.invalidate(*dst);
            }
        }
        IrOp::SetKey { key_idx, val } => {
            if let Some(v) = resolve_i64(val, &state.consts, keys) {
                keys[*key_idx as usize] = Some(v as u32);
            } else {
                // Never retain a stale old key when a new key value is unknown!
                keys[*key_idx as usize] = None;
                observed_captures.had_unknown_setkey = true;
            }
        }
        IrOp::BinOp { dst, op, lhs, rhs } => {
            if matches!(
                op,
                IrBinOp::Lt
                    | IrBinOp::Le
                    | IrBinOp::Gt
                    | IrBinOp::Ge
                    | IrBinOp::Add
                    | IrBinOp::Sub
                    | IrBinOp::Mul
                    | IrBinOp::Div
                    | IrBinOp::FloorDiv
                    | IrBinOp::Mod
                    | IrBinOp::Pow
                    | IrBinOp::Concat
            ) {
                mark_val_truthy_non_nil(lhs, state);
                mark_val_truthy_non_nil(rhs, state);
            }
            if *op == IrBinOp::Add {
                if let (IrVal::Reg(la), IrVal::Reg(rb)) = (lhs, rhs) {
                    if let (Some((ta, ka)), Some((tb, kb))) = (
                        state.cff5_reg_src.get(la).copied(),
                        state.cff5_reg_src.get(rb).copied(),
                    ) {
                        if ta == tb && ka != kb {
                            let fields_opt = state.cff5_fields.get(&ta).cloned();
                            if let Some(fields) = fields_opt {
                                if let (Some(va), Some(vb)) =
                                    (fields.get(&ka).cloned(), fields.get(&kb).cloned())
                                {
                                    if let Some(counter) =
                                        cff5_loop_counter_abs(&fields, ka, &va, kb, &vb)
                                    {
                                        state.set_abs(*dst, counter);
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let (Some(a), Some(b)) = (
                resolve_i64(lhs, &state.consts, keys),
                resolve_i64(rhs, &state.consts, keys),
            ) {
                if op.is_cmp() {
                    let cmp_res = match op {
                        IrBinOp::Eq => a == b,
                        IrBinOp::Ne => a != b,
                        IrBinOp::Lt => a < b,
                        IrBinOp::Le => a <= b,
                        IrBinOp::Gt => a > b,
                        IrBinOp::Ge => a >= b,
                        _ => unreachable!(),
                    };
                    state.set_truthy(*dst, cmp_res);
                    state.val_type.insert(*dst, RegType::Bool);
                    return;
                }
                if let Some(res) = eval_binop_i64(*op, a, b) {
                    state.set_const(*dst, res);
                    return;
                }
            }
            // Float arithmetic fallback (handles `v32 % 1`, `v32 - v4`, `v32 + ...` for Path2D:GetLength()!)
            if let (Some(fa), Some(fb)) = (
                resolve_f64(lhs, state, keys),
                resolve_f64(rhs, state, keys),
            ) {
                let fres = match op {
                    IrBinOp::Add => Some(fa + fb),
                    IrBinOp::Sub => Some(fa - fb),
                    IrBinOp::Mul => Some(fa * fb),
                    IrBinOp::Div if fb != 0.0 => Some(fa / fb),
                    IrBinOp::FloorDiv if fb != 0.0 => Some((fa / fb).floor()),
                    IrBinOp::Mod if fb != 0.0 => Some(fa - (fa / fb).floor() * fb),
                    _ => None,
                };
                if let Some(r) = fres {
                    state.set_float(*dst, r);
                    return;
                }
            }
            // Float-interval arithmetic: real-valued results feeding `// D` (e.g. Luraph's
            // `(byte + -36.7568359375) // 64` or `(math.random(-9e20, 9e20) + C) // D` states).
            if !op.is_cmp() && !matches!(op, IrBinOp::Concat) {
                let is_floaty = matches!(lhs, IrVal::Const(ConstVal::Num(n)) if n.is_finite() && (n.fract() != 0.0 || n.abs() > (i64::MAX as f64)))
                    || matches!(rhs, IrVal::Const(ConstVal::Num(n)) if n.is_finite() && (n.fract() != 0.0 || n.abs() > (i64::MAX as f64)))
                    || matches!(lhs, IrVal::Reg(r) if state.fabs.contains_key(r) || (state.floats.contains_key(r) && !state.consts.contains_key(r)))
                    || matches!(rhs, IrVal::Reg(r) if state.fabs.contains_key(r) || (state.floats.contains_key(r) && !state.consts.contains_key(r)));
                if is_floaty {
                    if let (Some((al, ah)), Some((bl, bh))) = (
                        resolve_f64_range(lhs, state, keys),
                        resolve_f64_range(rhs, state, keys),
                    ) {
                        match op {
                            IrBinOp::Add => {
                                state.invalidate(*dst);
                                state.fabs.insert(*dst, (al + bl, ah + bh));
                                return;
                            }
                            IrBinOp::Sub => {
                                state.invalidate(*dst);
                                state.fabs.insert(*dst, (al - bh, ah - bl));
                                return;
                            }
                            IrBinOp::Mul => {
                                let vals = [al * bl, al * bh, ah * bl, ah * bh];
                                let lo = vals.iter().cloned().fold(f64::INFINITY, f64::min);
                                let hi = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                                state.invalidate(*dst);
                                state.fabs.insert(*dst, (lo, hi));
                                return;
                            }
                            IrBinOp::Div => {
                                let (lo, hi) = if bl > 0.0 {
                                    (al / bh, ah / bl)
                                } else if bh < 0.0 {
                                    (ah / bh, al / bl)
                                } else {
                                    (f64::NAN, f64::NAN)
                                };
                                if lo.is_finite() && hi.is_finite() {
                                    state.invalidate(*dst);
                                    state.fabs.insert(*dst, (lo, hi));
                                    return;
                                }
                            }
                            IrBinOp::FloorDiv => {
                                if let Some((lo, hi)) = floor_div_interval(al, ah, bl, bh) {
                                    if lo >= (i64::MIN as f64) && hi <= (i64::MAX as f64) {
                                        if let Some(ab) = IntAbs::from_bounds(lo as i64, hi as i64) {
                                            state.invalidate(*dst);
                                            state.set_abs(*dst, ab);
                                            return;
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            if matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
                if let (Some(sa), Some(sb)) =
                    (resolve_bytes(lhs, state), resolve_bytes(rhs, state))
                {
                    let eq = sa == sb;
                    state.set_truthy(*dst, if *op == IrBinOp::Eq { eq } else { !eq });
                    state.val_type.insert(*dst, RegType::Bool);
                    return;
                }
                if let (IrVal::Reg(a), IrVal::Reg(b)) = (lhs, rhs) {
                    if a == b
                        && (state.consts.contains_key(a)
                            || state.strs.contains_key(a)
                            || state.table_id.contains_key(a)
                            || state.proto_ref.contains_key(a)
                            || state.known_fn.contains_key(a)
                            || state.obj_id.contains_key(a)
                            || state.non_nan.contains(a))
                    {
                        state.set_truthy(*dst, *op == IrBinOp::Eq);
                        state.val_type.insert(*dst, RegType::Bool);
                        return;
                    }
                }
                if vals_provably_unequal_by_type(lhs, rhs, state) {
                    state.set_truthy(*dst, *op == IrBinOp::Ne);
                    state.val_type.insert(*dst, RegType::Bool);
                    return;
                }
            }
            if op.is_cmp() {
                if let (IrVal::Reg(a), IrVal::Reg(b)) = (lhs, rhs) {
                    if let Some(res) = state.eval_reg_rel(*op, *a, *b) {
                        state.set_truthy(*dst, res);
                        state.val_type.insert(*dst, RegType::Bool);
                        return;
                    }
                }
                if let (Some(la), Some(rb)) =
                    (resolve_abs(lhs, state, keys), resolve_abs(rhs, state, keys))
                {
                    if let Some(res) = eval_abs_cmp(*op, &la, &rb) {
                        state.invalidate(*dst);
                        state.truthy.insert(*dst, res);
                        state.val_type.insert(*dst, RegType::Bool);
                        return;
                    }
                }
                if let (Some(la), Some(rb)) = (
                    resolve_f64_range(lhs, state, keys),
                    resolve_f64_range(rhs, state, keys),
                ) {
                    if let Some(res) = eval_fabs_cmp(*op, la, rb) {
                        state.invalidate(*dst);
                        state.truthy.insert(*dst, res);
                        state.val_type.insert(*dst, RegType::Bool);
                        return;
                    }
                }
            }
            let abs_res = if !op.is_cmp() && !matches!(op, IrBinOp::Concat) {
                match (resolve_abs(lhs, state, keys), resolve_abs(rhs, state, keys)) {
                    (Some(la), Some(rb)) => abs_binop(*op, &la, &rb),
                    (Some(la), None) | (None, Some(la)) if *op == IrBinOp::BitAnd => {
                        if la.lo() >= 0 && la.hi() <= u32::MAX as i64 {
                            IntAbs::from_bounds(0, la.hi())
                        } else {
                            IntAbs::from_bounds(0, u32::MAX as i64)
                        }
                    }
                    _ => match op {
                        IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor
                        | IrBinOp::BitLshift
                        | IrBinOp::BitRshift
                        | IrBinOp::BitLrotate
                        | IrBinOp::BitRrotate => IntAbs::from_bounds(0, u32::MAX as i64),
                        IrBinOp::BitArshift => {
                            IntAbs::from_bounds(i32::MIN as i64, u32::MAX as i64)
                        }
                        _ => None,
                    },
                }
            } else {
                None
            };
            let both_int = matches!(op, IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul)
                && val_reg_type(lhs, state) == Some(RegType::Int)
                && val_reg_type(rhs, state) == Some(RegType::Int);
            let cmp_fact = if op.is_cmp() {
                let reg_as_const = |r: u32, st: &RegState| -> Option<ConstVal> {
                    if let Some(&n) = st.consts.get(&r) {
                        Some(ConstVal::Num(n as f64))
                    } else if let Some(&f) = st.floats.get(&r) {
                        Some(ConstVal::Num(f))
                    } else if let Some(bs) = st.strs.get(&r) {
                        Some(ConstVal::Str(bs.clone()))
                    } else {
                        None
                    }
                };
                match (lhs, rhs) {
                    (IrVal::Reg(r), IrVal::Const(c))
                        if matches!(
                            c,
                            ConstVal::Num(_) | ConstVal::Str(_) | ConstVal::Bool(_)
                        ) =>
                    {
                        let src_r = state.resolve_alias(*r);
                        if src_r != *dst {
                            Some((src_r, *op, c.clone()))
                        } else {
                            None
                        }
                    }
                    (IrVal::Const(c), IrVal::Reg(r))
                        if matches!(
                            c,
                            ConstVal::Num(_) | ConstVal::Str(_) | ConstVal::Bool(_)
                        ) =>
                    {
                        let src_r = state.resolve_alias(*r);
                        if src_r != *dst {
                            Some((src_r, flip_cmp_op(*op), c.clone()))
                        } else {
                            None
                        }
                    }
                    (IrVal::Reg(lr), IrVal::Reg(rr)) => {
                        if let Some(rc) = reg_as_const(*rr, state) {
                            let src_l = state.resolve_alias(*lr);
                            if src_l != *dst {
                                Some((src_l, *op, rc))
                            } else {
                                None
                            }
                        } else if let Some(lc) = reg_as_const(*lr, state) {
                            let src_r = state.resolve_alias(*rr);
                            if src_r != *dst {
                                Some((src_r, flip_cmp_op(*op), lc))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            } else {
                None
            };
            let cmp_reg_fact = if op.is_cmp() {
                match (lhs, rhs) {
                    (IrVal::Reg(a), IrVal::Reg(b)) if *a != *dst && *b != *dst => {
                        Some((state.resolve_alias(*a), *op, state.resolve_alias(*b)))
                    }
                    _ => None,
                }
            } else {
                None
            };
            state.invalidate(*dst);
            if let Some(ab) = abs_res {
                state.set_abs(*dst, ab);
                return;
            }
            if let Some(cf) = cmp_fact {
                state.cmp_const.insert(*dst, cf);
            }
            if let Some(cr) = cmp_reg_fact {
                state.cmp_reg.insert(*dst, cr);
            }
            if op.is_cmp() {
                state.val_type.insert(*dst, RegType::Bool);
            } else {
                // Arithmetic, bitwise, and string-concat results in Luau are always numbers/strings (truthy).
                state.truthy.insert(*dst, true);
                if *op == IrBinOp::Concat {
                    state.val_type.insert(*dst, RegType::Str);
                } else if both_int
                    || matches!(
                        op,
                        IrBinOp::BitXor
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitLshift
                            | IrBinOp::BitRshift
                            | IrBinOp::BitArshift
                            | IrBinOp::BitLrotate
                            | IrBinOp::BitRrotate
                            | IrBinOp::Imul32
                            | IrBinOp::FloorDiv
                    )
                {
                    state.val_type.insert(*dst, RegType::Int);
                }
            }
        }
        IrOp::UnOp { dst, op, val } => {
            if matches!(op, IrUnOp::Neg | IrUnOp::Len) {
                mark_val_truthy_non_nil(val, state);
            }
            if *op == IrUnOp::Not {
                let truth = eval_val_truthy(val, state, keys);
                let src_reg = match val {
                    IrVal::Reg(s) if *s != *dst => Some(*s),
                    _ => None,
                };
                state.invalidate(*dst);
                if let Some(t) = truth {
                    state.truthy.insert(*dst, !t);
                }
                state.val_type.insert(*dst, RegType::Bool);
                if let Some(s) = src_reg {
                    state.negated.insert(*dst, s);
                }
                return;
            }
            if let Some(a) = resolve_i64(val, &state.consts, keys) {
                let res = match op {
                    IrUnOp::Neg => Some(-a),
                    IrUnOp::BitNot => Some((!(a as u32)) as i64),
                    IrUnOp::ToU32 => Some((a as u32) as i64),
                    _ => None,
                };
                if let Some(r) = res {
                    state.set_const(*dst, r);
                    return;
                }
            }
            if *op == IrUnOp::Len {
                if let Some(bs) = resolve_bytes(val, state) {
                    state.set_const(*dst, bs.len() as i64);
                    return;
                }
                if let IrVal::Reg(tr) = val {
                    if let Some(&tid) = state.table_id.get(tr) {
                        if let Some(&len) = state.table_lens.get(&tid) {
                            state.set_const(*dst, len as i64);
                            return;
                        }
                    }
                }
            }
            let src_ty = val_reg_type(val, state);
            let abs_res = if *op == IrUnOp::Len {
                Some(IntAbs::Range(0, 0x7fff_ffff))
            } else {
                resolve_abs(val, state, keys)
                    .and_then(|a| abs_unop(*op, &a))
                    .or_else(|| match op {
                        IrUnOp::BitNot | IrUnOp::ToU32 => IntAbs::from_bounds(0, u32::MAX as i64),
                        _ => None,
                    })
            };
            state.invalidate(*dst);
            if let Some(ab) = abs_res {
                state.set_abs(*dst, ab);
                return;
            }
            // `#x`, `-x`, `bnot(x)`, `toU32(x)` always yield a number (truthy in Luau).
            state.truthy.insert(*dst, true);
            if matches!(op, IrUnOp::BitNot | IrUnOp::ToU32)
                || (*op == IrUnOp::Neg && src_ty == Some(RegType::Int))
                || (*op == IrUnOp::Len && src_ty == Some(RegType::Str))
            {
                state.val_type.insert(*dst, RegType::Int);
            }
        }
        IrOp::BuiltinCall { dst, builtin, args } => {
            if let Some(kf) = resolve_known_fn(&IrVal::Const(ConstVal::Builtin(*builtin)), state) {
                let mark_reg = |r: u32, is_tbl: bool, st: &mut RegState| {
                    let src = st.resolve_alias(r);
                    for reg in [r, src] {
                        st.truthy.insert(reg, true);
                        if is_tbl {
                            st.val_type.insert(reg, RegType::Table);
                            st.non_nan.insert(reg);
                        }
                    }
                };
                match kf {
                    KnownFn::TableArg0 => {
                        if let Some(IrVal::Reg(r)) = args.first() {
                            mark_reg(*r, true, state);
                        }
                    }
                    KnownFn::TableMove => {
                        if let Some(IrVal::Reg(r)) = args.first() {
                            mark_reg(*r, true, state);
                        }
                        if let Some(IrVal::Reg(r)) = args.get(4) {
                            mark_reg(*r, true, state);
                        }
                    }
                    KnownFn::PairsFn
                    | KnownFn::Arg0Truthy
                    | KnownFn::StringByte
                    | KnownFn::StringLen
                    | KnownFn::BufferReadu8
                    | KnownFn::BufferReadi8
                    | KnownFn::BufferReadu16
                    | KnownFn::BufferReadi16
                    | KnownFn::BufferReadu32
                    | KnownFn::BufferReadi32
                    | KnownFn::MathFloor
                    | KnownFn::MathCeil
                    | KnownFn::MathAbs
                    | KnownFn::MathClamp
                    | KnownFn::MathMin
                    | KnownFn::MathMax
                    | KnownFn::Bit32Band
                    | KnownFn::Bit32Bxor
                    | KnownFn::Bit32Bor
                    | KnownFn::Bit32Bnot
                    | KnownFn::Bit32Lshift
                    | KnownFn::Bit32Rshift
                    | KnownFn::Bit32Arshift
                    | KnownFn::Bit32Lrotate
                    | KnownFn::Bit32Rrotate => {
                        if let Some(IrVal::Reg(r)) = args.first() {
                            mark_reg(*r, false, state);
                        }
                    }
                    _ => {}
                }
            }
            if *builtin == BuiltinId::TableCreate {
                if let Some(d) = dst {
                    // 5-slot tables are Luraph CFF numeric-loop state tables; tracked abstractly in
                    // `cff5_fields` (with loop-counter ranges, never first-iteration constants).
                    let sz = args.first().and_then(|a| resolve_i64(a, &state.consts, keys));
                    let tid = state.alloc_table(*d);
                    if sz == Some(5) {
                        state.cff5_fields.insert(tid, FxHashMap::default());
                    }
                }
                return;
            }
            if *builtin == BuiltinId::TableMove && args.len() == 5 {
                if let (IrVal::Reg(sr), IrVal::Reg(dr)) = (&args[0], &args[4]) {
                    if let (Some(&stid), Some(&dtid)) =
                        (state.table_id.get(sr), state.table_id.get(dr))
                    {
                        let a = resolve_i64(&args[1], &state.consts, keys).unwrap_or(1);
                        let b = resolve_i64(&args[2], &state.consts, keys)
                            .unwrap_or_else(|| state.table_lens.get(&stid).copied().unwrap_or(0) as i64);
                        let t = resolve_i64(&args[3], &state.consts, keys).unwrap_or(1);
                        let mut copies = Vec::new();
                        if let Some(smap) = state.table_store.get(&stid) {
                            for idx in a..=b.min(a.saturating_add(4096)) {
                                if let Some(&v) = smap.get(&idx) {
                                    copies.push((t + (idx - a), v));
                                }
                            }
                        }
                        if let Some(dmap) = state.table_store.get_mut(&dtid) {
                            for (k, v) in copies {
                                if dmap.len() < 4096 {
                                    dmap.insert(k, v);
                                }
                            }
                        }
                    }
                }
                return;
            }
            if let Some(d) = dst {
                if matches!(builtin, BuiltinId::Type | BuiltinId::Typeof) {
                    let arg0_reg = match args.first() {
                        Some(IrVal::Reg(ar)) => Some(state.resolve_alias(*ar)),
                        _ => None,
                    };
                    if let Some(ty_bytes) = args
                        .first()
                        .and_then(|a| eval_type_of_val(a, state, keys))
                    {
                        state.set_str(*d, ty_bytes.to_vec());
                        return;
                    }
                    if let Some(ar) = arg0_reg {
                        state.invalidate(*d);
                        state.truthy.insert(*d, true);
                        state.val_type.insert(*d, RegType::Str);
                        if ar != *d {
                            state.type_of_reg.insert(*d, ar);
                        }
                        return;
                    }
                }
                if *builtin == BuiltinId::MathClamp && args.len() >= 3 {
                    if let (Some((lo, _)), Some((_, hi))) = (
                        resolve_f64_range(&args[1], state, keys),
                        resolve_f64_range(&args[2], state, keys),
                    ) {
                        if lo <= hi && lo.is_finite() && hi.is_finite() {
                            state.invalidate(*d);
                            state.fabs.insert(*d, (lo, hi));
                            state.truthy.insert(*d, true);
                            state.non_nan.insert(*d);
                            return;
                        }
                    }
                }
                let folded = match (builtin, args.as_slice()) {
                    (BuiltinId::Bit32Byteswap, [a]) => {
                        resolve_i64(a, &state.consts, keys).map(|v| (v as u32).swap_bytes() as i64)
                    }
                    (BuiltinId::Bit32Extract, [a, f]) => {
                        match (
                            resolve_i64(a, &state.consts, keys),
                            resolve_i64(f, &state.consts, keys),
                        ) {
                            (Some(n), Some(field)) if (0..32).contains(&field) => {
                                Some((((n as u32) >> (field as u32)) & 1) as i64)
                            }
                            _ => None,
                        }
                    }
                    (BuiltinId::Bit32Extract, [a, f, w]) => {
                        match (
                            resolve_i64(a, &state.consts, keys),
                            resolve_i64(f, &state.consts, keys),
                            resolve_i64(w, &state.consts, keys),
                        ) {
                            (Some(n), Some(field), Some(width))
                                if field >= 0 && width >= 1 && field + width <= 32 =>
                            {
                                let mask = if width == 32 {
                                    u32::MAX
                                } else {
                                    (1u32 << (width as u32)) - 1
                                };
                                Some((((n as u32) >> (field as u32)) & mask) as i64)
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let folded = folded.or_else(|| {
                    let mut vals = Vec::with_capacity(args.len());
                    for a in args {
                        vals.push(resolve_i64(a, &state.consts, keys)?);
                    }
                    eval_builtin_i64_values(*builtin, &vals)
                });
                if let Some(v) = folded {
                    state.set_const(*d, v);
                } else {
                    let abs_opt = builtin_abs(*builtin, args, state, keys);
                    state.invalidate(*d);
                    if let Some(ab) = abs_opt {
                        state.set_abs(*d, ab);
                    } else if let Some(ty) = builtin_ret_type(*builtin) {
                        state.val_type.insert(*d, ty);
                        if ty != RegType::Bool {
                            state.truthy.insert(*d, true);
                        }
                    }
                }
            }
        }
        IrOp::MethodPrep {
            dst_base,
            obj,
            method,
        } => {
            if let IrVal::Reg(r) = obj {
                state.truthy.insert(*r, true);
            }
            let obj_bytes = resolve_bytes(obj, state);
            let obj_oid = if let IrVal::Reg(r) = obj {
                state.obj_id.get(r).copied()
            } else {
                None
            };
            let mbytes = resolve_bytes(method, state);
            state.invalidate(*dst_base);
            state.invalidate(dst_base.saturating_add(1));
            if let Some(oid) = obj_oid {
                state.obj_id.insert(dst_base.saturating_add(1), oid);
                state.truthy.insert(dst_base.saturating_add(1), true);
                state.val_type.insert(dst_base.saturating_add(1), RegType::Obj);
            }
            match mbytes.as_deref() {
                Some(b"byte") => {
                    state.set_fn(*dst_base, KnownFn::StringByte);
                    if let Some(bs) = obj_bytes {
                        state.set_str(dst_base.saturating_add(1), bs);
                    }
                }
                Some(b"SetControlPoints") => {
                    state.set_fn(*dst_base, KnownFn::Path2DSetCP);
                }
                Some(b"GetLength") => {
                    state.set_fn(*dst_base, KnownFn::Path2DGetLen);
                }
                Some(b"NextInteger") => {
                    state.set_fn(*dst_base, KnownFn::RandomNextInt);
                }
                Some(b"NextNumber") => {
                    state.set_fn(*dst_base, KnownFn::RandomNextNum);
                }
                Some(b"GetTangentOnCurve" | b"GetTangentOnCurveArcLength") => {
                    state.set_fn(*dst_base, KnownFn::VecF32Ret);
                }
                Some(b"NextUnitVector") => {
                    state.set_fn(*dst_base, KnownFn::UnitVecRet);
                }
                Some(b"HttpGet") => {
                    state.set_fn(*dst_base, KnownFn::HttpGet);
                }
                Some(b"GetService") => {
                    state.set_fn(*dst_base, KnownFn::GetService);
                }
                _ => {}
            }
        }
        IrOp::Call { func, args, rets } => {
            if let IrVal::Reg(fr) = func {
                state.truthy.insert(*fr, true);
                if let Some(&uv_idx) = state.reg_upval_src.get(fr) {
                    state.upval_truthy.insert(uv_idx);
                    let peers: Vec<u32> = state
                        .reg_upval_src
                        .iter()
                        .filter_map(|(&r, &u)| if u == uv_idx { Some(r) } else { None })
                        .collect();
                    for pr in peers {
                        state.truthy.insert(pr, true);
                    }
                }
            }
            let kf = resolve_known_fn(func, state);
            if let Some(k) = kf {
                let mark_reg = |r: u32, is_tbl: bool, st: &mut RegState| {
                    let src = st.resolve_alias(r);
                    for reg in [r, src] {
                        st.truthy.insert(reg, true);
                        if is_tbl {
                            st.val_type.insert(reg, RegType::Table);
                            st.non_nan.insert(reg);
                        }
                    }
                };
                match k {
                    KnownFn::TableArg0 => {
                        if let Some(IrVal::Reg(r)) = resolve_call_arg_val(args, 0) {
                            mark_reg(r, true, state);
                        }
                    }
                    KnownFn::TableMove => {
                        if let Some(IrVal::Reg(r)) = resolve_call_arg_val(args, 0) {
                            mark_reg(r, true, state);
                        }
                        if let Some(IrVal::Reg(r)) = resolve_call_arg_val(args, 4) {
                            mark_reg(r, true, state);
                        }
                    }
                    KnownFn::PairsFn
                    | KnownFn::Arg0Truthy
                    | KnownFn::StringByte
                    | KnownFn::StringLen
                    | KnownFn::BufferReadu8
                    | KnownFn::BufferReadi8
                    | KnownFn::BufferReadu16
                    | KnownFn::BufferReadi16
                    | KnownFn::BufferReadu32
                    | KnownFn::BufferReadi32
                    | KnownFn::MathFloor
                    | KnownFn::MathCeil
                    | KnownFn::MathAbs
                    | KnownFn::MathClamp
                    | KnownFn::MathMin
                    | KnownFn::MathMax
                    | KnownFn::Bit32Band
                    | KnownFn::Bit32Bxor
                    | KnownFn::Bit32Bor
                    | KnownFn::Bit32Bnot
                    | KnownFn::Bit32Lshift
                    | KnownFn::Bit32Rshift
                    | KnownFn::Bit32Arshift
                    | KnownFn::Bit32Lrotate
                    | KnownFn::Bit32Rrotate => {
                        if let Some(IrVal::Reg(r)) = resolve_call_arg_val(args, 0) {
                            mark_reg(r, false, state);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(KnownFn::TypeFn | KnownFn::TostringFn) = kf {
                let arg0_reg = if kf == Some(KnownFn::TypeFn) {
                    match resolve_call_arg_val(args, 0) {
                        Some(IrVal::Reg(ar)) => Some(state.resolve_alias(ar)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(d) = take_first_call_ret_reg(rets, state) {
                    if kf == Some(KnownFn::TypeFn) {
                        if let Some(ty_bytes) = resolve_call_arg_val(args, 0)
                            .and_then(|a0| eval_type_of_val(&a0, state, keys))
                        {
                            state.set_str(d, ty_bytes.to_vec());
                            return;
                        }
                    }
                    state.set_truthy(d, true);
                    state.val_type.insert(d, RegType::Str);
                    if let Some(ar) = arg0_reg {
                        if ar != d {
                            state.type_of_reg.insert(d, ar);
                        }
                    }
                    return;
                }
            }
            if let Some(KnownFn::RandomNextInt) = kf {
                if let Some(d) = take_first_call_ret_reg(rets, state) {
                    state.set_truthy(d, true);
                    state.val_type.insert(d, RegType::Int);
                    return;
                }
            }
            if let Some(KnownFn::RandomNextNum) = kf {
                let is_zero_arg = matches!(
                    args,
                    CallArgs::Fixed(vs) if vs.len() <= 1
                ) || matches!(
                    args,
                    CallArgs::Range { count, .. } if *count <= 1
                );
                if is_zero_arg {
                    if let Some(d) = take_first_call_ret_reg(rets, state) {
                        state.set_truthy(d, true);
                        state.val_type.insert(d, RegType::UnitFloat);
                        state.fabs.insert(d, (0.0, 0.9999999999999999));
                        state.non_nan.insert(d);
                        return;
                    }
                }
            }
            if let Some(KnownFn::MathClamp) = kf {
                if let (Some(a1), Some(a2)) =
                    (resolve_call_arg_val(args, 1), resolve_call_arg_val(args, 2))
                {
                    if let (Some((lo, _)), Some((_, hi))) = (
                        resolve_f64_range(&a1, state, keys),
                        resolve_f64_range(&a2, state, keys),
                    ) {
                        if lo <= hi && lo.is_finite() && hi.is_finite() {
                            if set_call_ret_fabs(rets, state, (lo, hi)) {
                                return;
                            }
                        }
                    }
                }
            }
            if let Some(KnownFn::MathRandom) = kf {
                let arg_cnt = match args {
                    CallArgs::Fixed(vs) => Some(vs.len()),
                    CallArgs::Range { count, .. } => Some(*count as usize),
                    _ => None,
                };
                if arg_cnt == Some(0) {
                    if set_call_ret_fabs(rets, state, (0.0, 0.9999999999999999)) {
                        return;
                    }
                } else if arg_cnt == Some(2) {
                    if let (Some(a0), Some(a1)) = (
                        resolve_call_arg_val(args, 0),
                        resolve_call_arg_val(args, 1),
                    ) {
                        if resolve_abs(&a0, state, keys).is_none()
                            || resolve_abs(&a1, state, keys).is_none()
                        {
                            if let (Some((lo, _)), Some((_, hi))) = (
                                resolve_f64_range(&a0, state, keys),
                                resolve_f64_range(&a1, state, keys),
                            ) {
                                if lo <= hi && lo.is_finite() && hi.is_finite() {
                                    if set_call_ret_fabs(rets, state, (lo, hi)) {
                                        return;
                                    }
                                }
                            }
                        }
                    }
                } else if arg_cnt == Some(1) {
                    if let Some(a0) = resolve_call_arg_val(args, 0) {
                        if resolve_abs(&a0, state, keys).is_none() {
                            if let Some((_, hi)) = resolve_f64_range(&a0, state, keys) {
                                if hi >= 1.0 && hi.is_finite() {
                                    if set_call_ret_fabs(rets, state, (1.0, hi)) {
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(KnownFn::VecF32Ret) = kf {
                if let Some(d) = take_first_call_ret_reg(rets, state) {
                    state.set_truthy(d, true);
                    state.val_type.insert(d, RegType::VecF32);
                    return;
                }
            }
            if let Some(KnownFn::UnitVecRet) = kf {
                if let Some(d) = take_first_call_ret_reg(rets, state) {
                    state.set_truthy(d, true);
                    state.val_type.insert(d, RegType::UnitVec);
                    return;
                }
            }
            if let Some(KnownFn::InstanceNew) = kf {
                if let Some(a0) = resolve_call_arg_val(args, 0) {
                    if let Some(cls) = resolve_bytes(&a0, state) {
                        let obj_opt = match cls.as_slice() {
                            b"Frame" => Some(RegObj::Frame { w: 0.0, h: 0.0 }),
                            b"Path2D" => Some(RegObj::Path2D {
                                parent_oid: None,
                                cps: Vec::new(),
                            }),
                            _ => None,
                        };
                        if let Some(obj) = obj_opt {
                            if let Some(d) = take_first_call_ret_reg(rets, state) {
                                state.alloc_obj(d, obj);
                                return;
                            }
                        }
                    }
                }
            }
            if let Some(KnownFn::UDim2New) = kf {
                let xs = resolve_call_arg_val(args, 0)
                    .and_then(|v| resolve_f64(&v, state, keys))
                    .unwrap_or(0.0);
                let xo = resolve_call_arg_val(args, 1)
                    .and_then(|v| resolve_f64(&v, state, keys))
                    .unwrap_or(0.0);
                let ys = resolve_call_arg_val(args, 2)
                    .and_then(|v| resolve_f64(&v, state, keys))
                    .unwrap_or(0.0);
                let yo = resolve_call_arg_val(args, 3)
                    .and_then(|v| resolve_f64(&v, state, keys))
                    .unwrap_or(0.0);
                match rets {
                    CallRets::Pack(d) => {
                        let oid = state.next_tid;
                        state.next_tid = state.next_tid.wrapping_add(1);
                        if state.obj_store.len() < 128 {
                            state.obj_store.insert(oid, RegObj::UDim2(xs, xo, ys, yo));
                        }
                        let tid = state.alloc_table(*d);
                        if let Some(map) = state.table_store.get_mut(&tid) {
                            map.insert(1, TableElem::Obj(oid));
                        }
                        state.table_lens.insert(tid, 1);
                        state
                            .table_str_store
                            .entry(tid)
                            .or_default()
                            .insert(b"n".to_vec(), TableElem::Int(1));
                        return;
                    }
                    _ => {
                        if let Some(d) = take_first_call_ret_reg(rets, state) {
                            state.alloc_obj(d, RegObj::UDim2(xs, xo, ys, yo));
                            return;
                        }
                    }
                }
            }
            if let Some(KnownFn::Path2DCPNew) = kf {
                let get_u2 = |idx: usize| -> Option<(f64, f64, f64, f64)> {
                    let oid = resolve_call_arg_obj(args, idx, state)?;
                    match state.obj_store.get(&oid)? {
                        RegObj::UDim2(a, b, c, d) => Some((*a, *b, *c, *d)),
                        _ => None,
                    }
                };
                if let (Some(pos), Some(lt), Some(rt)) = (get_u2(0), get_u2(1), get_u2(2)) {
                    let obj = RegObj::Path2DCP { pos, lt, rt };
                    match rets {
                        CallRets::Pack(d) => {
                            let oid = state.next_tid;
                            state.next_tid = state.next_tid.wrapping_add(1);
                            if state.obj_store.len() < 128 {
                                state.obj_store.insert(oid, obj);
                            }
                            let tid = state.alloc_table(*d);
                            if let Some(map) = state.table_store.get_mut(&tid) {
                                map.insert(1, TableElem::Obj(oid));
                            }
                            state.table_lens.insert(tid, 1);
                            state
                                .table_str_store
                                .entry(tid)
                                .or_default()
                                .insert(b"n".to_vec(), TableElem::Int(1));
                            return;
                        }
                        _ => {
                            if let Some(d) = take_first_call_ret_reg(rets, state) {
                                state.alloc_obj(d, obj);
                                return;
                            }
                        }
                    }
                }
            }
            if let Some(KnownFn::Path2DSetCP) = kf {
                if let (Some(IrVal::Reg(self_r)), Some(IrVal::Reg(tbl_r))) =
                    (resolve_call_arg_val(args, 0), resolve_call_arg_val(args, 1))
                {
                    if let (Some(&p_oid), Some(&tid)) =
                        (state.obj_id.get(&self_r), state.table_id.get(&tbl_r))
                    {
                        let mut cps = Vec::new();
                        if let Some(tmap) = state.table_store.get(&tid) {
                            for idx in 1..=64i64 {
                                let Some(TableElem::Obj(cp_oid)) = tmap.get(&idx) else {
                                    break;
                                };
                                if let Some(RegObj::Path2DCP { pos, lt, rt }) =
                                    state.obj_store.get(cp_oid)
                                {
                                    cps.push((*pos, *lt, *rt));
                                }
                            }
                        }
                        if let Some(RegObj::Path2D { cps: dst_cps, .. }) =
                            state.obj_store.get_mut(&p_oid)
                        {
                            *dst_cps = cps;
                        }
                    }
                }
                return;
            }
            if let Some(KnownFn::Path2DGetLen) = kf {
                if let Some(IrVal::Reg(self_r)) = resolve_call_arg_val(args, 0) {
                    if let Some(&p_oid) = state.obj_id.get(&self_r) {
                        if let Some(RegObj::Path2D { parent_oid, cps }) =
                            state.obj_store.get(&p_oid)
                        {
                            let (w, h) = parent_oid
                                .and_then(|po| state.obj_store.get(&po))
                                .map(|o| match o {
                                    RegObj::Frame { w, h } => (*w, *h),
                                    _ => (0.0, 0.0),
                                })
                                .unwrap_or((0.0, 0.0));
                            let len = eval_path2d_length(w, h, cps);
                            if let Some(d) = take_first_call_ret_reg(rets, state) {
                                state.set_float(d, len);
                                return;
                            }
                        }
                    }
                }
            }
            if let Some(KnownFn::TableCreate) = kf {
                let sz = resolve_call_arg_val(args, 0)
                    .and_then(|a| resolve_i64(&a, &state.consts, keys));
                if let Some(d) = take_first_call_ret_reg(rets, state) {
                    let tid = state.alloc_table(d);
                    if sz == Some(5) {
                        state.cff5_fields.insert(tid, FxHashMap::default());
                    }
                    return;
                }
            }
            if let Some(KnownFn::TablePack) = kf {
                let mut elems: Vec<Option<TableElem>> = Vec::new();
                let mut push_val = |v: &IrVal, st: &RegState| {
                    let el = if let Some(n) = resolve_i64(v, &st.consts, keys) {
                        Some(TableElem::Int(n))
                    } else if let IrVal::Const(ConstVal::ProtoRef(pid)) = v {
                        Some(TableElem::Proto(*pid))
                    } else if let IrVal::Reg(r) = v {
                        if let Some(&oid) = st.obj_id.get(r) {
                            Some(TableElem::Obj(oid))
                        } else {
                            st.proto_ref.get(r).copied().map(TableElem::Proto)
                        }
                    } else {
                        None
                    };
                    elems.push(el);
                };
                let push_pack = |pack_reg: u32, st: &RegState, out: &mut Vec<Option<TableElem>>| {
                    if let Some(&stid) = st.table_id.get(&pack_reg) {
                        let slen = st.table_lens.get(&stid).copied().unwrap_or(0).min(256);
                        let smap = st.table_store.get(&stid);
                        for idx in 1..=(slen as i64) {
                            out.push(smap.and_then(|m| m.get(&idx).copied()));
                        }
                    }
                };
                match args {
                    CallArgs::Fixed(vs) => {
                        for v in vs {
                            push_val(v, state);
                        }
                    }
                    CallArgs::Range { base, count } => {
                        let c = (*count).min(256);
                        for i in 0..c {
                            push_val(&IrVal::Reg(base.saturating_add(i)), state);
                        }
                    }
                    CallArgs::RangeWithPack { fixed, pack_reg } => {
                        for v in fixed {
                            push_val(v, state);
                        }
                        push_pack(*pack_reg, state, &mut elems);
                    }
                    CallArgs::RangeOpen {
                        base,
                        fixed_count,
                        pack_reg,
                    } => {
                        let c = (*fixed_count).min(256);
                        for i in 0..c {
                            push_val(&IrVal::Reg(base.saturating_add(i)), state);
                        }
                        push_pack(*pack_reg, state, &mut elems);
                    }
                }
                if let Some(d) = take_first_call_ret_reg(rets, state) {
                    let n = elems.len();
                    let tid = state.alloc_table(d);
                    if let Some(map) = state.table_store.get_mut(&tid) {
                        for (idx, el) in elems.into_iter().enumerate() {
                            if let Some(e) = el {
                                map.insert((idx + 1) as i64, e);
                            }
                        }
                    }
                    state.table_lens.insert(tid, n);
                    state
                        .table_str_store
                        .entry(tid)
                        .or_default()
                        .insert(b"n".to_vec(), TableElem::Int(n as i64));
                    return;
                }
            }
            if let Some(KnownFn::TableMove) = kf {
                let dst_tid_opt = resolve_call_arg_val(args, 4).and_then(|v| {
                    if let IrVal::Reg(dr) = v {
                        state.table_id.get(&dr).copied()
                    } else {
                        None
                    }
                });
                if let (Some(IrVal::Reg(sr)), Some(dtid)) =
                    (resolve_call_arg_val(args, 0), dst_tid_opt)
                {
                    if let Some(&stid) = state.table_id.get(&sr) {
                        let a = resolve_call_arg_val(args, 1)
                            .and_then(|v| resolve_i64(&v, &state.consts, keys))
                            .unwrap_or(1);
                        let b = resolve_call_arg_val(args, 2)
                            .and_then(|v| resolve_i64(&v, &state.consts, keys))
                            .unwrap_or_else(|| {
                                state.table_lens.get(&stid).copied().unwrap_or(0) as i64
                            });
                        let t = resolve_call_arg_val(args, 3)
                            .and_then(|v| resolve_i64(&v, &state.consts, keys))
                            .unwrap_or(1);
                        let mut copies = Vec::new();
                        if let Some(smap) = state.table_store.get(&stid) {
                            for idx in a..=b.min(a.saturating_add(4096)) {
                                if let Some(&v) = smap.get(&idx) {
                                    copies.push((t + (idx - a), v));
                                }
                            }
                        }
                        if let Some(dmap) = state.table_store.get_mut(&dtid) {
                            for (k, v) in copies {
                                if dmap.len() < 4096 {
                                    dmap.insert(k, v);
                                }
                            }
                        }
                    }
                }
                if let Some(d) = take_first_call_ret_reg(rets, state) {
                    if let Some(dtid) = dst_tid_opt {
                        state.invalidate(d);
                        state.table_id.insert(d, dtid);
                        state.truthy.insert(d, true);
                        state.val_type.insert(d, RegType::Table);
                    } else {
                        state.invalidate(d);
                    }
                }
                return;
            }
            if let Some(KnownFn::Utf8Nfd | KnownFn::Utf8Nfc) = kf {
                if let Some(a0) = resolve_call_arg_val(args, 0) {
                    if let Some(raw_bs) = resolve_bytes(&a0, state) {
                        let norm = if kf == Some(KnownFn::Utf8Nfd) {
                            nfd_normalize(&raw_bs)
                        } else {
                            nfc_normalize(&raw_bs)
                        };
                        if let Some(res_bs) = norm {
                            if let Some(d) = take_first_call_ret_reg(rets, state) {
                                state.set_str(d, res_bs);
                                return;
                            }
                        }
                    }
                }
            }
            if let Some(KnownFn::StringByte) = kf {
                if let Some(a0) = resolve_call_arg_val(args, 0) {
                    if let Some(bs) = resolve_bytes(&a0, state) {
                        let i_opt = resolve_call_arg_val(args, 1)
                            .and_then(|v| resolve_i64(&v, &state.consts, keys));
                        let j_opt = resolve_call_arg_val(args, 2)
                            .and_then(|v| resolve_i64(&v, &state.consts, keys));
                        let vals = eval_lua_string_byte(&bs, i_opt, j_opt);
                        match rets {
                            CallRets::Pack(d) => {
                                let tid = state.alloc_table(*d);
                                let n = vals.len();
                                if let Some(map) = state.table_store.get_mut(&tid) {
                                    for (idx, v) in vals.into_iter().enumerate() {
                                        map.insert((idx + 1) as i64, TableElem::Int(v));
                                    }
                                }
                                state.table_lens.insert(tid, n);
                                state
                                    .table_str_store
                                    .entry(tid)
                                    .or_default()
                                    .insert(b"n".to_vec(), TableElem::Int(n as i64));
                                return;
                            }
                            CallRets::Single(d) => {
                                if let Some(&v0) = vals.first() {
                                    state.set_const(*d, v0);
                                } else {
                                    state.invalidate(*d);
                                }
                                return;
                            }
                            CallRets::Multi(ds) => {
                                for (idx, &d) in ds.iter().enumerate() {
                                    if let Some(&v) = vals.get(idx) {
                                        state.set_const(d, v);
                                    } else {
                                        state.invalidate(d);
                                    }
                                }
                                return;
                            }
                            CallRets::Range { base, count } => {
                                let c = (*count).min(256);
                                for idx in 0..c {
                                    let d = base.saturating_add(idx);
                                    if let Some(&v) = vals.get(idx as usize) {
                                        state.set_const(d, v);
                                    } else {
                                        state.invalidate(d);
                                    }
                                }
                                return;
                            }
                            CallRets::None => return,
                        }
                    }
                }
            }
            if let Some(kf) = kf {
                if kf == KnownFn::OsClock {
                    if set_call_ret_fabs(rets, state, (0.0, 1.0e300)) {
                        return;
                    }
                }
                if kf == KnownFn::HttpGet {
                    if let Some(d) = take_first_call_ret_reg(rets, state) {
                        state.invalidate(d);
                        state.val_type.insert(d, RegType::Str);
                        state.truthy.insert(d, true);
                        return;
                    }
                }
                if kf == KnownFn::GetService {
                    if let Some(d) = take_first_call_ret_reg(rets, state) {
                        state.invalidate(d);
                        state.val_type.insert(d, RegType::Obj);
                        state.truthy.insert(d, true);
                        state.non_nan.insert(d);
                        return;
                    }
                }
                if let Some(ab) = known_fn_abs_call(kf, args, state, keys) {
                    if set_call_ret_abs(rets, state, ab) {
                        return;
                    }
                }
            }
            // Interprocedural VM key-weaving summary evaluation + constant call-arg observation
            let callee_pid = match func {
                IrVal::Const(ConstVal::ProtoRef(pid)) => Some(*pid),
                IrVal::Reg(r) => state.proto_ref.get(r).copied(),
                _ => None,
            };
            if let Some(cpid) = callee_pid {
                let mut arg_vals: Vec<Option<i64>> = Vec::with_capacity(8);
                for aidx in 0..8 {
                    if let Some(av) = resolve_call_arg_val(args, aidx) {
                        let v = resolve_i64(&av, &state.consts, keys);
                        observed_captures.call_args.push((cpid, aidx, v));
                        arg_vals.push(v);
                    } else {
                        arg_vals.push(None);
                    }
                }
                if let Some(summary) = proto_summaries.get(&cpid) {
                    // Apply side-effect `SetUpval` summaries to any open-captured parent registers!
                    let callee_open_uvs: Vec<(u32, u32)> = match func {
                        IrVal::Reg(r) => state.closure_open_upvals.get(r).cloned().unwrap_or_default(),
                        _ => Vec::new(),
                    };
                    for (uv_s1, open_r) in callee_open_uvs {
                        if let Some(val) = summary.eval_upval_write(uv_s1, &arg_vals) {
                            state.set_const(open_r, val);
                        } else if summary.mutated_upvals.contains(&uv_s1) {
                            state.invalidate(open_r);
                        }
                    }
                    let mut resolved_rets: HashMap<usize, i64> = HashMap::new();
                    for &slot in summary.slots.keys() {
                        if let Some(val) = summary.eval_slot(slot, &arg_vals) {
                            resolved_rets.insert(slot, val);
                        }
                    }
                    match rets {
                        CallRets::None => {}
                        CallRets::Single(r) => {
                            if let Some(&v) = resolved_rets.get(&0) {
                                state.set_const(*r, v);
                            } else {
                                state.invalidate(*r);
                            }
                        }
                        CallRets::Multi(rs) => {
                            for (slot, &r) in rs.iter().enumerate() {
                                if let Some(&v) = resolved_rets.get(&slot) {
                                    state.set_const(r, v);
                                } else {
                                    state.invalidate(r);
                                }
                            }
                        }
                        CallRets::Range { base, count } => {
                            let c = (*count).min(256);
                            for slot in 0..(c as usize) {
                                let r = base.saturating_add(slot as u32);
                                if let Some(&v) = resolved_rets.get(&slot) {
                                    state.set_const(r, v);
                                } else {
                                    state.invalidate(r);
                                }
                            }
                        }
                        CallRets::Pack(r) => {
                            if !resolved_rets.is_empty() {
                                let tid = state.alloc_table(*r);
                                if let Some(map) = state.table_store.get_mut(&tid) {
                                    for (&slot, &v) in &resolved_rets {
                                        map.insert((slot + 1) as i64, TableElem::Int(v));
                                    }
                                }
                                let max_slot =
                                    resolved_rets.keys().copied().max().map_or(0, |m| m + 1);
                                state.table_lens.insert(tid, max_slot);
                                state
                                    .table_str_store
                                    .entry(tid)
                                    .or_default()
                                    .insert(b"n".to_vec(), TableElem::Int(max_slot as i64));
                            } else {
                                state.invalidate(*r);
                            }
                        }
                    }
                    return;
                }
            }
            // Known Luau builtin return-type propagation (sound non-nil type facts for opaque predicates)
            let builtin_opt = match func {
                IrVal::Const(ConstVal::Builtin(b)) => Some(*b),
                IrVal::Reg(r) => state.known_builtin.get(r).copied(),
                _ => None,
            };
            if let Some(bi) = builtin_opt {
                if let Some(vals) = collect_call_arg_i64s(args, state, keys, 32) {
                    if let Some(v) = eval_builtin_i64_values(bi, &vals) {
                        if set_call_ret_abs(rets, state, IntAbs::Set(vec![v])) {
                            return;
                        }
                    }
                }
                let call_arg_vals: Option<Vec<IrVal>> = match args {
                    CallArgs::Fixed(vs) => Some(vs.clone()),
                    CallArgs::Range { base, count } => {
                        let c = (*count).min(32);
                        Some((0..c).map(|i| IrVal::Reg(base.saturating_add(i))).collect())
                    }
                    _ => None,
                };
                if let Some(av) = call_arg_vals {
                    if let Some(ab) = builtin_abs(bi, &av, state, keys) {
                        if set_call_ret_abs(rets, state, ab) {
                            return;
                        }
                    }
                }
                let ret_ty = if bi == BuiltinId::StringUnpack {
                    resolve_call_arg_val(args, 0)
                        .and_then(|v| resolve_bytes(&v, state))
                        .and_then(|fmt| unpack_first_ret_type(&fmt))
                } else {
                    builtin_ret_type(bi)
                };
                if let Some(ty) = ret_ty {
                    if let Some(d) = take_first_call_ret_reg(rets, state) {
                        state.invalidate(d);
                        state.val_type.insert(d, ty);
                        if ty != RegType::Bool {
                            state.truthy.insert(d, true);
                        }
                        return;
                    }
                }
            }
            // Higher-order / unknown calls (e.g. `pcall(closure)`, `xpcall(closure, ...)`) may
            // execute any closure passed in `args` and mutate its open-captured parent registers.
            // Without invalidating those registers, `ok = false; pcall(fn); while not ok do end`
            // falsely folds into an infinite loop and truncates the remainder of the function.
            let mut arg_regs_to_check: Vec<u32> = Vec::new();
            match args {
                CallArgs::Fixed(vs) => {
                    for v in vs {
                        if let IrVal::Reg(ar) = v {
                            arg_regs_to_check.push(*ar);
                        }
                    }
                }
                CallArgs::Range { base, count } => {
                    let c = (*count).min(64);
                    for i in 0..c {
                        arg_regs_to_check.push(base.saturating_add(i));
                    }
                }
                CallArgs::RangeWithPack { fixed, .. } => {
                    for v in fixed {
                        if let IrVal::Reg(ar) = v {
                            arg_regs_to_check.push(*ar);
                        }
                    }
                }
                CallArgs::RangeOpen {
                    base, fixed_count, ..
                } => {
                    let c = (*fixed_count).min(64);
                    for i in 0..c {
                        arg_regs_to_check.push(base.saturating_add(i));
                    }
                }
            }
            for ar in arg_regs_to_check {
                if let Some(open_uvs) = state.closure_open_upvals.get(&ar).cloned() {
                    let arg_cpid = state.proto_ref.get(&ar).copied();
                    if let Some(summary) = arg_cpid.and_then(|p| proto_summaries.get(&p)) {
                        for (uv_s1, open_r) in open_uvs {
                            if summary.mutated_upvals.contains(&uv_s1) {
                                state.invalidate(open_r);
                            }
                        }
                    } else {
                        for (_, open_r) in open_uvs {
                            state.invalidate(open_r);
                        }
                    }
                }
            }
            // Fallback: invalidate call return registers
            match rets {
                CallRets::None => {}
                CallRets::Single(r) | CallRets::Pack(r) => {
                    state.invalidate(*r);
                }
                CallRets::Multi(rs) => {
                    for r in rs {
                        state.invalidate(*r);
                    }
                }
                CallRets::Range { base, count } => {
                    let c = (*count).min(256);
                    for r in *base..base.saturating_add(c) {
                        state.invalidate(r);
                    }
                }
            }
        }
        IrOp::PackRange {
            dst,
            start_reg,
            end_reg,
        } => {
            let tid = state.alloc_table(*dst);
            if start_reg <= end_reg {
                let cap_end = (*end_reg).min(start_reg.saturating_add(256));
                let mut entries = Vec::new();
                for r in *start_reg..=cap_end {
                    if let Some(&v) = state.consts.get(&r) {
                        entries.push(((r - start_reg + 1) as i64, TableElem::Int(v)));
                    } else if let Some(&oid) = state.obj_id.get(&r) {
                        entries.push(((r - start_reg + 1) as i64, TableElem::Obj(oid)));
                    } else if let Some(&pid) = state.proto_ref.get(&r) {
                        entries.push(((r - start_reg + 1) as i64, TableElem::Proto(pid)));
                    }
                }
                let n = (cap_end - start_reg + 1) as usize;
                if let Some(map) = state.table_store.get_mut(&tid) {
                    for (k, v) in entries {
                        map.insert(k, v);
                    }
                }
                state.table_lens.insert(tid, n);
                state
                    .table_str_store
                    .entry(tid)
                    .or_default()
                    .insert(b"n".to_vec(), TableElem::Int(n as i64));
            }
        }
        IrOp::NewClosure {
            dst,
            proto_id,
            upvals,
        } => {
            let mut open_uvs: Vec<(u32, u32)> = Vec::new();
            for (slot_idx, uv) in upvals.iter().enumerate() {
                let s1 = (slot_idx as u32) + 1;
                match uv {
                    UpvalCaptureSpec::CopyReg(r) => {
                        let known = lookup_reg_known(state, *r);
                        observed_captures.immediate.push((*proto_id, s1, known, None));
                    }
                    UpvalCaptureSpec::OpenReg(r) => {
                        let known = if *r == *dst {
                            Some(UpvalKnown::Proto(*proto_id))
                        } else {
                            lookup_reg_known(state, *r)
                        };
                        let pre_w = state.write_counts.get(r).copied().unwrap_or(0);
                        let cell_id = *state.active_open_cell.entry(*r).or_insert_with(|| {
                            observed_captures.next_open_cell_id =
                                observed_captures.next_open_cell_id.wrapping_add(1);
                            observed_captures.next_open_cell_id
                        });
                        observed_captures
                            .immediate
                            .push((*proto_id, s1, known, Some((*r, pre_w, cell_id))));
                        let list = state.captured_open.entry(*r).or_default();
                        if !list.contains(&(*proto_id, s1)) {
                            list.push((*proto_id, s1));
                        }
                        if *r != *dst {
                            open_uvs.push((s1, *r));
                        }
                    }
                    UpvalCaptureSpec::ParentUpval(pu) => {
                        let known = cur_upvals.and_then(|m| m.get(pu).copied());
                        observed_captures.immediate.push((*proto_id, s1, known, None));
                    }
                    UpvalCaptureSpec::VarargRange { .. } => {}
                }
            }
            state.invalidate(*dst);
            state.proto_ref.insert(*dst, *proto_id);
            state.truthy.insert(*dst, true);
            state.val_type.insert(*dst, RegType::Func);
            if !open_uvs.is_empty() {
                state.closure_open_upvals.insert(*dst, open_uvs);
            }
        }
        IrOp::CloseUpvals { regs } => {
            for r in regs {
                if let Some(targets) = state.captured_open.remove(r) {
                    let known = lookup_reg_known(state, *r);
                    for (cpid, s1) in targets {
                        observed_captures.record_explicit_closed(cpid, s1, known);
                    }
                }
                state.active_open_cell.remove(r);
                for list in state.closure_open_upvals.values_mut() {
                    list.retain(|&(_, open_r)| open_r != *r);
                }
            }
        }
        IrOp::GetUpval { dst, idx, .. } => {
            if let Some(&known) = cur_upvals.and_then(|m| m.get(idx)) {
                match known {
                    UpvalKnown::Int(v) => state.set_const(*dst, v),
                    UpvalKnown::Float(bits) => state.set_float(*dst, f64::from_bits(bits)),
                    UpvalKnown::Proto(pid) => {
                        state.invalidate(*dst);
                        state.proto_ref.insert(*dst, pid);
                        state.truthy.insert(*dst, true);
                        state.val_type.insert(*dst, RegType::Func);
                    }
                    UpvalKnown::Fn(f) => state.set_fn(*dst, f),
                }
            } else {
                state.invalidate(*dst);
                if state.upval_truthy.contains(idx) {
                    state.truthy.insert(*dst, true);
                }
            }
            state.reg_upval_src.insert(*dst, *idx);
        }
        IrOp::SetUpval { idx, val, .. } => {
            state.reg_upval_src.retain(|_, u| u != idx);
            if eval_val_truthy(val, state, keys) == Some(true) {
                state.upval_truthy.insert(*idx);
            } else {
                state.upval_truthy.remove(idx);
            }
        }
        IrOp::PackSlice { dst, .. } => {
            state.invalidate(*dst);
            state.truthy.insert(*dst, true);
            state.val_type.insert(*dst, RegType::Table);
        }
        IrOp::GetUpvalTable { dst, idx, key, .. } => {
            state.upval_truthy.insert(*idx);
            let kb = resolve_bytes(key, state);
            state.invalidate(*dst);
            if kb.as_deref() == Some(b"Magnitude") {
                state.non_nan.insert(*dst);
                state.fabs.insert(*dst, (0.0, 1.0e300));
                state.truthy.insert(*dst, true);
            }
        }
        IrOp::SetUpvalTable { idx, .. } => {
            state.upval_truthy.insert(*idx);
        }
        IrOp::VarargLoad { base_reg, count, pack_rest } => {
            let c = (*count).min(256);
            for r in *base_reg..base_reg.saturating_add(c + u32::from(*pack_rest)) {
                state.invalidate(r);
            }
            if !state.entry_params_seeded {
                state.entry_params_seeded = true;
                if let Some(pm) = cur_param_consts {
                    for i in 0..(c as usize) {
                        if let Some(&v) = pm.get(&i) {
                            state.set_const(base_reg.saturating_add(i as u32), v);
                        }
                    }
                }
            }
        }
        IrOp::ClearRegs { start, end } => {
            if start <= end {
                let cap_end = (*end).min(start.saturating_add(256));
                for r in *start..=cap_end {
                    state.invalidate(r);
                }
            }
        }
        IrOp::ForNumPrep { base_reg } => {
            let start = resolve_abs(&IrVal::Reg(*base_reg), state, &[None, None, None]);
            let limit = resolve_abs(&IrVal::Reg(base_reg.saturating_add(1)), state, &[None, None, None]);
            let step = resolve_abs(&IrVal::Reg(base_reg.saturating_add(2)), state, &[None, None, None]);
            let vals = match (start, limit, step) {
                (Some(a), Some(b), Some(c)) => for_num_values_abs(&a, &b, &c),
                _ => None,
            };
            if state.for_num_stack.len() >= 8 {
                state.for_num_stack.remove(0);
            }
            state.for_num_stack.push((*base_reg, vals));
        }
        _ => {}
    }
}

fn op_is_luau_noreturn(op: &IrOp, state: &RegState) -> bool {
    let val_is_nil_or_bool = |v: &IrVal| {
        matches!(v, IrVal::Const(ConstVal::Nil | ConstVal::Bool(_)))
            || matches!(
                v,
                IrVal::Reg(r)
                    if !state.captured_open.contains_key(r)
                        && state.val_type.get(r) == Some(&RegType::Bool)
            )
    };
    let is_bit32_builtin = |b: BuiltinId| {
        matches!(
            b,
            BuiltinId::Bit32Band
                | BuiltinId::Bit32Bxor
                | BuiltinId::Bit32Bor
                | BuiltinId::Bit32Bnot
                | BuiltinId::Bit32Lshift
                | BuiltinId::Bit32Rshift
                | BuiltinId::Bit32Arshift
                | BuiltinId::Bit32Lrotate
                | BuiltinId::Bit32Rrotate
                | BuiltinId::Bit32Extract
                | BuiltinId::Bit32Replace
                | BuiltinId::Bit32Countlz
                | BuiltinId::Bit32Countrz
                | BuiltinId::Bit32Byteswap
                | BuiltinId::Bit32Btest
        )
    };
    let is_bit32_known = |k: KnownFn| {
        matches!(
            k,
            KnownFn::Bit32Band
                | KnownFn::Bit32Bxor
                | KnownFn::Bit32Bor
                | KnownFn::Bit32Bnot
                | KnownFn::Bit32Lshift
                | KnownFn::Bit32Rshift
                | KnownFn::Bit32Arshift
                | KnownFn::Bit32Lrotate
                | KnownFn::Bit32Rrotate
        )
    };
    match op {
        IrOp::BuiltinCall { builtin, args, .. } => {
            if *builtin == BuiltinId::Error {
                return true;
            }
            if is_bit32_builtin(*builtin) && args.iter().any(val_is_nil_or_bool) {
                return true;
            }
            false
        }
        IrOp::Call { func, args, .. } => {
            if matches!(
                func,
                IrVal::Const(
                    ConstVal::Builtin(BuiltinId::Error)
                        | ConstVal::Nil
                        | ConstVal::Bool(_)
                        | ConstVal::Num(_)
                )
            ) || resolve_known_fn(func, state) == Some(KnownFn::ErrorFn)
                || matches!(func, IrVal::Reg(r) if !state.captured_open.contains_key(r) && (state.known_builtin.get(r) == Some(&BuiltinId::Error)
                    || matches!(state.val_type.get(r), Some(RegType::Bool | RegType::Int))))
            {
                return true;
            }
            let is_bit32 = matches!(func, IrVal::Const(ConstVal::Builtin(b)) if is_bit32_builtin(*b))
                || resolve_known_fn(func, state).map_or(false, is_bit32_known)
                || matches!(func, IrVal::Reg(r) if state.known_builtin.get(r).map_or(false, |b| is_bit32_builtin(*b)));
            if is_bit32 {
                let any_bad = match args {
                    CallArgs::Fixed(vs) => vs.iter().any(val_is_nil_or_bool),
                    CallArgs::Range { base, count } => (0..(*count).min(8))
                        .any(|i| val_is_nil_or_bool(&IrVal::Reg(base.saturating_add(i)))),
                    CallArgs::RangeWithPack { fixed, .. } => fixed.iter().any(val_is_nil_or_bool),
                    CallArgs::RangeOpen {
                        base, fixed_count, ..
                    } => (0..(*fixed_count).min(8))
                        .any(|i| val_is_nil_or_bool(&IrVal::Reg(base.saturating_add(i)))),
                };
                if any_bad {
                    return true;
                }
            }
            false
        }
        IrOp::SetTable { tbl, .. } => {
            matches!(tbl, IrVal::Const(ConstVal::Nil))
        }
        IrOp::BinOp {
            op:
                IrBinOp::Lt
                | IrBinOp::Le
                | IrBinOp::Gt
                | IrBinOp::Ge
                | IrBinOp::Add
                | IrBinOp::Sub
                | IrBinOp::Mul
                | IrBinOp::Div
                | IrBinOp::FloorDiv
                | IrBinOp::Mod
                | IrBinOp::Pow,
            lhs,
            rhs,
            ..
        } => val_is_nil_or_bool(lhs) || val_is_nil_or_bool(rhs),
        _ => false,
    }
}

fn mark_val_truthy_non_nil(v: &IrVal, state: &mut RegState) {
    if let IrVal::Reg(r) = v {
        let src = state.resolve_alias(*r);
        for reg in [*r, src] {
            state.truthy.insert(reg, true);
            if let Some(&uv) = state.reg_upval_src.get(&reg) {
                state.upval_truthy.insert(uv);
            }
        }
    }
}

fn cond_is_luau_noreturn(cond: &IrCond, state: &RegState) -> bool {
    let val_is_nil_or_bool = |v: &IrVal| {
        matches!(v, IrVal::Const(ConstVal::Nil | ConstVal::Bool(_)))
            || matches!(
                v,
                IrVal::Reg(r)
                    if !state.captured_open.contains_key(r)
                        && state.val_type.get(r) == Some(&RegType::Bool)
            )
    };
    matches!(
        cond,
        IrCond::Cmp {
            op: IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge,
            lhs,
            rhs,
        } if val_is_nil_or_bool(lhs) || val_is_nil_or_bool(rhs)
    )
}

fn refine_branch_cond(state: &mut RegState, cond: &IrCond, taken: bool) {
    match cond {
        IrCond::Truthy(IrVal::Reg(r)) => state.refine_truthy(*r, taken),
        IrCond::Falsy(IrVal::Reg(r)) => state.refine_truthy(*r, !taken),
        IrCond::Cmp { op, lhs, rhs } => {
            if matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge) {
                mark_val_truthy_non_nil(lhs, state);
                mark_val_truthy_non_nil(rhs, state);
            }
            let no_keys = [None, None, None];
            let numeric_handled = match (lhs, rhs) {
                (IrVal::Reg(_), _) => resolve_abs(rhs, state, &no_keys).is_some(),
                (_, IrVal::Reg(_)) => resolve_abs(lhs, state, &no_keys).is_some(),
                _ => false,
            };
            if !numeric_handled {
                match (lhs, rhs) {
                    (IrVal::Reg(r), IrVal::Const(c)) | (IrVal::Const(c), IrVal::Reg(r)) => {
                        let is_eq =
                            (*op == IrBinOp::Eq && taken) || (*op == IrBinOp::Ne && !taken);
                        if is_eq {
                            state.refine_const_val(*r, c);
                        }
                    }
                    _ => {}
                }
            }
            if let (IrVal::Reg(r), Some(c)) = (lhs, resolve_abs(rhs, state, &no_keys)) {
                if !state.fabs.contains_key(r) {
                    refine_reg_cmp(state, *r, *op, &c, taken);
                }
            } else if let (Some(c), IrVal::Reg(r)) = (resolve_abs(lhs, state, &no_keys), rhs) {
                if !state.fabs.contains_key(r) {
                    refine_reg_cmp(state, *r, flip_cmp_op(*op), &c, taken);
                }
            }
            if let (IrVal::Reg(r), Some(fc)) = (lhs, resolve_f64_range(rhs, state, &no_keys)) {
                if state.fabs.contains_key(r)
                    || (state.reg_abs(*r).is_none() && (fc.0.fract() != 0.0 || fc.1.fract() != 0.0))
                {
                    refine_reg_fabs_cmp(state, *r, *op, fc, taken);
                }
            } else if let (Some(fc), IrVal::Reg(r)) = (resolve_f64_range(lhs, state, &no_keys), rhs)
            {
                if state.fabs.contains_key(r)
                    || (state.reg_abs(*r).is_none() && (fc.0.fract() != 0.0 || fc.1.fract() != 0.0))
                {
                    refine_reg_fabs_cmp(state, *r, flip_cmp_op(*op), fc, taken);
                }
            }
            // Record pairwise relational facts AFTER numeric refinement so `set_abs -> invalidate`
            // never clears the newly-established `(lhs, op, rhs)` relation.
            if let (IrVal::Reg(a), IrVal::Reg(b)) = (lhs, rhs) {
                state.record_reg_rel(*a, *op, *b, taken);
            }
        }
        _ => {}
    }
}

fn flip_cmp_op(op: IrBinOp) -> IrBinOp {
    match op {
        IrBinOp::Lt => IrBinOp::Gt,
        IrBinOp::Le => IrBinOp::Ge,
        IrBinOp::Gt => IrBinOp::Lt,
        IrBinOp::Ge => IrBinOp::Le,
        other => other,
    }
}

fn apply_refined_abs(state: &mut RegState, r: u32, ab: IntAbs) {
    apply_refined_abs_depth(state, r, ab, 0);
}

fn apply_refined_abs_depth(state: &mut RegState, r: u32, ab: IntAbs, depth: usize) {
    let src_root = state.resolve_alias(r);
    let mut alias_peers: Vec<u32> = Vec::new();
    if src_root != r {
        alias_peers.push(src_root);
    }
    for (&k, &v) in &state.alias {
        if (v == r || v == src_root || state.resolve_alias(k) == src_root)
            && k != r
            && !alias_peers.contains(&k)
        {
            alias_peers.push(k);
        }
    }
    let deps: Vec<(u32, u32, u32)> = if depth < 8 {
        state
            .table_key_dep
            .iter()
            .filter(|(_, &(_, kr))| kr == r || kr == src_root)
            .map(|(&d, &(tid, kr))| (d, tid, kr))
            .collect()
    } else {
        Vec::new()
    };
    if let Some(c) = ab.singleton() {
        state.set_const(r, c);
        for &ap in &alias_peers {
            state.set_const(ap, c);
        }
    } else {
        state.set_abs(r, ab.clone());
        for &ap in &alias_peers {
            state.set_abs(ap, ab.clone());
        }
    }
    for (d, tid, kr) in deps {
        state.table_key_dep.insert(d, (tid, kr));
        if d == r {
            continue;
        }
        if let Some(key_abs) = state.reg_abs(r) {
            if let Some(samples) = key_abs.samples(64) {
                let mut out = Vec::new();
                let mut ok = true;
                for k in &samples {
                    match state.table_store.get(&tid).and_then(|m| m.get(k)) {
                        Some(TableElem::Int(v)) => out.push(*v),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && !out.is_empty() {
                    if let Some(vals_ab) = IntAbs::from_vec(out) {
                        apply_refined_abs_depth(state, d, vals_ab, depth + 1);
                    }
                }
            }
        }
    }
}

fn refine_reg_cmp(state: &mut RegState, r: u32, op: IrBinOp, c: &IntAbs, truth: bool) {
    let op = if truth {
        op
    } else {
        match op {
            IrBinOp::Eq => IrBinOp::Ne,
            IrBinOp::Ne => IrBinOp::Eq,
            IrBinOp::Lt => IrBinOp::Ge,
            IrBinOp::Le => IrBinOp::Gt,
            IrBinOp::Gt => IrBinOp::Le,
            IrBinOp::Ge => IrBinOp::Lt,
            _ => return,
        }
    };
    let cur = state.reg_abs(r);
    match op {
        IrBinOp::Eq => {
            let new = match cur {
                Some(IntAbs::Set(v)) => {
                    let vals: Vec<i64> = v
                        .into_iter()
                        .filter(|x| {
                            (c.lo()..=c.hi()).contains(x)
                        })
                        .collect();
                    if vals.is_empty() {
                        return;
                    }
                    IntAbs::Set(vals)
                }
                Some(IntAbs::Range(lo, hi)) => {
                    let l = lo.max(c.lo());
                    let h = hi.min(c.hi());
                    if l > h {
                        return;
                    }
                    match IntAbs::from_bounds(l, h) {
                        Some(ab) => ab,
                        None => return,
                    }
                }
                None => c.clone(),
            };
            apply_refined_abs(state, r, new);
        }
        IrBinOp::Ne => {
            let Some(cv) = c.singleton() else { return };
            match cur {
                Some(IntAbs::Set(vals)) => {
                    let nv: Vec<i64> = vals.into_iter().filter(|x| *x != cv).collect();
                    if nv.is_empty() {
                        return;
                    }
                    if let Some(ab) = IntAbs::from_vec(nv) {
                        apply_refined_abs(state, r, ab);
                    }
                }
                Some(IntAbs::Range(lo, hi)) => {
                    if hi <= lo {
                        return;
                    }
                    if lo == cv {
                        if let Some(ab) = IntAbs::from_bounds(lo.saturating_add(1), hi) {
                            apply_refined_abs(state, r, ab);
                        }
                    } else if hi == cv {
                        if let Some(ab) = IntAbs::from_bounds(lo, hi.saturating_sub(1)) {
                            apply_refined_abs(state, r, ab);
                        }
                    }
                }
                None => {}
            }
        }
        IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
            let (new_lo, new_hi) = match op {
                IrBinOp::Lt => (i64::MIN, c.hi().saturating_sub(1)),
                IrBinOp::Le => (i64::MIN, c.hi()),
                IrBinOp::Gt => (c.lo().saturating_add(1), i64::MAX),
                IrBinOp::Ge => (c.lo(), i64::MAX),
                _ => unreachable!(),
            };
            match cur {
                Some(IntAbs::Set(vals)) => {
                    let nv: Vec<i64> = vals
                        .into_iter()
                        .filter(|x| *x >= new_lo && *x <= new_hi)
                        .collect();
                    if nv.is_empty() {
                        return;
                    }
                    if let Some(ab) = IntAbs::from_vec(nv) {
                        apply_refined_abs(state, r, ab);
                    }
                }
                Some(IntAbs::Range(lo, hi)) => {
                    let l = lo.max(new_lo);
                    let h = hi.min(new_hi);
                    if l > h {
                        return;
                    }
                    if let Some(ab) = IntAbs::from_bounds(l, h) {
                        apply_refined_abs(state, r, ab);
                    }
                }
                None => {
                    if new_lo <= new_hi && (new_lo > i64::MIN || new_hi < i64::MAX) {
                        if let Some(ab) = IntAbs::from_bounds(new_lo, new_hi) {
                            apply_refined_abs(state, r, ab);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn refine_reg_fabs_cmp(
    state: &mut RegState,
    r: u32,
    op: IrBinOp,
    c: (f64, f64),
    truth: bool,
) {
    if !(c.0.is_finite() && c.1.is_finite()) {
        return;
    }
    let op = if truth {
        op
    } else {
        match op {
            IrBinOp::Eq => IrBinOp::Ne,
            IrBinOp::Ne => IrBinOp::Eq,
            IrBinOp::Lt => IrBinOp::Ge,
            IrBinOp::Le => IrBinOp::Gt,
            IrBinOp::Gt => IrBinOp::Le,
            IrBinOp::Ge => IrBinOp::Lt,
            _ => return,
        }
    };
    let (mut lo, mut hi) = state
        .fabs
        .get(&r)
        .copied()
        .or_else(|| state.floats.get(&r).map(|&f| (f, f)))
        .or_else(|| state.reg_abs(r).map(|a| (a.lo() as f64, a.hi() as f64)))
        .unwrap_or((-1.0e300, 1.0e300));
    match op {
        IrBinOp::Lt | IrBinOp::Le => {
            hi = hi.min(c.1);
        }
        IrBinOp::Gt | IrBinOp::Ge => {
            lo = lo.max(c.0);
        }
        IrBinOp::Eq => {
            lo = lo.max(c.0);
            hi = hi.min(c.1);
        }
        _ => return,
    }
    if lo <= hi && (lo > -1.0e299 || hi < 1.0e299) {
        state.fabs.insert(r, (lo, hi));
        state.truthy.insert(r, true);
        state.non_nan.insert(r);
    }
}

fn eval_const_cond(
    cond: &IrCond,
    state: &RegState,
    keys: &[Option<u32>; 3],
) -> Option<bool> {
    match cond {
        IrCond::Truthy(v) => eval_val_truthy(v, state, keys),
        IrCond::Falsy(v) => eval_val_truthy(v, state, keys).map(|b| !b),
        IrCond::Cmp { op, lhs, rhs } => {
            if let (IrVal::Reg(a), IrVal::Reg(b)) = (lhs, rhs) {
                if let Some(res) = state.eval_reg_rel(*op, *a, *b) {
                    return Some(res);
                }
            }
            if let (Some(a), Some(b)) = (
                resolve_i64(lhs, &state.consts, keys),
                resolve_i64(rhs, &state.consts, keys),
            ) {
                return Some(match op {
                    IrBinOp::Eq => a == b,
                    IrBinOp::Ne => a != b,
                    IrBinOp::Lt => a < b,
                    IrBinOp::Le => a <= b,
                    IrBinOp::Gt => a > b,
                    IrBinOp::Ge => a >= b,
                    _ => return None,
                });
            }
            if let (Some(la), Some(rb)) =
                (resolve_abs(lhs, state, keys), resolve_abs(rhs, state, keys))
            {
                if let Some(res) = eval_abs_cmp(*op, &la, &rb) {
                    return Some(res);
                }
            }
            if let (Some(la), Some(rb)) = (
                resolve_f64_range(lhs, state, keys),
                resolve_f64_range(rhs, state, keys),
            ) {
                if let Some(res) = eval_fabs_cmp(*op, la, rb) {
                    return Some(res);
                }
            }
            if matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
                if let (Some(sa), Some(sb)) =
                    (resolve_bytes(lhs, state), resolve_bytes(rhs, state))
                {
                    let eq = sa == sb;
                    return Some(if *op == IrBinOp::Eq { eq } else { !eq });
                }
                if let (IrVal::Reg(a), IrVal::Reg(b)) = (lhs, rhs) {
                    if a == b
                        && (state.consts.contains_key(a)
                            || state.strs.contains_key(a)
                            || state.table_id.contains_key(a)
                            || state.proto_ref.contains_key(a)
                            || state.known_fn.contains_key(a)
                            || state.obj_id.contains_key(a)
                            || state.non_nan.contains(a))
                    {
                        return Some(*op == IrBinOp::Eq);
                    }
                }
                if vals_provably_unequal_by_type(lhs, rhs, state) {
                    return Some(*op == IrBinOp::Ne);
                }
            }
            None
        }
    }
}

fn collect_cond_dep_regs(cond: &IrCond, ops: &[IrOp], state: &RegState) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let push_reg = |out: &mut Vec<u32>, r: u32| {
        if r < 100_000 && !out.contains(&r) {
            out.push(r);
        }
    };
    let add_val = |out: &mut Vec<u32>, v: &IrVal| {
        if let IrVal::Reg(r) = v {
            push_reg(out, *r);
            if let Some(&(src, _, _)) = state.cmp_const.get(r) {
                push_reg(out, src);
            }
            if let Some(&(a, _, b)) = state.cmp_reg.get(r) {
                push_reg(out, a);
                push_reg(out, b);
            }
            if let Some(&neg) = state.negated.get(r) {
                push_reg(out, neg);
                if let Some(&(src, _, _)) = state.cmp_const.get(&neg) {
                    push_reg(out, src);
                }
                if let Some(&(a, _, b)) = state.cmp_reg.get(&neg) {
                    push_reg(out, a);
                    push_reg(out, b);
                }
            }
        }
    };
    match cond {
        IrCond::Truthy(v) | IrCond::Falsy(v) => add_val(&mut out, v),
        IrCond::Cmp { lhs, rhs, .. } => {
            add_val(&mut out, lhs);
            add_val(&mut out, rhs);
        }
    }
    // Also pull source registers of ops in the same site that produced any cond register.
    for op in ops.iter().rev() {
        match op {
            IrOp::Move { dst, src } if out.contains(dst) => {
                if let IrVal::Reg(r) = src {
                    push_reg(&mut out, *r);
                }
            }
            IrOp::UnOp { dst, val, .. } if out.contains(dst) => {
                if let IrVal::Reg(r) = val {
                    push_reg(&mut out, *r);
                }
            }
            IrOp::BinOp { dst, lhs, rhs, .. } if out.contains(dst) => {
                if let IrVal::Reg(r) = lhs {
                    push_reg(&mut out, *r);
                }
                if let IrVal::Reg(r) = rhs {
                    push_reg(&mut out, *r);
                }
            }
            _ => {}
        }
    }
    out
}

fn collect_reachable_sites(
    decoded: &FxHashMap<(u32, usize), DecodedSite>,
    start: (u32, usize),
    max_nodes: usize,
) -> FxHashSet<(u32, usize)> {
    let mut visited: FxHashSet<(u32, usize)> = FxHashSet::default();
    let mut q: VecDeque<(u32, usize)> = VecDeque::new();
    visited.insert(start);
    q.push_back(start);
    while let Some(cur) = q.pop_front() {
        if visited.len() >= max_nodes {
            break;
        }
        let Some(site) = decoded.get(&cur) else {
            continue;
        };
        let mut push = |t: (u32, usize)| {
            if visited.len() < max_nodes && visited.insert(t) {
                q.push_back(t);
            }
        };
        match &site.term {
            RawEdgeTerm::Fallthrough(d, p) | RawEdgeTerm::Jump(d, p) => push((*d, *p)),
            RawEdgeTerm::CondJump {
                then_target,
                else_target,
                ..
            } => {
                push(*then_target);
                push(*else_target);
            }
            RawEdgeTerm::ForNumStep {
                body_target,
                exit_target,
                ..
            }
            | RawEdgeTerm::ForGenStep {
                body_target,
                exit_target,
                ..
            } => {
                push(*body_target);
                push(*exit_target);
            }
            RawEdgeTerm::IndirectJump { targets, .. } => {
                for &(_, d, p) in targets {
                    push((d, p));
                }
            }
            _ => {}
        }
    }
    visited
}

fn reaches_unresolved_ij(
    decoded: &FxHashMap<(u32, usize), DecodedSite>,
    start: (u32, usize),
    unresolved: &FxHashSet<(u32, usize)>,
    max_nodes: usize,
) -> bool {
    if unresolved.contains(&start) {
        return true;
    }
    let mut visited: FxHashSet<(u32, usize)> = FxHashSet::default();
    let mut stack: Vec<(u32, usize)> = Vec::with_capacity(16);
    visited.insert(start);
    stack.push(start);
    while let Some(node) = stack.pop() {
        let Some(site) = decoded.get(&node) else {
            continue;
        };
        let push = |nxt: (u32, usize),
                        vis: &mut FxHashSet<(u32, usize)>,
                        st: &mut Vec<(u32, usize)>|
         -> bool {
            if unresolved.contains(&nxt) {
                return true;
            }
            if vis.len() < max_nodes && vis.insert(nxt) {
                st.push(nxt);
            }
            false
        };
        match &site.term {
            RawEdgeTerm::Fallthrough(d, p) | RawEdgeTerm::Jump(d, p) => {
                if push((*d, *p), &mut visited, &mut stack) {
                    return true;
                }
            }
            RawEdgeTerm::CondJump {
                then_target,
                else_target,
                ..
            } => {
                if push(*then_target, &mut visited, &mut stack)
                    || push(*else_target, &mut visited, &mut stack)
                {
                    return true;
                }
            }
            RawEdgeTerm::ForNumStep {
                body_target,
                exit_target,
                ..
            }
            | RawEdgeTerm::ForGenStep {
                body_target,
                exit_target,
                ..
            } => {
                if push(*body_target, &mut visited, &mut stack)
                    || push(*exit_target, &mut visited, &mut stack)
                {
                    return true;
                }
            }
            RawEdgeTerm::IndirectJump { targets, .. } => {
                if targets.is_empty() {
                    return true;
                }
                for &(_, d, p) in targets {
                    if push((d, p), &mut visited, &mut stack) {
                        return true;
                    }
                }
            }
            _ => {}
        }
    }
    false
}

fn peek_reaches_jump_reg(
    disp: &crate::vm::lifter::LiftedDispatcher,
    cols: &[Vec<i64>; 4],
    start_pc: usize,
    target_reg: u32,
    max_hops: usize,
) -> bool {
    let op_col = disp.op_col as usize;
    let mut pc = start_pc;
    for _ in 0..max_hops {
        if pc == 0 || pc >= cols[op_col].len() {
            return false;
        }
        let op = cols[op_col][pc] as u32;
        match disp.get_handler(op) {
            Some(VmHandlerSemantics::Nop) => {
                pc += 1;
            }
            Some(VmHandlerSemantics::Generic {
                ops,
                term: TmplTerm::Jump(tgt_tv),
                ..
            }) if ops.is_empty() => {
                let Some(t) = eval_simple_tmpl_i64(tgt_tv, cols, pc) else {
                    return false;
                };
                pc = (t + 1).max(0) as usize;
            }
            Some(VmHandlerSemantics::Generic {
                ops,
                term: TmplTerm::JumpReg(r_tv),
                ..
            }) if ops.is_empty() => {
                let Some(r) = eval_simple_tmpl_i64(r_tv, cols, pc) else {
                    return false;
                };
                return r >= 0 && (r as u32) == target_reg;
            }
            _ => return false,
        }
    }
    false
}

fn eval_simple_tmpl_i64(tv: &TmplVal, cols: &[Vec<i64>; 4], pc: usize) -> Option<i64> {
    match tv {
        TmplVal::IntCol(c, off) => {
            let idx = (pc as i64 + *off as i64).max(0) as usize;
            cols[*c as usize].get(idx).copied()
        }
        TmplVal::Lit(c) => c.as_i64(),
        TmplVal::Add(a, b) => Some(eval_simple_tmpl_i64(a, cols, pc)? + eval_simple_tmpl_i64(b, cols, pc)?),
        TmplVal::Sub(a, b) => Some(eval_simple_tmpl_i64(a, cols, pc)? - eval_simple_tmpl_i64(b, cols, pc)?),
        _ => None,
    }
}

fn sync_int_cols_to_tables(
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

fn retarget_pred_edge(
    decoded: &mut FxHashMap<(u32, usize), DecodedSite>,
    pred: PredEdge,
    new_target: (u32, usize),
) {
    match pred {
        PredEdge::Fallthrough(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                site.term = RawEdgeTerm::Jump(new_target.0, new_target.1);
            }
        }
        PredEdge::Jump(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                site.term = RawEdgeTerm::Jump(new_target.0, new_target.1);
            }
        }
        PredEdge::CondThen(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                if let RawEdgeTerm::CondJump { then_target, .. } = &mut site.term {
                    *then_target = new_target;
                }
            }
        }
        PredEdge::CondElse(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                if let RawEdgeTerm::CondJump { else_target, .. } = &mut site.term {
                    *else_target = new_target;
                }
            }
        }
        PredEdge::ForBody(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                match &mut site.term {
                    RawEdgeTerm::ForNumStep { body_target, .. }
                    | RawEdgeTerm::ForGenStep { body_target, .. } => {
                        *body_target = new_target;
                    }
                    _ => {}
                }
            }
        }
        PredEdge::ForExit(pd, pp) => {
            if let Some(site) = decoded.get_mut(&(pd, pp)) {
                match &mut site.term {
                    RawEdgeTerm::ForNumStep { exit_target, .. }
                    | RawEdgeTerm::ForGenStep { exit_target, .. } => {
                        *exit_target = new_target;
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Doc-hidden test helper exposing the anti-wipe heuristic score for a column slice [start..end).
#[doc(hidden)]
pub fn test_score_decrypted_slice(
    cols: &[Vec<i64>; 4],
    start: usize,
    end: usize,
    factory: &LiftedVmFactory,
) -> i32 {
    score_decrypted_slice(cols, start, end, factory)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reg_rel_nan_sound_and_post_refine_preservation() {
        let no_keys = [None, None, None];

        // 1) NaN-sound: negating `r1 < r2` WITHOUT `non_nan` must NOT infer `r1 >= r2`.
        let mut st_nan = RegState::default();
        refine_branch_cond(
            &mut st_nan,
            &IrCond::Cmp {
                op: IrBinOp::Lt,
                lhs: IrVal::Reg(1),
                rhs: IrVal::Reg(2),
            },
            false,
        );
        assert_eq!(
            eval_const_cond(
                &IrCond::Cmp {
                    op: IrBinOp::Ge,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Reg(2),
                },
                &st_nan,
                &no_keys,
            ),
            None,
            "negated < without non_nan must stay unknown (NaN-sound)"
        );

        // 2) With both operands proven non_nan, negating `r1 < r2` soundly implies `r1 >= r2`.
        let mut st_non_nan = RegState::default();
        st_non_nan.non_nan.insert(1);
        st_non_nan.non_nan.insert(2);
        refine_branch_cond(
            &mut st_non_nan,
            &IrCond::Cmp {
                op: IrBinOp::Lt,
                lhs: IrVal::Reg(1),
                rhs: IrVal::Reg(2),
            },
            false,
        );
        assert_eq!(
            eval_const_cond(
                &IrCond::Cmp {
                    op: IrBinOp::Ge,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Reg(2),
                },
                &st_non_nan,
                &no_keys,
            ),
            Some(true)
        );
        assert_eq!(
            eval_const_cond(
                &IrCond::Cmp {
                    op: IrBinOp::Lt,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Reg(2),
                },
                &st_non_nan,
                &no_keys,
            ),
            Some(false)
        );

        // 3) Post-refine preservation: when r2 already has an IntAbs range so `refine_reg_cmp`
        // updates r1 via `set_abs` -> `invalidate(1)`, `record_reg_rel` runs AFTER numeric
        // refinement and preserves `(1, Lt, 2)`.
        let mut st_range = RegState::default();
        st_range.set_abs(2, IntAbs::Range(0, 100));
        refine_branch_cond(
            &mut st_range,
            &IrCond::Cmp {
                op: IrBinOp::Lt,
                lhs: IrVal::Reg(1),
                rhs: IrVal::Reg(2),
            },
            true,
        );
        assert_eq!(
            eval_const_cond(
                &IrCond::Cmp {
                    op: IrBinOp::Gt,
                    lhs: IrVal::Reg(2),
                    rhs: IrVal::Reg(1),
                },
                &st_range,
                &no_keys,
            ),
            Some(true),
            "r1 < r2 must survive refine_reg_cmp and prove flipped r2 > r1"
        );
        assert_eq!(
            eval_const_cond(
                &IrCond::Cmp {
                    op: IrBinOp::Ge,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Reg(2),
                },
                &st_range,
                &no_keys,
            ),
            Some(false)
        );
    }

    #[test]
    fn test_count_open_reg_writes_after_and_dead_trap() {
        // bb0: NewClosure(441, [OpenReg(94)]) -> cond -> bb1 (good path) | bb2 (anti-tamper trap)
        // bb1: r94 = 42; CloseUpvals([94]); return
        // bb2: ClearRegs(0..100) -> bb3 (pure arithmetic self-loop: dead trap)
        // bb4 (unreachable): r94 = 871771; return
        let func = IrFunc {
            proto_id: 51,
            name: "main".into(),
            num_params: 0,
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
                    ops: vec![(
                        1,
                        IrOp::NewClosure {
                            dst: 10,
                            proto_id: 441,
                            upvals: vec![UpvalCaptureSpec::OpenReg(94)],
                        },
                    )],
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
                    ops: vec![
                        (2, IrOp::Move { dst: 94, src: IrVal::Const(ConstVal::Num(42.0)) }),
                        (3, IrOp::CloseUpvals { regs: vec![94] }),
                    ],
                    term: Terminator::Return(ReturnVals::Empty),
                },
                BasicBlock {
                    id: 2,
                    start_pc: 4,
                    disp_id: 0,
                    ops: vec![(4, IrOp::ClearRegs { start: 0, end: 100 })],
                    term: Terminator::Jump(3),
                },
                BasicBlock {
                    id: 3,
                    start_pc: 5,
                    disp_id: 0,
                    ops: vec![(
                        5,
                        IrOp::BinOp {
                            dst: 2,
                            op: IrBinOp::Add,
                            lhs: IrVal::Reg(2),
                            rhs: IrVal::Const(ConstVal::Num(1.0)),
                        },
                    )],
                    term: Terminator::Jump(3),
                },
                BasicBlock {
                    id: 4,
                    start_pc: 99,
                    disp_id: 0,
                    ops: vec![(99, IrOp::Move { dst: 94, src: IrVal::Const(ConstVal::Num(871771.0)) })],
                    term: Terminator::Return(ReturnVals::Empty),
                },
            ],
            total_instrs_lifted: 6,
            unlifted_instrs: 0,
        };
        assert!(tail_is_dead_trap(&func, 2, 0), "ClearRegs -> pure arithmetic loop is a dead trap");
        assert!(
            !tail_is_dead_trap(&func, 1, 0),
            "block ending in Return is observable, not a dead trap"
        );
        assert_eq!(
            count_open_reg_writes_after(&func, 441, 94),
            Some(1),
            "must count only the single reachable non-trap post-capture write (ignoring unreachable bb4 and dead-trap ClearRegs)"
        );

        // If bb3 returns instead of trapping, ClearRegs in bb2 is observable -> must return None.
        let mut func_live_clear = func.clone();
        func_live_clear.blocks[3].term = Terminator::Return(ReturnVals::Empty);
        assert!(!tail_is_dead_trap(&func_live_clear, 2, 0));
        assert_eq!(count_open_reg_writes_after(&func_live_clear, 441, 94), None);

        // If the write block can reach itself without CloseUpvals(94) (cyclic), must return None.
        let mut func_cyclic = func.clone();
        func_cyclic.blocks[1].ops.pop(); // remove CloseUpvals([94])
        func_cyclic.blocks[1].term = Terminator::Jump(1);
        assert_eq!(count_open_reg_writes_after(&func_cyclic, 441, 94), None);
    }

    #[test]
    fn test_collect_cond_dep_regs_and_reachable_sites() {
        let mut state = RegState::default();
        state.cmp_const.insert(5, (21, IrBinOp::Lt, ConstVal::Num(11.0)));
        state.negated.insert(6, 5);
        state.cmp_reg.insert(7, (3, IrBinOp::Eq, 4));
        let ops = vec![IrOp::Move {
            dst: 8,
            src: IrVal::Reg(9),
        }];
        let deps1 = collect_cond_dep_regs(&IrCond::Truthy(IrVal::Reg(6)), &ops, &state);
        assert!(deps1.contains(&6) && deps1.contains(&5) && deps1.contains(&21));
        let deps2 = collect_cond_dep_regs(
            &IrCond::Cmp {
                op: IrBinOp::Ne,
                lhs: IrVal::Reg(7),
                rhs: IrVal::Reg(8),
            },
            &ops,
            &state,
        );
        assert!(
            deps2.contains(&7)
                && deps2.contains(&3)
                && deps2.contains(&4)
                && deps2.contains(&8)
                && deps2.contains(&9)
        );

        let mut decoded: FxHashMap<(u32, usize), DecodedSite> = FxHashMap::default();
        decoded.insert(
            (0, 1),
            DecodedSite {
                ops: Vec::new(),
                term: RawEdgeTerm::CondJump {
                    cond: IrCond::Truthy(IrVal::Reg(1)),
                    then_target: (0, 2),
                    else_target: (0, 3),
                },
                is_unlifted: false,
                is_nop: false,
            },
        );
        decoded.insert(
            (0, 2),
            DecodedSite {
                ops: Vec::new(),
                term: RawEdgeTerm::Jump(0, 4),
                is_unlifted: false,
                is_nop: false,
            },
        );
        let reach = collect_reachable_sites(&decoded, (0, 1), 16);
        assert!(reach.contains(&(0, 1)));
        assert!(reach.contains(&(0, 2)));
        assert!(reach.contains(&(0, 3)));
        assert!(reach.contains(&(0, 4)));
    }

    #[test]
    fn test_float_interval_and_ordering_truthy_narrowing() {
        let no_keys = [None, None, None];
        let mut st = RegState::default();
        // Simulate `r1 = math.random()` in [0.0, 1.0].
        st.fabs.insert(1, (0.0, 1.0));
        st.non_nan.insert(1);
        st.truthy.insert(1, true);

        // Comparing `r1 < 0.5` on true branch narrows fabs to [0.0, 0.5] and proves `r1 < 0.75`.
        refine_branch_cond(
            &mut st,
            &IrCond::Cmp {
                op: IrBinOp::Lt,
                lhs: IrVal::Reg(1),
                rhs: IrVal::Const(ConstVal::Num(0.5)),
            },
            true,
        );
        assert_eq!(st.fabs.get(&1), Some(&(0.0, 0.5)));
        assert_eq!(
            eval_const_cond(
                &IrCond::Cmp {
                    op: IrBinOp::Lt,
                    lhs: IrVal::Reg(1),
                    rhs: IrVal::Const(ConstVal::Num(0.75)),
                },
                &st,
                &no_keys,
            ),
            Some(true)
        );
        // Ordering operand `r2 < 10` marks `r2` truthy (cannot be nil/false in Luau `<`).
        refine_branch_cond(
            &mut st,
            &IrCond::Cmp {
                op: IrBinOp::Lt,
                lhs: IrVal::Reg(2),
                rhs: IrVal::Const(ConstVal::Num(10.0)),
            },
            true,
        );
        assert_eq!(st.truthy.get(&2), Some(&true));
    }
}

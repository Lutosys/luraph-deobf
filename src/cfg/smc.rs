use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use crate::deser::{LuaTable, Val};
use crate::vm::{DynColPatch, DynSplitMode, DynValSrc, SeedSource, VarintScheme};

/// Resolve the 32-bit SMC seed from either a raw int column or `col[pc] ^ key_fold(KeyReg[idx])`.
#[inline]
pub fn resolve_seed(
    seed_source: SeedSource,
    cols: &[Vec<i64>; 4],
    pc: usize,
    keys: [Option<u32>; 3],
) -> Result<u32, String> {
    match seed_source {
        SeedSource::Col(c) => cols[c as usize]
            .get(pc)
            .map(|&v| v as u32)
            .ok_or_else(|| format!("SMC seed col {} oob at pc {}", c, pc)),
        SeedSource::ColXorKey { col, key_idx } => {
            let base = *cols[col as usize]
                .get(pc)
                .ok_or_else(|| format!("SMC seed col {} oob at pc {}", col, pc))?
                as u32;
            let k = keys[key_idx as usize]
                .ok_or_else(|| format!("SMC missing KeyReg({}) at pc {}", key_idx, pc))?;
            let key_fold = (k ^ ((k >> 29) & 7)) & 0x1FFF_FFFF;
            Ok(base ^ key_fold)
        }
    }
}

/// Pure-Rust static executor for Luraph's 29-bit Xorshift self-decrypting block handler.
/// Returns the half-open decrypted range `(start_pc, end_pc)`.
pub fn apply_xorshift29(
    cols: &mut [Vec<i64>; 4],
    pc: usize,
    start_col: u8,
    start_add: i64,
    len_col: u8,
    len_off: i32,
    seed_off: i32,
    seed_source: SeedSource,
    col_shifts: &[(u8, u32)],
    nop_col: u8,
    nop_val: i64,
    keys: [Option<u32>; 3],
) -> Result<(usize, usize), String> {
    let start_raw = *cols[start_col as usize]
        .get(pc)
        .ok_or_else(|| format!("xorshift start_col {} oob at pc {}", start_col, pc))?;
    let len_idx = (pc as i64 + len_off as i64).max(0) as usize;
    let len_raw = *cols[len_col as usize]
        .get(len_idx)
        .ok_or_else(|| format!("xorshift len_col {} oob at pc {} off {}", len_col, pc, len_off))?;
    let max_col_len = cols.iter().map(|c| c.len()).max().unwrap_or(0);
    if start_raw < 0 || len_raw < 0 {
        return Err(format!(
            "xorshift invalid range start={} len={} at pc {}",
            start_raw, len_raw, pc
        ));
    }
    let start = (start_raw + start_add).max(0) as usize;
    let len = len_raw as usize;
    if start >= max_col_len || len > max_col_len {
        return Err(format!(
            "xorshift out-of-bounds range start={} len={} (col_len={}) at pc {}",
            start, len, max_col_len, pc
        ));
    }
    let end = start.saturating_add(len).min(max_col_len);

    let seed_idx = (pc as i64 + seed_off as i64).max(0) as usize;
    let mut x = resolve_seed(seed_source, cols, seed_idx, keys)?;

    for dst_pc in start..end {
        x = (x ^ (x << 13)) & 0x1FFF_FFFF;
        x = x ^ (x >> 13);
        x = (x ^ (x << 14)) & 0x1FFF_FFFF;
        for &(col, shift) in col_shifts {
            let cvec = &mut cols[col as usize];
            if dst_pc < cvec.len() {
                let cur = cvec[dst_pc] as u32;
                let dec = cur ^ ((x >> shift) & 127);
                cvec[dst_pc] = dec as i64;
            }
        }
    }

    if let Some(slot) = cols[nop_col as usize].get_mut(pc) {
        *slot = nop_val;
    }

    Ok((start, end))
}

/// Pure-Rust static executor for Luraph's dynamic packed-opcode unpacker (`262143` / `15`).
/// Mutates all 4 columns at `pc` in-place; the caller re-dispatches the same `pc`.
pub fn apply_dynamic_unpack(
    cols: &mut [Vec<i64>; 4],
    pc: usize,
    key_idx: u8,
    packed_col: u8,
    split_mode: DynSplitMode,
    patches: &[DynColPatch],
    keys: [Option<u32>; 3],
) -> Result<(), String> {
    let h = keys[key_idx as usize]
        .ok_or_else(|| format!("dynamic unpack missing KeyReg({}) at pc {}", key_idx, pc))?;
    let y = h ^ ((h >> 14) & 262_143) ^ ((h >> 28) & 15);

    let packed = *cols[packed_col as usize]
        .get(pc)
        .ok_or_else(|| format!("dynamic unpack packed_col {} oob at pc {}", packed_col, pc))?
        as u32;
    let mut orig = [0u32; 4];
    for c in 0..4 {
        if let Some(&v) = cols[c].get(pc) {
            orig[c] = v as u32;
        }
    }
    for p in patches {
        if let DynValSrc::OrigCol(c) = p.src {
            if cols[c as usize].get(pc).is_none() {
                return Err(format!("dynamic unpack src col {} oob at pc {}", c, pc));
            }
        }
        if cols[p.target_col as usize].get(pc).is_none() {
            return Err(format!(
                "dynamic unpack target col {} oob at pc {}",
                p.target_col, pc
            ));
        }
    }
    let r: u32 = match split_mode {
        DynSplitMode::ThreeWay16K2M => {
            if packed < 16384 {
                7
            } else if packed < 2_097_152 {
                14
            } else {
                21
            }
        }
        DynSplitMode::TwoWay2M => {
            if packed < 2_097_152 {
                7
            } else {
                14
            }
        }
    };

    let split_hi = packed >> r;
    let split_lo = packed & ((1u32 << r) - 1);

    for p in patches {
        let src_val = match p.src {
            DynValSrc::OrigCol(c) => orig[c as usize],
            DynValSrc::SplitLo => split_lo,
            DynValSrc::SplitHi => split_hi,
        };
        let new_val = src_val ^ p.const_xor ^ ((y >> p.shift) & 127);
        cols[p.target_col as usize][pc] = new_val as i64;
    }

    Ok(())
}

/// Pure-Rust static executor for Luraph's lazy constant-buffer XOR decryptor (`16843009`).
/// Guarded by `decrypted_consts: HashSet<(chunk_table_id, const_id)>` so no constant slice
/// is ever double-XORed even across multiple prototypes sharing the same chunk.
#[allow(clippy::too_many_arguments)]
pub fn apply_lazy_buf_xor<S: std::hash::BuildHasher>(
    cols: &mut [Vec<i64>; 4],
    pc: usize,
    chunk_tbl: Option<&Rc<RefCell<LuaTable>>>,
    const_id_col: u8,
    key_source: SeedSource,
    packed_shift8: bool,
    off_slot: i64,
    buf_slot: i64,
    magic_xor: u32,
    varint: VarintScheme,
    patches: &[(u8, i64)],
    keys: [Option<u32>; 3],
    decrypted_consts: &mut HashSet<(u64, i64), S>,
) -> Result<i64, String> {
    let raw_seed = resolve_seed(key_source, cols, pc, keys)?;
    let (const_id, seed_key) = if packed_shift8 {
        ((raw_seed >> 8) as i64, raw_seed & 0xFF)
    } else {
        let cid = *cols[const_id_col as usize]
            .get(pc)
            .ok_or_else(|| format!("lazy buf xor const_id_col {} oob at pc {}", const_id_col, pc))?;
        (cid, raw_seed)
    };

    let chunk_rc = chunk_tbl.ok_or_else(|| format!("lazy buf xor missing chunk table at pc {}", pc))?;
    let chunk_id = chunk_rc.borrow().id;

    if !decrypted_consts.contains(&(chunk_id, const_id)) {
        let y = seed_key;
        let (off_tbl_val, buf_val) = {
            let cb = chunk_rc.borrow();
            (cb.raw_get_int(off_slot), cb.raw_get_int(buf_slot))
        };
        let Val::Table(off_tbl) = off_tbl_val else {
            return Err(format!("chunk[{}] is not an offset table", off_slot));
        };
        let Val::Buf(_, buf_rc) = buf_val else {
            return Err(format!("chunk[{}] is not a buffer", buf_slot));
        };

        let enc_off = off_tbl
            .borrow()
            .raw_get_int(const_id)
            .as_i64()
            .ok_or_else(|| format!("chunk off_tbl[{}] is not an integer", const_id))?;
        let dec_off = ((enc_off as u32) ^ magic_xor) as usize;
        let buf_len = buf_rc.borrow().len();
        if dec_off >= buf_len && enc_off >= 0 && (enc_off as usize) < buf_len {
            // Already decrypted (offset is already inside buffer and XORing with magic_xor puts it OOB)
            decrypted_consts.insert((chunk_id, const_id));
        } else {
            {
                let mut buf = buf_rc.borrow_mut();
                let (len, data_start) = varint.decode(&buf, dec_off + 1).ok_or_else(|| {
                    format!("lazy buf xor varint decode oob at off {}", dec_off + 1)
                })?;
                let data_end = data_start.saturating_add(len);
                if data_end > buf.len() {
                    return Err(format!(
                        "lazy buf xor slice {}..{} exceeds buffer len {}",
                        data_start,
                        data_end,
                        buf.len()
                    ));
                }
                let end_u32 = data_end - (len % 4);
                let e32 = y.wrapping_mul(16_843_009);
                let y8 = (y & 0xFF) as u8;
                let mut pos = data_start;
                while pos < end_u32 {
                    let w =
                        u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                    let dec = (w ^ e32).to_le_bytes();
                    buf[pos..pos + 4].copy_from_slice(&dec);
                    pos += 4;
                }
                for b in &mut buf[end_u32..data_end] {
                    *b ^= y8;
                }
                static DBG_LAZY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *DBG_LAZY.get_or_init(|| std::env::var("LURAPH_DBG_LAZY").is_ok()) {
                    let probe: Vec<u32> = buf[data_start..data_end.min(data_start + 24)]
                        .chunks(4)
                        .map(|c| {
                            let mut a = [0u8; 4];
                            a[..c.len()].copy_from_slice(c);
                            u32::from_le_bytes(a)
                        })
                        .collect();
                    eprintln!(
                        "[DBG LAZY] pc={} cid={} seed={} dec_off={} data_start={} len={} first={:08x?}",
                        pc, const_id, y, dec_off, data_start, len, probe
                    );
                }
            }
            // Only update `off_tbl[const_id]` AFTER varint/bounds validation and XOR decryption succeed.
            off_tbl
                .borrow_mut()
                .raw_set_int(const_id, Val::Num(dec_off as f64));
            decrypted_consts.insert((chunk_id, const_id));
        }
    }

    // Always apply the self-patch to all 4 columns at `pc` (turning it into NOP)
    for &(col, val) in patches {
        if let Some(slot) = cols[col as usize].get_mut(pc) {
            *slot = val;
        }
    }

    Ok(const_id)
}

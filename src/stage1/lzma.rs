/// Pure-Rust static mirror of Luraph v15.2's inline raw LZMA1 range decoder
/// (`lc=3, lp=0, pb=0`, `range_init = 0xFFFFFFFF`, `kTopMask = 0x00FFFFFF`).

const LIT_STATE: [usize; 12] = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 4, 5];

struct LenCoder {
    choice: u32,
    choice2: u32,
    low: [u32; 8],
    mid: [u32; 8],
    high: [u32; 256],
}

impl LenCoder {
    fn new() -> Self {
        Self {
            choice: 1024,
            choice2: 1024,
            low: [1024; 8],
            mid: [1024; 8],
            high: [1024; 256],
        }
    }
}

struct RangeDecoder<'a> {
    input: &'a [u8],
    pos: usize,
    range: u64,
    code: u64,
}

impl<'a> RangeDecoder<'a> {
    fn new(input: &'a [u8]) -> Result<Self, String> {
        if input.len() < 5 {
            return Err(format!("LZMA input too short ({} bytes)", input.len()));
        }
        let mut code: u64 = 0;
        for &b in &input[..5] {
            code = (code << 8) + (b as u64);
        }
        Ok(Self {
            input,
            pos: 5,
            range: 0xFFFF_FFFF,
            code,
        })
    }

    #[inline]
    fn normalize(&mut self) {
        if self.range <= 0x00FF_FFFF {
            self.range <<= 8;
            let b = self.input.get(self.pos).copied().unwrap_or(0) as u64;
            self.pos += 1;
            self.code = (self.code << 8) + b;
        }
    }

    #[inline]
    fn decode_bit(&mut self, prob: &mut u32) -> u32 {
        let p = *prob as u64;
        let bound = (self.range >> 11) * p;
        let bit = if self.code < bound {
            self.range = bound;
            *prob = (p + ((2048 - p) >> 5)) as u32;
            0
        } else {
            self.range -= bound;
            self.code -= bound;
            *prob = (p - (p >> 5)) as u32;
            1
        };
        self.normalize();
        bit
    }

    #[inline]
    fn decode_direct_bits(&mut self, num_bits: u32) -> u32 {
        let mut res: u32 = 0;
        for _ in 0..num_bits {
            self.range >>= 1;
            res <<= 1;
            if self.code >= self.range {
                self.code -= self.range;
                res += 1;
            }
            self.normalize();
        }
        res
    }

    #[inline]
    fn decode_bit_tree(&mut self, probs: &mut [u32], num_bits: u32) -> u32 {
        let mut m: usize = 1;
        for _ in 0..num_bits {
            m = (m << 1) + (self.decode_bit(&mut probs[m]) as usize);
        }
        (m - (1usize << num_bits)) as u32
    }

    #[inline]
    fn decode_reverse_bit_tree(&mut self, probs: &mut [u32], base: usize, num_bits: u32) -> u32 {
        let mut m: usize = 1;
        let mut sym: u32 = 0;
        for i in 0..num_bits {
            let bit = self.decode_bit(&mut probs[base + m]);
            m = (m << 1) + (bit as usize);
            sym += bit << i;
        }
        sym
    }

    #[inline]
    fn decode_len(&mut self, lc: &mut LenCoder) -> usize {
        if self.decode_bit(&mut lc.choice) == 0 {
            self.decode_bit_tree(&mut lc.low, 3) as usize
        } else if self.decode_bit(&mut lc.choice2) == 0 {
            8 + self.decode_bit_tree(&mut lc.mid, 3) as usize
        } else {
            16 + self.decode_bit_tree(&mut lc.high, 8) as usize
        }
    }

    #[inline]
    fn decode_literal_matched(&mut self, probs: &mut [u32], match_byte: u8) -> u8 {
        let mut sym: usize = 1;
        for i in (0..8).rev() {
            let match_bit = ((match_byte >> i) & 1) as usize;
            let bit = self.decode_bit(&mut probs[sym + match_bit * 256 + 256]) as usize;
            sym = (sym << 1) + bit;
            if match_bit != bit {
                while sym < 256 {
                    sym = (sym << 1) + (self.decode_bit(&mut probs[sym]) as usize);
                }
                break;
            }
        }
        (sym & 0xFF) as u8
    }
}

pub fn lzma_decompress(input: &[u8], out_len: usize) -> Result<Vec<u8>, String> {
    let mut rd = RangeDecoder::new(input)?;
    let mut out = vec![0u8; out_len];

    let mut lit_probs = vec![[1024u32; 768]; 8];
    let mut is_match = [1024u32; 12];
    let mut is_rep = [1024u32; 12];
    let mut is_rep_g0 = [1024u32; 12];
    let mut is_rep_g1 = [1024u32; 12];
    let mut is_rep_g2 = [1024u32; 12];
    let mut is_rep0_long = [1024u32; 12];

    let mut pos_slot = [[1024u32; 64]; 4];
    let mut spec_pos = [1024u32; 115];
    let mut align = [1024u32; 16];

    let mut len_coder = LenCoder::new();
    let mut rep_len_coder = LenCoder::new();

    let mut rep0: usize = 0;
    let mut rep1: usize = 0;
    let mut rep2: usize = 0;
    let mut rep3: usize = 0;
    let mut state: usize = 0;
    let mut out_pos: usize = 0;

    while out_pos < out_len {
        if rd.decode_bit(&mut is_match[state]) == 0 {
            let prev = if out_pos == 0 { 0 } else { out[out_pos - 1] };
            let sub = &mut lit_probs[(prev >> 5) as usize];
            let byte = if state < 7 {
                rd.decode_bit_tree(sub, 8) as u8
            } else {
                let mb = out_pos
                    .checked_sub(rep0 + 1)
                    .map(|idx| out[idx])
                    .unwrap_or(0);
                rd.decode_literal_matched(sub, mb)
            };
            out[out_pos] = byte;
            out_pos += 1;
            state = LIT_STATE[state];
        } else {
            let len = if rd.decode_bit(&mut is_rep[state]) != 0 {
                let mut rep_len = None;
                if rd.decode_bit(&mut is_rep_g0[state]) == 0 {
                    if rd.decode_bit(&mut is_rep0_long[state]) == 0 {
                        rep_len = Some(1usize);
                        state = if state < 7 { 9 } else { 11 };
                    }
                } else {
                    let dist = if rd.decode_bit(&mut is_rep_g1[state]) == 0 {
                        rep1
                    } else {
                        let d = if rd.decode_bit(&mut is_rep_g2[state]) == 0 {
                            rep2
                        } else {
                            let d = rep3;
                            rep3 = rep2;
                            d
                        };
                        rep2 = rep1;
                        d
                    };
                    rep1 = rep0;
                    rep0 = dist;
                }
                match rep_len {
                    Some(l) => l,
                    None => {
                        state = if state < 7 { 8 } else { 11 };
                        2 + rd.decode_len(&mut rep_len_coder)
                    }
                }
            } else {
                let l = 2 + rd.decode_len(&mut len_coder);
                let slot_idx = (l - 2).min(3);
                let slot = rd.decode_bit_tree(&mut pos_slot[slot_idx], 6);
                let dist = if slot >= 4 {
                    let direct = (slot >> 1) - 1;
                    let base = (2 + (slot & 1)) << direct;
                    if slot < 14 {
                        base + rd.decode_reverse_bit_tree(&mut spec_pos, (base - slot) as usize, direct)
                    } else {
                        base + (rd.decode_direct_bits(direct - 4) << 4)
                            + rd.decode_reverse_bit_tree(&mut align, 0, 4)
                    }
                } else {
                    slot
                };
                state = if state < 7 { 7 } else { 10 };
                if (dist as usize) >= out_pos {
                    break;
                }
                rep3 = rep2;
                rep2 = rep1;
                rep1 = rep0;
                rep0 = dist as usize;
                l
            };

            if out_pos < rep0 + 1 {
                return Err(format!(
                    "LZMA invalid distance {} at out_pos {}",
                    rep0, out_pos
                ));
            }
            if out_pos + len > out_len {
                return Err(format!(
                    "LZMA output overflow: {} + {} > {}",
                    out_pos, len, out_len
                ));
            }
            for _ in 0..len {
                let b = out[out_pos - rep0 - 1];
                out[out_pos] = b;
                out_pos += 1;
            }
        }
    }

    if out_pos != out_len {
        return Err(format!(
            "LZMA decoded {} bytes, expected {}",
            out_pos, out_len
        ));
    }
    Ok(out)
}

//! PlayStation Macroblock Decoder (MDEC): RLE decoding, dequantization,
//! 2D IDCT using the uploaded scale table, and YCbCr to 4/8/15/24-bit output.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Macroblock
//! Decoder (MDEC).
#![forbid(unsafe_code)]

use std::collections::VecDeque;

/// Standard JPEG zigzag scan index table (`zigzag[pos] = natural_idx`, inverted as `ZAGZIG`).
const ZIGZAG: [usize; 64] = [
    0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43, 9, 11,
    18, 24, 31, 40, 44, 53, 10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60, 21, 34,
    37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63,
];

/// Reverse zigzag table: `ZAGZIG[k]` maps RLE index `k` to natural 8x8 block position.
const fn build_zagzig() -> [usize; 64] {
    let mut out = [0usize; 64];
    let mut i = 0;
    while i < 64 {
        out[ZIGZAG[i]] = i;
        i += 1;
    }
    out
}

const ZAGZIG: [usize; 64] = build_zagzig();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveCmd {
    Idle,
    DecodeMacroblock,
    SetQuantTable { with_color: bool },
    SetScaleTable,
}

/// Optional color-conversion hook invoked for each 8x8 luma sub-block of a 16x16 colored
/// MDEC macroblock (`(xx, yy)` in `{(0, 0), (8, 0), (0, 8), (8, 8)}`).
///
/// Arguments: `(cr_blk, cb_blk, y_blk, xx, yy, output_signed, rgb_buf)`.
///
/// When `None`, [`Mdec`] runs its exact hardware 2x2 nearest chroma replication path.
pub type YuvToRgbHook = fn(
    cr_blk: &[i32; 64],
    cb_blk: &[i32; 64],
    y_blk: &[i32; 64],
    xx: usize,
    yy: usize,
    output_signed: bool,
    rgb_buf: &mut [[u8; 3]; 256],
);

/// PlayStation MDEC state (`0x1F80_1820` command/data, `0x1F80_1824` control/status).
#[derive(Clone, Debug)]
pub struct Mdec {
    cmd: ActiveCmd,
    remaining_words: u16,
    output_depth: u8,
    output_signed: bool,
    output_bit15: bool,
    current_block: u8,
    enable_dma_in: bool,
    enable_dma_out: bool,

    iq_y: [u8; 64],
    iq_uv: [u8; 64],
    scale_table: [i16; 64],

    // Parameter collection state for MDEC(2) / MDEC(3).
    table_words_received: usize,

    // Streaming RLE state for MDEC(1).
    in_halfwords: VecDeque<u16>,
    rle_block: [i32; 64],
    rle_k: usize,
    rle_q_scale: i32,
    rle_in_block: bool,
    cr_blk: [i32; 64],
    cb_blk: [i32; 64],
    rgb_buf: [[u8; 3]; 256],
    color_stage: u8, // 0=Cr, 1=Cb, 2=Y1, 3=Y2, 4=Y3, 5=Y4

    // Decoded 32-bit output words ready for CPU/DMA1 reads.
    out_fifo: VecDeque<u32>,

    // Derived caches (not serialized; rebuilt on load from `scale_table` and `rle_block`).
    scale_shifted: [[i32; 8]; 8],
    scale_symmetric: bool,
    scale_row0_uniform: bool,
    rle_nz_mask: u64,

    // Optional frontend YCbCr-to-RGB hook (not serialized; preserved across `reset()`).
    yuv_hook: Option<YuvToRgbHook>,
}

impl forge_state::Stateful for ActiveCmd {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let mut tag = match self {
            Self::Idle => 0u8,
            Self::DecodeMacroblock => 1,
            Self::SetQuantTable { with_color: false } => 2,
            Self::SetQuantTable { with_color: true } => 3,
            Self::SetScaleTable => 4,
        };
        io.io(&mut tag);
        if io.loading() {
            *self = match tag {
                0 => Self::Idle,
                1 => Self::DecodeMacroblock,
                2 => Self::SetQuantTable { with_color: false },
                3 => Self::SetQuantTable { with_color: true },
                4 => Self::SetScaleTable,
                _ => {
                    io.fail("invalid MDEC active command");
                    return;
                }
            };
        }
    }
}

impl forge_state::Stateful for Mdec {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        io.io(&mut self.cmd);
        io.io(&mut self.remaining_words);
        io.io(&mut self.output_depth);
        io.io(&mut self.output_signed);
        io.io(&mut self.output_bit15);
        io.io(&mut self.current_block);
        io.io(&mut self.enable_dma_in);
        io.io(&mut self.enable_dma_out);
        io.io(&mut self.iq_y);
        io.io(&mut self.iq_uv);
        io.io(&mut self.scale_table);
        io.io(&mut self.table_words_received);
        io.io(&mut self.in_halfwords);
        io.io(&mut self.rle_block);
        io.io(&mut self.rle_k);
        io.io(&mut self.rle_q_scale);
        io.io(&mut self.rle_in_block);
        io.io(&mut self.cr_blk);
        io.io(&mut self.cb_blk);
        io.io(&mut self.rgb_buf);
        io.io(&mut self.color_stage);
        io.io(&mut self.out_fifo);
        if io.loading() {
            self.rebuild_caches();
        }
    }
}

impl Default for Mdec {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn sign_extend_10(v: u16) -> i32 {
    (((v & 0x3FF) as i16) << 6 >> 6) as i32
}

#[inline(always)]
fn clamp_9bit_to_i8(val: i32) -> i32 {
    // Hardware clips IDCT output to 9-bit signed before saturating to [-128, 127].
    let s9 = (val << 23) >> 23;
    s9.clamp(-128, 127)
}

impl Mdec {
    /// Create a freshly reset MDEC unit.
    pub fn new() -> Self {
        Self {
            cmd: ActiveCmd::Idle,
            remaining_words: 0,
            output_depth: 0,
            output_signed: false,
            output_bit15: false,
            current_block: 4,
            enable_dma_in: false,
            enable_dma_out: false,
            iq_y: [0; 64],
            iq_uv: [0; 64],
            scale_table: [0; 64],
            table_words_received: 0,
            in_halfwords: VecDeque::new(),
            rle_block: [0; 64],
            rle_k: 0,
            rle_q_scale: 0,
            rle_in_block: false,
            cr_blk: [0; 64],
            cb_blk: [0; 64],
            rgb_buf: [[0; 3]; 256],
            color_stage: 0,
            out_fifo: VecDeque::with_capacity(1024),
            scale_shifted: [[0; 8]; 8],
            scale_symmetric: false,
            scale_row0_uniform: false,
            rle_nz_mask: 0,
            yuv_hook: None,
        }
    }

    /// Attach or detach an optional YCbCr-to-RGB conversion hook for colored macroblocks.
    ///
    /// When `None` (the default), [`Mdec`] executes its exact hardware 2x2 nearest chroma
    /// replication path with zero overhead. The hook is preserved across [`Mdec::reset`]
    /// and is not serialized in savestates.
    pub fn set_yuv_hook(&mut self, hook: Option<YuvToRgbHook>) {
        self.yuv_hook = hook;
    }

    /// Returns `true` when a custom YCbCr-to-RGB conversion hook is attached.
    #[must_use]
    #[inline]
    pub fn has_yuv_hook(&self) -> bool {
        self.yuv_hook.is_some()
    }

    fn update_scale_flags(&mut self) {
        let mut sym = true;
        for (z, row) in self.scale_shifted.iter().enumerate() {
            let odd = (z & 1) != 0;
            for x in 0..4 {
                let expected = if odd { -row[x] } else { row[x] };
                if row[7 - x] != expected {
                    sym = false;
                    break;
                }
            }
            if !sym {
                break;
            }
        }
        self.scale_symmetric = sym;
        let s0 = self.scale_shifted[0][0];
        self.scale_row0_uniform = self.scale_shifted[0].iter().all(|&v| v == s0);
    }

    fn rebuild_caches(&mut self) {
        for z in 0..8 {
            for x in 0..8 {
                self.scale_shifted[z][x] = i32::from(self.scale_table[z * 8 + x] >> 3);
            }
        }
        self.update_scale_flags();
        let mut mask = 0u64;
        for (i, &v) in self.rle_block.iter().enumerate() {
            if v != 0 {
                mask |= 1u64 << i;
            }
        }
        self.rle_nz_mask = mask;
    }

    /// Soft/hard reset MDEC state and FIFOs (`MDEC1` bit 31).
    pub fn reset(&mut self) {
        self.cmd = ActiveCmd::Idle;
        self.remaining_words = 0;
        self.output_depth = 0;
        self.output_signed = false;
        self.output_bit15 = false;
        self.current_block = 4;
        self.enable_dma_in = false;
        self.enable_dma_out = false;
        self.table_words_received = 0;
        self.in_halfwords.clear();
        self.rle_in_block = false;
        self.color_stage = 0;
        self.out_fifo.clear();
    }

    /// Returns `true` when MDEC has decoded output words ready for DMA1.
    #[inline]
    pub fn has_output(&self) -> bool {
        !self.out_fifo.is_empty()
    }

    /// Write a 32-bit word to `MDEC0` (`0x1F80_1820`).
    pub fn write_command(&mut self, word: u32) {
        match self.cmd {
            ActiveCmd::DecodeMacroblock => {
                if !self.in_halfwords.is_empty() {
                    self.drain_in_halfwords();
                }
                self.process_halfword(word as u16);
                self.process_halfword((word >> 16) as u16);
                self.remaining_words = self.remaining_words.saturating_sub(1);
                if self.remaining_words == 0 {
                    self.cmd = ActiveCmd::Idle;
                }
            }
            ActiveCmd::Idle => {
                let op = (word >> 29) & 7;
                self.output_depth = ((word >> 27) & 3) as u8;
                self.output_signed = (word & (1 << 26)) != 0;
                self.output_bit15 = (word & (1 << 25)) != 0;
                match op {
                    1 => {
                        let count = (word & 0xFFFF) as u16;
                        self.remaining_words = count;
                        self.rle_in_block = false;
                        self.color_stage = 0;
                        self.current_block = 4;
                        self.in_halfwords.clear();
                        if count > 0 {
                            self.cmd = ActiveCmd::DecodeMacroblock;
                        }
                    }
                    2 => {
                        let with_color = (word & 1) != 0;
                        self.remaining_words = if with_color { 32 } else { 16 };
                        self.table_words_received = 0;
                        self.cmd = ActiveCmd::SetQuantTable { with_color };
                    }
                    3 => {
                        self.remaining_words = 32;
                        self.table_words_received = 0;
                        self.cmd = ActiveCmd::SetScaleTable;
                    }
                    _ => {
                        self.remaining_words = (word & 0xFFFF) as u16;
                    }
                }
            }
            ActiveCmd::SetQuantTable { with_color } => {
                let bytes = word.to_le_bytes();
                let base = self.table_words_received * 4;
                if base < 64 {
                    self.iq_y[base..base + 4].copy_from_slice(&bytes);
                } else if with_color && base < 128 {
                    self.iq_uv[base - 64..base - 60].copy_from_slice(&bytes);
                }
                self.table_words_received += 1;
                self.remaining_words = self.remaining_words.saturating_sub(1);
                if self.remaining_words == 0 {
                    self.update_scale_flags();
                    self.cmd = ActiveCmd::Idle;
                }
            }
            ActiveCmd::SetScaleTable => {
                let base = self.table_words_received * 2;
                if base + 1 < 64 {
                    let v0 = word as i16;
                    let v1 = (word >> 16) as i16;
                    self.scale_table[base] = v0;
                    self.scale_table[base + 1] = v1;
                    let row = base >> 3;
                    let col = base & 7;
                    self.scale_shifted[row][col] = i32::from(v0 >> 3);
                    self.scale_shifted[row][col + 1] = i32::from(v1 >> 3);
                }
                self.table_words_received += 1;
                self.remaining_words = self.remaining_words.saturating_sub(1);
                if self.remaining_words == 0 {
                    self.update_scale_flags();
                    self.cmd = ActiveCmd::Idle;
                }
            }
        }
    }

    #[cold]
    fn drain_in_halfwords(&mut self) {
        while let Some(hw) = self.in_halfwords.pop_front() {
            self.process_halfword(hw);
        }
    }

    /// Write a 32-bit word to `MDEC1` control register (`0x1F80_1824`).
    pub fn write_control(&mut self, word: u32) {
        if (word & (1 << 31)) != 0 {
            self.reset();
        }
        self.enable_dma_in = (word & (1 << 30)) != 0;
        self.enable_dma_out = (word & (1 << 29)) != 0;
    }

    /// Read a 32-bit decoded pixel word from `MDEC0` (`0x1F80_1820`).
    #[inline]
    pub fn read_data(&mut self) -> u32 {
        self.out_fifo.pop_front().unwrap_or(0)
    }

    /// Read `MDEC1` status register (`0x1F80_1824`).
    #[inline]
    pub fn read_status(&self) -> u32 {
        let out_empty = self.out_fifo.is_empty();
        // Bit 29 (Command Busy) tracks whether MDEC is still accepting/processing
        // parameters for an active command; remaining unread words in `out_fifo`
        // keep bit 31 clear (`out_empty == false`) without stalling `DecDCTinSync`.
        let busy = self.cmd != ActiveCmd::Idle;
        let dreq_in = self.enable_dma_in && self.cmd != ActiveCmd::Idle;
        let dreq_out = self.enable_dma_out && !out_empty;
        let rem = self.remaining_words.wrapping_sub(1);

        let mut s = u32::from(rem);
        s |= u32::from(self.current_block & 7) << 16;
        s |= u32::from(self.output_bit15) << 23;
        s |= u32::from(self.output_signed) << 24;
        s |= u32::from(self.output_depth & 3) << 25;
        s |= u32::from(dreq_out) << 27;
        s |= u32::from(dreq_in) << 28;
        s |= u32::from(busy) << 29;
        s |= u32::from(out_empty) << 31;
        s
    }

    #[inline(always)]
    fn process_halfword(&mut self, hw: u16) {
        if !self.rle_in_block {
            // Skip leading 0xFE00 padding halfwords between blocks.
            if hw == 0xFE00 {
                return;
            }
            self.rle_block = [0; 64];
            self.rle_nz_mask = 0;
            self.rle_q_scale = i32::from((hw >> 10) & 0x3F);
            self.rle_k = 0;
            let dc = sign_extend_10(hw);
            let val = if self.rle_q_scale == 0 {
                dc * 2
            } else {
                dc * i32::from(self.active_quant_table()[0])
            };
            let clamped = val.clamp(-0x400, 0x3FF);
            // ZAGZIG[0] == 0, so DC always lands at index 0.
            self.rle_block[0] = clamped;
            if clamped != 0 {
                self.rle_nz_mask = 1;
            }
            self.rle_in_block = true;
            return;
        }

        // Inside an active 8x8 block: RLE entry or 0xFE00 end-of-block.
        let skip = usize::from((hw >> 10) & 0x3F);
        self.rle_k += skip + 1;
        if self.rle_k >= 64 {
            self.rle_in_block = false;
            self.finish_block();
            return;
        }

        let ac = sign_extend_10(hw);
        let (idx, val) = if self.rle_q_scale == 0 {
            (self.rle_k, ac * 2)
        } else {
            let qt = self.active_quant_table();
            let raw = ac * i32::from(qt[self.rle_k]) * self.rle_q_scale;
            // Hardware rounds away from zero on half: `(raw +- 4) / 8` truncating toward zero.
            // Branchless exact identity for all `raw` in `[i32::MIN + 4, i32::MAX - 4]`:
            // non-negative -> `(raw + 4) >> 3`; negative -> `(raw + 3) >> 3`.
            let rounded = (raw + 4 + (raw >> 31)) >> 3;
            (ZAGZIG[self.rle_k], rounded)
        };
        let clamped = val.clamp(-0x400, 0x3FF);
        self.rle_block[idx] = clamped;
        if clamped != 0 {
            self.rle_nz_mask |= 1u64 << idx;
        }
        if self.rle_k == 63 {
            self.rle_in_block = false;
            self.finish_block();
        }
    }

    #[inline(always)]
    fn active_quant_table(&self) -> &[u8; 64] {
        let colored = self.output_depth >= 2;
        if colored && self.color_stage < 2 { &self.iq_uv } else { &self.iq_y }
    }

    fn idct_2d(&self) -> [i32; 64] {
        let nz_mask = self.rle_nz_mask;
        if nz_mask == 0 {
            return [0; 64];
        }

        // Fast path for DC-only blocks (very common in flat areas and chroma channels).
        // Pass 0 only populates row 0 of `tmp`; Pass 1 only reads `z = 0`.
        if nz_mask == 1 {
            let dc = self.rle_block[0];
            if self.scale_row0_uniform {
                let s0 = self.scale_shifted[0][0];
                let t = (dc * s0 + 0x0FFF) >> 13;
                let v = (t * s0 + 0x0FFF) >> 13;
                return [v; 64];
            }
            let row0 = &self.scale_shifted[0];
            let mut tmp0 = [0i32; 8];
            for x in 0..8 {
                tmp0[x] = (dc * row0[x] + 0x0FFF) >> 13;
            }
            let mut dst = [0i32; 64];
            for y in 0..8 {
                let t = tmp0[y];
                let out = &mut dst[y * 8..y * 8 + 8];
                for x in 0..8 {
                    out[x] = (t * row0[x] + 0x0FFF) >> 13;
                }
            }
            return dst;
        }

        // Even/odd symmetric IDCT butterfly for standard cosine scale tables:
        // even rows satisfy `scale[z][7 - x] == scale[z][x]` and odd rows satisfy
        // `scale[z][7 - x] == -scale[z][x]`. Since all `i32` sums stay within +-2^27
        // (zero overflow), splitting into 4-lane even/odd accumulators is bit-identical
        // while halving MAC operations.
        const COL0_MASK: u64 = 0x0101_0101_0101_0101;
        let mut tmp = [[0i32; 8]; 8];
        let mut active_rows = 0u8;

        if self.scale_symmetric {
            for y in 0..8 {
                let mut col_bits = (nz_mask >> y) & COL0_MASK;
                if col_bits == 0 {
                    continue;
                }
                active_rows |= 1u8 << y;
                let mut even = [0x0FFFi32; 4];
                let mut odd = [0i32; 4];
                while col_bits != 0 {
                    let z = (col_bits.trailing_zeros() >> 3) as usize;
                    col_bits &= col_bits - 1;
                    let s = self.rle_block[y + z * 8];
                    let row = &self.scale_shifted[z];
                    if (z & 1) == 0 {
                        for x in 0..4 {
                            even[x] += s * row[x];
                        }
                    } else {
                        for x in 0..4 {
                            odd[x] += s * row[x];
                        }
                    }
                }
                for x in 0..4 {
                    tmp[y][x] = (even[x] + odd[x]) >> 13;
                    tmp[y][7 - x] = (even[x] - odd[x]) >> 13;
                }
            }

            let mut dst = [0i32; 64];
            for y in 0..8 {
                let mut even = [0x0FFFi32; 4];
                let mut odd = [0i32; 4];
                let mut rows = active_rows;
                while rows != 0 {
                    let z = rows.trailing_zeros() as usize;
                    rows &= rows - 1;
                    let t = tmp[z][y];
                    let row = &self.scale_shifted[z];
                    if (z & 1) == 0 {
                        for x in 0..4 {
                            even[x] += t * row[x];
                        }
                    } else {
                        for x in 0..4 {
                            odd[x] += t * row[x];
                        }
                    }
                }
                let out = &mut dst[y * 8..y * 8 + 8];
                for x in 0..4 {
                    out[x] = (even[x] + odd[x]) >> 13;
                    out[7 - x] = (even[x] - odd[x]) >> 13;
                }
            }
            return dst;
        }

        // General fallback for arbitrary non-symmetric uploaded scale tables.
        // Pass 0: columns of `rle_block` -> transposed rows of `tmp`.
        for y in 0..8 {
            let mut col_bits = (nz_mask >> y) & COL0_MASK;
            if col_bits == 0 {
                continue;
            }
            active_rows |= 1u8 << y;
            let mut acc = [0x0FFFi32; 8];
            while col_bits != 0 {
                let z = (col_bits.trailing_zeros() >> 3) as usize;
                col_bits &= col_bits - 1;
                let s = self.rle_block[y + z * 8];
                let row = &self.scale_shifted[z];
                for x in 0..8 {
                    acc[x] += s * row[x];
                }
            }
            for x in 0..8 {
                tmp[y][x] = acc[x] >> 13;
            }
        }

        // Pass 1: columns of `tmp` -> transposed rows of `dst`.
        let mut dst = [0i32; 64];
        for y in 0..8 {
            let mut acc = [0x0FFFi32; 8];
            let mut rows = active_rows;
            while rows != 0 {
                let z = rows.trailing_zeros() as usize;
                rows &= rows - 1;
                let t = tmp[z][y];
                let row = &self.scale_shifted[z];
                for x in 0..8 {
                    acc[x] += t * row[x];
                }
            }
            let out = &mut dst[y * 8..y * 8 + 8];
            for x in 0..8 {
                out[x] = acc[x] >> 13;
            }
        }

        dst
    }

    fn finish_block(&mut self) {
        let decoded = self.idct_2d();

        match self.output_depth {
            // 4-bit monochrome (8x8 -> 8 words)
            0 => {
                self.current_block = 4;
                let mut words = [0u32; 8];
                for (w, chunk) in words.iter_mut().zip(decoded.as_chunks::<8>().0) {
                    let b0 = (self.mono_byte(chunk[0]) >> 4) | (self.mono_byte(chunk[1]) & 0xF0);
                    let b1 = (self.mono_byte(chunk[2]) >> 4) | (self.mono_byte(chunk[3]) & 0xF0);
                    let b2 = (self.mono_byte(chunk[4]) >> 4) | (self.mono_byte(chunk[5]) & 0xF0);
                    let b3 = (self.mono_byte(chunk[6]) >> 4) | (self.mono_byte(chunk[7]) & 0xF0);
                    *w = u32::from_le_bytes([b0, b1, b2, b3]);
                }
                self.out_fifo.extend(words);
            }
            // 8-bit monochrome (8x8 -> 16 words)
            1 => {
                self.current_block = 4;
                let mut words = [0u32; 16];
                for (w, chunk) in words.iter_mut().zip(decoded.as_chunks::<4>().0) {
                    *w = u32::from_le_bytes([
                        self.mono_byte(chunk[0]),
                        self.mono_byte(chunk[1]),
                        self.mono_byte(chunk[2]),
                        self.mono_byte(chunk[3]),
                    ]);
                }
                self.out_fifo.extend(words);
            }
            // 24-bit or 15-bit colored macroblock (Cr, Cb, Y1, Y2, Y3, Y4)
            _ => match self.color_stage {
                0 => {
                    self.cr_blk = decoded;
                    self.color_stage = 1;
                    self.current_block = 5;
                }
                1 => {
                    self.cb_blk = decoded;
                    self.color_stage = 2;
                    self.current_block = 0;
                }
                2 => {
                    self.yuv_to_rgb(&decoded, 0, 0);
                    self.color_stage = 3;
                    self.current_block = 1;
                }
                3 => {
                    self.yuv_to_rgb(&decoded, 8, 0);
                    self.color_stage = 4;
                    self.current_block = 2;
                }
                4 => {
                    self.yuv_to_rgb(&decoded, 0, 8);
                    self.color_stage = 5;
                    self.current_block = 3;
                }
                _ => {
                    self.yuv_to_rgb(&decoded, 8, 8);
                    self.color_stage = 0;
                    self.current_block = 4;
                    self.emit_colored_macroblock();
                }
            },
        }
    }

    #[inline(always)]
    fn mono_byte(&self, val: i32) -> u8 {
        let clamped = clamp_9bit_to_i8(val) as i8 as u8;
        if self.output_signed { clamped } else { clamped ^ 0x80 }
    }

    fn yuv_to_rgb(&mut self, y_blk: &[i32; 64], xx: usize, yy: usize) {
        if let Some(hook) = self.yuv_hook {
            hook(&self.cr_blk, &self.cb_blk, y_blk, xx, yy, self.output_signed, &mut self.rgb_buf);
            return;
        }
        let xor = if self.output_signed { 0u8 } else { 0x80u8 };
        let cy_base = (yy >> 1).min(4);
        let cx_base = (xx >> 1).min(4);

        // Each chroma sample covers a 2x2 luma quad; hoist the BT.601 deltas once per quad.
        for cy in 0..4 {
            let c_off = (cy + cy_base) * 8 + cx_base;
            let cr_row = &self.cr_blk[c_off..c_off + 4];
            let cb_row = &self.cb_blk[c_off..c_off + 4];
            let y_r0 = &y_blk[cy * 16..cy * 16 + 8];
            let y_r1 = &y_blk[cy * 16 + 8..cy * 16 + 16];
            let rgb_off = (yy + cy * 2) * 16 + xx;
            let (rgb_r0, rgb_r1) = self.rgb_buf[rgb_off..rgb_off + 24].split_at_mut(16);

            for cx in 0..4 {
                let cr = cr_row[cx];
                let cb = cb_row[cx];

                // BT.601 fixed-point coefficients scaled by 1024:
                // 1.402 * 1024 = 1436, -0.3437 * 1024 = -352, -0.7143 * 1024 = -731, 1.772 * 1024 = 1815
                let r_add = (1436 * cr + 512) >> 10;
                let g_add = (-352 * cb - 731 * cr + 512) >> 10;
                let b_add = (1815 * cb + 512) >> 10;

                let x0 = cx * 2;
                let l00 = y_r0[x0];
                let l01 = y_r0[x0 + 1];
                let l10 = y_r1[x0];
                let l11 = y_r1[x0 + 1];

                rgb_r0[x0] = [
                    clamp_9bit_to_i8(l00 + r_add) as i8 as u8 ^ xor,
                    clamp_9bit_to_i8(l00 + g_add) as i8 as u8 ^ xor,
                    clamp_9bit_to_i8(l00 + b_add) as i8 as u8 ^ xor,
                ];
                rgb_r0[x0 + 1] = [
                    clamp_9bit_to_i8(l01 + r_add) as i8 as u8 ^ xor,
                    clamp_9bit_to_i8(l01 + g_add) as i8 as u8 ^ xor,
                    clamp_9bit_to_i8(l01 + b_add) as i8 as u8 ^ xor,
                ];
                rgb_r1[x0] = [
                    clamp_9bit_to_i8(l10 + r_add) as i8 as u8 ^ xor,
                    clamp_9bit_to_i8(l10 + g_add) as i8 as u8 ^ xor,
                    clamp_9bit_to_i8(l10 + b_add) as i8 as u8 ^ xor,
                ];
                rgb_r1[x0 + 1] = [
                    clamp_9bit_to_i8(l11 + r_add) as i8 as u8 ^ xor,
                    clamp_9bit_to_i8(l11 + g_add) as i8 as u8 ^ xor,
                    clamp_9bit_to_i8(l11 + b_add) as i8 as u8 ^ xor,
                ];
            }
        }
    }

    fn emit_colored_macroblock(&mut self) {
        if self.output_depth == 2 {
            // 24-bit packed RGB888: 256 pixels * 3 bytes = 768 bytes = 192 words.
            let mut words = [0u32; 192];
            for (out, quad) in
                words.as_chunks_mut::<3>().0.iter_mut().zip(self.rgb_buf.as_chunks::<4>().0)
            {
                let [p0, p1, p2, p3] = *quad;
                out[0] = u32::from_le_bytes([p0[0], p0[1], p0[2], p1[0]]);
                out[1] = u32::from_le_bytes([p1[1], p1[2], p2[0], p2[1]]);
                out[2] = u32::from_le_bytes([p2[2], p3[0], p3[1], p3[2]]);
            }
            self.out_fifo.extend(words);
        } else {
            // 15-bit RGB555 (+ optional bit 15): 256 pixels = 128 words.
            let stp = if self.output_bit15 { 0x8000u32 } else { 0u32 };
            let mut words = [0u32; 128];
            for (w, pair) in words.iter_mut().zip(self.rgb_buf.as_chunks::<2>().0) {
                let p0 = u32::from(pair[0][0] >> 3)
                    | (u32::from(pair[0][1] >> 3) << 5)
                    | (u32::from(pair[0][2] >> 3) << 10)
                    | stp;
                let p1 = u32::from(pair[1][0] >> 3)
                    | (u32::from(pair[1][1] >> 3) << 5)
                    | (u32::from(pair[1][2] >> 3) << 10)
                    | stp;
                *w = p0 | (p1 << 16);
            }
            self.out_fifo.extend(words);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mdec_reset_restores_idle_status() {
        let mut mdec = Mdec::new();
        mdec.write_control(0x8000_0000);
        assert_eq!(mdec.read_status(), 0x8004_FFFF);
    }

    #[test]
    fn mdec_decodes_dc_only_8bit_monochrome_block() {
        let mut mdec = Mdec::new();
        // Upload flat quant table (all 1s)
        mdec.write_command(0x4000_0000); // MDEC(2), Y only (16 words)
        for _ in 0..16 {
            mdec.write_command(0x0101_0101);
        }
        // Upload standard DC scale factor (0x5A82 across row 0)
        mdec.write_command(0x6000_0000); // MDEC(3), 32 words
        for i in 0..32 {
            let w = if i < 4 { 0x5A82_5A82 } else { 0 };
            mdec.write_command(w);
        }
        // Decode 1 word: depth=1 (8-bit), unsigned, 1 param word = (q=1, dc=0) + 0xFE00 EOB
        mdec.write_command(0x2800_0001);
        assert_ne!(mdec.read_status() & (1 << 29), 0, "busy while awaiting input parameters");
        mdec.write_command(0xFE00_0400);
        assert!(mdec.has_output());
        assert_eq!(
            mdec.read_status() & (1 << 29),
            0,
            "busy clears once input finishes even while out_fifo still holds unread strips"
        );
        assert_eq!(
            mdec.read_status() & (1 << 31),
            0,
            "out_empty bit stays clear while output waits"
        );
        // Unsigned DC=0 maps to 0x80 across all 64 pixels -> 0x8080_8080
        assert_eq!(mdec.read_data(), 0x8080_8080);
    }

    // Verbatim copy of the original reference MDEC implementation for bit-exact equivalence tests.
    #[derive(Clone, Debug)]
    struct RefMdec {
        cmd: ActiveCmd,
        remaining_words: u16,
        output_depth: u8,
        output_signed: bool,
        output_bit15: bool,
        current_block: u8,
        enable_dma_in: bool,
        enable_dma_out: bool,
        iq_y: [u8; 64],
        iq_uv: [u8; 64],
        scale_table: [i16; 64],
        table_words_received: usize,
        in_halfwords: VecDeque<u16>,
        rle_block: [i32; 64],
        rle_k: usize,
        rle_q_scale: i32,
        rle_in_block: bool,
        cr_blk: [i32; 64],
        cb_blk: [i32; 64],
        rgb_buf: [[u8; 3]; 256],
        color_stage: u8,
        out_fifo: VecDeque<u32>,
    }

    forge_state::state_struct!(RefMdec {
        cmd,
        remaining_words,
        output_depth,
        output_signed,
        output_bit15,
        current_block,
        enable_dma_in,
        enable_dma_out,
        iq_y,
        iq_uv,
        scale_table,
        table_words_received,
        in_halfwords,
        rle_block,
        rle_k,
        rle_q_scale,
        rle_in_block,
        cr_blk,
        cb_blk,
        rgb_buf,
        color_stage,
        out_fifo,
    });

    impl RefMdec {
        fn new() -> Self {
            Self {
                cmd: ActiveCmd::Idle,
                remaining_words: 0,
                output_depth: 0,
                output_signed: false,
                output_bit15: false,
                current_block: 4,
                enable_dma_in: false,
                enable_dma_out: false,
                iq_y: [0; 64],
                iq_uv: [0; 64],
                scale_table: [0; 64],
                table_words_received: 0,
                in_halfwords: VecDeque::with_capacity(1024),
                rle_block: [0; 64],
                rle_k: 0,
                rle_q_scale: 0,
                rle_in_block: false,
                cr_blk: [0; 64],
                cb_blk: [0; 64],
                rgb_buf: [[0; 3]; 256],
                color_stage: 0,
                out_fifo: VecDeque::with_capacity(1024),
            }
        }

        fn reset(&mut self) {
            self.cmd = ActiveCmd::Idle;
            self.remaining_words = 0;
            self.output_depth = 0;
            self.output_signed = false;
            self.output_bit15 = false;
            self.current_block = 4;
            self.enable_dma_in = false;
            self.enable_dma_out = false;
            self.table_words_received = 0;
            self.in_halfwords.clear();
            self.rle_in_block = false;
            self.color_stage = 0;
            self.out_fifo.clear();
        }

        fn has_output(&self) -> bool {
            !self.out_fifo.is_empty()
        }

        fn write_command(&mut self, word: u32) {
            if self.cmd == ActiveCmd::Idle {
                let op = (word >> 29) & 7;
                self.output_depth = ((word >> 27) & 3) as u8;
                self.output_signed = (word & (1 << 26)) != 0;
                self.output_bit15 = (word & (1 << 25)) != 0;
                match op {
                    1 => {
                        let count = (word & 0xFFFF) as u16;
                        self.remaining_words = count;
                        self.rle_in_block = false;
                        self.color_stage = 0;
                        self.current_block = 4;
                        self.in_halfwords.clear();
                        if count > 0 {
                            self.cmd = ActiveCmd::DecodeMacroblock;
                        }
                    }
                    2 => {
                        let with_color = (word & 1) != 0;
                        self.remaining_words = if with_color { 32 } else { 16 };
                        self.table_words_received = 0;
                        self.cmd = ActiveCmd::SetQuantTable { with_color };
                    }
                    3 => {
                        self.remaining_words = 32;
                        self.table_words_received = 0;
                        self.cmd = ActiveCmd::SetScaleTable;
                    }
                    _ => {
                        self.remaining_words = (word & 0xFFFF) as u16;
                    }
                }
                return;
            }

            match self.cmd {
                ActiveCmd::SetQuantTable { with_color } => {
                    let bytes = word.to_le_bytes();
                    let base = self.table_words_received * 4;
                    if base < 64 {
                        self.iq_y[base..base + 4].copy_from_slice(&bytes);
                    } else if with_color && base < 128 {
                        self.iq_uv[base - 64..base - 60].copy_from_slice(&bytes);
                    }
                    self.table_words_received += 1;
                    self.remaining_words = self.remaining_words.saturating_sub(1);
                    if self.remaining_words == 0 {
                        self.cmd = ActiveCmd::Idle;
                    }
                }
                ActiveCmd::SetScaleTable => {
                    let base = self.table_words_received * 2;
                    if base + 1 < 64 {
                        self.scale_table[base] = word as i16;
                        self.scale_table[base + 1] = (word >> 16) as i16;
                    }
                    self.table_words_received += 1;
                    self.remaining_words = self.remaining_words.saturating_sub(1);
                    if self.remaining_words == 0 {
                        self.cmd = ActiveCmd::Idle;
                    }
                }
                ActiveCmd::DecodeMacroblock => {
                    self.in_halfwords.push_back(word as u16);
                    self.in_halfwords.push_back((word >> 16) as u16);
                    self.process_rle_stream();
                    self.remaining_words = self.remaining_words.saturating_sub(1);
                    if self.remaining_words == 0 {
                        self.cmd = ActiveCmd::Idle;
                    }
                }
                ActiveCmd::Idle => {}
            }
        }

        fn write_control(&mut self, word: u32) {
            if (word & (1 << 31)) != 0 {
                self.reset();
            }
            self.enable_dma_in = (word & (1 << 30)) != 0;
            self.enable_dma_out = (word & (1 << 29)) != 0;
        }

        fn read_data(&mut self) -> u32 {
            self.out_fifo.pop_front().unwrap_or(0)
        }

        fn read_status(&self) -> u32 {
            let out_empty = self.out_fifo.is_empty();
            let busy = self.cmd != ActiveCmd::Idle;
            let dreq_in = self.enable_dma_in && self.cmd != ActiveCmd::Idle;
            let dreq_out = self.enable_dma_out && !out_empty;
            let rem = self.remaining_words.wrapping_sub(1);

            let mut s = u32::from(rem);
            s |= u32::from(self.current_block & 7) << 16;
            s |= u32::from(self.output_bit15) << 23;
            s |= u32::from(self.output_signed) << 24;
            s |= u32::from(self.output_depth & 3) << 25;
            s |= u32::from(dreq_out) << 27;
            s |= u32::from(dreq_in) << 28;
            s |= u32::from(busy) << 29;
            s |= u32::from(out_empty) << 31;
            s
        }

        fn process_rle_stream(&mut self) {
            while let Some(hw) = self.in_halfwords.pop_front() {
                if !self.rle_in_block {
                    if hw == 0xFE00 {
                        continue;
                    }
                    self.rle_block.fill(0);
                    self.rle_q_scale = i32::from((hw >> 10) & 0x3F);
                    self.rle_k = 0;
                    let qt = self.active_quant_table();
                    let dc = sign_extend_10(hw);
                    let val = if self.rle_q_scale == 0 { dc * 2 } else { dc * i32::from(qt[0]) };
                    let clamped = val.clamp(-0x400, 0x3FF);
                    if self.rle_q_scale == 0 {
                        self.rle_block[0] = clamped;
                    } else {
                        self.rle_block[ZAGZIG[0]] = clamped;
                    }
                    self.rle_in_block = true;
                    continue;
                }

                let skip = usize::from((hw >> 10) & 0x3F);
                self.rle_k += skip + 1;
                if self.rle_k >= 64 {
                    self.rle_in_block = false;
                    self.finish_block();
                    continue;
                }

                let ac = sign_extend_10(hw);
                let val = if self.rle_q_scale == 0 {
                    ac * 2
                } else {
                    let qt = self.active_quant_table();
                    let raw = ac * i32::from(qt[self.rle_k]) * self.rle_q_scale;
                    if raw >= 0 { (raw + 4) / 8 } else { (raw - 4) / 8 }
                };
                let clamped = val.clamp(-0x400, 0x3FF);
                if self.rle_q_scale == 0 {
                    self.rle_block[self.rle_k] = clamped;
                } else {
                    self.rle_block[ZAGZIG[self.rle_k]] = clamped;
                }
                if self.rle_k == 63 {
                    self.rle_in_block = false;
                    self.finish_block();
                }
            }
        }

        fn active_quant_table(&self) -> &[u8; 64] {
            let colored = self.output_depth >= 2;
            if colored && self.color_stage < 2 { &self.iq_uv } else { &self.iq_y }
        }

        fn idct_2d(&self, src: &[i32; 64]) -> [i32; 64] {
            let mut tmp = [0i32; 64];
            let mut dst = [0i32; 64];

            for x in 0..8 {
                for y in 0..8 {
                    let mut sum = 0i64;
                    for z in 0..8 {
                        sum +=
                            i64::from(src[y + z * 8]) * i64::from(self.scale_table[x + z * 8] >> 3);
                    }
                    tmp[x + y * 8] = ((sum + 0x0FFF) >> 13) as i32;
                }
            }

            for x in 0..8 {
                for y in 0..8 {
                    let mut sum = 0i64;
                    for z in 0..8 {
                        sum +=
                            i64::from(tmp[y + z * 8]) * i64::from(self.scale_table[x + z * 8] >> 3);
                    }
                    dst[x + y * 8] = ((sum + 0x0FFF) >> 13) as i32;
                }
            }

            dst
        }

        fn finish_block(&mut self) {
            let decoded = self.idct_2d(&self.rle_block);

            match self.output_depth {
                0 => {
                    self.current_block = 4;
                    let mut bytes = [0u8; 32];
                    for i in 0..32 {
                        let y0 = self.mono_byte(decoded[i * 2]) >> 4;
                        let y1 = self.mono_byte(decoded[i * 2 + 1]) >> 4;
                        bytes[i] = y0 | (y1 << 4);
                    }
                    for &chunk in bytes.as_chunks::<4>().0 {
                        self.out_fifo.push_back(u32::from_le_bytes(chunk));
                    }
                }
                1 => {
                    self.current_block = 4;
                    let mut bytes = [0u8; 64];
                    for i in 0..64 {
                        bytes[i] = self.mono_byte(decoded[i]);
                    }
                    for &chunk in bytes.as_chunks::<4>().0 {
                        self.out_fifo.push_back(u32::from_le_bytes(chunk));
                    }
                }
                _ => match self.color_stage {
                    0 => {
                        self.cr_blk = decoded;
                        self.color_stage = 1;
                        self.current_block = 5;
                    }
                    1 => {
                        self.cb_blk = decoded;
                        self.color_stage = 2;
                        self.current_block = 0;
                    }
                    2 => {
                        self.yuv_to_rgb(&decoded, 0, 0);
                        self.color_stage = 3;
                        self.current_block = 1;
                    }
                    3 => {
                        self.yuv_to_rgb(&decoded, 8, 0);
                        self.color_stage = 4;
                        self.current_block = 2;
                    }
                    4 => {
                        self.yuv_to_rgb(&decoded, 0, 8);
                        self.color_stage = 5;
                        self.current_block = 3;
                    }
                    _ => {
                        self.yuv_to_rgb(&decoded, 8, 8);
                        self.color_stage = 0;
                        self.current_block = 4;
                        self.emit_colored_macroblock();
                    }
                },
            }
        }

        fn mono_byte(&self, val: i32) -> u8 {
            let clamped = clamp_9bit_to_i8(val) as i8 as u8;
            if self.output_signed { clamped } else { clamped ^ 0x80 }
        }

        fn yuv_to_rgb(&mut self, y_blk: &[i32; 64], xx: usize, yy: usize) {
            let xor = if self.output_signed { 0u8 } else { 0x80u8 };
            for y in 0..8 {
                for x in 0..8 {
                    let c_idx = ((y + yy) >> 1) * 8 + ((x + xx) >> 1);
                    let cr = self.cr_blk[c_idx];
                    let cb = self.cb_blk[c_idx];
                    let lum = y_blk[y * 8 + x];

                    let r = clamp_9bit_to_i8(lum + ((1436 * cr + 512) >> 10)) as i8 as u8 ^ xor;
                    let g = clamp_9bit_to_i8(lum + ((-352 * cb - 731 * cr + 512) >> 10)) as i8
                        as u8
                        ^ xor;
                    let b = clamp_9bit_to_i8(lum + ((1815 * cb + 512) >> 10)) as i8 as u8 ^ xor;

                    self.rgb_buf[(y + yy) * 16 + (x + xx)] = [r, g, b];
                }
            }
        }

        fn emit_colored_macroblock(&mut self) {
            if self.output_depth == 2 {
                let mut flat = [0u8; 768];
                for (i, px) in self.rgb_buf.iter().enumerate() {
                    flat[i * 3] = px[0];
                    flat[i * 3 + 1] = px[1];
                    flat[i * 3 + 2] = px[2];
                }
                for &chunk in flat.as_chunks::<4>().0 {
                    self.out_fifo.push_back(u32::from_le_bytes(chunk));
                }
            } else {
                let stp = if self.output_bit15 { 0x8000u16 } else { 0u16 };
                for pair in self.rgb_buf.as_chunks::<2>().0 {
                    let p0 = u16::from(pair[0][0] >> 3)
                        | (u16::from(pair[0][1] >> 3) << 5)
                        | (u16::from(pair[0][2] >> 3) << 10)
                        | stp;
                    let p1 = u16::from(pair[1][0] >> 3)
                        | (u16::from(pair[1][1] >> 3) << 5)
                        | (u16::from(pair[1][2] >> 3) << 10)
                        | stp;
                    self.out_fifo.push_back(u32::from(p0) | (u32::from(p1) << 16));
                }
            }
        }
    }

    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_u32(&mut self) -> u32 {
            self.next() as u32
        }
        fn next_u16(&mut self) -> u16 {
            self.next() as u16
        }
    }

    fn save_bytes<T: forge_state::Stateful>(v: &mut T) -> Vec<u8> {
        let mut io = forge_state::StateIo::save();
        v.state(&mut io);
        io.into_bytes()
    }

    fn load_bytes<T: forge_state::Stateful>(v: &mut T, bytes: &[u8]) {
        let mut io = forge_state::StateIo::load(bytes.to_vec());
        v.state(&mut io);
        assert!(io.failed().is_none(), "savestate load failed: {:?}", io.failed());
    }

    fn push_block_rle(rng: &mut XorShift64, hws: &mut Vec<u16>, mode: u8) {
        if rng.next() & 3 == 0 {
            hws.push(0xFE00);
        }
        match mode {
            // All-zero block (DC=0 + EOB)
            0 => {
                let q = ((rng.next_u16() & 0x3F) << 10) & 0xFC00;
                hws.push(q);
                hws.push(0xFE00);
            }
            // DC-only block (non-zero DC + EOB)
            1 => {
                let q = (rng.next_u16() & 0x3F) << 10;
                let dc = (rng.next_u16() & 0x3FF).max(1);
                hws.push(q | dc);
                hws.push(0xFE00);
            }
            // Sparse block (2..10 AC entries + EOB)
            2 => {
                let q = (rng.next_u16() & 0x3F) << 10;
                let dc = rng.next_u16() & 0x3FF;
                hws.push(q | dc);
                let count = 2 + (rng.next() as usize % 9);
                let mut k = 0usize;
                for _ in 0..count {
                    let skip = (rng.next() as usize) % 6;
                    if k + skip + 1 >= 63 {
                        break;
                    }
                    k += skip + 1;
                    let ac = rng.next_u16() & 0x3FF;
                    hws.push(((skip as u16) << 10) | ac);
                }
                hws.push(0xFE00);
            }
            // Fully dense block (all 64 entries, terminates at k==63 without EOB)
            _ => {
                let q = (rng.next_u16() & 0x3F) << 10;
                let dc = rng.next_u16() & 0x3FF;
                hws.push(q | dc);
                for _ in 1..64 {
                    let ac = rng.next_u16() & 0x3FF;
                    hws.push(ac);
                }
            }
        }
    }

    #[test]
    fn mdec_optimized_matches_reference_across_all_depths_tables_and_savestates() {
        let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABE);
        let mut opt = Mdec::new();
        let mut ref_m = RefMdec::new();

        // Standard PS1 IDCT scale table (from psx-spx), plus random and extreme tables.
        let standard_scale: [i16; 64] = [
            0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x7D8A, 0x6A6D, 0x471C,
            0x18F8, -0x18F8, -0x471C, -0x6A6D, -0x7D8A, 0x7641, 0x30FB, -0x30FB, -0x7641, -0x7641,
            -0x30FB, 0x30FB, 0x7641, 0x6A6D, -0x18F8, -0x7D8A, -0x471C, 0x471C, 0x7D8A, 0x18F8,
            -0x6A6D, 0x5A82, -0x5A82, -0x5A82, 0x5A82, 0x5A82, -0x5A82, -0x5A82, 0x5A82, 0x471C,
            -0x7D8A, 0x18F8, 0x6A6D, -0x6A6D, -0x18F8, 0x7D8A, -0x471C, 0x30FB, -0x7641, 0x7641,
            -0x30FB, -0x30FB, 0x7641, -0x7641, 0x30FB, 0x18F8, -0x471C, 0x6A6D, -0x7D8A, 0x7D8A,
            -0x6A6D, 0x471C, -0x18F8,
        ];

        for table_kind in 0..4u8 {
            // Upload quant tables (both Y and UV).
            opt.write_command(0x4000_0001);
            ref_m.write_command(0x4000_0001);
            for _ in 0..32 {
                let w = rng.next_u32();
                opt.write_command(w);
                ref_m.write_command(w);
            }

            // Upload scale table.
            opt.write_command(0x6000_0000);
            ref_m.write_command(0x6000_0000);
            for i in 0..32 {
                let (s0, s1) = match table_kind {
                    0 => (standard_scale[i * 2], standard_scale[i * 2 + 1]),
                    1 => (i16::MIN, i16::MAX),
                    2 => (i16::MIN, i16::MIN),
                    _ => (rng.next_u16() as i16, rng.next_u16() as i16),
                };
                let w = u32::from(s0 as u16) | (u32::from(s1 as u16) << 16);
                opt.write_command(w);
                ref_m.write_command(w);
            }
            assert_eq!(opt.read_status(), ref_m.read_status());

            // Test every combination of output_depth (0..4), signed (0..2), bit15 (0..2).
            for depth in 0..4u32 {
                for signed in 0..2u32 {
                    for bit15 in 0..2u32 {
                        let mut hws = Vec::new();
                        let blocks = if depth >= 2 { 12 } else { 8 };
                        for b in 0..blocks {
                            push_block_rle(&mut rng, &mut hws, (b % 4) as u8);
                        }
                        if hws.len() % 2 != 0 {
                            hws.push(0xFE00);
                        }
                        let word_count = (hws.len() / 2) as u32;
                        let cmd =
                            (1 << 29) | (depth << 27) | (signed << 26) | (bit15 << 25) | word_count;

                        let ctrl = (rng.next_u32() & 3) << 29;
                        opt.write_control(ctrl);
                        ref_m.write_control(ctrl);

                        opt.write_command(cmd);
                        ref_m.write_command(cmd);
                        assert_eq!(opt.read_status(), ref_m.read_status());

                        for (idx, pair) in hws.as_chunks::<2>().0.iter().enumerate() {
                            let w = u32::from(pair[0]) | (u32::from(pair[1]) << 16);
                            opt.write_command(w);
                            ref_m.write_command(w);
                            assert_eq!(opt.read_status(), ref_m.read_status());
                            assert_eq!(opt.has_output(), ref_m.has_output());

                            // Mid-stream savestate byte-equality + reload check.
                            if idx == hws.len() / 4 {
                                let opt_s = save_bytes(&mut opt);
                                let ref_s = save_bytes(&mut ref_m);
                                assert_eq!(opt_s, ref_s, "savestate mismatch mid-stream");
                                let mut reloaded = Mdec::new();
                                load_bytes(&mut reloaded, &ref_s);
                                opt = reloaded;
                            }
                        }

                        while ref_m.has_output() {
                            assert!(opt.has_output());
                            assert_eq!(opt.read_data(), ref_m.read_data());
                            assert_eq!(opt.read_status(), ref_m.read_status());
                        }
                        assert!(!opt.has_output());
                        assert_eq!(opt.read_data(), ref_m.read_data());
                    }
                }
            }
        }

        // Verify savestate containing non-empty `in_halfwords` still drains identically.
        let mut ref_queued = RefMdec::new();
        ref_queued.write_command(0x4000_0000);
        for _ in 0..16 {
            ref_queued.write_command(0x0101_0101);
        }
        ref_queued.write_command(0x6000_0000);
        for i in 0..32 {
            let w = u32::from(standard_scale[i * 2] as u16)
                | (u32::from(standard_scale[i * 2 + 1] as u16) << 16);
            ref_queued.write_command(w);
        }
        ref_queued.write_command(0x2800_0002);
        ref_queued.in_halfwords.push_back(0x0410);
        let bytes = save_bytes(&mut ref_queued);
        let mut opt_queued = Mdec::new();
        load_bytes(&mut opt_queued, &bytes);
        ref_queued.write_command(0xFE00_0005);
        opt_queued.write_command(0xFE00_0005);
        while ref_queued.has_output() {
            assert_eq!(opt_queued.read_data(), ref_queued.read_data());
        }
        assert_eq!(save_bytes(&mut opt_queued), save_bytes(&mut ref_queued));
    }

    #[test]
    fn mdec_yuv_hook_intercepts_colored_macroblocks_and_preserves_savestate_layout() {
        fn test_hook(
            _cr_blk: &[i32; 64],
            _cb_blk: &[i32; 64],
            _y_blk: &[i32; 64],
            xx: usize,
            yy: usize,
            output_signed: bool,
            rgb_buf: &mut [[u8; 3]; 256],
        ) {
            let tag = if output_signed { 0x40u8 } else { 0xC0u8 };
            let q = ((yy >> 3) * 2 + (xx >> 3)) as u8;
            for y in 0..8 {
                for x in 0..8 {
                    rgb_buf[(yy + y) * 16 + (xx + x)] = [tag + q, (xx + x) as u8, (yy + y) as u8];
                }
            }
        }

        let mut stock = Mdec::new();
        let mut hooked = Mdec::new();
        assert!(!hooked.has_yuv_hook());
        hooked.set_yuv_hook(Some(test_hook));
        assert!(hooked.has_yuv_hook());

        // Hardware reset (`MDEC1` bit 31) must preserve the attached hook.
        hooked.write_control(0x8000_0000);
        assert!(hooked.has_yuv_hook());

        // Upload flat quant tables (Y + UV) and DC-only scale table.
        for m in [&mut stock, &mut hooked] {
            m.write_command(0x4000_0001);
            for _ in 0..32 {
                m.write_command(0x0101_0101);
            }
            m.write_command(0x6000_0000);
            for i in 0..32 {
                m.write_command(if i < 4 { 0x5A82_5A82 } else { 0 });
            }
        }

        // Savestate bytes before decoding must be identical regardless of the attached hook.
        let s_stock = save_bytes(&mut stock);
        let s_hooked = save_bytes(&mut hooked);
        assert_eq!(s_stock, s_hooked);

        // Loading a savestate must also preserve the live hook setting.
        load_bytes(&mut hooked, &s_stock);
        assert!(hooked.has_yuv_hook());

        // Decode one 24-bit unsigned colored macroblock (6 DC-only blocks: Cr, Cb, Y1..Y4).
        let decode_24bit_unsigned = 0x3000_0006u32; // op=1, depth=2, unsigned, 6 param words
        for m in [&mut stock, &mut hooked] {
            m.write_command(decode_24bit_unsigned);
            for _ in 0..6 {
                m.write_command(0xFE00_0400); // q=1, dc=0 + EOB
            }
        }

        let mut stock_words = Vec::new();
        while stock.has_output() {
            stock_words.push(stock.read_data());
        }
        let mut hooked_words = Vec::new();
        while hooked.has_output() {
            hooked_words.push(hooked.read_data());
        }
        assert_eq!(stock_words.len(), 192);
        assert_eq!(hooked_words.len(), 192);
        assert_ne!(hooked_words, stock_words);

        // Unpack hooked RGB bytes and confirm all 4 quadrants received the expected (xx, yy) tag.
        let mut bytes = Vec::with_capacity(768);
        for w in &hooked_words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(&bytes[0..3], &[0xC0, 0, 0]); // Y1 (0, 0)
        assert_eq!(&bytes[8 * 3..8 * 3 + 3], &[0xC1, 8, 0]); // Y2 (8, 0)
        assert_eq!(&bytes[(8 * 16) * 3..(8 * 16) * 3 + 3], &[0xC2, 0, 8]); // Y3 (0, 8)
        assert_eq!(&bytes[(8 * 16 + 8) * 3..(8 * 16 + 8) * 3 + 3], &[0xC3, 8, 8]); // Y4 (8, 8)

        // Signed 24-bit decode passes `output_signed = true` to the hook.
        hooked.write_command(0x3400_0006); // op=1, depth=2, signed, 6 param words
        for _ in 0..6 {
            hooked.write_command(0xFE00_0400);
        }
        let first_signed = hooked.read_data().to_le_bytes();
        assert_eq!(first_signed[0], 0x40);
        while hooked.has_output() {
            let _ = hooked.read_data();
        }

        // Detaching the hook restores bit-exact stock output.
        hooked.set_yuv_hook(None);
        assert!(!hooked.has_yuv_hook());
        hooked.write_command(decode_24bit_unsigned);
        for _ in 0..6 {
            hooked.write_command(0xFE00_0400);
        }
        let mut restored_words = Vec::new();
        while hooked.has_output() {
            restored_words.push(hooked.read_data());
        }
        assert_eq!(restored_words, stock_words);
    }
}

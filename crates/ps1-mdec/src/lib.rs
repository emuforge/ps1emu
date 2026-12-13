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

forge_state::state_struct!(Mdec {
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

    /// Write a 32-bit word to `MDEC1` control register (`0x1F80_1824`).
    pub fn write_control(&mut self, word: u32) {
        if (word & (1 << 31)) != 0 {
            self.reset();
        }
        self.enable_dma_in = (word & (1 << 30)) != 0;
        self.enable_dma_out = (word & (1 << 29)) != 0;
    }

    /// Read a 32-bit decoded pixel word from `MDEC0` (`0x1F80_1820`).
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

    fn process_rle_stream(&mut self) {
        while let Some(hw) = self.in_halfwords.pop_front() {
            if !self.rle_in_block {
                // Skip leading 0xFE00 padding halfwords between blocks.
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

            // Inside an active 8x8 block: RLE entry or 0xFE00 end-of-block.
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
                // Hardware adds 4 (or -4) before dividing by 8? Per psx-spx: `(val + 4) / 8`
                // with truncation toward zero (`raw / 8` with rounding away from zero on half).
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

    #[inline]
    fn active_quant_table(&self) -> &[u8; 64] {
        let colored = self.output_depth >= 2;
        if colored && self.color_stage < 2 { &self.iq_uv } else { &self.iq_y }
    }

    fn idct_2d(&self, src: &[i32; 64]) -> [i32; 64] {
        let mut tmp = [0i32; 64];
        let mut dst = [0i32; 64];

        // Pass 0: columns of `src` -> transposed into `tmp`.
        for x in 0..8 {
            for y in 0..8 {
                let mut sum = 0i64;
                for z in 0..8 {
                    sum += i64::from(src[y + z * 8]) * i64::from(self.scale_table[x + z * 8] >> 3);
                }
                tmp[x + y * 8] = ((sum + 0x0FFF) >> 13) as i32;
            }
        }

        // Pass 1: columns of `tmp` -> transposed into `dst`.
        for x in 0..8 {
            for y in 0..8 {
                let mut sum = 0i64;
                for z in 0..8 {
                    sum += i64::from(tmp[y + z * 8]) * i64::from(self.scale_table[x + z * 8] >> 3);
                }
                dst[x + y * 8] = ((sum + 0x0FFF) >> 13) as i32;
            }
        }

        dst
    }

    fn finish_block(&mut self) {
        let decoded = self.idct_2d(&self.rle_block);

        match self.output_depth {
            // 4-bit monochrome (8x8 -> 8 words)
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
            // 8-bit monochrome (8x8 -> 16 words)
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
        let xor = if self.output_signed { 0u8 } else { 0x80u8 };
        for y in 0..8 {
            for x in 0..8 {
                let c_idx = ((y + yy) >> 1) * 8 + ((x + xx) >> 1);
                let cr = self.cr_blk[c_idx];
                let cb = self.cb_blk[c_idx];
                let lum = y_blk[y * 8 + x];

                // BT.601 fixed-point coefficients scaled by 1024:
                // 1.402 * 1024 = 1436, -0.3437 * 1024 = -352, -0.7143 * 1024 = -731, 1.772 * 1024 = 1815
                let r = clamp_9bit_to_i8(lum + ((1436 * cr + 512) >> 10)) as i8 as u8 ^ xor;
                let g =
                    clamp_9bit_to_i8(lum + ((-352 * cb - 731 * cr + 512) >> 10)) as i8 as u8 ^ xor;
                let b = clamp_9bit_to_i8(lum + ((1815 * cb + 512) >> 10)) as i8 as u8 ^ xor;

                self.rgb_buf[(y + yy) * 16 + (x + xx)] = [r, g, b];
            }
        }
    }

    fn emit_colored_macroblock(&mut self) {
        if self.output_depth == 2 {
            // 24-bit packed RGB888: 256 pixels * 3 bytes = 768 bytes = 192 words.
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
            // 15-bit RGB555 (+ optional bit 15): 256 pixels = 128 words.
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
}

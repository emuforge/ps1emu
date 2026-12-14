//! Pure-Rust x86_64 machine-code emitter for `ps1-r3000-jit`.
//!
//! Emits compact x86_64 instructions into a `Vec<u8>` with forward/backward jump
//! label patching and zero `unsafe` code.
#![forbid(unsafe_code)]
#![allow(dead_code)]

/// 64-bit / 32-bit x86_64 general-purpose register encoding (`0..=15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    #[inline(always)]
    const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline(always)]
    const fn hi(self) -> u8 {
        (self as u8) >> 3
    }
}

/// x86_64 condition codes for `jcc` / `setcc` / `cmovcc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Cc {
    O = 0x0,
    No = 0x1,
    B = 0x2,
    Ae = 0x3,
    E = 0x4,
    Ne = 0x5,
    Be = 0x6,
    A = 0x7,
    S = 0x8,
    Ns = 0x9,
    L = 0xC,
    Ge = 0xD,
    Le = 0xE,
    G = 0xF,
}

/// Forward jump patch handle (`rel32` byte offset in the emitter buffer).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Patch32(usize);

/// Compact x86_64 assembler writing bytes into a reusable `Vec<u8>`.
pub(crate) struct Asm {
    pub buf: Vec<u8>,
}

impl Asm {
    pub(crate) fn new(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap) }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.buf.clear();
    }

    #[inline]
    pub(crate) fn pos(&self) -> usize {
        self.buf.len()
    }

    #[inline(always)]
    fn emit(&mut self, b: u8) {
        self.buf.push(b);
    }

    #[inline(always)]
    fn emit_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn emit_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let byte = 0x40 | (u8::from(w) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
        if byte != 0x40 {
            self.emit(byte);
        }
    }

    /// Force REX prefix even when `w/r/x/b` are 0 (needed for `sil/dil/bpl/spl`).
    #[inline(always)]
    fn rex_byte(&mut self, r: u8, x: u8, b: u8, force: bool) {
        let byte = 0x40 | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
        if force || byte != 0x40 {
            self.emit(byte);
        }
    }

    #[inline(always)]
    fn modrm_reg(&mut self, reg: u8, rm: u8) {
        self.emit(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    /// Emit ModRM (+ optional SIB) + disp for `[base + disp]`.
    fn modrm_disp(&mut self, reg_field: u8, base: Reg, disp: i32) {
        let b = base.lo();
        let need_sib = b == 4; // rsp / r12
        if disp == 0 && b != 5 {
            self.emit(((reg_field & 7) << 3) | b);
            if need_sib {
                self.emit(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.emit(0x40 | ((reg_field & 7) << 3) | b);
            if need_sib {
                self.emit(0x24);
            }
            self.emit(disp as i8 as u8);
        } else {
            self.emit(0x80 | ((reg_field & 7) << 3) | b);
            if need_sib {
                self.emit(0x24);
            }
            self.emit_i32(disp);
        }
    }

    /// Emit ModRM + SIB for `[base + index * scale]` (`scale` in `{1, 2, 4, 8}`, `index != Rsp`).
    fn modrm_sib(&mut self, reg_field: u8, base: Reg, index: Reg, scale: u8, disp: i32) {
        debug_assert_ne!(index, Reg::Rsp);
        let ss = match scale {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => panic!("invalid scale"),
        };
        let b = base.lo();
        let sib = (ss << 6) | (index.lo() << 3) | b;
        if disp == 0 && b != 5 {
            self.emit(((reg_field & 7) << 3) | 4);
            self.emit(sib);
        } else if (-128..=127).contains(&disp) {
            self.emit(0x40 | ((reg_field & 7) << 3) | 4);
            self.emit(sib);
            self.emit(disp as i8 as u8);
        } else {
            self.emit(0x80 | ((reg_field & 7) << 3) | 4);
            self.emit(sib);
            self.emit_i32(disp);
        }
    }

    // --- Stack & control flow ---

    pub(crate) fn push(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0x50 + r.lo());
    }

    pub(crate) fn pop(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0x58 + r.lo());
    }

    pub(crate) fn ret(&mut self) {
        self.emit(0xC3);
    }

    pub(crate) fn call_reg(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0xFF);
        self.modrm_reg(2, r.lo());
    }

    pub(crate) fn jmp_reg(&mut self, r: Reg) {
        self.rex(false, 0, 0, r.hi());
        self.emit(0xFF);
        self.modrm_reg(4, r.lo());
    }

    pub(crate) fn jmp_mem64(&mut self, base: Reg, disp: i32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xFF);
        self.modrm_disp(4, base, disp);
    }

    pub(crate) fn jmp_mem64_sib(&mut self, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(false, 0, index.hi(), base.hi());
        self.emit(0xFF);
        self.modrm_sib(4, base, index, scale, disp);
    }

    pub(crate) fn lea64_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x8D);
        self.modrm_disp(dst.lo(), base, disp);
    }

    pub(crate) fn jmp_rel32(&mut self) -> Patch32 {
        self.emit(0xE9);
        let p = self.pos();
        self.emit_i32(0);
        Patch32(p)
    }

    pub(crate) fn jcc_rel32(&mut self, cc: Cc) -> Patch32 {
        self.emit(0x0F);
        self.emit(0x80 | (cc as u8));
        let p = self.pos();
        self.emit_i32(0);
        Patch32(p)
    }

    pub(crate) fn patch_here(&mut self, patch: Patch32) {
        let target = self.pos();
        let rel = (target as isize - (patch.0 as isize + 4)) as i32;
        self.buf[patch.0..patch.0 + 4].copy_from_slice(&rel.to_le_bytes());
    }

    pub(crate) fn jmp_to(&mut self, target: usize) {
        self.emit(0xE9);
        let rel = (target as isize - (self.pos() as isize + 4)) as i32;
        self.emit_i32(rel);
    }

    // --- Moves & loads/stores ---

    pub(crate) fn mov32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x89);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub(crate) fn mov64_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x89);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub(crate) fn mov32_ri(&mut self, dst: Reg, imm: u32) {
        if imm == 0 {
            self.xor32_rr(dst, dst);
            return;
        }
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xB8 + dst.lo());
        self.emit_u32(imm);
    }

    pub(crate) fn mov64_ri(&mut self, dst: Reg, imm: u64) {
        self.rex(true, 0, 0, dst.hi());
        self.emit(0xB8 + dst.lo());
        self.emit_u64(imm);
    }

    pub(crate) fn mov32_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x8B);
        self.modrm_disp(dst.lo(), base, disp);
    }

    pub(crate) fn mov32_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(false, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.modrm_disp(src.lo(), base, disp);
    }

    pub(crate) fn mov32_mi(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC7);
        self.modrm_disp(0, base, disp);
        self.emit_u32(imm);
    }

    pub(crate) fn mov8_mi(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xC6);
        self.modrm_disp(0, base, disp);
        self.emit(imm);
    }

    pub(crate) fn mov8_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        let force = matches!(src, Reg::Rsp | Reg::Rbp | Reg::Rsi | Reg::Rdi);
        self.rex_byte(src.hi(), 0, base.hi(), force);
        self.emit(0x88);
        self.modrm_disp(src.lo(), base, disp);
    }

    pub(crate) fn movzx8_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_disp(dst.lo(), base, disp);
    }

    pub(crate) fn mov64_rm(&mut self, dst: Reg, base: Reg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.emit(0x8B);
        self.modrm_disp(dst.lo(), base, disp);
    }

    pub(crate) fn mov64_mr(&mut self, base: Reg, disp: i32, src: Reg) {
        self.rex(true, src.hi(), 0, base.hi());
        self.emit(0x89);
        self.modrm_disp(src.lo(), base, disp);
    }

    /// `mov dst, qword ptr [base + index * scale + disp]`
    pub(crate) fn mov64_rm_sib(&mut self, dst: Reg, base: Reg, index: Reg, scale: u8, disp: i32) {
        self.rex(true, dst.hi(), index.hi(), base.hi());
        self.emit(0x8B);
        self.modrm_sib(dst.lo(), base, index, scale, disp);
    }

    /// `mov dst32, dword ptr [base + index * 1]`
    pub(crate) fn mov32_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x8B);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    /// `mov dword ptr [base + index * 1], src32`
    pub(crate) fn mov32_mr_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.modrm_sib(src.lo(), base, index, 1, 0);
    }

    /// `movzx dst32, byte ptr [base + index * 1]`
    pub(crate) fn movzx8_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    /// `movsx dst32, byte ptr [base + index * 1]`
    pub(crate) fn movsx8_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xBE);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    /// `movzx dst32, word ptr [base + index * 1]`
    pub(crate) fn movzx16_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xB7);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    /// `movsx dst32, word ptr [base + index * 1]`
    pub(crate) fn movsx16_rm_idx(&mut self, dst: Reg, base: Reg, index: Reg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.emit(0x0F);
        self.emit(0xBF);
        self.modrm_sib(dst.lo(), base, index, 1, 0);
    }

    /// `mov byte ptr [base + index * 1], src8`
    pub(crate) fn mov8_mr_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        let force = matches!(src, Reg::Rsp | Reg::Rbp | Reg::Rsi | Reg::Rdi);
        self.rex_byte(src.hi(), index.hi(), base.hi(), force);
        self.emit(0x88);
        self.modrm_sib(src.lo(), base, index, 1, 0);
    }

    /// `mov word ptr [base + index * 1], src16`
    pub(crate) fn mov16_mr_idx(&mut self, base: Reg, index: Reg, src: Reg) {
        self.emit(0x66);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.emit(0x89);
        self.modrm_sib(src.lo(), base, index, 1, 0);
    }

    // --- 32-bit and 64-bit ALU ---

    pub(crate) fn add32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x01);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub(crate) fn sub32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x29);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub(crate) fn and32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x21);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub(crate) fn or32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x09);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub(crate) fn xor32_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.emit(0x31);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub(crate) fn not32(&mut self, dst: Reg) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xF7);
        self.modrm_reg(2, dst.lo());
    }

    pub(crate) fn alu32_ri(&mut self, ext: u8, dst: Reg, imm: i32) {
        self.rex(false, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit(0x83);
            self.modrm_reg(ext, dst.lo());
            self.emit(imm as i8 as u8);
        } else {
            self.emit(0x81);
            self.modrm_reg(ext, dst.lo());
            self.emit_i32(imm);
        }
    }

    pub(crate) fn add32_ri(&mut self, dst: Reg, imm: i32) {
        self.alu32_ri(0, dst, imm);
    }

    pub(crate) fn or32_ri(&mut self, dst: Reg, imm: u32) {
        self.alu32_ri(1, dst, imm as i32);
    }

    pub(crate) fn and32_ri(&mut self, dst: Reg, imm: u32) {
        self.alu32_ri(4, dst, imm as i32);
    }

    pub(crate) fn xor32_ri(&mut self, dst: Reg, imm: u32) {
        self.alu32_ri(6, dst, imm as i32);
    }

    pub(crate) fn cmp32_ri(&mut self, dst: Reg, imm: i32) {
        self.alu32_ri(7, dst, imm);
    }

    pub(crate) fn add64_ri(&mut self, dst: Reg, imm: i32) {
        self.rex(true, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit(0x83);
            self.modrm_reg(0, dst.lo());
            self.emit(imm as i8 as u8);
        } else {
            self.emit(0x81);
            self.modrm_reg(0, dst.lo());
            self.emit_i32(imm);
        }
    }

    pub(crate) fn sub64_ri(&mut self, dst: Reg, imm: i32) {
        self.rex(true, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.emit(0x83);
            self.modrm_reg(5, dst.lo());
            self.emit(imm as i8 as u8);
        } else {
            self.emit(0x81);
            self.modrm_reg(5, dst.lo());
            self.emit_i32(imm);
        }
    }

    pub(crate) fn add64_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x01);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub(crate) fn sub64_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.hi(), 0, dst.hi());
        self.emit(0x29);
        self.modrm_reg(src.lo(), dst.lo());
    }

    pub(crate) fn cmp32_rr(&mut self, lhs: Reg, rhs: Reg) {
        self.rex(false, rhs.hi(), 0, lhs.hi());
        self.emit(0x39);
        self.modrm_reg(rhs.lo(), lhs.lo());
    }

    pub(crate) fn cmp64_rr(&mut self, lhs: Reg, rhs: Reg) {
        self.rex(true, rhs.hi(), 0, lhs.hi());
        self.emit(0x39);
        self.modrm_reg(rhs.lo(), lhs.lo());
    }

    pub(crate) fn cmp64_rm(&mut self, lhs: Reg, base: Reg, disp: i32) {
        self.rex(true, lhs.hi(), 0, base.hi());
        self.emit(0x3B);
        self.modrm_disp(lhs.lo(), base, disp);
    }

    pub(crate) fn cmp32_mi(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0x81);
        self.modrm_disp(7, base, disp);
        self.emit_u32(imm);
    }

    pub(crate) fn cmp8_mi(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0x80);
        self.modrm_disp(7, base, disp);
        self.emit(imm);
    }

    pub(crate) fn test8_mi(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xF6);
        self.modrm_disp(0, base, disp);
        self.emit(imm);
    }

    pub(crate) fn or8_mi(&mut self, base: Reg, disp: i32, imm: u8) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0x80);
        self.modrm_disp(1, base, disp);
        self.emit(imm);
    }

    pub(crate) fn test32_rr(&mut self, a: Reg, b: Reg) {
        self.rex(false, b.hi(), 0, a.hi());
        self.emit(0x85);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub(crate) fn test64_rr(&mut self, a: Reg, b: Reg) {
        self.rex(true, b.hi(), 0, a.hi());
        self.emit(0x85);
        self.modrm_reg(b.lo(), a.lo());
    }

    pub(crate) fn test32_ri(&mut self, dst: Reg, imm: u32) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xF7);
        self.modrm_reg(0, dst.lo());
        self.emit_u32(imm);
    }

    pub(crate) fn test32_mi(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.emit(0xF7);
        self.modrm_disp(0, base, disp);
        self.emit_u32(imm);
    }

    /// `setcc dst8` followed by `movzx dst32, dst8`.
    pub(crate) fn setcc_zext32(&mut self, cc: Cc, dst: Reg) {
        let force = matches!(dst, Reg::Rsp | Reg::Rbp | Reg::Rsi | Reg::Rdi);
        self.rex_byte(0, 0, dst.hi(), force);
        self.emit(0x0F);
        self.emit(0x90 | (cc as u8));
        self.modrm_reg(0, dst.lo());
        self.rex_byte(dst.hi(), 0, dst.hi(), force);
        self.emit(0x0F);
        self.emit(0xB6);
        self.modrm_reg(dst.lo(), dst.lo());
    }

    /// `cmovcc dst64, src64`
    pub(crate) fn cmov64(&mut self, cc: Cc, dst: Reg, src: Reg) {
        self.rex(true, dst.hi(), 0, src.hi());
        self.emit(0x0F);
        self.emit(0x40 | (cc as u8));
        self.modrm_reg(dst.lo(), src.lo());
    }

    /// `bt [base + disp], bit_reg64` (sets CF to bit `bit_reg` in bit array at `[base + disp]`).
    pub(crate) fn bt64_mdr(&mut self, base: Reg, disp: i32, bit_reg: Reg) {
        self.rex(true, bit_reg.hi(), 0, base.hi());
        self.emit(0x0F);
        self.emit(0xA3);
        self.modrm_disp(bit_reg.lo(), base, disp);
    }

    // --- Shifts (32-bit) ---

    pub(crate) fn shl32_ri(&mut self, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(4, dst.lo());
        self.emit(imm & 31);
    }

    pub(crate) fn shr32_ri(&mut self, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(5, dst.lo());
        self.emit(imm & 31);
    }

    pub(crate) fn sar32_ri(&mut self, dst: Reg, imm: u8) {
        if imm == 0 {
            return;
        }
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xC1);
        self.modrm_reg(7, dst.lo());
        self.emit(imm & 31);
    }

    /// Shift by `CL` (low 5 bits masked automatically by x86_64 32-bit shifts!).
    pub(crate) fn shl32_cl(&mut self, dst: Reg) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm_reg(4, dst.lo());
    }

    pub(crate) fn shr32_cl(&mut self, dst: Reg) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm_reg(5, dst.lo());
    }

    pub(crate) fn sar32_cl(&mut self, dst: Reg) {
        self.rex(false, 0, 0, dst.hi());
        self.emit(0xD3);
        self.modrm_reg(7, dst.lo());
    }

    // --- Multiply / Divide (EAX / EDX) ---

    /// Signed 32x32 -> 64 multiply: `EDX:EAX = EAX * src`.
    pub(crate) fn imul32_r(&mut self, src: Reg) {
        self.rex(false, 0, 0, src.hi());
        self.emit(0xF7);
        self.modrm_reg(5, src.lo());
    }

    /// Unsigned 32x32 -> 64 multiply: `EDX:EAX = EAX * src`.
    pub(crate) fn mul32_r(&mut self, src: Reg) {
        self.rex(false, 0, 0, src.hi());
        self.emit(0xF7);
        self.modrm_reg(4, src.lo());
    }

    /// `cdq`: sign-extend `EAX` into `EDX:EAX`.
    pub(crate) fn cdq(&mut self) {
        self.emit(0x99);
    }

    /// Signed 64/32 divide: `EAX = EDX:EAX / src`, `EDX = rem`.
    pub(crate) fn idiv32_r(&mut self, src: Reg) {
        self.rex(false, 0, 0, src.hi());
        self.emit(0xF7);
        self.modrm_reg(7, src.lo());
    }

    /// Unsigned 64/32 divide: `EAX = EDX:EAX / src`, `EDX = rem`.
    pub(crate) fn div32_r(&mut self, src: Reg) {
        self.rex(false, 0, 0, src.hi());
        self.emit(0xF7);
        self.modrm_reg(6, src.lo());
    }

    /// Unsigned 128/64 divide: `RAX = RDX:RAX / src`, `RDX = rem`.
    pub(crate) fn div64_r(&mut self, src: Reg) {
        self.rex(true, 0, 0, src.hi());
        self.emit(0xF7);
        self.modrm_reg(6, src.lo());
    }
}

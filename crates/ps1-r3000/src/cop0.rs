//! MIPS R3000A System Control Coprocessor (COP0).
//!
//! Facts from `psx-spx` (`stable` commit `6d7d1bc1`), CPU Specifications:
//! COP0 register summary, exception handling, and debug registers.

/// Processor Revision Identifier for PS1 R3000A (`CXD8606CQ` reports `0x0000_0002`).
pub const PRID_PS1: u32 = 0x0000_0002;

/// `SR` bit 0: Current interrupt enable (`IEc`).
pub const SR_IEC: u32 = 1 << 0;
/// `SR` bit 1: Current kernel/user mode (`KUc`, 0 = kernel, 1 = user).
pub const SR_KUC: u32 = 1 << 1;
/// `SR` bit 16: Isolate cache (`IsC`).
pub const SR_ISC: u32 = 1 << 16;
/// `SR` bit 19: Cache miss / isolated load hit status (`CM`).
pub const SR_CM: u32 = 1 << 19;
/// `SR` bit 22: Boot exception vector select (`BEV`: 0 = RAM `0x8000_0080`, 1 = ROM `0xBFC0_0180`).
pub const SR_BEV: u32 = 1 << 22;
/// `SR` bit 28: COP0 usable in user mode (`CU0`).
pub const SR_CU0: u32 = 1 << 28;
/// `SR` bit 30: COP2 (GTE) usable (`CU2`).
pub const SR_CU2: u32 = 1 << 30;

/// Writable bits mask for `SR` (`cop0r12`) on PS1 R3000A.
const SR_WRITE_MASK: u32 = 0xF27F_FF3F;

/// `Cause` bit 10: Hardware interrupt pending (`IP2`, driven by `(I_STAT & I_MASK) != 0`).
pub const CAUSE_IP2: u32 = 1 << 10;
/// `Cause` bit 30: Branch taken (`BT`, valid when `BD` is set).
pub const CAUSE_BT: u32 = 1 << 30;
/// `Cause` bit 31: Branch delay slot (`BD`).
pub const CAUSE_BD: u32 = 1 << 31;

/// COP0 system control coprocessor state.
#[derive(Clone, Debug)]
pub struct Cop0 {
    /// `cop0r3`: Breakpoint program counter (`BPC`).
    pub bpc: u32,
    /// `cop0r5`: Breakpoint data address (`BDA`).
    pub bda: u32,
    /// `cop0r6`: Target address register (`TAR` / `JUMPDEST`).
    pub tar: u32,
    /// `cop0r7`: Debug and cache invalidate control (`DCIC`).
    pub dcic: u32,
    /// `cop0r8`: Bad virtual address (`BadVAddr`).
    pub bad_vaddr: u32,
    /// `cop0r9`: Breakpoint data address mask (`BDAM`).
    pub bdam: u32,
    /// `cop0r11`: Breakpoint program counter mask (`BPCM`).
    pub bpcm: u32,
    /// `cop0r12`: Status register (`SR`).
    pub sr: u32,
    /// `cop0r13`: Cause register (`Cause`).
    pub cause: u32,
    /// `cop0r14`: Exception program counter (`EPC`).
    pub epc: u32,
    /// `cop0r15`: Processor revision identifier (`PRId`).
    pub prid: u32,
}

impl Default for Cop0 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cop0 {
    /// Create power-on COP0 state (`BEV = 1`, `PRId = 0x0000_0002`).
    pub fn new() -> Self {
        Self {
            bpc: 0,
            bda: 0,
            tar: 0,
            dcic: 0,
            bad_vaddr: 0,
            bdam: 0,
            bpcm: 0,
            sr: SR_BEV,
            cause: 0,
            epc: 0,
            prid: PRID_PS1,
        }
    }

    /// Read a COP0 register (`0..=31`).
    ///
    /// Returns `None` for unimplemented registers `0, 1, 2, 4, 10` which trigger a
    /// Reserved Instruction exception on real hardware.
    #[inline]
    pub fn read(&self, reg: u8) -> Option<u32> {
        match reg & 31 {
            3 => Some(self.bpc),
            5 => Some(self.bda),
            6 => Some(self.tar),
            7 => Some(self.dcic),
            8 => Some(self.bad_vaddr),
            9 => Some(self.bdam),
            11 => Some(self.bpcm),
            12 => Some(self.sr),
            13 => Some(self.cause),
            14 => Some(self.epc),
            15 => Some(self.prid),
            // Garbage registers 16..=31 do not trap on PS1 hardware.
            16..=31 => Some(0),
            _ => None,
        }
    }

    /// Write a COP0 register (`0..=31`).
    #[inline]
    pub fn write(&mut self, reg: u8, value: u32) {
        match reg & 31 {
            3 => self.bpc = value,
            5 => self.bda = value,
            6 => self.tar = value,
            7 => self.dcic = value & 0xFF80_F03F,
            9 => self.bdam = value,
            11 => self.bpcm = value,
            12 => self.sr = value & SR_WRITE_MASK,
            // Only software interrupt bits 8..=9 are writable in Cause.
            13 => self.cause = (self.cause & !0x0300) | (value & 0x0300),
            _ => {}
        }
    }

    /// Execute `RFE` (Return From Exception): shift `SR[5:2]` right by 2 into `SR[3:0]`.
    #[inline]
    pub fn rfe(&mut self) {
        let mode = self.sr & 0x3F;
        self.sr = (self.sr & !0x0F) | ((mode >> 2) & 0x0F);
    }

    /// Push exception mode bits in `SR`: shift `SR[3:0]` left by 2 into `SR[5:2]` and clear `IEc`/`KUc`.
    #[inline]
    pub fn push_exception_mode(&mut self) {
        let mode = self.sr & 0x3F;
        self.sr = (self.sr & !0x3F) | ((mode << 2) & 0x3F);
    }

    /// Returns `true` when the CPU is in user mode (`SR.KUc == 1`).
    #[inline]
    pub fn in_user_mode(&self) -> bool {
        (self.sr & SR_KUC) != 0
    }

    /// Returns `true` when COP0 is usable in the current privilege mode.
    #[inline]
    pub fn cop0_usable(&self) -> bool {
        !self.in_user_mode() || (self.sr & SR_CU0) != 0
    }

    /// Returns `true` when COP2 (GTE) is enabled (`SR.CU2 == 1`).
    #[inline]
    pub fn cop2_usable(&self) -> bool {
        (self.sr & SR_CU2) != 0
    }

    /// Returns `true` when `SR.IsC` (Isolate Cache) is set.
    #[inline]
    pub fn cache_isolated(&self) -> bool {
        (self.sr & SR_ISC) != 0
    }

    /// Update hardware interrupt pending bit `Cause.IP2` (bit 10).
    #[inline]
    pub fn set_irq_pending(&mut self, pending: bool) {
        if pending {
            self.cause |= CAUSE_IP2;
        } else {
            self.cause &= !CAUSE_IP2;
        }
    }

    /// Returns `true` if an unmasked hardware or software interrupt should fire now.
    #[inline]
    pub fn interrupt_ready(&self) -> bool {
        (self.sr & SR_IEC) != 0 && ((self.sr & self.cause) & 0xFF00) != 0
    }
}

forge_state::state_struct!(Cop0 {
    bpc,
    bda,
    tar,
    dcic,
    bad_vaddr,
    bdam,
    bpcm,
    sr,
    cause,
    epc,
    prid
});

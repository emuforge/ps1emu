//! 4 KiB direct-mapped instruction cache (256 lines x 4 words) and internal
//! BIU/Cache Control register (`0xFFFE_0130`).
//!
//! Each cache line also stores pre-decoded [`DecodedInstr`] entries alongside its
//! raw instruction words so cache hits skip opcode decoding completely. The
//! decoded entries are derived data excluded from `forge-state` serialization
//! and rebuilt automatically on state load and reset.
//!
//! Facts from `psx-spx` (`stable` commit `6d7d1bc1`), Memory Map (i-Cache) and
//! Memory Control (`FFFE0130h`).

use crate::Bus;
use crate::decode::DecodedInstr;

/// Number of direct-mapped cache lines (`256 * 16 bytes = 4 KiB`).
pub const ICACHE_LINES: usize = 256;

/// Number of direct-mapped L2 pre-decoded lines (`4096 * 16 bytes = 64 KiB` of PS1 code).
const L2_DECODE_LINES: usize = 4096;

/// BIU/Cache Control register bit 2: tag test mode (when `SR.IsC` is set, writes target tags).
const CACHE_CTRL_TAG_TEST: u32 = 1 << 2;
/// BIU/Cache Control register bit 11: instruction cache enable (`IS1`).
const CACHE_CTRL_ICACHE_ENABLE: u32 = 1 << 11;

/// Single 16-byte (4-word) instruction cache line with embedded pre-decoded entries.
///
/// Padded and aligned to 64 bytes so every 4-word PlayStation I-cache line sits
/// in a single host L1 cache line and indexes with a shift (`line_idx << 6`).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
pub(crate) struct CacheLine {
    /// Physical tag (`phys_addr & 0xFFFF_F000`).
    pub(crate) tag: u32,
    /// Per-word valid bitmask (bits 0..=3 correspond to words 0..=3).
    pub(crate) valid: u8,
    /// Pre-decoded instruction entries mirroring `words` (not serialized).
    pub(crate) decoded: [DecodedInstr; 4],
    /// Cached 32-bit instruction words.
    pub(crate) words: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<CacheLine>() == 64);
const _: () = assert!(core::mem::offset_of!(CacheLine, tag) == 0);
const _: () = assert!(core::mem::offset_of!(CacheLine, valid) == 4);
const _: () = assert!(core::mem::offset_of!(CacheLine, words) == 40);

/// Self-validating L2 pre-decoded cache line holding up to 4 decoded instructions
/// alongside their raw words and physical 16-byte base address.
///
/// Excluded from `forge-state` serialization; cleared on reset and state load.
/// Every L2 hit checks `base_addr`, `valid`, and the freshly fetched raw words,
/// so self-modifying code, DMA overwrites, and MMIO never see stale decodes.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
struct L2DecodeLine {
    /// Physical 16-byte-aligned base address (`phys_addr & !0xF`).
    base_addr: u32,
    /// Per-word valid bitmask (bits 0..=3 correspond to words 0..=3).
    valid: u8,
    /// Pre-decoded instruction entries mirroring `words`.
    decoded: [DecodedInstr; 4],
    /// Raw 32-bit instruction words last decoded for `base_addr`.
    words: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<L2DecodeLine>() == 64);

/// PlayStation R3000A 4 KiB instruction cache and BIU/Cache Control register.
#[derive(Clone, Debug)]
pub struct ICache {
    pub(crate) lines: Box<[CacheLine; ICACHE_LINES]>,
    l2: Box<[L2DecodeLine; L2_DECODE_LINES]>,
    /// Internal `0xFFFE_0130` BIU/Cache Configuration register.
    pub control: u32,
    /// Per-line bitmask of L1 lines refilled by a native JIT whose derived `decoded` entries
    /// need lazy synchronization before interpreter execution.
    decoded_dirty: [u64; 4],
    any_decoded_dirty: bool,
}

impl Default for ICache {
    fn default() -> Self {
        Self::new()
    }
}

impl ICache {
    /// Allocate and reset the instruction cache.
    pub fn new() -> Self {
        Self {
            lines: vec![CacheLine::default(); ICACHE_LINES]
                .into_boxed_slice()
                .try_into()
                .expect("exact I-cache size"),
            l2: vec![L2DecodeLine::default(); L2_DECODE_LINES]
                .into_boxed_slice()
                .try_into()
                .expect("exact L2 decode cache size"),
            control: 0,
            decoded_dirty: [0; 4],
            any_decoded_dirty: false,
        }
    }

    /// Clear all cache lines, the derived L2 decode cache, and cache control.
    pub fn reset(&mut self) {
        self.lines.fill(CacheLine::default());
        self.l2.fill(L2DecodeLine::default());
        self.control = 0;
        self.decoded_dirty = [0; 4];
        self.any_decoded_dirty = false;
    }

    /// Clear L1 cache lines and cache control (for BIOS `FlushCache`), keeping
    /// the self-validating L2 decode cache intact.
    ///
    /// Every L1 refill validates freshly fetched bus words against `l2.words`,
    /// so stale L2 entries can never produce incorrect instructions.
    pub fn flush_l1(&mut self) {
        self.lines.fill(CacheLine::default());
        self.control = 0;
        self.decoded_dirty = [0; 4];
        self.any_decoded_dirty = false;
    }

    /// Rebuild all derived pre-decoded instruction entries from the raw cached words
    /// and clear the derived L2 decode cache.
    ///
    /// Called automatically when loading a `forge-state` savestate.
    pub fn rebuild_decoded(&mut self) {
        for line in self.lines.iter_mut() {
            for i in 0..4 {
                line.decoded[i] = DecodedInstr::decode(line.words[i]);
            }
        }
        self.l2.fill(L2DecodeLine::default());
        self.decoded_dirty = [0; 4];
        self.any_decoded_dirty = false;
    }

    /// Returns `true` when the instruction cache is enabled (`FFFE0130h` bit 11).
    #[inline(always)]
    pub fn enabled(&self) -> bool {
        (self.control & CACHE_CTRL_ICACHE_ENABLE) != 0
    }

    /// Raw pointer to the 256 x 64-byte `CacheLine` array (`tag: u32` at offset 0, `valid: u8`
    /// at offset 4, `words: [u32; 4]` at offset 40) for fast inline checks/refills from a native JIT.
    #[inline(always)]
    pub fn lines_ptr(&self) -> *const u8 {
        self.lines.as_ptr().cast::<u8>()
    }

    /// Mutable raw pointer to the 32-byte (`256`-bit) `decoded_dirty` bitmask updated inline
    /// when a native JIT refills a cache line without decoding `DecodedInstr` entries.
    #[inline(always)]
    pub fn decoded_dirty_ptr(&mut self) -> *mut u8 {
        self.decoded_dirty.as_mut_ptr().cast::<u8>()
    }

    /// Return the currently cached instruction word at `phys_addr` if present and valid in L1,
    /// without triggering a refill (used by a native JIT to detect stale L1-vs-RAM mismatches).
    #[inline(always)]
    pub fn peek_line_word(&self, phys_addr: u32) -> Option<u32> {
        let line = &self.lines[((phys_addr >> 4) & 0xFF) as usize];
        let wi = ((phys_addr >> 2) & 3) as usize;
        let tag = phys_addr & 0xFFFF_F000;
        if line.tag == tag && (line.valid & (1u8 << wi)) != 0 { Some(line.words[wi]) } else { None }
    }

    /// Refill a missed instruction cache line directly from Main RAM without decoding
    /// `DecodedInstr` entries (deferring decoding until an interpreter fallback actually runs),
    /// returning the extra stall cycles beyond the base 1-cycle fetch cost (`cost - 1`).
    #[inline]
    pub fn jit_miss_refill_ram(&mut self, phys_addr: u32, ram: &[u8]) -> u32 {
        let line_idx = ((phys_addr >> 4) & 0xFF) as usize;
        let word_idx = ((phys_addr >> 2) & 3) as usize;
        let tag = phys_addr & 0xFFFF_F000;
        let line_mask = ((ram.len() - 1) as u32) & !0xF;
        let base = (phys_addr & line_mask) as usize;
        let line = &mut self.lines[line_idx];

        let fill_start = if line.tag == tag { 0 } else { word_idx };
        let extra = if fill_start == 0 {
            line.tag = tag;
            line.valid = 0x0F;
            let bytes = &ram[base..base + 16];
            line.words[0] = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            line.words[1] = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            line.words[2] = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
            line.words[3] = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
            6
        } else {
            line.tag = tag;
            line.valid = (0x0Fu8 << fill_start) & 0x0F;
            for (i, slot) in line.words.iter_mut().enumerate().skip(fill_start) {
                let off = base + (i << 2);
                *slot = u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
            }
            2 + (4 - fill_start) as u32
        };
        self.decoded_dirty[line_idx >> 6] |= 1u64 << (line_idx & 63);
        self.any_decoded_dirty = true;
        extra
    }

    /// Synchronize derived `DecodedInstr` entries for the single L1 line containing `phys_addr`
    /// if it was refilled by a native JIT without decoding.
    #[inline(always)]
    pub fn sync_line_if_dirty(&mut self, phys_addr: u32) {
        let line_idx = ((phys_addr >> 4) & 0xFF) as usize;
        let w = line_idx >> 6;
        let bit = 1u64 << (line_idx & 63);
        if (self.decoded_dirty[w] & bit) == 0 {
            return;
        }
        self.decoded_dirty[w] &= !bit;
        let line = &mut self.lines[line_idx];
        let valid = line.valid;
        if valid != 0 {
            let base_addr = line.tag | ((line_idx as u32) << 4);
            let l2 = &mut self.l2[((base_addr >> 4) & (L2_DECODE_LINES as u32 - 1)) as usize];
            let fill_start = valid.trailing_zeros() as usize;
            if fill_start < 4 {
                Self::decode_words_with_l2(l2, line, base_addr, fill_start);
            }
        }
    }

    /// Synchronize derived `DecodedInstr` entries for all L1 cache lines refilled by a native JIT.
    #[inline]
    pub fn sync_decoded_if_dirty(&mut self) {
        self.any_decoded_dirty = false;
        for w in 0..4 {
            let mut mask = self.decoded_dirty[w];
            if mask == 0 {
                continue;
            }
            self.decoded_dirty[w] = 0;
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                let line_idx = (w << 6) | b;
                let line = &mut self.lines[line_idx];
                let valid = line.valid;
                if valid != 0 {
                    let base_addr = line.tag | ((line_idx as u32) << 4);
                    let l2 =
                        &mut self.l2[((base_addr >> 4) & (L2_DECODE_LINES as u32 - 1)) as usize];
                    let fill_start = valid.trailing_zeros() as usize;
                    if fill_start < 4 {
                        Self::decode_words_with_l2(l2, line, base_addr, fill_start);
                    }
                }
                mask &= mask - 1;
            }
        }
    }

    /// Populate `line.decoded[fill_start..4]` from `line.words[fill_start..4]`,
    /// reusing verified entries from the L2 pre-decoded line cache whenever raw
    /// instruction words match.
    #[inline(always)]
    fn decode_words_with_l2(
        l2: &mut L2DecodeLine,
        line: &mut CacheLine,
        base_addr: u32,
        fill_start: usize,
    ) {
        if fill_start == 0 {
            if l2.base_addr == base_addr && l2.valid == 0x0F && l2.words == line.words {
                line.decoded = l2.decoded;
                return;
            }
            if l2.base_addr != base_addr {
                l2.base_addr = base_addr;
                l2.valid = 0x0F;
                for i in 0..4 {
                    let word = line.words[i];
                    let d = DecodedInstr::decode(word);
                    l2.words[i] = word;
                    l2.decoded[i] = d;
                    line.decoded[i] = d;
                }
                return;
            }
            for i in 0..4 {
                let word = line.words[i];
                let bit = 1u8 << i;
                if (l2.valid & bit) != 0 && l2.words[i] == word {
                    line.decoded[i] = l2.decoded[i];
                } else {
                    let d = DecodedInstr::decode(word);
                    l2.words[i] = word;
                    l2.decoded[i] = d;
                    l2.valid |= bit;
                    line.decoded[i] = d;
                }
            }
        } else {
            if l2.base_addr != base_addr {
                l2.base_addr = base_addr;
                l2.valid = 0;
            }
            for i in fill_start..4 {
                let word = line.words[i];
                let bit = 1u8 << i;
                if (l2.valid & bit) != 0 && l2.words[i] == word {
                    line.decoded[i] = l2.decoded[i];
                } else {
                    let d = DecodedInstr::decode(word);
                    l2.words[i] = word;
                    l2.decoded[i] = d;
                    l2.valid |= bit;
                    line.decoded[i] = d;
                }
            }
        }
    }

    /// Fetch a 32-bit instruction word from a cacheable physical address (`KUSEG`/`KSEG0`).
    ///
    /// Returns `(opcode, cycle_cost)`.
    #[inline]
    pub fn fetch<F>(&mut self, phys_addr: u32, mut read_word: F) -> (u32, u32)
    where
        F: FnMut(u32) -> u32,
    {
        if !self.enabled() {
            return (read_word(phys_addr), 4);
        }

        let line_idx = ((phys_addr >> 4) & 0xFF) as usize;
        let word_idx = ((phys_addr >> 2) & 3) as usize;
        let tag = phys_addr & 0xFFFF_F000;
        let line = &mut self.lines[line_idx];

        if line.tag == tag && (line.valid & (1 << word_idx)) != 0 {
            return (line.words[word_idx], 1);
        }

        // Fill sequentially from `word_idx` to the end of the 4-word line.
        // If the tag matched but the requested word was invalid, refill all 4 words.
        let fill_start = if line.tag == tag { 0 } else { word_idx };
        let base_addr = phys_addr & !0xF;
        let l2 = &mut self.l2[((base_addr >> 4) & (L2_DECODE_LINES as u32 - 1)) as usize];
        if fill_start == 0 {
            line.tag = tag;
            line.valid = 0x0F;
            line.words[0] = read_word(base_addr);
            line.words[1] = read_word(base_addr + 4);
            line.words[2] = read_word(base_addr + 8);
            line.words[3] = read_word(base_addr + 12);
            Self::decode_words_with_l2(l2, line, base_addr, 0);
            (line.words[word_idx], 7)
        } else {
            line.tag = tag;
            line.valid = (0x0Fu8 << fill_start) & 0x0F;
            for (i, slot) in line.words.iter_mut().enumerate().skip(fill_start) {
                *slot = read_word(base_addr + ((i as u32) << 2));
            }
            Self::decode_words_with_l2(l2, line, base_addr, fill_start);
            let filled = (4 - fill_start) as u32;
            (line.words[word_idx], 3 + filled)
        }
    }

    /// Fetch and decode one uncached instruction (`KSEG1` ROM or uncached RAM) using the
    /// self-validating L2 decode cache without modifying hardware L1 I-cache state.
    #[inline(always)]
    pub(crate) fn fetch_uncached_decoded<B: Bus>(
        &mut self,
        phys_addr: u32,
        bus: &mut B,
    ) -> DecodedInstr {
        let word = bus.fetch32(phys_addr);
        let base_addr = phys_addr & !0xF;
        let word_idx = ((phys_addr >> 2) & 3) as usize;
        let bit = 1u8 << word_idx;
        let l2 = &mut self.l2[((base_addr >> 4) & (L2_DECODE_LINES as u32 - 1)) as usize];
        if l2.base_addr == base_addr && (l2.valid & bit) != 0 && l2.words[word_idx] == word {
            return l2.decoded[word_idx];
        }
        let d = DecodedInstr::decode(word);
        if l2.base_addr != base_addr {
            l2.base_addr = base_addr;
            l2.valid = bit;
        } else {
            l2.valid |= bit;
        }
        l2.words[word_idx] = word;
        l2.decoded[word_idx] = d;
        d
    }

    /// Refill a missed cache line and return `(decoded_instr, cycle_cost)`.
    ///
    /// Separated as `#[cold]` so the hot cache-hit path inside the CPU loop stays
    /// compact and keeps registers unspilled.
    #[cold]
    #[inline(never)]
    pub(crate) fn refill_decoded<B: Bus>(
        &mut self,
        phys_addr: u32,
        bus: &mut B,
    ) -> (DecodedInstr, u32) {
        let line_idx = ((phys_addr >> 4) & 0xFF) as usize;
        let word_idx = ((phys_addr >> 2) & 3) as usize;
        let tag = phys_addr & 0xFFFF_F000;
        let base_addr = phys_addr & !0xF;
        let line = &mut self.lines[line_idx];
        let l2 = &mut self.l2[((base_addr >> 4) & (L2_DECODE_LINES as u32 - 1)) as usize];

        let fill_start = if line.tag == tag { 0 } else { word_idx };
        if fill_start == 0 {
            line.tag = tag;
            line.valid = 0x0F;
            line.words = bus.fetch_line4(base_addr);
            Self::decode_words_with_l2(l2, line, base_addr, 0);
            (line.decoded[word_idx], 7)
        } else {
            line.tag = tag;
            line.valid = (0x0Fu8 << fill_start) & 0x0F;
            for (i, slot) in line.words.iter_mut().enumerate().skip(fill_start) {
                *slot = bus.fetch32(base_addr + ((i as u32) << 2));
            }
            Self::decode_words_with_l2(l2, line, base_addr, fill_start);
            let filled = (4 - fill_start) as u32;
            (line.decoded[word_idx], 3 + filled)
        }
    }

    /// Fetch a pre-decoded instruction from a cacheable physical address (`KUSEG`/`KSEG0`),
    /// handling both enabled and disabled I-cache states.
    #[inline]
    pub(crate) fn fetch_decoded<B: Bus>(
        &mut self,
        phys_addr: u32,
        bus: &mut B,
    ) -> (DecodedInstr, u32) {
        if !self.enabled() {
            return (DecodedInstr::decode(bus.fetch32(phys_addr)), 4);
        }

        let line_idx = ((phys_addr >> 4) & 0xFF) as usize;
        let word_idx = ((phys_addr >> 2) & 3) as usize;
        let tag = phys_addr & 0xFFFF_F000;
        let line = &self.lines[line_idx];

        if line.tag == tag && (line.valid & (1 << word_idx)) != 0 {
            return (line.decoded[word_idx], 1);
        }

        self.refill_decoded(phys_addr, bus)
    }

    /// Handle a 32-bit isolated-cache write (`SR.IsC == 1`).
    ///
    /// When `TAG` (bit 2 of `0xFFFE_0130`) is set, writes invalidate/update the line tag;
    /// otherwise writes go directly to the cached word.
    #[inline]
    pub fn isolated_write(&mut self, phys_addr: u32, value: u32) {
        let line_idx = ((phys_addr >> 4) & 0xFF) as usize;
        let word_idx = ((phys_addr >> 2) & 3) as usize;
        let line = &mut self.lines[line_idx];

        if (self.control & CACHE_CTRL_TAG_TEST) != 0 {
            line.tag = phys_addr & 0xFFFF_F000;
            line.valid = (value & 0x0F) as u8;
        } else {
            // Data-only isolated write updates the cache word without altering valid bits.
            line.words[word_idx] = value;
            line.decoded[word_idx] = DecodedInstr::decode(value);
        }
    }

    /// Handle a 32-bit isolated-cache read (`SR.IsC == 1`).
    ///
    /// Returns `(value, hit)` where `hit` updates `SR.CM` (bit 19).
    #[inline]
    pub fn isolated_read(&self, phys_addr: u32) -> (u32, bool) {
        let line_idx = ((phys_addr >> 4) & 0xFF) as usize;
        let word_idx = ((phys_addr >> 2) & 3) as usize;
        let tag = phys_addr & 0xFFFF_F000;
        let line = &self.lines[line_idx];
        let hit = line.tag == tag && (line.valid & (1 << word_idx)) != 0;
        if (self.control & CACHE_CTRL_TAG_TEST) != 0 {
            (line.tag | u32::from(line.valid), hit)
        } else {
            (line.words[word_idx], hit)
        }
    }
}

forge_state::state_struct!(CacheLine { tag, valid, words } skip { decoded });

impl forge_state::Stateful for ICache {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        io.io(&mut self.lines);
        io.io(&mut self.control);
        if io.loading() {
            self.rebuild_decoded();
        }
    }
}

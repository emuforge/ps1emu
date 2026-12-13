//! 4 KiB direct-mapped instruction cache (256 lines x 4 words) and internal
//! BIU/Cache Control register (`0xFFFE_0130`).
//!
//! Facts from `psx-spx` (`stable` commit `6d7d1bc1`), Memory Map (i-Cache) and
//! Memory Control (`FFFE0130h`).

/// Number of direct-mapped cache lines (`256 * 16 bytes = 4 KiB`).
pub const ICACHE_LINES: usize = 256;

/// BIU/Cache Control register bit 2: tag test mode (when `SR.IsC` is set, writes target tags).
const CACHE_CTRL_TAG_TEST: u32 = 1 << 2;
/// BIU/Cache Control register bit 11: instruction cache enable (`IS1`).
const CACHE_CTRL_ICACHE_ENABLE: u32 = 1 << 11;

/// Single 16-byte (4-word) instruction cache line.
#[derive(Clone, Copy, Debug, Default)]
struct CacheLine {
    /// Physical tag (`phys_addr & 0xFFFF_F000`).
    tag: u32,
    /// Per-word valid bitmask (bits 0..=3 correspond to words 0..=3).
    valid: u8,
    /// Cached 32-bit instruction words.
    words: [u32; 4],
}

/// PlayStation R3000A 4 KiB instruction cache and BIU/Cache Control register.
#[derive(Clone, Debug)]
pub struct ICache {
    lines: Box<[CacheLine; ICACHE_LINES]>,
    /// Internal `0xFFFE_0130` BIU/Cache Configuration register.
    pub control: u32,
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
            control: 0,
        }
    }

    /// Clear all cache lines and reset cache control.
    pub fn reset(&mut self) {
        self.lines.fill(CacheLine::default());
        self.control = 0;
    }

    /// Returns `true` when the instruction cache is enabled (`FFFE0130h` bit 11).
    #[inline]
    pub fn enabled(&self) -> bool {
        (self.control & CACHE_CTRL_ICACHE_ENABLE) != 0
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
        if line.tag != tag {
            line.tag = tag;
            line.valid = 0;
        }
        for i in fill_start..4 {
            line.words[i] = read_word(base_addr + ((i as u32) << 2));
            line.valid |= 1 << i;
        }
        let filled = (4 - fill_start) as u32;
        (line.words[word_idx], 3 + filled)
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

forge_state::state_struct!(CacheLine { tag, valid, words });
forge_state::state_struct!(ICache { lines, control });

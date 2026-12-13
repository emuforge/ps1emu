//! PlayStation 3 Root Counter Timers (`0x1F80_1100..=0x1F80_112F`).
//!
//! - Timer 0: System clock or GPU dotclock; HBlank sync modes.
//! - Timer 1: System clock or HBlank; VBlank sync modes.
//! - Timer 2: System clock or System clock / 8; stop/free-run sync modes.
//!
//! Timers run lazily by cycle delta and report their next target/overflow horizon
//! into the shared single-event scheduler.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Timers.

use crate::Irq;

/// Single 16-bit root counter timer.
#[derive(Clone, Debug)]
struct Timer {
    /// Timer index (`0`, `1`, or `2`).
    index: u8,
    /// Current 16-bit counter value.
    count: u16,
    /// Mode register (bits 0..=12).
    mode: u16,
    /// Target / compare register (`COMP`).
    target: u16,
    /// Last CPU cycle at which this timer was updated.
    last_cycle: u64,
    /// Fractional sub-tick accumulator (for Timer 2 `/8` or Timer 0 dotclock).
    sub_cycles: u64,
    /// `true` once a one-shot IRQ has already fired since the last mode write.
    irq_fired_once: bool,
    /// `true` while paused by sync mode (e.g. waiting for HBlank/VBlank).
    paused: bool,
    /// `true` when sync mode 3 has triggered and transitioned to free-run.
    sync3_triggered: bool,
}

impl Timer {
    fn new(index: u8) -> Self {
        Self {
            index,
            count: 0,
            mode: 1 << 10, // INTF = 1 (no IRQ active)
            target: 0,
            last_cycle: 0,
            sub_cycles: 0,
            irq_fired_once: false,
            paused: false,
            sync3_triggered: false,
        }
    }

    #[inline]
    const fn sync_enable(&self) -> bool {
        (self.mode & 1) != 0
    }

    #[inline]
    const fn sync_mode(&self) -> u16 {
        (self.mode >> 1) & 3
    }

    #[inline]
    const fn reset_on_target(&self) -> bool {
        (self.mode & (1 << 3)) != 0
    }

    #[inline]
    const fn irq_on_target(&self) -> bool {
        (self.mode & (1 << 4)) != 0
    }

    #[inline]
    const fn irq_on_overflow(&self) -> bool {
        (self.mode & (1 << 5)) != 0
    }

    #[inline]
    const fn irq_repeat(&self) -> bool {
        (self.mode & (1 << 6)) != 0
    }

    #[inline]
    const fn irq_toggle(&self) -> bool {
        (self.mode & (1 << 7)) != 0
    }

    /// Clock source field (`mode[9:8]`).
    #[inline]
    const fn clock_source(&self) -> u16 {
        (self.mode >> 8) & 3
    }

    /// Returns `true` if this timer is currently clocked from CPU cycles directly (or `/8` for T2).
    #[inline]
    const fn uses_sysclk(&self) -> bool {
        match self.index {
            0 => (self.clock_source() & 1) == 0,
            1 => (self.clock_source() & 1) == 0,
            _ => true,
        }
    }

    /// Returns `true` if Timer 2 is using `Sysclk / 8`.
    #[inline]
    const fn is_div8(&self) -> bool {
        self.index == 2 && (self.clock_source() & 2) != 0
    }

    /// Returns `true` if Timer 0 is using GPU dotclock (`clock_source` bit 0 == 1).
    #[inline]
    const fn is_dotclock(&self) -> bool {
        self.index == 0 && (self.clock_source() & 1) != 0
    }

    /// Returns `true` if Timer 1 is clocked by HBlank pulses (`clock_source` bit 0 == 1).
    #[inline]
    const fn is_hblank_clock(&self) -> bool {
        self.index == 1 && (self.clock_source() & 1) != 0
    }

    /// Advance the counter by `ticks` input ticks and return whether an IRQ edge occurred.
    fn advance_ticks(&mut self, mut ticks: u64) -> bool {
        if ticks == 0 || self.paused {
            return false;
        }
        let mut irq = false;

        while ticks > 0 {
            let cur = u64::from(self.count);
            let target = u64::from(self.target);

            // Determine next stopping point within `ticks`.
            let reset_target = self.reset_on_target();
            if reset_target && cur <= target && target > 0 {
                if cur == target {
                    // Already hit target on a prior step; the next tick wraps back to 0
                    // without firing a second target IRQ.
                    ticks -= 1;
                    self.count = 0;
                    continue;
                }
                let to_hit = target - cur;
                if ticks < to_hit {
                    self.count = (cur + ticks) as u16;
                    break;
                }
                // Reached target!
                self.mode |= 1 << 11; // EQUF
                if target == 0xFFFF {
                    self.mode |= 1 << 12; // OVFF
                }
                if self.irq_on_target() || (target == 0xFFFF && self.irq_on_overflow()) {
                    irq |= self.trigger_irq();
                }
                if ticks == to_hit {
                    self.count = self.target;
                    break;
                }
                // Next tick resets to 0.
                ticks -= to_hit + 1;
                self.count = 0;
                continue;
            }

            // Distance to target match (if counter is strictly below target, or target == 0 on wrap).
            let dist_target = if cur < target {
                target - cur
            } else if cur == target {
                0x1_0000
            } else {
                0x1_0000 - cur + target
            };
            let dist_ovfl = 0xFFFF - cur;

            // Free-running to 0xFFFF wrap (or cur > target with ZRET set).
            if cur < target && ticks >= dist_target && dist_target <= dist_ovfl {
                self.count = self.target;
                self.mode |= 1 << 11; // EQUF
                if self.irq_on_target() {
                    irq |= self.trigger_irq();
                }
                ticks -= dist_target;
                continue;
            }

            if cur == 0xFFFF {
                // Already hit 0xFFFF on a prior step; the next tick wraps back to 0
                // without firing a second overflow IRQ.
                ticks -= 1;
                self.count = 0;
                if self.target == 0 {
                    self.mode |= 1 << 11; // EQUF
                    if self.irq_on_target() {
                        irq |= self.trigger_irq();
                    }
                }
                continue;
            }

            if ticks <= dist_ovfl {
                self.count = (cur + ticks) as u16;
                if self.count == 0xFFFF {
                    self.mode |= 1 << 12; // OVFF
                    if self.irq_on_overflow() {
                        irq |= self.trigger_irq();
                    }
                }
                break;
            }

            // Crosses 0xFFFF -> 0x0000.
            self.mode |= 1 << 12; // OVFF
            if self.irq_on_overflow() {
                irq |= self.trigger_irq();
            }
            ticks -= dist_ovfl + 1;
            self.count = 0;
            if self.target == 0 {
                self.mode |= 1 << 11; // EQUF
                if self.irq_on_target() {
                    irq |= self.trigger_irq();
                }
            }
        }

        irq
    }

    fn trigger_irq(&mut self) -> bool {
        if !self.irq_repeat() && self.irq_fired_once {
            return false;
        }
        self.irq_fired_once = true;

        if self.irq_toggle() {
            // Toggle mode: invert INTF (bit 10); IRQ edge fires on 1 -> 0 transition.
            let was_high = (self.mode & (1 << 10)) != 0;
            self.mode ^= 1 << 10;
            was_high
        } else {
            // Pulse mode: brief low pulse -> always assert edge, INTF returns to 1.
            self.mode |= 1 << 10;
            true
        }
    }

    /// Update this timer from `self.last_cycle` to `now` (CPU cycles).
    fn catch_up(&mut self, now: u64, dotclock_div: u64) -> bool {
        let delta = now.saturating_sub(self.last_cycle);
        self.last_cycle = now;
        if delta == 0 || self.paused || self.is_hblank_clock() {
            return false;
        }

        if self.is_div8() {
            let total = self.sub_cycles + delta;
            let ticks = total >> 3;
            self.sub_cycles = total & 7;
            self.advance_ticks(ticks)
        } else if self.is_dotclock() {
            // Approximate dotclock ratio: GPU clock (~53.693 MHz) / dotclock_div vs CPU (33.8688 MHz).
            // Ratio = 11 / (7 * dotclock_div) CPU cycles per dot? Actually GPU/CPU = 11/7 (~1.585),
            // so dotclock ticks = delta * 11 / (7 * dotclock_div).
            let num = self.sub_cycles + delta * 11;
            let denom = 7 * dotclock_div.max(4);
            let ticks = num / denom;
            self.sub_cycles = num % denom;
            self.advance_ticks(ticks)
        } else if self.uses_sysclk() {
            self.advance_ticks(delta)
        } else {
            false
        }
    }

    /// Compute the earliest CPU cycle at which this timer could raise an IRQ.
    fn next_irq_cycle(&self, dotclock_div: u64) -> u64 {
        if self.paused || self.is_hblank_clock() {
            return u64::MAX;
        }
        if !self.irq_on_target() && !self.irq_on_overflow() {
            return u64::MAX;
        }
        if !self.irq_repeat() && self.irq_fired_once {
            return u64::MAX;
        }

        let cur = u64::from(self.count);
        let target = u64::from(self.target);
        let mut ticks_needed = u64::MAX;

        if self.irq_on_target() {
            let d = if cur < target {
                target - cur
            } else if self.reset_on_target() && target > 0 {
                if cur == target { target + 1 } else { 0x1_0000 - cur + target }
            } else {
                0x1_0000 - cur + target
            };
            ticks_needed = ticks_needed.min(d.max(1));
        }
        if self.irq_on_overflow() && (!self.reset_on_target() || target == 0 || cur > target) {
            let d = if cur < 0xFFFF { 0xFFFF - cur } else { 0x1_0000 };
            ticks_needed = ticks_needed.min(d.max(1));
        }

        if ticks_needed == u64::MAX {
            return u64::MAX;
        }

        let cpu_cycles = if self.is_div8() {
            ticks_needed.saturating_mul(8).saturating_sub(self.sub_cycles)
        } else if self.is_dotclock() {
            let denom = 7 * dotclock_div.max(4);
            ticks_needed.saturating_mul(denom).div_ceil(11)
        } else {
            ticks_needed
        };
        self.last_cycle.saturating_add(cpu_cycles.max(1))
    }

    fn write_mode(&mut self, val: u16, in_blank: bool) {
        // Writing MODE clears bits 11..12, sets bit 10 (INTF=1), resets COUNT to 0,
        // and rearms one-shot IRQ.
        self.mode = (val & 0x03FF) | (1 << 10);
        self.count = 0;
        self.sub_cycles = 0;
        self.irq_fired_once = false;
        self.sync3_triggered = false;

        if self.sync_enable() {
            self.paused = match (self.index, self.sync_mode()) {
                (2, 0 | 3) => true,
                (2, _) => false,
                (_, 0) => in_blank,
                (_, 1) => false,
                (_, 2) => !in_blank,
                (_, 3) => true,
                _ => false,
            };
        } else {
            self.paused = false;
        }
    }

    fn on_blank_start(&mut self) {
        if !self.sync_enable() || self.index == 2 {
            return;
        }
        match self.sync_mode() {
            0 => self.paused = true,
            1 => self.count = 0,
            2 => {
                self.count = 0;
                self.paused = false;
            }
            3 if !self.sync3_triggered => {
                self.sync3_triggered = true;
                self.paused = false;
            }
            _ => {}
        }
    }

    fn on_blank_end(&mut self) {
        if !self.sync_enable() || self.index == 2 {
            return;
        }
        match self.sync_mode() {
            0 => self.paused = false,
            2 => self.paused = true,
            _ => {}
        }
    }
}

/// All three PlayStation root counters.
#[derive(Clone, Debug)]
pub struct Timers {
    timers: [Timer; 3],
    in_hblank: bool,
    in_vblank: bool,
    dotclock_div: u64,
    pending_irqs: u16,
}

forge_state::state_struct!(Timer {
    index,
    count,
    mode,
    target,
    last_cycle,
    sub_cycles,
    irq_fired_once,
    paused,
    sync3_triggered,
});
forge_state::state_struct!(Timers { timers, in_hblank, in_vblank, dotclock_div, pending_irqs });

impl Default for Timers {
    fn default() -> Self {
        Self::new()
    }
}

impl Timers {
    /// Create reset root counters 0, 1, and 2.
    pub fn new() -> Self {
        Self {
            timers: [Timer::new(0), Timer::new(1), Timer::new(2)],
            in_hblank: false,
            in_vblank: false,
            dotclock_div: 8, // default 320px horizontal dotclock divider
            pending_irqs: 0,
        }
    }

    /// Reset all timers to power-on state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Update the active GPU horizontal dotclock divider (`4`, `5`, `7`, `8`, or `10`).
    #[inline]
    pub fn set_dotclock_div(&mut self, div: u64) {
        self.dotclock_div = div.max(4);
    }

    /// Catch up all timers to CPU cycle `now`.
    pub fn catch_up(&mut self, now: u64) {
        let div = self.dotclock_div;
        for (i, t) in self.timers.iter_mut().enumerate() {
            if t.catch_up(now, div) {
                self.pending_irqs |= timer_irq(i).mask();
            }
        }
    }

    /// Earliest CPU cycle at which any timer could assert an IRQ.
    pub fn next_event(&self) -> u64 {
        let div = self.dotclock_div;
        self.timers[0]
            .next_irq_cycle(div)
            .min(self.timers[1].next_irq_cycle(div))
            .min(self.timers[2].next_irq_cycle(div))
    }

    /// Notify timers of a combined zero-width HBlank pulse at `now`.
    ///
    /// Equivalent to calling [`Timers::on_hblank_start`] followed immediately by
    /// [`Timers::on_hblank_end`] at the same cycle, without a redundant second catch-up.
    #[inline]
    pub fn on_hblank(&mut self, now: u64) {
        self.catch_up(now);
        self.timers[0].on_blank_start();
        if self.timers[1].is_hblank_clock() && self.timers[1].advance_ticks(1) {
            self.pending_irqs |= Irq::Timer1.mask();
        }
        self.in_hblank = false;
        self.timers[0].on_blank_end();
    }

    /// Notify timers of an HBlank start edge at `now`.
    pub fn on_hblank_start(&mut self, now: u64) {
        self.catch_up(now);
        self.in_hblank = true;
        self.timers[0].on_blank_start();
        if self.timers[1].is_hblank_clock() && self.timers[1].advance_ticks(1) {
            self.pending_irqs |= Irq::Timer1.mask();
        }
    }

    /// Notify timers of an HBlank end edge at `now`.
    pub fn on_hblank_end(&mut self, now: u64) {
        self.catch_up(now);
        self.in_hblank = false;
        self.timers[0].on_blank_end();
    }

    /// Notify timers of a VBlank start edge at `now`.
    pub fn on_vblank_start(&mut self, now: u64) {
        self.catch_up(now);
        self.in_vblank = true;
        self.timers[1].on_blank_start();
    }

    /// Notify timers of a VBlank end edge at `now`.
    pub fn on_vblank_end(&mut self, now: u64) {
        self.catch_up(now);
        self.in_vblank = false;
        self.timers[1].on_blank_end();
    }

    /// Read a timer register (`0x1F80_1100..=0x1F80_112F`, offset from `0x1F80_1100`).
    pub fn read32(&mut self, offset: u32, now: u64) -> u32 {
        let idx = ((offset >> 4) & 3) as usize;
        if idx >= 3 {
            return 0;
        }
        let div = self.dotclock_div;
        if self.timers[idx].catch_up(now, div) {
            self.pending_irqs |= timer_irq(idx).mask();
        }
        match offset & 0xC {
            0x0 => u32::from(self.timers[idx].count),
            0x4 => {
                let val = self.timers[idx].mode;
                // Bits 11 (EQUF) and 12 (OVFF) are cleared after reading MODE.
                self.timers[idx].mode &= !((1 << 11) | (1 << 12));
                u32::from(val)
            }
            0x8 => u32::from(self.timers[idx].target),
            _ => 0,
        }
    }

    /// Write a timer register (`0x1F80_1100..=0x1F80_112F`, offset from `0x1F80_1100`).
    pub fn write32(&mut self, offset: u32, value: u32, now: u64) {
        let idx = ((offset >> 4) & 3) as usize;
        if idx >= 3 {
            return;
        }
        let div = self.dotclock_div;
        if self.timers[idx].catch_up(now, div) {
            self.pending_irqs |= timer_irq(idx).mask();
        }
        match offset & 0xC {
            0x0 => {
                self.timers[idx].count = value as u16;
                self.timers[idx].sub_cycles = 0;
            }
            0x4 => {
                let in_blank = match idx {
                    0 => self.in_hblank,
                    1 => self.in_vblank,
                    _ => false,
                };
                self.timers[idx].write_mode(value as u16, in_blank);
            }
            0x8 => {
                self.timers[idx].target = value as u16;
            }
            _ => {}
        }
    }

    /// Drain pending Timer 0/1/2 IRQ bitmask (`I_STAT` bits 4..=6).
    #[inline]
    pub fn take_irqs(&mut self) -> u16 {
        core::mem::take(&mut self.pending_irqs)
    }

    /// Format a compact diagnostic summary of all three root counters.
    pub fn debug_summary(&self) -> String {
        format!(
            "timers: t0(cnt={:04X} mode={:04X} tgt={:04X} paused={}) t1(cnt={:04X} mode={:04X} tgt={:04X} paused={}) t2(cnt={:04X} mode={:04X} tgt={:04X} paused={})\n",
            self.timers[0].count,
            self.timers[0].mode,
            self.timers[0].target,
            self.timers[0].paused,
            self.timers[1].count,
            self.timers[1].mode,
            self.timers[1].target,
            self.timers[1].paused,
            self.timers[2].count,
            self.timers[2].mode,
            self.timers[2].target,
            self.timers[2].paused,
        )
    }
}

#[inline]
const fn timer_irq(idx: usize) -> Irq {
    match idx {
        0 => Irq::Timer0,
        1 => Irq::Timer1,
        _ => Irq::Timer2,
    }
}

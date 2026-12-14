//! Cycle-exact native x86_64 dynamic recompiler for the PlayStation MIPS R3000A CPU.
//!
//! Translates `KUSEG`/`KSEG0` Main RAM basic blocks directly into host x86_64 machine code
//! using `forge-jit-memory`, preserving exact R3000A load-delay slots, branch delay slots,
//! 4 KiB L1 instruction cache timing, multiply/divide stalls, GTE latencies, and self-modifying
//! code invalidation.
//!
//! On unsupported hosts (such as WebAssembly or non-x86_64/non-Unix targets), [`R3000Jit::new`]
//! returns `Err(...)` so callers fall back cleanly to the pure-Rust interpreter.
#![deny(unsafe_code)]

#[cfg(all(target_arch = "x86_64", unix))]
mod jit;
#[cfg(all(target_arch = "x86_64", unix))]
mod x64;

#[cfg(all(target_arch = "x86_64", unix))]
pub use jit::{JitStats, R3000Jit};

#[cfg(not(all(target_arch = "x86_64", unix)))]
mod stub {
    use ps1_r3000::Cpu;
    use ps1emu_core::{BusState, CpuRunner};

    /// Diagnostic counters for JIT profiling and testing.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct JitStats {
        /// Total basic blocks compiled.
        pub blocks_compiled: u64,
        /// Total 4 KiB page invalidations.
        pub page_invalidations: u64,
        /// Total full cache flushes.
        pub full_flushes: u64,
        /// Total interpreter fallback steps taken.
        pub interp_steps: u64,
    }

    /// Stub native JIT runner on unsupported host architectures.
    pub struct R3000Jit;

    impl R3000Jit {
        /// Always returns `Err` on targets without native x86_64 Unix JIT support.
        pub fn new() -> Result<Self, String> {
            Err("R3000A native JIT is only available on x86_64 Unix hosts".into())
        }

        /// Return diagnostic JIT statistics.
        #[must_use]
        pub fn stats(&self) -> JitStats {
            JitStats::default()
        }
    }

    impl CpuRunner for R3000Jit {
        fn run_until(&mut self, cpu: &mut Cpu, bus: &mut BusState, target_cycle: u64) {
            cpu.run_until(bus, target_cycle);
        }

        fn invalidate_all(&mut self) {}
    }
}

#[cfg(not(all(target_arch = "x86_64", unix)))]
pub use stub::{JitStats, R3000Jit};

/// Returns `true` when this host target supports the native R3000A JIT.
#[must_use]
pub const fn is_supported() -> bool {
    cfg!(all(target_arch = "x86_64", unix))
}

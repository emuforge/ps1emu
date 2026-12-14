# MIPS R3000A CPU (`ps1-r3000`)

The PlayStation main processor is a little-endian 32-bit MIPS R3000A (LSI LR33300 / Sony CXD8606CQ) clocked at `33_868_800 Hz` (`44_100 * 768`). `crates/ps1-r3000` implements the processor, its System Control Coprocessor (COP0), its 4 KiB direct-mapped instruction cache, and the monomorphized `Bus` trait.

## Sources

Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`, CPU Specifications and Memory Map). Instruction-level behavior is verified against all 55,000 test cases of `SingleStepTests/r3000` (MIT, commit `51e22744`), with unit tests covering COP0, exceptions, isolated cache flushes, and load/branch delay slots.

## What is emulated

- **MIPS I instruction set:** All integer ALU, shift, branch, jump, multiply/divide, load, store, unaligned load/store (`LWL`/`LWR`/`SWL`/`SWR`), `SYSCALL`, `BREAK`, COP0, and COP2 (`MFC2`/`CFC2`/`MTC2`/`CTC2`/`LWC2`/`SWC2`/`COP2`) instructions.
- **Load delay slot:** Loads (`LB`/`LBU`/`LH`/`LHU`/`LW`/`LWL`/`LWR`, `MFC0`, `MFC2`, `CFC2`) commit after the following instruction reads its operands. Writing or loading the same register in the delay slot cancels the pending load; `LWL` and `LWR` merge directly with a pending load targeting the same register.
- **Branch delay slot:** Branches and jumps update `next_pc` relative to the delay-slot PC (`pc` after pipeline advance), matching hardware behavior including back-to-back branches in a delay slot.
- **Multiply/divide edge cases and timing:** `DIV`/`DIVU` match hardware division-by-zero and `i32::MIN / -1` results without trapping. `MULT`/`MULTU` track operand-magnitude latency (6, 9, or 13 cycles) and `DIV`/`DIVU` track 36-cycle latency, stalling on `MFHI`/`MFLO` only if read before completion.
- **COP0 (`cop0.rs`):** `BPC`, `BDA`, `TAR`, `DCIC`, `BadVAddr`, `BDAM`, `BPCM`, `SR`, `Cause`, `EPC`, and `PRId` (`0x0000_0002`), `RFE`, exception vectors (`0x8000_0080` when `BEV = 0`, `0xBFC0_0180` when `BEV = 1`), `BD`/`BT`/`TAR` recording on delay-slot exceptions, and the PS1 hardware quirk where an external interrupt arriving at a COP2 command executes the GTE command while leaving `EPC` pointing to it.
- **4 KiB Instruction Cache (`icache.rs`):** 256 direct-mapped 4-word lines indexed by physical address bits `[11:4]` with per-word valid bits, sequential miss refill to end-of-line, internal `0xFFFE_0130` BIU/Cache Control register, and `SR.IsC` (Isolate Cache) tag/word reads and writes for `FlushCache`.
- **Address translation:** Branchless 8-entry mask lookup across `KUSEG`, `KSEG0`, `KSEG1`, and `KSEG2`, enforcing alignment checks and user-mode `KUSEG` bounds.

## Native x86_64 JIT (`ps1-r3000-jit`)

On x86_64 Unix hosts, `crates/ps1-r3000-jit` provides an optional cycle-exact dynamic recompiler built on `forge-jit-memory` that plugs into `ps1emu-core::System` through the `CpuRunner` trait (and is omitted from WebAssembly and unsupported hosts). It translates `KUSEG`/`KSEG0` Main RAM basic blocks into native x86_64 machine code while preserving every R3000A behavior listed above: load-delay slots (including `LWL`/`LWR` merging), branch delay slots, 4 KiB L1 instruction cache refill timing, multiply/divide stalls, GTE latencies, COP0 exceptions, and 2-level self-modifying code / DMA invalidation. Both unit parity tests (`crates/ps1-r3000-jit/tests/parity.rs`) and real-game runs verify 100% byte-for-byte identical output against `ps1-r3000::Cpu`.

## Known gaps and guesses

- **Bus wait-states and write queue:** Fetch costs currently model cache hit (1 cycle), uncached fetch (4 cycles), and cache miss fill (`3 + filled_words`), without yet modeling full DRAM page-hit/miss wait-states or the 4-entry CPU write queue stall timing.
- **COP0 hardware breakpoints (`DCIC`/`BPC`/`BDA`):** Registers are stored and readable/writable (used by games such as Soul Reaver as scratch storage), while active debug breakpoint trapping to `0x8000_0040` is not yet wired.
- **COP2 store delay:** `MTC2`/`CTC2` take effect immediately rather than after the 2-to-3 cycle hardware pipeline delay.

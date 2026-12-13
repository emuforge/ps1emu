# Geometry Transformation Engine (`ps1-gte`)

The PlayStation Geometry Transformation Engine (GTE) is attached to MIPS COP2 and performs fixed-point 3D matrix transforms, perspective projection, lighting, depth cueing, normal clipping, and Z averaging. `crates/ps1-gte` implements all 32 data registers, 32 control registers, and all 23 hardware commands in pure Rust.

## Sources

Hardware facts and formulas rest on `psx-spx` (`stable` commit `6d7d1bc1`), Geometry Transformation Engine (GTE). The 257-entry Unsigned Newton-Raphson (`UNR`) reciprocal table is generated at compile time from the published formula `max(0, (0x40000 / (i + 0x100) + 1) / 2 - 0x101)`.

## What is emulated

- **Data and control registers:** All 64 COP2 registers (`V0..V2`, `RGBC`, `OTZ`, `IR0..3`, `SXY0..2`/`SXYP` FIFO push, `SZ0..3` FIFO, `RGB0..2` FIFO, `RES1`, `MAC0..3`, `IRGB`/`ORGB` 15-bit/48-bit conversion, `LZCS`/`LZCR` leading sign-bit count, `RT`/`LLM`/`LCM` 3x3 matrices, `TR`/`BK`/`FC` vectors, `OFX`/`OFY`, `H` with CPU sign-extension read quirk, `DQA`/`DQB`, `ZSF3`/`ZSF4`, and `FLAG` with bit 31 error summary).
- **All 23 GTE commands:** `RTPS`, `RTPT`, `NCLIP`, `AVSZ3`, `AVSZ4`, `MVMVA`, `OP`, `SQR`, `DPCS`, `DPCT`, `INTPL`, `DCPL`, `NCS`, `NCT`, `NCCS`, `NCCT`, `NCDS`, `NCDT`, `CC`, `CDP`, `GPF`, and `GPL`, with exact hardware cycle durations.
- **Exact arithmetic and flags:** Per-addition 44-bit signed `MAC1..3` overflow detection and wrap, 32-bit `MAC0` overflow detection, `lm`-dependent `IR1..3` clamping (including the `RTPS`/`RTPT` `IR3` `FLAG.22` quirk), `SZ3`/`OTZ`, `SX2`/`SY2`, `IR0`, and Color FIFO clamping, plus the `MVMVA` `mx=3` garbage matrix and `cv=2` far-color hardware bugs.
- **UNR division:** Exact Unsigned Newton-Raphson division with `H >= 2 * SZ3` overflow detection (`FLAG.17`) and `0x1FFFF` clamping.

## Known gaps and guesses

- **Verification against `ps1-tests/gte/test-all`:** Pending the `ps1emu-dev` PS-X EXE sideloader in the next milestone; any remaining flag or bit-level discrepancies found by `test-all.exe` will be fixed and noted here.
- **Undefined GTE opcodes:** Unused command encodings (not among the 23 documented commands) currently execute as 1-cycle no-ops.

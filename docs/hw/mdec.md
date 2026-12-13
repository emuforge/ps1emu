# Macroblock Decoder (`ps1-mdec`)

The PlayStation MDEC (`0x1F80_1820` command/data, `0x1F80_1824` control/status) decompresses run-length encoded DCT macroblocks into 4-bit/8-bit monochrome (8x8) or 15-bit/24-bit RGB (16x16) bitmaps for full-motion video and compressed textures. `crates/ps1-mdec` implements the full decoder pipeline in pure Rust.

## Sources

Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Macroblock Decoder (MDEC).

Verified against `JaCzekanski/ps1-tests/mdec/*` (`build-158`):
- `4bit.exe` and `8bit.exe`: **99.99% exact pixel match** across 1024x512 VRAM.
- `frame-15bit-dma.exe`: **100.00% match within 1 LSB** (88.10% bit-exact) across all 524,288 VRAM pixels of the decoded 320x240 frame.

## What is emulated

- **Commands:** `MDEC(1)` Decode Macroblock(s) (`4bpp`, `8bpp`, `15bpp`, `24bpp`, signed/unsigned output, 15-bit STP flag), `MDEC(2)` Set Quantization Table(s) (64-byte Y and optional 64-byte Cr/Cb), `MDEC(3)` Set Scale Table (64 signed 16-bit IDCT entries), and `MDEC1` reset/DMA enable control bits.
- **RLE and dequantization:** 10-bit signed DC/AC decoding, leading/trailing `0xFE00` padding skip, end-of-block termination both on `k >= 64` and after filling `k == 63` (handling `0xF800` blocks with no trailing `0xFE00`), `q_scale == 0` direct mode (no zigzag/quant table), and 11-bit `[-1024, +1023]` saturation.
- **2D IDCT:** Full 2-pass matrix IDCT using the uploaded `MDEC(3)` scale table (top 13 bits) so custom scale tables work identically to standard JPEG matrices.
- **Color conversion and DMA0/DMA1:** Cr/Cb upsampling and fixed-point BT.601 YCbCr to RGB conversion with 9-bit signed clip and `[-128, +127]` saturation, paired with `DMA0` (`MDECin`) and `DMA1` (`MDECout`) auto-drain in `ps1emu-core`.

## Known gaps and guesses

- **CPU-read vs DMA1 block swizzle:** `emit_colored_macroblock` outputs macroblocks in 16x16 row order (matching DMA1's automatic swizzle). Direct CPU reads via `MDEC0` (`frame-15bit.exe`) on real hardware receive the four 8x8 Y1..Y4 sub-blocks sequentially.
- **IDCT / YCbCr rounding:** Hardware's exact intermediate rounding bits in the 2-pass IDCT and YCbCr matrix produce occasional 1-LSB differences on 15-bit output (`88.10%` exact, `100.00%` within 1 LSB).

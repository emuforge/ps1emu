# The hardware

A page for each part of the PlayStation and each format of its games, such as a processor,
the picture, sound, cartridges or discs, and controllers. So far only the BIOS has one, a stub. Each
one says what the part does, how ps1emu emulates it, where its facts are from, and what
is missing or a guess. Add it to `SUMMARY.md`, and list it here.

Facts from psx-spx come from its `stable` version at commit `6d7d1bc106a7e0b616b0330fe58401ab1ba57f0f`
([the caveat](../../ATTRIBUTION.md#a-caveat-about-psx-spx)).

- [MIPS R3000A CPU](cpu.md): `ps1-r3000`, the main processor, COP0, and 4 KiB instruction cache
- [Geometry Transformation Engine (GTE)](gte.md): `ps1-gte`, COP2 3D transform, lighting, and UNR division
- [DMA, Interrupts and Timers](dma-timers.md): `ps1emu-core` bus, 7-channel DMA, `I_STAT`/`I_MASK`, 3 root counters, and PS-X EXE sideloader
- [Graphics Processing Unit (GPU)](gpu.md): `ps1-gpu`, 1 MiB VRAM, GP0/GP1, and exact 1x software rasterizer
- [Sound Processing Unit (SPU)](spu.md): `ps1-spu`, 24 ADPCM voices, ADSR, noise, 22.05 kHz reverb, and DMA4
- [CD-ROM Drive (CXD1815Q)](cdrom.md): `ps1-cdrom`, host registers, commands, Mode 2 sectors, XA-ADPCM, CD-DA, and `forge-disc`
- [Controllers and Memory Cards (SIO0)](sio.md): `ps1emu-core` SIO0 serial protocol, Digital/DualShock controllers, and 128 KiB memory cards
- [Macroblock Decoder (MDEC)](mdec.md): `ps1-mdec`, RLE decode, 2D IDCT, and YCbCr to RGB conversion
- [The BIOS](bios.md): `ps1-bios`, the console's BIOS, written for ps1emu

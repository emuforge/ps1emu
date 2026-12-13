# Controllers and Memory Cards (SIO0)

PlayStation controllers and 128 KiB memory cards share the synchronous serial interface `SIO0` (`0x1F80_1040..=0x1F80_104E`), using a single `/CS` line per port (`Slot 1` / `Slot 2`) and an addressing first byte (`0x01` = controller, `0x81` = memory card) with `/ACK` pulses generating `IRQ7`.

## Hardware interface

- **Registers (`0x1F80_1040..=0x1F80_104E`):**
  - `0x1F80_1040` (`DR`): 8-bit TX write initiates a serial byte exchange; read pops from the 8-byte RX FIFO (16/32-bit reads preview upcoming FIFO bytes).
  - `0x1F80_1044` (`SR`): `TXRDY` (bit 0), `RXRDY` (bit 1), `TXU` idle (bit 2), `DSR` / `/ACK` asserted (bit 7), sticky `IRQ` (bit 9).
  - `0x1F80_1048` (`MR`): baud reload factor, character length, parity, clock polarity.
  - `0x1F80_104A` (`CR`): `TXEN` (bit 0), `DTR` / `/CS` (bit 1), `RXEN` single-byte strobe (bit 2), `ERRRST` / IRQ acknowledge (bit 4, ignored while `/ACK` is low), `INTRST` reset (bit 6), `DSRIEN` `/ACK` interrupt enable (bit 12), `PORT` select (bit 13: 0 = Slot 1, 1 = Slot 2).
  - `0x1F80_104E` (`BR`): baud reload value (standard `0x0088` = ~250 kHz).
- **Timing quirk:** Hardware and the PlayStation kernel wait ~100 cycles after writing `DR` before clearing old `IRQ7` flags and waiting for the new `/ACK` pulse. `SIO0` therefore schedules byte arrival (~500 cycles), `/ACK` assertion + `IRQ7` (~1,000 cycles), and `/ACK` release (~100 cycles later) into `BusState::next_event_cycle`. No `/ACK` is pulsed after the final byte of a packet.

## How `ps1emu-core` emulates it

Implemented in `crates/ps1emu-core/src/sio.rs` and wired into `crates/ps1emu-core/src/bus.rs`:

- **Digital Pad (`0x5A41`) and DualShock (`0x5A41` / `0x5A73`):** Supports standard button polling (`0x42`), active-low 16-bit button bitmasks, 4 analog axes (`RightX/Y`, `LeftX/Y`), DualShock config mode (`0x43`, ID `0x5AF3`), software analog LED toggle & lock (`0x44`), identity/actuator queries (`0x45`, `0x46`, `0x47`, `0x48`, `0x4C`), and rumble motor mapping (`0x4D`) + small/large motor state.
- **128 KiB Memory Cards (`0x81`):** Two slots backed by 128 KiB (`1024 x 128`-byte frame) storage initialized with a standard formatted header (`"MC"` + XOR checksum), 15 free directory frames (`0xA0`), 20 broken-sector entries, and backup header frame 63. Implements Read (`0x52`), Write (`0x57`) with XOR checksum verification and `flag` bit 3 clearing, and GetID (`0x53`), plus `dirty` tracking for persistence.
- **Direct byte/halfword MMIO routing:** `bus.rs` routes 8-bit and 16-bit reads/writes to `0x1F80_1040..=0x1F80_104E` directly without read-modify-write side effects on the RX FIFO.

## Sources of facts

- `psx-spx` (`stable` commit `6d7d1bc1`), Serial Interfaces (SIO) and Controllers and Memory Cards: register layout, `/ACK` pulse and `STAT.9` acknowledge rules, controller command packets (`0x42..0x4D`), memory card commands (`0x52`, `0x57`, `0x53`), `FLAG` bit 3 behavior, and 128 KiB directory/header format.

## Verification

- `cargo test -p ps1emu-core`: unit tests verifying full Digital Pad polling (ID, active-low buttons, `/ACK` + `IRQ7` suppression on final byte) and Memory Card frame read (`"MC"` header + checksum) and frame write roundtrip (verifying `flag` bit 3 clearing and `dirty` latch).

## Known gaps and guesses

- **Other peripherals:** Sony Mouse (`0x5A12`), Multitap (`0x5A80`), neGcon (`0x5A23`), and Lightguns (`IRQ10`) are not yet implemented.
- **SIO1 link cable (`0x1F80_1050..=0x1F80_105E`):** Stubbed with idle TX-ready status (`0x0005`); serial link cable networking is out of scope for initial NTSC-U bring-up.
- **Memory card late `/ACK` delay:** Read command byte 7 uses the standard `/ACK` timing rather than the ~31,000-cycle Sony flash-read pause; this will be added if any game checks exact flash latency.

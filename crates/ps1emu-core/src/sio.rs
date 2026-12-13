//! PlayStation SIO0 serial controller and 128 KiB memory card interface
//! (`0x1F80_1040..=0x1F80_104E`).
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), Serial
//! Interfaces (SIO) and Controllers and Memory Cards.

use std::collections::VecDeque;

/// Size of a standard PlayStation memory card image in bytes (128 KiB = 1024 x 128-byte frames).
pub const MEMCARD_BYTES: usize = 128 * 1024;
/// Number of 128-byte frames in a standard PlayStation memory card.
const MEMCARD_FRAMES: usize = MEMCARD_BYTES / 128;

/// Delay from writing `SIO0_DATA` until the 8-bit serial exchange finishes and lands in RX FIFO.
const SIO_BYTE_CYCLES: u64 = 500;
/// Delay from writing `SIO0_DATA` until the peripheral pulls `/ACK` low and raises `IRQ7`.
const SIO_ACK_CYCLES: u64 = 1_000;
/// Duration in CPU cycles that `/ACK` remains asserted (low, `STAT.7 = 1`).
const SIO_ACK_PULSE_CYCLES: u64 = 100;

/// Controller hardware type connected to a PlayStation port.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ControllerKind {
    /// No controller connected.
    None,
    /// Standard Digital Pad (`SCPH-1080`, ID `0x5A41`).
    Digital,
    /// DualShock Analog Controller (`SCPH-1200`, ID `0x5A41` digital / `0x5A73` analog).
    #[default]
    DualShock,
}

/// Digital button bit masks (active-low on the wire: `0 = pressed`, `1 = released`).
pub mod buttons {
    /// Select button (bit 0).
    pub const SELECT: u16 = 1 << 0;
    /// Left stick click L3 (bit 1, analog mode).
    pub const L3: u16 = 1 << 1;
    /// Right stick click R3 (bit 2, analog mode).
    pub const R3: u16 = 1 << 2;
    /// Start button (bit 3).
    pub const START: u16 = 1 << 3;
    /// D-pad Up (bit 4).
    pub const UP: u16 = 1 << 4;
    /// D-pad Right (bit 5).
    pub const RIGHT: u16 = 1 << 5;
    /// D-pad Down (bit 6).
    pub const DOWN: u16 = 1 << 6;
    /// D-pad Left (bit 7).
    pub const LEFT: u16 = 1 << 7;
    /// L2 shoulder button (bit 8).
    pub const L2: u16 = 1 << 8;
    /// R2 shoulder button (bit 9).
    pub const R2: u16 = 1 << 9;
    /// L1 shoulder button (bit 10).
    pub const L1: u16 = 1 << 10;
    /// R1 shoulder button (bit 11).
    pub const R1: u16 = 1 << 11;
    /// Triangle button (bit 12).
    pub const TRIANGLE: u16 = 1 << 12;
    /// Circle button (bit 13).
    pub const CIRCLE: u16 = 1 << 13;
    /// Cross button (bit 14).
    pub const CROSS: u16 = 1 << 14;
    /// Square button (bit 15).
    pub const SQUARE: u16 = 1 << 15;
}

/// State of a single PlayStation controller port.
#[derive(Clone, Debug)]
pub struct Controller {
    /// Connected controller model.
    pub kind: ControllerKind,
    /// Active-low 16-bit button state (`0xFFFF` = all buttons released).
    pub buttons: u16,
    /// Analog axes: `[right_x, right_y, left_x, left_y]`, centered at `0x80`.
    pub axes: [u8; 4],
    /// `true` when DualShock analog mode (red LED) is enabled.
    pub analog_mode: bool,
    /// `true` when software locked the Analog button via config command `0x44`.
    pub analog_locked: bool,
    /// `true` when inside DualShock config mode (`ID = 0x5AF3`).
    pub config_mode: bool,
    /// Rumble motor mapping configured by command `0x4D` (`0xFF` = disabled).
    motor_map: [u8; 6],
    /// Current right/small digital rumble motor state.
    pub small_motor: bool,
    /// Current left/large variable rumble motor intensity (`0..=255`).
    pub large_motor: u8,

    // Active packet state
    step: usize,
    cmd: u8,
    response: [u8; 9],
    response_len: usize,
    pending_config_exit: Option<bool>,
    pending_analog_mode: Option<(u8, u8)>,
}

impl Default for Controller {
    fn default() -> Self {
        Self::new(ControllerKind::DualShock)
    }
}

impl Controller {
    /// Create a controller with all buttons released and sticks centered.
    pub fn new(kind: ControllerKind) -> Self {
        Self {
            kind,
            buttons: 0xFFFF,
            axes: [0x80; 4],
            analog_mode: false,
            analog_locked: false,
            config_mode: false,
            motor_map: [0xFF; 6],
            small_motor: false,
            large_motor: 0,
            step: 0,
            cmd: 0,
            response: [0xFF; 9],
            response_len: 0,
            pending_config_exit: None,
            pending_analog_mode: None,
        }
    }

    /// Set or clear a button mask from [`buttons`].
    #[inline]
    pub fn set_button(&mut self, mask: u16, pressed: bool) {
        if pressed {
            self.buttons &= !mask;
        } else {
            self.buttons |= mask;
        }
    }

    /// Reset packet framing when `/CS` is deasserted.
    fn deselect(&mut self) {
        self.step = 0;
        self.cmd = 0;
        self.response_len = 0;
        self.pending_config_exit = None;
        self.pending_analog_mode = None;
    }

    /// Exchange one byte on the serial bus. Returns `(reply_byte, ack)`.
    fn transfer(&mut self, tx: u8) -> (u8, bool) {
        if self.kind == ControllerKind::None {
            return (0xFF, false);
        }

        if self.step == 0 {
            if tx != 0x01 {
                return (0xFF, false);
            }
            self.step = 1;
            return (0xFF, true);
        }

        if self.step == 1 {
            self.cmd = tx;
            if !self.prepare_response(tx) {
                self.deselect();
                return (0xFF, false);
            }
            let reply = self.response[1];
            self.step = 2;
            return (reply, self.step < self.response_len);
        }

        let idx = self.step;
        if idx >= self.response_len {
            return (0xFF, false);
        }

        // Capture command parameters arriving in later bytes.
        match self.cmd {
            0x42 => {
                // Rumble control bytes arrive at idx 3..=8 when unlocked via 0x4D.
                if (3..9).contains(&idx) {
                    match self.motor_map[idx - 3] {
                        0x00 => self.small_motor = (tx & 1) != 0,
                        0x01 => self.large_motor = tx,
                        _ => {}
                    }
                }
            }
            0x43 if idx == 3 => {
                self.pending_config_exit = Some(tx == 0x01);
            }
            0x44 => {
                if idx == 3 {
                    self.pending_analog_mode = Some((tx, 0));
                } else if idx == 4
                    && let Some((led, _)) = self.pending_analog_mode
                {
                    self.pending_analog_mode = Some((led, tx));
                }
            }
            0x46 if idx == 3 => {
                let tail: [u8; 4] = match tx {
                    0x00 => [0x01, 0x02, 0x00, 0x0A],
                    0x01 => [0x01, 0x01, 0x01, 0x14],
                    _ => [0x00; 4],
                };
                self.response[5..9].copy_from_slice(&tail);
            }
            0x4C if idx == 3 => {
                let val = match tx {
                    0x00 => 0x04,
                    0x01 => 0x07,
                    _ => 0x00,
                };
                self.response[6] = val;
            }
            0x4D if (3..9).contains(&idx) => {
                self.response[idx] = self.motor_map[idx - 3];
                self.motor_map[idx - 3] = tx;
            }
            _ => {}
        }

        let reply = self.response[idx];
        self.step += 1;
        let more = self.step < self.response_len;
        if !more {
            // Apply mode changes at the end of the packet.
            if let Some(enter_cfg) = self.pending_config_exit.take() {
                self.config_mode = enter_cfg;
            }
            if let Some((led, key)) = self.pending_analog_mode.take() {
                if led <= 1 {
                    self.analog_mode = led == 1;
                }
                self.analog_locked = (key & 0x03) == 0x03;
            }
        }
        (reply, more)
    }

    fn prepare_response(&mut self, cmd: u8) -> bool {
        self.response.fill(0x00);
        self.response[0] = 0xFF;
        self.response[2] = 0x5A;

        let is_dualshock = self.kind == ControllerKind::DualShock;
        let digital_buttons = if self.analog_mode || self.config_mode {
            self.buttons
        } else {
            // L3/R3 bits are always 1 (released) in digital mode.
            self.buttons | buttons::L3 | buttons::R3
        };

        if !self.config_mode {
            match cmd {
                0x42 | 0x43 => {
                    if cmd == 0x43 && !is_dualshock {
                        return false;
                    }
                    self.response[1] = if self.analog_mode && is_dualshock { 0x73 } else { 0x41 };
                    self.response[3] = (digital_buttons & 0xFF) as u8;
                    self.response[4] = (digital_buttons >> 8) as u8;
                    if self.analog_mode && is_dualshock {
                        self.response[5..9].copy_from_slice(&self.axes);
                        self.response_len = 9;
                    } else {
                        self.response_len = 5;
                    }
                    true
                }
                _ => false,
            }
        } else {
            self.response[1] = 0xF3;
            self.response_len = 9;
            match cmd {
                0x42 => {
                    self.response[3] = (digital_buttons & 0xFF) as u8;
                    self.response[4] = (digital_buttons >> 8) as u8;
                    self.response[5..9].copy_from_slice(&self.axes);
                    true
                }
                0x43 | 0x44 => true,
                0x45 => {
                    self.response[3..9].copy_from_slice(&[
                        0x01,
                        0x02,
                        u8::from(self.analog_mode),
                        0x02,
                        0x01,
                        0x00,
                    ]);
                    true
                }
                0x46 => {
                    self.response[5..9].copy_from_slice(&[0x01, 0x02, 0x00, 0x0A]);
                    true
                }
                0x47 => {
                    self.response[5..9].copy_from_slice(&[0x02, 0x00, 0x01, 0x00]);
                    true
                }
                0x48 => {
                    self.response[5..9].copy_from_slice(&[0x00, 0x00, 0x01, 0x00]);
                    true
                }
                0x4C => {
                    self.response[5..9].copy_from_slice(&[0x00, 0x04, 0x00, 0x00]);
                    true
                }
                0x4D => {
                    self.response[3..9].copy_from_slice(&self.motor_map);
                    true
                }
                _ => false,
            }
        }
    }
}

/// 128 KiB PlayStation Memory Card state (`0x81` serial protocol).
#[derive(Clone, Debug)]
pub struct MemoryCard {
    /// Raw 128 KiB card storage (1024 frames of 128 bytes).
    pub data: Box<[u8; MEMCARD_BYTES]>,
    /// Status flag byte (bit 3 = directory not yet written since insertion; cleared on write).
    pub flag: u8,
    /// `true` when any frame has been written since creation or last clear.
    pub dirty: bool,

    // Active packet state
    step: usize,
    cmd: u8,
    addr_msb: u8,
    addr_lsb: u8,
    prev_tx: u8,
    checksum: u8,
    write_buf: [u8; 128],
}

impl Default for MemoryCard {
    fn default() -> Self {
        Self::new_formatted()
    }
}

impl MemoryCard {
    /// Create a freshly formatted 128 KiB PlayStation memory card image.
    pub fn new_formatted() -> Self {
        let mut data: Box<[u8; MEMCARD_BYTES]> =
            vec![0u8; MEMCARD_BYTES].into_boxed_slice().try_into().expect("exact memory card size");
        Self::format_in_place(&mut data);
        Self {
            data,
            flag: 0x08,
            dirty: false,
            step: 0,
            cmd: 0,
            addr_msb: 0,
            addr_lsb: 0,
            prev_tx: 0,
            checksum: 0,
            write_buf: [0; 128],
        }
    }

    /// Create a memory card from an existing raw 128 KiB `.mcr` image.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != MEMCARD_BYTES {
            return None;
        }
        let mut card = Self::new_formatted();
        card.data.copy_from_slice(bytes);
        Some(card)
    }

    /// Format raw memory card storage with standard header, 15 free directory frames,
    /// 20 empty broken-sector entries, and backup header frame 63.
    pub fn format_in_place(data: &mut [u8; MEMCARD_BYTES]) {
        data.fill(0);
        // Frame 0: Header ("MC" + XOR checksum 0x0E)
        data[0] = b'M';
        data[1] = b'C';
        data[0x7F] = 0x0E;
        // Frames 1..=15: Free directory entries (state = 0xA0, next = 0xFFFF, xor = 0xA0)
        for frame in 1..=15 {
            let base = frame * 128;
            data[base] = 0xA0;
            data[base + 8] = 0xFF;
            data[base + 9] = 0xFF;
            data[base + 0x7F] = 0xA0;
        }
        // Frames 16..=35: Broken sector list (sector = 0xFFFF_FFFF, next = 0xFFFF, xor = 0x00)
        for frame in 16..=35 {
            let base = frame * 128;
            data[base..base + 4].fill(0xFF);
            data[base + 8] = 0xFF;
            data[base + 9] = 0xFF;
            data[base + 0x7F] = 0x00;
        }
        // Frame 63: Backup copy of Frame 0 header
        let backup = 63 * 128;
        data[backup] = b'M';
        data[backup + 1] = b'C';
        data[backup + 0x7F] = 0x0E;
    }

    fn deselect(&mut self) {
        self.step = 0;
        self.cmd = 0;
        self.addr_msb = 0;
        self.addr_lsb = 0;
        self.prev_tx = 0;
        self.checksum = 0;
    }

    /// Exchange one byte on the serial bus. Returns `(reply_byte, ack)`.
    fn transfer(&mut self, tx: u8) -> (u8, bool) {
        let step = self.step;
        self.step += 1;

        if step == 0 {
            if tx != 0x81 {
                self.deselect();
                return (0xFF, false);
            }
            return (0xFF, true);
        }

        if step == 1 {
            self.cmd = tx;
            let reply = self.flag;
            match tx {
                0x52 | 0x57 | 0x53 => return (reply, true),
                _ => {
                    self.deselect();
                    return (reply, false);
                }
            }
        }

        match self.cmd {
            // 0x52 'R': Read 128-byte frame
            0x52 => match step {
                2 => (0x5A, true),
                3 => (0x5D, true),
                4 => {
                    self.addr_msb = tx;
                    self.prev_tx = tx;
                    (0x00, true)
                }
                5 => {
                    let prev = self.prev_tx;
                    self.addr_lsb = tx;
                    self.prev_tx = tx;
                    (prev, true)
                }
                6 => (0x5C, true),
                7 => (0x5D, true),
                8 => {
                    let frame = (usize::from(self.addr_msb) << 8) | usize::from(self.addr_lsb);
                    if frame >= MEMCARD_FRAMES {
                        (0xFF, true)
                    } else {
                        self.checksum = self.addr_msb ^ self.addr_lsb;
                        (self.addr_msb, true)
                    }
                }
                9 => {
                    let frame = (usize::from(self.addr_msb) << 8) | usize::from(self.addr_lsb);
                    if frame >= MEMCARD_FRAMES {
                        self.deselect();
                        (0xFF, false)
                    } else {
                        (self.addr_lsb, true)
                    }
                }
                10..=137 => {
                    let frame = (usize::from(self.addr_msb) << 8) | usize::from(self.addr_lsb);
                    let byte = self.data[frame * 128 + (step - 10)];
                    self.checksum ^= byte;
                    (byte, true)
                }
                138 => (self.checksum, true),
                139 => {
                    self.deselect();
                    (0x47, false) // 'G' = Good (no /ACK after final byte)
                }
                _ => {
                    self.deselect();
                    (0xFF, false)
                }
            },
            // 0x57 'W': Write 128-byte frame
            0x57 => match step {
                2 => (0x5A, true),
                3 => (0x5D, true),
                4 => {
                    self.addr_msb = tx;
                    self.prev_tx = tx;
                    self.checksum = tx;
                    (0x00, true)
                }
                5 => {
                    let prev = self.prev_tx;
                    self.addr_lsb = tx;
                    self.prev_tx = tx;
                    self.checksum ^= tx;
                    (prev, true)
                }
                6..=133 => {
                    let prev = self.prev_tx;
                    self.write_buf[step - 6] = tx;
                    self.checksum ^= tx;
                    self.prev_tx = tx;
                    (prev, true)
                }
                134 => {
                    let prev = self.prev_tx;
                    self.prev_tx = tx; // expected XOR checksum from host
                    (prev, true)
                }
                135 => (0x5C, true),
                136 => (0x5D, true),
                137 => {
                    let frame = (usize::from(self.addr_msb) << 8) | usize::from(self.addr_lsb);
                    let status = if frame >= MEMCARD_FRAMES {
                        0xFF // Bad sector
                    } else if self.prev_tx != self.checksum {
                        0x4E // 'N' = Bad checksum
                    } else {
                        let base = frame * 128;
                        self.data[base..base + 128].copy_from_slice(&self.write_buf);
                        self.flag &= !0x08; // Clear fresh-card flag on write
                        self.dirty = true;
                        0x47 // 'G' = Good
                    };
                    self.deselect();
                    (status, false)
                }
                _ => {
                    self.deselect();
                    (0xFF, false)
                }
            },
            // 0x53 'S': Get Memory Card ID
            0x53 => match step {
                2 => (0x5A, true),
                3 => (0x5D, true),
                4 => (0x5C, true),
                5 => (0x5D, true),
                6 => (0x04, true),
                7 => (0x00, true),
                8 => (0x00, true),
                9 => {
                    self.deselect();
                    (0x80, false)
                }
                _ => {
                    self.deselect();
                    (0xFF, false)
                }
            },
            _ => {
                self.deselect();
                (0xFF, false)
            }
        }
    }
}

/// Active peripheral currently selected during a `/CS` low transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveTarget {
    None,
    Controller,
    MemoryCard,
}

/// Complete PlayStation SIO0 controller & memory card subsystem (`0x1F80_1040..=0x1F80_104E`).
#[derive(Clone, Debug)]
pub struct Sio0 {
    /// Two controller ports (Slot 1 = index 0, Slot 2 = index 1).
    pub controllers: [Controller; 2],
    /// Two memory card slots (Slot 1 = `bu00:`, Slot 2 = `bu10:`).
    pub memcards: [Option<MemoryCard>; 2],

    rx_fifo: VecDeque<u8>,
    last_rx: u8,
    mode: u16,
    ctrl: u16,
    baud: u16,

    ack_low: bool,
    irq_flag: bool,
    irq_requested: bool,
    tx_idle: bool,

    active_port: usize,
    active_target: ActiveTarget,

    // Pending timed byte completion and /ACK pulse
    current_cycle: u64,
    pending_rx: Option<u8>,
    rx_due_cycle: u64,
    ack_start_cycle: u64,
    ack_end_cycle: u64,
}

forge_state::state_enum!(ControllerKind { None, Digital, DualShock });
forge_state::state_enum!(ActiveTarget { None, Controller, MemoryCard });
forge_state::state_struct!(Controller {
    kind,
    buttons,
    axes,
    analog_mode,
    analog_locked,
    config_mode,
    motor_map,
    small_motor,
    large_motor,
    step,
    cmd,
    response,
    response_len,
    pending_config_exit,
    pending_analog_mode,
});
forge_state::state_struct!(MemoryCard {
    data,
    flag,
    dirty,
    step,
    cmd,
    addr_msb,
    addr_lsb,
    prev_tx,
    checksum,
    write_buf,
});
forge_state::state_struct!(Sio0 {
    controllers,
    memcards,
    rx_fifo,
    last_rx,
    mode,
    ctrl,
    baud,
    ack_low,
    irq_flag,
    irq_requested,
    tx_idle,
    active_port,
    active_target,
    current_cycle,
    pending_rx,
    rx_due_cycle,
    ack_start_cycle,
    ack_end_cycle,
});

impl Default for Sio0 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sio0 {
    /// Create a freshly reset SIO0 with a DualShock in port 1, no controller in port 2,
    /// and a formatted 128 KiB memory card in slot 1.
    pub fn new() -> Self {
        Self {
            controllers: [
                Controller::new(ControllerKind::DualShock),
                Controller::new(ControllerKind::None),
            ],
            memcards: [Some(MemoryCard::new_formatted()), None],
            rx_fifo: VecDeque::with_capacity(8),
            last_rx: 0xFF,
            mode: 0x000D,
            ctrl: 0,
            baud: 0x0088,
            ack_low: false,
            irq_flag: false,
            irq_requested: false,
            tx_idle: true,
            active_port: 0,
            active_target: ActiveTarget::None,
            current_cycle: 0,
            pending_rx: None,
            rx_due_cycle: u64::MAX,
            ack_start_cycle: u64::MAX,
            ack_end_cycle: u64::MAX,
        }
    }

    /// Reset SIO0 registers and transfer state while preserving attached devices and saves.
    pub fn reset(&mut self) {
        self.rx_fifo.clear();
        self.last_rx = 0xFF;
        self.mode = 0x000D;
        self.ctrl = 0;
        self.baud = 0x0088;
        self.ack_low = false;
        self.irq_flag = false;
        self.irq_requested = false;
        self.tx_idle = true;
        self.deselect_all();
        self.current_cycle = 0;
        self.pending_rx = None;
        self.rx_due_cycle = u64::MAX;
        self.ack_start_cycle = u64::MAX;
        self.ack_end_cycle = u64::MAX;
    }

    fn deselect_all(&mut self) {
        self.active_target = ActiveTarget::None;
        for c in &mut self.controllers {
            c.deselect();
        }
        for mc in self.memcards.iter_mut().flatten() {
            mc.deselect();
        }
    }

    /// Earliest CPU cycle at which SIO0 needs timed event service.
    #[inline]
    pub fn next_event(&self) -> u64 {
        self.rx_due_cycle.min(self.ack_start_cycle).min(self.ack_end_cycle)
    }

    /// Advance SIO0 byte transfer and `/ACK` pulse timers up to `cycle`.
    pub fn step_to(&mut self, cycle: u64) {
        self.current_cycle = cycle;

        if cycle >= self.rx_due_cycle {
            self.rx_due_cycle = u64::MAX;
            if let Some(byte) = self.pending_rx.take() {
                if self.rx_fifo.len() >= 8 {
                    self.rx_fifo.pop_back();
                }
                self.rx_fifo.push_back(byte);
                self.last_rx = byte;
            }
            self.tx_idle = true;
            // Clear RXEN force-single-byte bit after receiving a byte per psx-spx.
            self.ctrl &= !(1 << 2);
        }

        if cycle >= self.ack_start_cycle {
            self.ack_start_cycle = u64::MAX;
            self.ack_low = true;
            self.ack_end_cycle = cycle.saturating_add(SIO_ACK_PULSE_CYCLES);
            if (self.ctrl & (1 << 12)) != 0 {
                // DSRIEN enabled -> latch STAT.9 and assert IRQ7 edge.
                if !self.irq_flag {
                    self.irq_requested = true;
                }
                self.irq_flag = true;
            }
        }

        if cycle >= self.ack_end_cycle {
            self.ack_end_cycle = u64::MAX;
            self.ack_low = false;
        }
    }

    /// Returns and clears any pending SIO0 IRQ7 edge.
    #[inline]
    pub fn take_irq(&mut self) -> bool {
        core::mem::take(&mut self.irq_requested)
    }

    /// Read `SIO0_STAT` (`0x1F80_1044`).
    pub fn read_stat(&self) -> u32 {
        let mut s = 1u32; // bit 0: TXRDY
        if !self.rx_fifo.is_empty() {
            s |= 1 << 1; // bit 1: RXRDY
        }
        if self.tx_idle {
            s |= 1 << 2; // bit 2: TXU (idle)
        }
        if self.ack_low {
            s |= 1 << 7; // bit 7: DSR (/ACK asserted)
        }
        if self.irq_flag {
            s |= 1 << 9; // bit 9: IRQ
        }
        s
    }

    /// Read one byte from `SIO0_DATA` (`0x1F80_1040`).
    pub fn read_data8(&mut self) -> u8 {
        self.rx_fifo.pop_front().unwrap_or(self.last_rx)
    }

    /// Read 32-bit preview word from `SIO0_DATA` (`0x1F80_1040`).
    pub fn read_data32(&mut self) -> u32 {
        let b0 = u32::from(self.read_data8());
        let b1 = u32::from(self.rx_fifo.front().copied().unwrap_or(self.last_rx));
        let b2 = u32::from(self.rx_fifo.get(1).copied().unwrap_or(self.last_rx));
        let b3 = u32::from(self.rx_fifo.get(2).copied().unwrap_or(self.last_rx));
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }

    /// Write one byte to `SIO0_DATA` (`0x1F80_1040`), initiating a serial exchange.
    pub fn write_data8(&mut self, value: u8) {
        if (self.ctrl & 1) == 0 {
            return;
        }

        let cs_active = (self.ctrl & (1 << 1)) != 0;
        let port = usize::from((self.ctrl >> 13) & 1);

        let (reply, ack) = if !cs_active {
            (0xFF, false)
        } else {
            if self.active_target == ActiveTarget::None {
                self.active_port = port;
                match value {
                    0x01 => self.active_target = ActiveTarget::Controller,
                    0x81 => self.active_target = ActiveTarget::MemoryCard,
                    _ => {}
                }
            }
            match self.active_target {
                ActiveTarget::Controller => self.controllers[self.active_port].transfer(value),
                ActiveTarget::MemoryCard => self.memcards[self.active_port]
                    .as_mut()
                    .map_or((0xFF, false), |mc| mc.transfer(value)),
                ActiveTarget::None => (0xFF, false),
            }
        };

        self.tx_idle = false;
        self.pending_rx = Some(reply);
        self.rx_due_cycle = self.current_cycle.saturating_add(SIO_BYTE_CYCLES);
        if ack {
            self.ack_start_cycle = self.current_cycle.saturating_add(SIO_ACK_CYCLES);
        } else {
            self.ack_start_cycle = u64::MAX;
        }
    }

    /// Read a 16-bit SIO0 register at `offset` (`0x0..=0xF` from `0x1F80_1040`).
    pub fn read16(&mut self, offset: u32) -> u16 {
        match offset {
            0x0 => {
                let b0 = u16::from(self.read_data8());
                let b1 = u16::from(self.rx_fifo.front().copied().unwrap_or(self.last_rx));
                b0 | (b1 << 8)
            }
            0x4 => self.read_stat() as u16,
            0x6 => (self.read_stat() >> 16) as u16,
            0x8 => self.mode,
            0xA => self.ctrl,
            0xE => self.baud,
            _ => 0,
        }
    }

    /// Write a 16-bit SIO0 register at `offset` (`0x0..=0xF` from `0x1F80_1040`).
    pub fn write16(&mut self, offset: u32, value: u16) {
        match offset {
            0x0 => self.write_data8(value as u8),
            0x8 => self.mode = value & 0x013F,
            0xA => {
                if (value & (1 << 6)) != 0 {
                    // INTRST: reset SIO0 registers & active transfer
                    self.ctrl = 0;
                    self.mode = 0;
                    self.baud = 0;
                    self.rx_fifo.clear();
                    self.irq_flag = false;
                    self.ack_low = false;
                    self.tx_idle = true;
                    self.pending_rx = None;
                    self.rx_due_cycle = u64::MAX;
                    self.ack_start_cycle = u64::MAX;
                    self.ack_end_cycle = u64::MAX;
                    self.deselect_all();
                    return;
                }
                if (value & (1 << 4)) != 0 {
                    // ERRRST / Acknowledge: clears STAT.9 only when /ACK is not currently low.
                    if !self.ack_low {
                        self.irq_flag = false;
                    }
                }
                let old_port = (self.ctrl >> 13) & 1;
                let new_port = (value >> 13) & 1;
                // Bits 4 and 6 are write-only strobes.
                self.ctrl = value & !((1 << 4) | (1 << 6));
                if (self.ctrl & (1 << 1)) == 0 || old_port != new_port {
                    self.deselect_all();
                }
            }
            0xE => self.baud = value,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exchange(sio: &mut Sio0, cycle: &mut u64, tx: u8) -> (u8, bool) {
        sio.step_to(*cycle);
        sio.write_data8(tx);
        *cycle += SIO_BYTE_CYCLES;
        sio.step_to(*cycle);
        assert_ne!(sio.read_stat() & 2, 0); // RXRDY
        let rx = sio.read_data8();
        *cycle += SIO_ACK_CYCLES;
        sio.step_to(*cycle);
        let irq = sio.take_irq();
        *cycle += SIO_ACK_PULSE_CYCLES;
        sio.step_to(*cycle);
        // Acknowledge STAT.9 after /ACK returns high.
        sio.write16(0xA, (sio.ctrl & !(1 << 4)) | (1 << 4));
        (rx, irq)
    }

    #[test]
    fn digital_pad_poll_reports_id_and_pressed_buttons() {
        let mut sio = Sio0::new();
        sio.controllers[0].set_button(buttons::CROSS | buttons::START, true);
        // Enable TXEN (0), /CS (1), DSRIEN (12), port 0 (13=0).
        sio.write16(0xA, (1 << 0) | (1 << 1) | (1 << 12));

        let mut cyc = 0u64;
        let (r0, ack0) = exchange(&mut sio, &mut cyc, 0x01);
        let (r1, ack1) = exchange(&mut sio, &mut cyc, 0x42);
        let (r2, ack2) = exchange(&mut sio, &mut cyc, 0x00);
        let (r3, ack3) = exchange(&mut sio, &mut cyc, 0x00);
        let (r4, ack4) = exchange(&mut sio, &mut cyc, 0x00);

        assert_eq!((r0, ack0), (0xFF, true));
        assert_eq!((r1, ack1), (0x41, true));
        assert_eq!((r2, ack2), (0x5A, true));
        let sw = u16::from_le_bytes([r3, r4]);
        assert_eq!(sw, !(buttons::CROSS | buttons::START));
        assert!(ack3);
        assert!(!ack4); // No /ACK on final byte
    }

    #[test]
    fn memory_card_read_and_write_roundtrip_frame_and_clear_fresh_flag() {
        let mut sio = Sio0::new();
        sio.write16(0xA, (1 << 0) | (1 << 1) | (1 << 12));

        let mut cyc = 0u64;
        // Read Frame 0 ("MC" header): should report flag=0x08 initially.
        assert_eq!(exchange(&mut sio, &mut cyc, 0x81), (0xFF, true));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x52), (0x08, true));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x5A, true));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x5D, true));
        assert!(exchange(&mut sio, &mut cyc, 0x00).1); // MSB=0
        assert!(exchange(&mut sio, &mut cyc, 0x00).1); // LSB=0
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x5C, true));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x5D, true));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x00, true)); // confirmed MSB
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x00, true)); // confirmed LSB
        let mut frame = [0u8; 128];
        for slot in &mut frame {
            let (b, ack) = exchange(&mut sio, &mut cyc, 0x00);
            assert!(ack);
            *slot = b;
        }
        assert_eq!(&frame[0..2], b"MC");
        let (chk, ack_chk) = exchange(&mut sio, &mut cyc, 0x00);
        assert!(ack_chk);
        assert_eq!(chk, 0x00); // 0x00 ^ 0x00 ^ ('M'^'C'^0x0E) = 0x00
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x47, false));

        // Deselect /CS and write Frame 64 with pattern + XOR checksum.
        sio.write16(0xA, (1 << 0) | (1 << 12));
        sio.write16(0xA, (1 << 0) | (1 << 1) | (1 << 12));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x81), (0xFF, true));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x57), (0x08, true));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x5A, true));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x5D, true));
        let mut xor = 0x40u8;
        assert!(exchange(&mut sio, &mut cyc, 0x00).1); // MSB=0
        assert!(exchange(&mut sio, &mut cyc, 0x40).1); // LSB=64
        for i in 0u8..128 {
            xor ^= i;
            assert!(exchange(&mut sio, &mut cyc, i).1);
        }
        assert!(exchange(&mut sio, &mut cyc, xor).1);
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x5C, true));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x5D, true));
        assert_eq!(exchange(&mut sio, &mut cyc, 0x00), (0x47, false));

        let mc = sio.memcards[0].as_ref().unwrap();
        assert_eq!(mc.flag & 0x08, 0);
        assert!(mc.dirty);
        assert_eq!(mc.data[64 * 128 + 42], 42);
    }
}

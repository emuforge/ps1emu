//! PlayStation CXD1815Q CD-ROM controller state machine, Mode 2 Form 1/2
//! sector delivery, XA-ADPCM decoding, and CD-DA audio streaming.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), CDROM Drive
//! and CDROM Format.
#![forbid(unsafe_code)]

mod xa;

use std::collections::VecDeque;

pub use forge_disc::{Disc, SECTOR, SECTORS_PER_SECOND, Track, TrackKind};

use crate::xa::{XaDecoder, mix_cd_volume};

/// PlayStation CPU clock frequency in Hz (`33.8688 MHz`).
const CPU_CLOCK_HZ: u64 = 33_868_800;
/// CPU cycles per CD sector at 1x speed (`33_868_800 / 75`).
const CYCLES_PER_SECTOR_1X: u64 = CPU_CLOCK_HZ / 75;
/// CPU cycles per CD sector at 2x speed (`33_868_800 / 150`).
const CYCLES_PER_SECTOR_2X: u64 = CPU_CLOCK_HZ / 150;
/// 2-second lead-in offset (150 sectors) between LBA 0 and MSF `00:02:00`.
const LEAD_IN_SECTORS: u32 = 2 * SECTORS_PER_SECOND;

/// Standard command first-response (`INT3`/`INT5`) latency in CPU cycles.
const CMD_ACK_CYCLES: u64 = 25_000;
/// Longer first-response latency for `Init` and `ReadTOC`.
const CMD_INIT_ACK_CYCLES: u64 = 50_000;
/// Delay between `HCLRCTL` interrupt acknowledge and promoting the next queued interrupt.
const IRQ_PROMOTE_CYCLES: u64 = 2_000;

/// Console region reported by `GetID` (`SCEx`) and `Test(22h)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CdRegion {
    /// North America (`SCEA`, `"for U/C"`).
    #[default]
    NtscU,
    /// Europe / Oceania (`SCEE`, `"for Europe"`).
    Pal,
    /// Japan (`SCEI`, `"for Japan"`).
    NtscJ,
}

impl CdRegion {
    /// Fourth ASCII character of the `SCEx` license string.
    const fn scex_letter(self) -> u8 {
        match self {
            Self::NtscU => b'A',
            Self::Pal => b'E',
            Self::NtscJ => b'I',
        }
    }

    /// Region identification string returned by `Test(22h)`.
    const fn test22_string(self) -> &'static [u8] {
        match self {
            Self::NtscU => b"for U/C",
            Self::Pal => b"for Europe",
            Self::NtscJ => b"for Japan",
        }
    }
}

/// Disc backend: either a real `forge-disc` image (`.chd`/`.cue`/`.zip`), a shared
/// cloneable handle for developer boundary comparison, or an in-memory disc for unit tests.
enum DiscImage {
    Forge(Disc),
    Shared { disc: std::sync::Arc<std::sync::Mutex<Disc>>, tracks: Vec<Track>, sectors: u32 },
    Memory { tracks: Vec<Track>, sectors: Vec<[u8; SECTOR]> },
}

impl std::fmt::Debug for DiscImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Forge(d) => f.debug_tuple("Forge").field(d).finish(),
            Self::Shared { tracks, sectors, .. } => {
                f.debug_struct("Shared").field("tracks", tracks).field("sectors", sectors).finish()
            }
            Self::Memory { tracks, sectors } => f
                .debug_struct("Memory")
                .field("tracks", tracks)
                .field("sector_count", &sectors.len())
                .finish(),
        }
    }
}

impl DiscImage {
    fn tracks(&self) -> &[Track] {
        match self {
            Self::Forge(d) => d.tracks(),
            Self::Shared { tracks, .. } => tracks,
            Self::Memory { tracks, .. } => tracks,
        }
    }

    fn sectors(&self) -> u32 {
        match self {
            Self::Forge(d) => d.sectors(),
            Self::Shared { sectors, .. } => *sectors,
            Self::Memory { tracks, sectors } => {
                tracks.last().map_or(sectors.len() as u32, |t| t.end)
            }
        }
    }

    fn track_at(&self, lba: u32) -> Option<&Track> {
        self.tracks().iter().find(|t| (t.pause..t.end).contains(&lba))
    }

    fn is_data_disc(&self) -> bool {
        self.tracks().first().is_some_and(|t| t.kind == TrackKind::Data)
    }

    fn read(&mut self, lba: u32, buf: &mut [u8; SECTOR]) -> bool {
        match self {
            Self::Forge(d) => d.read(lba, buf).is_ok(),
            Self::Shared { disc, .. } => disc.lock().expect("disc lock").read(lba, buf).is_ok(),
            Self::Memory { sectors, .. } => {
                if let Some(sec) = sectors.get(lba as usize) {
                    buf.copy_from_slice(sec);
                    true
                } else {
                    false
                }
            }
        }
    }

    fn clone_shared(&self) -> Option<Self> {
        match self {
            Self::Shared { disc, tracks, sectors } => Some(Self::Shared {
                disc: std::sync::Arc::clone(disc),
                tracks: tracks.clone(),
                sectors: *sectors,
            }),
            Self::Memory { tracks, sectors } => {
                Some(Self::Memory { tracks: tracks.clone(), sectors: sectors.clone() })
            }
            Self::Forge(_) => None,
        }
    }
}

/// Queued HC05 response waiting for delivery once `HINTSTS[2:0]` is clear.
#[derive(Clone, Debug, Default)]
struct QueuedResponse {
    irq: u8,
    bytes: Vec<u8>,
    sector: Option<Vec<u8>>,
}

/// Delayed second-stage command action scheduled to fire after `INT3`.
#[derive(Clone, Copy, Debug, Default)]
enum SecondStage {
    #[default]
    GetId,
    Pause,
    Stop,
    Init,
    MotorOn,
    SeekL(u32),
    SeekP(u32),
    ReadToc,
    SetSession(u8),
}

/// Active drive streaming mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DriveMode {
    Idle,
    Reading,
    Playing { speed_step: i32 },
}

forge_state::state_enum!(CdRegion { NtscU, Pal, NtscJ });
forge_state::state_struct!(QueuedResponse { irq, bytes, sector });

impl forge_state::Stateful for SecondStage {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let mut tag = match self {
            Self::GetId => 0u8,
            Self::Pause => 1,
            Self::Stop => 2,
            Self::Init => 3,
            Self::MotorOn => 4,
            Self::SeekL(_) => 5,
            Self::SeekP(_) => 6,
            Self::ReadToc => 7,
            Self::SetSession(_) => 8,
        };
        io.io(&mut tag);
        if io.loading() {
            *self = match tag {
                0 => Self::GetId,
                1 => Self::Pause,
                2 => Self::Stop,
                3 => Self::Init,
                4 => Self::MotorOn,
                5 => Self::SeekL(0),
                6 => Self::SeekP(0),
                7 => Self::ReadToc,
                8 => Self::SetSession(0),
                _ => {
                    io.fail("invalid CD-ROM second-stage command");
                    return;
                }
            };
        }
        match self {
            Self::SeekL(lba) | Self::SeekP(lba) => io.io(lba),
            Self::SetSession(s) => io.io(s),
            _ => {}
        }
    }
}

impl forge_state::Stateful for DriveMode {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let mut tag = match self {
            Self::Idle => 0u8,
            Self::Reading => 1,
            Self::Playing { .. } => 2,
        };
        io.io(&mut tag);
        if io.loading() {
            *self = match tag {
                0 => Self::Idle,
                1 => Self::Reading,
                2 => Self::Playing { speed_step: 1 },
                _ => {
                    io.fail("invalid CD-ROM drive mode");
                    return;
                }
            };
        }
        if let Self::Playing { speed_step } = self {
            io.io(speed_step);
        }
    }
}

/// PlayStation CXD1815Q CD-ROM controller state (`0x1F80_1800..=0x1F80_1803`).
pub struct Cdrom {
    disc: Option<DiscImage>,
    region: CdRegion,
    shell_open: bool,
    shell_was_open: bool,

    // Host interface registers
    index: u8,
    hintmsk: u8,
    hintsts: u8,
    hchpctl: u8,
    adpctl: u8,
    soundmap_ci: u8,
    soundmap_buf: Vec<u8>,
    atv_pending: [u8; 4],
    atv_active: [u8; 4],

    // Parameter, result, and sector data FIFOs
    param_fifo: VecDeque<u8>,
    result_fifo: [u8; 16],
    result_len: usize,
    result_pos: usize,

    pending_sector: [u8; SECTOR],
    has_pending_sector: bool,
    data_fifo: [u8; 0x924],
    data_len: usize,
    data_pos: usize,

    // Drive configuration & state
    mode: u8,
    effective_whole_sector: bool,
    filter_file: u8,
    filter_channel: u8,
    muted: bool,
    motor_on: bool,
    seeking: bool,
    drive_mode: DriveMode,
    xa_playing: bool,

    // Disc head & seek targets (0-based LBA where LBA 0 = MSF 00:02:00)
    current_lba: u32,
    setloc_lba: u32,
    setloc_pending: bool,
    play_track: u8,
    last_header: [u8; 8],
    has_last_header: bool,
    report_peak_right: bool,

    // Command / response / sector event scheduling (CPU cycles)
    current_cycle: u64,
    pending_cmd: Option<u8>,
    cmd_due_cycle: u64,
    second_stage: Option<SecondStage>,
    second_due_cycle: u64,
    sector_due_cycle: u64,
    promote_due_cycle: u64,
    response_queue: VecDeque<QueuedResponse>,

    // IRQ2 edge latch
    irq_line: bool,
    irq_requested: bool,

    // XA-ADPCM decoder & stereo 44.1 kHz output staging buffer for SPU
    xa: XaDecoder,
    audio_out: Vec<(i16, i16)>,
}

forge_state::state_struct!(Cdrom {
    region,
    shell_open,
    shell_was_open,
    index,
    hintmsk,
    hintsts,
    hchpctl,
    adpctl,
    soundmap_ci,
    soundmap_buf,
    atv_pending,
    atv_active,
    param_fifo,
    result_fifo,
    result_len,
    result_pos,
    pending_sector,
    has_pending_sector,
    data_fifo,
    data_len,
    data_pos,
    mode,
    effective_whole_sector,
    filter_file,
    filter_channel,
    muted,
    motor_on,
    seeking,
    drive_mode,
    xa_playing,
    current_lba,
    setloc_lba,
    setloc_pending,
    play_track,
    last_header,
    has_last_header,
    report_peak_right,
    current_cycle,
    pending_cmd,
    cmd_due_cycle,
    second_stage,
    second_due_cycle,
    sector_due_cycle,
    promote_due_cycle,
    response_queue,
    irq_line,
    irq_requested,
    xa,
    audio_out,
} skip { disc });

impl std::fmt::Debug for Cdrom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cdrom")
            .field("has_disc", &self.disc.is_some())
            .field("region", &self.region)
            .field("index", &self.index)
            .field("hintsts", &self.hintsts)
            .field("hintmsk", &self.hintmsk)
            .field("drive_mode", &self.drive_mode)
            .field("current_lba", &self.current_lba)
            .finish_non_exhaustive()
    }
}

impl Default for Cdrom {
    fn default() -> Self {
        Self::new()
    }
}

impl Cdrom {
    /// Create a freshly reset CD-ROM controller with no disc inserted.
    pub fn new() -> Self {
        Self {
            disc: None,
            region: CdRegion::NtscU,
            shell_open: false,
            shell_was_open: false,
            index: 0,
            hintmsk: 0,
            hintsts: 0,
            hchpctl: 0,
            adpctl: 0,
            soundmap_ci: 0,
            soundmap_buf: Vec::with_capacity(0x900),
            atv_pending: [0x80, 0x00, 0x80, 0x00],
            atv_active: [0x80, 0x00, 0x80, 0x00],
            param_fifo: VecDeque::with_capacity(16),
            result_fifo: [0; 16],
            result_len: 0,
            result_pos: 0,
            pending_sector: [0; SECTOR],
            has_pending_sector: false,
            data_fifo: [0; 0x924],
            data_len: 0,
            data_pos: 0,
            mode: 0,
            effective_whole_sector: false,
            filter_file: 0,
            filter_channel: 0,
            muted: false,
            motor_on: false,
            seeking: false,
            drive_mode: DriveMode::Idle,
            xa_playing: false,
            current_lba: 0,
            setloc_lba: 0,
            setloc_pending: false,
            play_track: 1,
            last_header: [0; 8],
            has_last_header: false,
            report_peak_right: false,
            current_cycle: 0,
            pending_cmd: None,
            cmd_due_cycle: u64::MAX,
            second_stage: None,
            second_due_cycle: u64::MAX,
            sector_due_cycle: u64::MAX,
            promote_due_cycle: u64::MAX,
            response_queue: VecDeque::new(),
            irq_line: false,
            irq_requested: false,
            xa: XaDecoder::new(),
            audio_out: Vec::with_capacity(4096),
        }
    }

    /// Reset CD-ROM controller registers and queues while keeping any inserted disc.
    pub fn reset(&mut self) {
        let disc = self.disc.take();
        let region = self.region;
        *self = Self::new();
        self.region = region;
        if let Some(d) = disc {
            self.disc = Some(d);
            self.motor_on = true;
        }
    }

    /// Configure the console region reported by `GetID` (`SCEx`) and `Test(22h)`.
    pub fn set_region(&mut self, region: CdRegion) {
        self.region = region;
    }

    /// Insert a `forge-disc` CD image (`.chd`, `.cue`, or `.zip`) and close the drive lid.
    pub fn insert_disc(&mut self, disc: Disc) {
        self.disc = Some(DiscImage::Forge(disc));
        self.shell_open = false;
        self.motor_on = true;
        self.drive_mode = DriveMode::Idle;
        self.seeking = false;
        self.current_lba = 0;
        self.has_last_header = false;
        self.xa.reset();
    }

    /// Insert an in-memory disc (primarily for unit tests and synthetic discs).
    pub fn insert_memory_disc(&mut self, tracks: Vec<Track>, sectors: Vec<[u8; SECTOR]>) {
        self.disc = Some(DiscImage::Memory { tracks, sectors });
        self.shell_open = false;
        self.motor_on = true;
        self.drive_mode = DriveMode::Idle;
        self.seeking = false;
        self.current_lba = 0;
        self.has_last_header = false;
        self.xa.reset();
    }

    /// Open the drive lid and remove any inserted disc, triggering `INT5(0x11, 0x08)` if active.
    pub fn eject_disc(&mut self) {
        let had_disc = self.disc.take().is_some();
        self.shell_open = true;
        self.shell_was_open = true;
        self.motor_on = false;
        self.seeking = false;
        self.drive_mode = DriveMode::Idle;
        self.xa_playing = false;
        self.second_stage = None;
        self.second_due_cycle = u64::MAX;
        self.sector_due_cycle = u64::MAX;
        if had_disc {
            self.enqueue_response(5, vec![0x11, 0x08]);
        }
    }

    /// Returns `true` if a disc is currently inserted and the lid is closed.
    #[inline]
    pub fn has_disc(&self) -> bool {
        self.disc.is_some() && !self.shell_open
    }

    /// Read a raw 2352-byte sector directly from the inserted disc (helper for BIOS/tools).
    pub fn read_raw_sector(&mut self, lba: u32, buf: &mut [u8; SECTOR]) -> bool {
        if self.shell_open {
            return false;
        }
        self.disc.as_mut().is_some_and(|d| d.read(lba, buf))
    }

    /// Track list of the currently inserted disc, or an empty slice when no disc is loaded.
    pub fn disc_tracks(&self) -> &[Track] {
        self.disc.as_ref().map_or(&[], DiscImage::tracks)
    }

    /// Total number of sectors on the currently inserted disc (0 if empty).
    pub fn disc_sectors(&self) -> u32 {
        self.disc.as_ref().map_or(0, DiscImage::sectors)
    }

    /// Drain all decoded 44,100 Hz stereo CD-Audio / XA-ADPCM samples produced so far.
    pub fn drain_audio(&mut self, mut sink: impl FnMut(i16, i16)) {
        for &(l, r) in &self.audio_out {
            sink(l, r);
        }
        self.audio_out.clear();
    }

    /// Compute the 8-bit `stat` status byte per `psx-spx`.
    fn stat_byte(&self) -> u8 {
        let mut s = 0u8;
        if self.motor_on {
            s |= 1 << 1;
        }
        if self.shell_open || self.shell_was_open {
            s |= 1 << 4;
        }
        // Only ONE of Play (bit 7), Seek (bit 6), or Read (bit 5) may be set at a time.
        if self.seeking {
            s |= 1 << 6;
        } else {
            match self.drive_mode {
                DriveMode::Idle => {}
                DriveMode::Reading => s |= 1 << 5,
                DriveMode::Playing { .. } => s |= 1 << 7,
            }
        }
        s
    }

    /// Update IRQ2 edge latch whenever `hintsts` or `hintmsk` changes.
    fn update_irq_line(&mut self) {
        let asserted = (self.hintsts & self.hintmsk & 0x1F) != 0;
        if !self.irq_line && asserted {
            self.irq_requested = true;
        }
        self.irq_line = asserted;
    }

    /// Push a response onto the delivery queue, activating it immediately if no INT is pending.
    fn enqueue_response(&mut self, irq: u8, bytes: Vec<u8>) {
        self.enqueue_response_with_sector(irq, bytes, None);
    }

    /// Push a response with an optional paired raw sector (for `INT1`), capping queued `INT1`
    /// sectors at the CXD1815Q 8-sector hardware buffer depth.
    fn enqueue_response_with_sector(&mut self, irq: u8, bytes: Vec<u8>, sector: Option<Vec<u8>>) {
        let resp = QueuedResponse { irq, bytes, sector };
        if (self.hintsts & 0x07) == 0 && self.response_queue.is_empty() {
            self.deliver_response(resp);
        } else {
            if irq == 1 {
                let queued_int1 = self.response_queue.iter().filter(|r| r.irq == 1).count();
                if queued_int1 >= 8
                    && let Some(pos) = self.response_queue.iter().position(|r| r.irq == 1)
                {
                    self.response_queue.remove(pos);
                }
            }
            self.response_queue.push_back(resp);
        }
    }

    /// Load a response into the result FIFO and assert `HINTSTS[2:0]`.
    fn deliver_response(&mut self, resp: QueuedResponse) {
        if let Some(sec) = resp.sector
            && sec.len() == SECTOR
        {
            self.pending_sector.copy_from_slice(&sec);
            self.has_pending_sector = true;
        }
        self.result_fifo.fill(0);
        let len = resp.bytes.len().min(16);
        self.result_fifo[..len].copy_from_slice(&resp.bytes[..len]);
        self.result_len = len;
        self.result_pos = 0;
        self.hintsts = (self.hintsts & !0x07) | (resp.irq & 0x07);
        self.update_irq_line();
    }

    /// Read one of the four CD-ROM I/O ports (`offset` in `0..=3`).
    pub fn read8(&mut self, offset: u8) -> u8 {
        match offset & 3 {
            // 0x1F80_1800: HSTS (all banks)
            0 => {
                let mut hsts = self.index & 3;
                if self.xa_playing {
                    hsts |= 1 << 2;
                }
                if self.param_fifo.is_empty() {
                    hsts |= 1 << 3; // PRMEMPT
                }
                if self.param_fifo.len() < 16 {
                    hsts |= 1 << 4; // PRMWRDY
                }
                if self.result_pos < self.result_len {
                    hsts |= 1 << 5; // RSLRRDY
                }
                if self.data_pos < self.data_len {
                    hsts |= 1 << 6; // DRQSTS
                }
                if self.pending_cmd.is_some() {
                    hsts |= 1 << 7; // BUSYSTS
                }
                hsts
            }
            // 0x1F80_1801: RESULT (all banks)
            1 => {
                let val = self.result_fifo[self.result_pos & 15];
                self.result_pos = (self.result_pos + 1) & 15;
                if self.result_pos >= self.result_len {
                    // Once drained, RSLRRDY clears; further reads wrap through zero-padded 16 bytes.
                    self.result_len = 0;
                }
                val
            }
            // 0x1F80_1802: RDDATA (all banks)
            2 => self.read_data_byte(),
            // 0x1F80_1803: HINTMSK (banks 0, 2) / HINTSTS (banks 1, 3)
            3 => match self.index & 1 {
                0 => self.hintmsk | 0xE0,
                _ => self.hintsts | 0xE0,
            },
            _ => 0,
        }
    }

    /// Pop one byte from the active sector data FIFO (`RDDATA`).
    pub fn read_data_byte(&mut self) -> u8 {
        if self.data_len == 0 {
            return 0;
        }
        if self.data_pos < self.data_len {
            let b = self.data_fifo[self.data_pos];
            self.data_pos += 1;
            b
        } else {
            // Hardware padding repeat: [0x800 - 8] for 2048-byte mode, [0x924 - 4] for 2340-byte.
            let pad_idx = if self.data_len == 0x800 { 0x800 - 8 } else { self.data_len - 4 };
            self.data_fifo[pad_idx]
        }
    }

    /// Read a 16-bit halfword from `RDDATA` (2 sequential bytes, little-endian).
    pub fn read_data16(&mut self) -> u16 {
        let lo = u16::from(self.read_data_byte());
        let hi = u16::from(self.read_data_byte());
        lo | (hi << 8)
    }

    /// Read a 32-bit word for DMA3 transfers from the active data sector buffer.
    pub fn read_dma_word(&mut self) -> u32 {
        let b0 = u32::from(self.read_data_byte());
        let b1 = u32::from(self.read_data_byte());
        let b2 = u32::from(self.read_data_byte());
        let b3 = u32::from(self.read_data_byte());
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }

    /// Write one of the four CD-ROM I/O ports (`offset` in `0..=3`).
    pub fn write8(&mut self, offset: u8, value: u8) {
        match (self.index, offset & 3) {
            // 0x1F80_1800: ADDRESS (all banks)
            (_, 0) => self.index = value & 3,

            // Bank 0
            (0, 1) => {
                // COMMAND
                self.pending_cmd = Some(value);
                let delay = if value == 0x0A || value == 0x1E {
                    CMD_INIT_ACK_CYCLES
                } else {
                    CMD_ACK_CYCLES
                };
                self.cmd_due_cycle = self.current_cycle.saturating_add(delay);
            }
            (0, 2) => {
                // PARAMETER
                if self.param_fifo.len() < 16 {
                    self.param_fifo.push_back(value);
                }
            }
            (0, 3) => {
                // HCHPCTL
                let new_bfrd = (value & 0x80) != 0;
                self.hchpctl = value;
                if !new_bfrd {
                    self.data_len = 0;
                    self.data_pos = 0;
                } else if self.has_pending_sector {
                    self.load_data_fifo();
                }
                if (value & 0x40) != 0 {
                    // BFWR: prepare for sound map writes
                    self.soundmap_buf.clear();
                    self.hintsts |= 0x10; // BFWRDY
                    self.update_irq_line();
                }
            }

            // Bank 1
            (1, 1) => {
                // WRDATA (sound map manual XA-ADPCM upload)
                if (self.hchpctl & 0x60) != 0 {
                    self.soundmap_buf.push(value);
                    if self.soundmap_buf.len() >= 0x900 {
                        let muted = self.muted || (self.adpctl & 1) != 0;
                        self.xa.decode_sector(
                            &self.soundmap_buf,
                            self.soundmap_ci,
                            self.atv_active,
                            muted,
                            &mut self.audio_out,
                        );
                        self.soundmap_buf.clear();
                        self.xa_playing = true;
                        self.hintsts |= 0x10; // BFWRDY ready for next 0x900 block
                        self.update_irq_line();
                    }
                }
            }
            (1, 2) => {
                // HINTMSK
                self.hintmsk = value & 0x1F;
                self.update_irq_line();
            }
            (1, 3) => {
                // HCLRCTL
                if (value & 0x80) != 0 {
                    // CHPRST: reset decoder host interface
                    self.hintsts = 0;
                    self.param_fifo.clear();
                    self.result_len = 0;
                    self.result_pos = 0;
                    self.data_len = 0;
                    self.data_pos = 0;
                    self.soundmap_buf.clear();
                    self.update_irq_line();
                    return;
                }
                if (value & 0x40) != 0 {
                    // CLRPRM
                    self.param_fifo.clear();
                }
                if (value & 0x20) != 0 {
                    // SMADPCLR
                    self.soundmap_buf.clear();
                    self.xa_playing = false;
                    self.xa.reset();
                }
                let prev_int = self.hintsts & 0x07;
                self.hintsts &= !(value & 0x1F);
                if prev_int != 0 && (self.hintsts & 0x07) == 0 {
                    // Preserve unread Result FIFO bytes until drained by CPU reads or replaced
                    // by the next HC05 response (PsyQ CD_intr acknowledges HINTSTS before reading RESULT).
                    if !self.response_queue.is_empty() {
                        self.promote_due_cycle =
                            self.current_cycle.saturating_add(IRQ_PROMOTE_CYCLES);
                    }
                }
                self.update_irq_line();
            }

            // Bank 2
            (2, 1) => self.soundmap_ci = value,
            (2, 2) => self.atv_pending[0] = value, // ATV0 (L->L)
            (2, 3) => self.atv_pending[1] = value, // ATV1 (L->R)

            // Bank 3
            (3, 1) => self.atv_pending[2] = value, // ATV2 (R->R)
            (3, 2) => self.atv_pending[3] = value, // ATV3 (R->L)
            (3, 3) => {
                // ADPCTL
                self.adpctl = value;
                if (value & 0x20) != 0 {
                    self.atv_active = self.atv_pending;
                }
            }
            _ => {}
        }
    }

    /// Populate `data_fifo` from `pending_sector` using the active `Setmode` sector size.
    fn load_data_fifo(&mut self) {
        if self.effective_whole_sector {
            // 0x924 bytes starting right after the 12-byte sync pattern.
            self.data_fifo[..0x924].copy_from_slice(&self.pending_sector[12..12 + 0x924]);
            self.data_len = 0x924;
        } else {
            // 0x800 bytes of user data: offset 16 for Mode 1, offset 24 for Mode 2.
            let mode_byte = self.pending_sector[15];
            let start = if mode_byte == 1 { 16 } else { 24 };
            self.data_fifo[..0x800].copy_from_slice(&self.pending_sector[start..start + 0x800]);
            self.data_len = 0x800;
        }
        self.data_pos = 0;
        self.has_pending_sector = false;
    }

    /// Earliest CPU cycle at which the CD-ROM controller needs service.
    #[inline]
    pub fn next_event(&self) -> u64 {
        let mut next = self.sector_due_cycle.min(self.second_due_cycle);
        if (self.hintsts & 0x07) == 0 {
            next = next.min(self.promote_due_cycle);
            if self.pending_cmd.is_some() {
                next = next.min(self.cmd_due_cycle);
            }
        }
        next
    }

    /// Advance CD-ROM timed state machines up to CPU cycle `cycle`.
    pub fn step_to(&mut self, cycle: u64) {
        self.current_cycle = cycle;

        // 1. Promote queued response if previous INT has been acknowledged.
        if (self.hintsts & 0x07) == 0 && cycle >= self.promote_due_cycle {
            self.promote_due_cycle = u64::MAX;
            if let Some(resp) = self.response_queue.pop_front() {
                self.deliver_response(resp);
            }
        }

        // 2. Execute pending command once its ACK latency expires and no INT is pending.
        if (self.hintsts & 0x07) == 0
            && cycle >= self.cmd_due_cycle
            && let Some(cmd) = self.pending_cmd.take()
        {
            self.cmd_due_cycle = u64::MAX;
            self.execute_command(cmd);
        }

        // 3. Fire second-stage command completion (`INT2`/`INT5`).
        if cycle >= self.second_due_cycle
            && let Some(stage) = self.second_stage.take()
        {
            self.second_due_cycle = u64::MAX;
            self.complete_second_stage(stage);
        }

        // 4. Advance periodic Read / Play sector delivery.
        if cycle >= self.sector_due_cycle {
            let period = self.sector_period_cycles();
            while self.drive_mode != DriveMode::Idle && cycle >= self.sector_due_cycle {
                self.sector_due_cycle = self.sector_due_cycle.saturating_add(period);
                self.step_sector();
            }
        }
    }

    /// Returns and clears any pending CD-ROM IRQ2 edge.
    #[inline]
    pub fn take_irq(&mut self) -> bool {
        core::mem::take(&mut self.irq_requested)
    }

    #[inline]
    fn sector_period_cycles(&self) -> u64 {
        if (self.mode & 0x80) != 0 { CYCLES_PER_SECTOR_2X } else { CYCLES_PER_SECTOR_1X }
    }

    fn execute_command(&mut self, cmd: u8) {
        let mut params = [0u8; 16];
        let mut pcount = 0usize;
        // Unsupported commands leave the parameter FIFO intact per psx-spx.
        let known = matches!(cmd, 0x01..=0x16 | 0x19 | 0x1A | 0x1B | 0x1C | 0x1E);
        if known {
            while let Some(b) = self.param_fifo.pop_front() {
                if pcount < 16 {
                    params[pcount] = b;
                    pcount += 1;
                }
            }
        }

        let stat = self.stat_byte();
        match cmd {
            // 0x01 Nop: returns stat, clears ShellOpen latch if door is closed.
            0x01 => {
                self.enqueue_response(3, vec![stat]);
                if !self.shell_open {
                    self.shell_was_open = false;
                }
            }
            // 0x02 Setloc(amm, ass, asect)
            0x02 => {
                if pcount < 3 {
                    self.enqueue_response(5, vec![stat | 0x01, 0x20]);
                    return;
                }
                if let Some(lba) = bcd_msf_to_lba(params[0], params[1], params[2]) {
                    self.setloc_lba = lba;
                    self.setloc_pending = true;
                    self.enqueue_response(3, vec![stat]);
                } else {
                    self.enqueue_response(5, vec![stat | 0x01, 0x10]);
                }
            }
            // 0x03 Play([track_bcd])
            0x03 => {
                if !self.has_disc() {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                }
                let track_param = if pcount >= 1 { params[0] } else { 0 };
                if track_param != 0 {
                    let Some(tnum) = from_bcd(track_param) else {
                        self.enqueue_response(5, vec![stat | 0x01, 0x10]);
                        return;
                    };
                    if let Some(disc) = &self.disc {
                        if let Some(tr) = disc.tracks().iter().find(|t| t.number == tnum) {
                            self.current_lba = tr.start;
                            self.play_track = tr.number;
                        } else if let Some(cur) = disc.track_at(self.current_lba) {
                            self.current_lba = cur.start;
                            self.play_track = cur.number;
                        }
                    }
                    self.setloc_pending = false;
                } else {
                    if self.setloc_pending {
                        self.current_lba = self.setloc_lba;
                        self.setloc_pending = false;
                    }
                    if let Some(tr) = self.disc.as_ref().and_then(|d| d.track_at(self.current_lba))
                    {
                        self.play_track = tr.number;
                    }
                }
                self.motor_on = true;
                self.seeking = false;
                self.xa_playing = false;
                self.drive_mode = DriveMode::Playing { speed_step: 1 };
                self.second_stage = None;
                self.second_due_cycle = u64::MAX;
                self.sector_due_cycle =
                    self.current_cycle.saturating_add(self.sector_period_cycles());
                self.enqueue_response(3, vec![self.stat_byte()]);
            }
            // 0x04 Forward / 0x05 Backward
            0x04 | 0x05 => {
                if !matches!(self.drive_mode, DriveMode::Playing { .. }) {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                }
                let step = if cmd == 0x04 { 4 } else { -4 };
                self.drive_mode = DriveMode::Playing { speed_step: step };
                self.enqueue_response(3, vec![self.stat_byte()]);
            }
            // 0x06 ReadN / 0x1B ReadS
            0x06 | 0x1B => {
                if !self.has_disc() {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                }
                if self.setloc_pending {
                    self.current_lba = self.setloc_lba;
                    self.setloc_pending = false;
                    self.xa.reset();
                }
                self.motor_on = true;
                self.seeking = false;
                self.drive_mode = DriveMode::Reading;
                self.second_stage = None;
                self.second_due_cycle = u64::MAX;
                self.sector_due_cycle =
                    self.current_cycle.saturating_add(self.sector_period_cycles());
                self.enqueue_response(3, vec![self.stat_byte()]);
            }
            // 0x07 MotorOn
            0x07 => {
                if !self.has_disc() {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                }
                if self.motor_on {
                    self.enqueue_response(5, vec![stat | 0x01, 0x20]);
                    return;
                }
                self.enqueue_response(3, vec![stat]);
                self.second_stage = Some(SecondStage::MotorOn);
                self.second_due_cycle = self.current_cycle.saturating_add(40_000);
            }
            // 0x08 Stop
            0x08 => {
                self.drive_mode = DriveMode::Idle;
                self.seeking = false;
                self.xa_playing = false;
                self.sector_due_cycle = u64::MAX;
                let first_stat = self.stat_byte();
                self.enqueue_response(3, vec![first_stat]);
                self.second_stage = Some(SecondStage::Stop);
                self.second_due_cycle = self.current_cycle.saturating_add(50_000);
            }
            // 0x09 Pause
            0x09 => {
                let first_stat = self.stat_byte();
                let was_active = self.drive_mode != DriveMode::Idle;
                self.drive_mode = DriveMode::Idle;
                self.seeking = false;
                self.xa_playing = false;
                self.sector_due_cycle = u64::MAX;
                self.enqueue_response(3, vec![first_stat]);
                self.second_stage = Some(SecondStage::Pause);
                let delay = if was_active { 100_000 } else { 8_000 };
                self.second_due_cycle = self.current_cycle.saturating_add(delay);
            }
            // 0x0A Init
            0x0A => {
                if matches!(self.second_stage, Some(SecondStage::Init)) {
                    // psx-spx: duplicate Init while Init is already in progress is silently dropped.
                    return;
                }
                self.drive_mode = DriveMode::Idle;
                self.seeking = false;
                self.xa_playing = false;
                self.sector_due_cycle = u64::MAX;
                self.mode = 0x20;
                self.effective_whole_sector = true;
                self.muted = false;
                self.motor_on = self.has_disc();
                self.enqueue_response(3, vec![self.stat_byte()]);
                self.second_stage = Some(SecondStage::Init);
                self.second_due_cycle = self.current_cycle.saturating_add(40_000);
            }
            // 0x0B Mute
            0x0B => {
                self.muted = true;
                self.enqueue_response(3, vec![stat]);
            }
            // 0x0C Demute
            0x0C => {
                self.muted = false;
                self.enqueue_response(3, vec![stat]);
            }
            // 0x0D Setfilter(file, channel)
            0x0D => {
                if pcount < 2 {
                    self.enqueue_response(5, vec![stat | 0x01, 0x20]);
                    return;
                }
                self.filter_file = params[0];
                self.filter_channel = params[1];
                self.enqueue_response(3, vec![stat]);
            }
            // 0x0E Setmode(mode)
            0x0E => {
                if pcount < 1 {
                    self.enqueue_response(5, vec![stat | 0x01, 0x20]);
                    return;
                }
                self.mode = params[0];
                // Bit 4 (Ignore Bit) causes hardware to retain the previous sector size bit.
                if (self.mode & 0x10) == 0 {
                    self.effective_whole_sector = (self.mode & 0x20) != 0;
                }
                self.enqueue_response(3, vec![stat]);
            }
            // 0x0F Getparam
            0x0F => {
                self.enqueue_response(
                    3,
                    vec![stat, self.mode, 0x00, self.filter_file, self.filter_channel],
                );
            }
            // 0x10 GetlocL
            0x10 => {
                if !self.has_disc() || self.seeking || !self.has_last_header {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                }
                self.enqueue_response(3, self.last_header.to_vec());
            }
            // 0x11 GetlocP
            0x11 => {
                if !self.has_disc() {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                }
                let (track, index, rmm, rss, rff, amm, ass, asect) = self.subq_position();
                self.enqueue_response(3, vec![track, index, rmm, rss, rff, amm, ass, asect]);
            }
            // 0x12 SetSession(session)
            0x12 => {
                if pcount < 1 {
                    self.enqueue_response(5, vec![stat | 0x01, 0x20]);
                    return;
                }
                let session = params[0];
                if session == 0 {
                    self.enqueue_response(5, vec![stat | 0x01, 0x10]);
                    return;
                }
                if !self.has_disc() || self.drive_mode != DriveMode::Idle {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                }
                self.seeking = true;
                self.enqueue_response(3, vec![self.stat_byte()]);
                self.second_stage = Some(SecondStage::SetSession(session));
                self.second_due_cycle = self.current_cycle.saturating_add(40_000);
            }
            // 0x13 GetTN -> (stat, first_bcd, last_bcd)
            0x13 => {
                let Some(disc) = self.disc.as_ref().filter(|_| !self.shell_open) else {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                };
                let tracks = disc.tracks();
                let first = tracks.first().map_or(1, |t| t.number);
                let last = tracks.last().map_or(1, |t| t.number);
                self.enqueue_response(3, vec![stat, to_bcd(first), to_bcd(last)]);
            }
            // 0x14 GetTD(track_bcd) -> (stat, mm_bcd, ss_bcd)
            0x14 => {
                if pcount < 1 {
                    self.enqueue_response(5, vec![stat | 0x01, 0x20]);
                    return;
                }
                let Some(disc) = self.disc.as_ref().filter(|_| !self.shell_open) else {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                };
                let Some(tnum) = from_bcd(params[0]) else {
                    self.enqueue_response(5, vec![stat | 0x01, 0x10]);
                    return;
                };
                let lba = if tnum == 0 {
                    disc.sectors()
                } else if let Some(tr) = disc.tracks().iter().find(|t| t.number == tnum) {
                    tr.start
                } else {
                    self.enqueue_response(5, vec![stat | 0x01, 0x10]);
                    return;
                };
                let (mm, ss, _) = lba_to_bcd_msf(lba);
                self.enqueue_response(3, vec![stat, mm, ss]);
            }
            // 0x15 SeekL / 0x16 SeekP
            0x15 | 0x16 => {
                if !self.has_disc() {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                }
                let target = if self.setloc_pending {
                    self.setloc_pending = false;
                    self.setloc_lba
                } else {
                    self.current_lba
                };
                self.motor_on = true;
                self.drive_mode = DriveMode::Idle;
                self.seeking = true;
                self.xa_playing = false;
                self.sector_due_cycle = u64::MAX;
                self.enqueue_response(3, vec![self.stat_byte()]);
                self.second_stage = Some(if cmd == 0x15 {
                    SecondStage::SeekL(target)
                } else {
                    SecondStage::SeekP(target)
                });
                self.second_due_cycle = self.current_cycle.saturating_add(40_000);
            }
            // 0x19 Test(sub, ...)
            0x19 => {
                if pcount < 1 {
                    self.enqueue_response(5, vec![stat | 0x01, 0x20]);
                    return;
                }
                match params[0] {
                    // 19h,04h: Start SCEx reading and reset counters.
                    // 19h,05h: Read SCEx counters (total_read, scex_matched).
                    // On genuine unmodded hardware outside the lead-in wobble groove, no SCEx
                    // strings arrive, so both counters stay (0, 0). Returning non-zero mimics
                    // a modchip and triggers anti-modchip lockout in retail games.
                    0x04 => self.enqueue_response(3, vec![stat]),
                    0x05 => self.enqueue_response(3, vec![0, 0]),
                    // 10 Jan 1997, vC2 (PU-18 US/EUR retail)
                    0x20 => self.enqueue_response(3, vec![0x97, 0x01, 0x10, 0xC2]),
                    // Switches: bit 0 = POS0, bit 1 = DoorOpen
                    0x21 => {
                        let sw = u8::from(self.current_lba == 0) | (u8::from(self.shell_open) << 1);
                        self.enqueue_response(3, vec![sw]);
                    }
                    0x22 => self.enqueue_response(3, self.region.test22_string().to_vec()),
                    0x23 => self.enqueue_response(3, b"CXD2545Q".to_vec()),
                    0x24 => self.enqueue_response(3, b"CXD2510Q".to_vec()),
                    0x25 => self.enqueue_response(3, b"CXD1815Q".to_vec()),
                    _ => self.enqueue_response(5, vec![stat | 0x01, 0x10]),
                }
            }
            // 0x1A GetID
            0x1A => {
                if self.shell_open {
                    self.enqueue_response(5, vec![0x11, 0x80]);
                    return;
                }
                self.enqueue_response(3, vec![stat]);
                self.second_stage = Some(SecondStage::GetId);
                self.second_due_cycle = self.current_cycle.saturating_add(19_000);
            }
            // 0x1C Reset
            0x1C => {
                self.enqueue_response(3, vec![stat]);
                self.drive_mode = DriveMode::Idle;
                self.seeking = false;
                self.xa_playing = false;
                self.mode = 0;
                self.effective_whole_sector = false;
                self.muted = false;
                self.current_lba = 0;
                self.setloc_pending = false;
                self.second_stage = None;
                self.second_due_cycle = u64::MAX;
                self.sector_due_cycle = u64::MAX;
                self.xa.reset();
            }
            // 0x1E ReadTOC
            0x1E => {
                if !self.has_disc() {
                    self.enqueue_response(5, vec![stat | 0x01, 0x80]);
                    return;
                }
                self.drive_mode = DriveMode::Idle;
                self.seeking = false;
                self.sector_due_cycle = u64::MAX;
                self.enqueue_response(3, vec![self.stat_byte()]);
                self.second_stage = Some(SecondStage::ReadToc);
                self.second_due_cycle = self.current_cycle.saturating_add(40_000);
            }
            // Unsupported command
            _ => {
                self.enqueue_response(5, vec![stat | 0x01, 0x40]);
            }
        }
    }

    fn complete_second_stage(&mut self, stage: SecondStage) {
        match stage {
            SecondStage::GetId => {
                let Some(disc) = &self.disc else {
                    // No disc inserted
                    self.enqueue_response(5, vec![0x08, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
                    return;
                };
                if !disc.is_data_disc() {
                    // Audio-only CD
                    self.enqueue_response(5, vec![0x0A, 0x90, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
                } else {
                    // Licensed Mode 2 PlayStation disc
                    self.enqueue_response(
                        2,
                        vec![0x02, 0x00, 0x20, 0x00, b'S', b'C', b'E', self.region.scex_letter()],
                    );
                }
            }
            SecondStage::Pause | SecondStage::Init | SecondStage::ReadToc => {
                self.enqueue_response(2, vec![self.stat_byte()]);
            }
            SecondStage::Stop => {
                self.motor_on = false;
                self.current_lba = 0;
                self.has_last_header = false;
                self.enqueue_response(2, vec![self.stat_byte()]);
            }
            SecondStage::MotorOn => {
                self.motor_on = true;
                self.enqueue_response(2, vec![self.stat_byte()]);
            }
            SecondStage::SeekL(target) => {
                self.seeking = false;
                self.current_lba = target;
                self.xa.reset();
                let mut raw = [0u8; SECTOR];
                let is_audio = self
                    .disc
                    .as_ref()
                    .and_then(|d| d.track_at(target))
                    .is_some_and(|t| t.kind == TrackKind::Audio);
                if is_audio {
                    self.motor_on = false;
                    self.enqueue_response(5, vec![self.stat_byte() | 0x04, 0x04]);
                    return;
                }
                if self.read_raw_sector(target, &mut raw) {
                    self.last_header.copy_from_slice(&raw[12..20]);
                    self.has_last_header = true;
                }
                self.enqueue_response(2, vec![self.stat_byte()]);
            }
            SecondStage::SeekP(target) => {
                self.seeking = false;
                self.current_lba = target;
                self.xa.reset();
                self.enqueue_response(2, vec![self.stat_byte()]);
            }
            SecondStage::SetSession(session) => {
                self.seeking = false;
                if session == 1 {
                    self.enqueue_response(2, vec![self.stat_byte()]);
                } else {
                    self.motor_on = false;
                    self.enqueue_response(5, vec![0x06, 0x40]);
                }
            }
        }
    }

    fn step_sector(&mut self) {
        let Some(total_sectors) = self.disc.as_ref().map(DiscImage::sectors) else {
            self.drive_mode = DriveMode::Idle;
            self.sector_due_cycle = u64::MAX;
            return;
        };

        match self.drive_mode {
            DriveMode::Idle => {}
            DriveMode::Reading => {
                if self.current_lba >= total_sectors {
                    self.drive_mode = DriveMode::Idle;
                    self.motor_on = false;
                    self.xa_playing = false;
                    self.sector_due_cycle = u64::MAX;
                    self.enqueue_response(4, vec![self.stat_byte()]);
                    return;
                }

                let lba = self.current_lba;
                self.current_lba = self.current_lba.saturating_add(1);

                let mut raw = [0u8; SECTOR];
                if !self.read_raw_sector(lba, &mut raw) {
                    self.enqueue_response(5, vec![self.stat_byte() | 0x04, 0x80]);
                    return;
                }

                let track_is_audio = self
                    .disc
                    .as_ref()
                    .and_then(|d| d.track_at(lba))
                    .is_some_and(|t| t.kind == TrackKind::Audio);

                if track_is_audio && (self.mode & 0x01) == 0 {
                    // Reading CD-DA track without Setmode.0 (CDDA) enabled -> error 40h.
                    self.drive_mode = DriveMode::Idle;
                    self.sector_due_cycle = u64::MAX;
                    self.enqueue_response(5, vec![self.stat_byte() | 0x01, 0x40]);
                    return;
                }

                if !track_is_audio {
                    self.last_header.copy_from_slice(&raw[12..20]);
                    self.has_last_header = true;

                    let sector_mode = raw[15];
                    let file_num = raw[16];
                    let chan_num = raw[17];
                    let submode = raw[18];
                    let coding_info = raw[19];

                    let is_adpcm_sector = sector_mode == 2 && (submode & 0x44) == 0x44;
                    let filter_enabled = (self.mode & 0x08) != 0;
                    let filter_matches = !filter_enabled
                        || (file_num == self.filter_file && chan_num == self.filter_channel);

                    if (self.mode & 0x40) != 0 && is_adpcm_sector && filter_matches {
                        // Deliver to XA-ADPCM decoder (suppresses INT1 data delivery).
                        self.xa_playing = true;
                        let muted = self.muted || (self.adpctl & 1) != 0;
                        self.xa.decode_sector(
                            &raw[24..24 + 0x900],
                            coding_info,
                            self.atv_active,
                            muted,
                            &mut self.audio_out,
                        );
                        return;
                    }
                    if (self.mode & 0x40) == 0 {
                        self.xa_playing = false;
                    }
                    // Reject non-matching XA-ADPCM sectors from CPU delivery when XA-ADPCM + XA-Filter are both on.
                    if (self.mode & 0x40) != 0 && filter_enabled && is_adpcm_sector {
                        return;
                    }
                } else {
                    self.xa_playing = false;
                }

                let mut stat = self.stat_byte();
                if (self.mode & 0x10) != 0 {
                    stat |= 1 << 3; // IdError when Ignore Bit is set
                }
                self.enqueue_response_with_sector(1, vec![stat], Some(raw.to_vec()));
            }
            DriveMode::Playing { speed_step } => {
                if self.current_lba >= total_sectors {
                    self.drive_mode = DriveMode::Idle;
                    self.motor_on = false;
                    self.sector_due_cycle = u64::MAX;
                    self.enqueue_response(4, vec![self.stat_byte()]);
                    return;
                }

                // AutoPause (Setmode.bit1): pause with INT4 on track transition.
                if (self.mode & 0x02) != 0
                    && let Some(tr) = self.disc.as_ref().and_then(|d| d.track_at(self.current_lba))
                    && tr.number != self.play_track
                {
                    self.drive_mode = DriveMode::Idle;
                    self.sector_due_cycle = u64::MAX;
                    self.enqueue_response(4, vec![self.stat_byte()]);
                    return;
                }

                let lba = self.current_lba;
                let mut raw = [0u8; SECTOR];
                let mut peak: u16 = 0;

                let is_audio = self
                    .disc
                    .as_ref()
                    .and_then(|d| d.track_at(lba))
                    .is_some_and(|t| t.kind == TrackKind::Audio);

                if is_audio && self.read_raw_sector(lba, &mut raw) {
                    // 588 stereo 16-bit PCM frames per CD-DA sector (588 * 4 = 2352 bytes).
                    for frame in raw.as_chunks::<4>().0 {
                        let l = i16::from_le_bytes([frame[0], frame[1]]);
                        let r = i16::from_le_bytes([frame[2], frame[3]]);
                        let ch_sample = if self.report_peak_right { r } else { l };
                        peak = peak.max(ch_sample.unsigned_abs().min(0x7FFF));
                        self.audio_out.push(mix_cd_volume(l, r, self.atv_active, self.muted));
                    }
                } else {
                    // Data sectors played as CD-DA output silence per psx-spx.
                    self.audio_out.resize(self.audio_out.len() + 588, (0, 0));
                }

                // Report INT1 (Setmode.bit2) on asect = 00, 10, 20, 30, 40, 50, 60, 70 BCD.
                if (self.mode & 0x04) != 0 {
                    let (track, index, rmm, rss, rff, amm, ass, asect) = self.subq_position();
                    if (asect & 0x0F) == 0 {
                        let relative = (asect & 0x10) != 0;
                        let (m, s, f) =
                            if relative { (rmm, rss | 0x80, rff) } else { (amm, ass, asect) };
                        let peak_word =
                            (peak & 0x7FFF) | if self.report_peak_right { 0x8000 } else { 0 };
                        self.report_peak_right = !self.report_peak_right;
                        self.enqueue_response(
                            1,
                            vec![
                                self.stat_byte(),
                                track,
                                index,
                                m,
                                s,
                                f,
                                (peak_word & 0xFF) as u8,
                                (peak_word >> 8) as u8,
                            ],
                        );
                    }
                }

                // Advance LBA (handle Backward returning to normal Play at start of track 1).
                if speed_step < 0 {
                    let step = speed_step.unsigned_abs();
                    if self.current_lba <= step {
                        self.current_lba = 0;
                        self.drive_mode = DriveMode::Playing { speed_step: 1 };
                    } else {
                        self.current_lba -= step;
                    }
                } else {
                    self.current_lba = self.current_lba.saturating_add(speed_step as u32);
                }
            }
        }
    }

    /// Compute BCD Subchannel Q position `(track, index, rmm, rss, rff, amm, ass, asect)`.
    fn subq_position(&self) -> (u8, u8, u8, u8, u8, u8, u8, u8) {
        let lba = self.current_lba;
        let (amm, ass, asect) = lba_to_bcd_msf(lba);
        let Some(disc) = &self.disc else {
            return (0x01, 0x01, 0, 0, 0, amm, ass, asect);
        };
        if lba >= disc.sectors() {
            let rel = lba.saturating_sub(disc.sectors());
            let (rmm, rss, rff) = sectors_to_bcd_msf(rel);
            return (0xAA, 0x01, rmm, rss, rff, amm, ass, asect);
        }
        if let Some(tr) = disc.track_at(lba) {
            let (index, rel) =
                if lba < tr.start { (0x00, tr.start - lba) } else { (0x01, lba - tr.start) };
            let (rmm, rss, rff) = sectors_to_bcd_msf(rel);
            (to_bcd(tr.number), index, rmm, rss, rff, amm, ass, asect)
        } else {
            let (rmm, rss, rff) = sectors_to_bcd_msf(lba);
            (0x01, 0x01, rmm, rss, rff, amm, ass, asect)
        }
    }
    /// Insert a shared cloneable `forge-disc` image (for developer firmware boundary watching).
    pub fn insert_shared_disc(&mut self, disc: std::sync::Arc<std::sync::Mutex<Disc>>) {
        let (tracks, sectors) = {
            let guard = disc.lock().expect("disc lock");
            (guard.tracks().to_vec(), guard.sectors())
        };
        self.disc = Some(DiscImage::Shared { disc, tracks, sectors });
        self.shell_open = false;
        self.motor_on = true;
    }

    /// Clone controller state while sharing the underlying disc handle (when inserted via
    /// [`Cdrom::insert_shared_disc`] or [`Cdrom::insert_memory_disc`]).
    #[must_use]
    pub fn clone_shared(&self) -> Self {
        Self {
            disc: self.disc.as_ref().and_then(DiscImage::clone_shared),
            region: self.region,
            shell_open: self.shell_open,
            shell_was_open: self.shell_was_open,
            index: self.index,
            hintmsk: self.hintmsk,
            hintsts: self.hintsts,
            hchpctl: self.hchpctl,
            adpctl: self.adpctl,
            soundmap_ci: self.soundmap_ci,
            soundmap_buf: self.soundmap_buf.clone(),
            atv_pending: self.atv_pending,
            atv_active: self.atv_active,
            param_fifo: self.param_fifo.clone(),
            result_fifo: self.result_fifo,
            result_len: self.result_len,
            result_pos: self.result_pos,
            pending_sector: self.pending_sector,
            has_pending_sector: self.has_pending_sector,
            data_fifo: self.data_fifo,
            data_len: self.data_len,
            data_pos: self.data_pos,
            mode: self.mode,
            effective_whole_sector: self.effective_whole_sector,
            filter_file: self.filter_file,
            filter_channel: self.filter_channel,
            muted: self.muted,
            motor_on: self.motor_on,
            seeking: self.seeking,
            drive_mode: self.drive_mode,
            xa_playing: self.xa_playing,
            current_lba: self.current_lba,
            setloc_lba: self.setloc_lba,
            setloc_pending: self.setloc_pending,
            play_track: self.play_track,
            last_header: self.last_header,
            has_last_header: self.has_last_header,
            report_peak_right: self.report_peak_right,
            current_cycle: self.current_cycle,
            pending_cmd: self.pending_cmd,
            cmd_due_cycle: self.cmd_due_cycle,
            second_stage: self.second_stage,
            second_due_cycle: self.second_due_cycle,
            sector_due_cycle: self.sector_due_cycle,
            promote_due_cycle: self.promote_due_cycle,
            response_queue: self.response_queue.clone(),
            irq_line: self.irq_line,
            irq_requested: self.irq_requested,
            xa: self.xa.clone(),
            audio_out: self.audio_out.clone(),
        }
    }

    /// Current 0-based disc head LBA (`0` = MSF `00:02:00`).
    #[inline]
    pub const fn current_lba(&self) -> u32 {
        self.current_lba
    }

    /// Format a compact diagnostic summary of CD-ROM controller state.
    pub fn debug_summary(&self) -> String {
        format!(
            "cdrom: mode=0x{:02X} drive={:?} motor={} seek={} xa={} muted={} lba={} setloc={} (pend={}) hintmsk=0x{:02X} hintsts=0x{:02X} pend_cmd={:?} stage2={:?} resp_q={} data={}/{} atv={:02X?}\n",
            self.mode,
            self.drive_mode,
            self.motor_on,
            self.seeking,
            self.xa_playing,
            self.muted,
            self.current_lba,
            self.setloc_lba,
            self.setloc_pending,
            self.hintmsk,
            self.hintsts,
            self.pending_cmd,
            self.second_stage,
            self.response_queue.len(),
            self.data_pos,
            self.data_len,
            self.atv_active,
        )
    }
}

/// Convert `0..=99` to packed BCD.
#[inline]
pub const fn to_bcd(value: u8) -> u8 {
    ((value / 10) << 4) | (value % 10)
}

/// Decode a valid packed BCD byte (`0x00..=0x99`).
#[inline]
pub const fn from_bcd(bcd: u8) -> Option<u8> {
    let hi = bcd >> 4;
    let lo = bcd & 0x0F;
    if hi < 10 && lo < 10 { Some(hi * 10 + lo) } else { None }
}

/// Convert a relative sector count (no lead-in) to BCD `(mm, ss, ff)`.
#[inline]
pub const fn sectors_to_bcd_msf(sectors: u32) -> (u8, u8, u8) {
    let ff = (sectors % 75) as u8;
    let total_sec = sectors / 75;
    let ss = (total_sec % 60) as u8;
    let raw_mm = total_sec / 60;
    let mm = if raw_mm > 99 { 99 } else { raw_mm as u8 };
    (to_bcd(mm), to_bcd(ss), to_bcd(ff))
}

/// Convert a 0-based LBA (`0` = MSF `00:02:00`) to absolute BCD `(amm, ass, asect)`.
#[inline]
pub const fn lba_to_bcd_msf(lba: u32) -> (u8, u8, u8) {
    sectors_to_bcd_msf(lba.saturating_add(LEAD_IN_SECTORS))
}

/// Convert absolute BCD `(amm, ass, asect)` to 0-based LBA (`00:02:00` -> `0`).
pub const fn bcd_msf_to_lba(amm: u8, ass: u8, asect: u8) -> Option<u32> {
    let Some(m) = from_bcd(amm) else {
        return None;
    };
    let Some(s) = from_bcd(ass) else {
        return None;
    };
    let Some(f) = from_bcd(asect) else {
        return None;
    };
    if s >= 60 || f >= 75 {
        return None;
    }
    let abs = (m as u32) * 60 * 75 + (s as u32) * 75 + (f as u32);
    Some(abs.saturating_sub(LEAD_IN_SECTORS))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_mode2_sector(lba: u32, payload_tag: u8) -> [u8; SECTOR] {
        let mut s = [0u8; SECTOR];
        s[1..11].fill(0xFF);
        let (m, sec, f) = lba_to_bcd_msf(lba);
        s[12] = m;
        s[13] = sec;
        s[14] = f;
        s[15] = 2; // Mode 2
        s[16..20].copy_from_slice(&[0x00, 0x00, 0x08, 0x00]); // Form 1 data subheader
        s[20..24].copy_from_slice(&[0x00, 0x00, 0x08, 0x00]);
        for i in 0..2048 {
            s[24 + i] = payload_tag.wrapping_add(i as u8);
        }
        s
    }

    fn ack_int(cd: &mut Cdrom) -> (u8, Vec<u8>) {
        cd.write8(0, 1);
        let irq = cd.read8(3) & 7;
        let mut bytes = Vec::new();
        while (cd.read8(0) & (1 << 5)) != 0 {
            bytes.push(cd.read8(1));
        }
        cd.write8(0, 1);
        cd.write8(3, 0x07); // CLRINT
        (irq, bytes)
    }

    #[test]
    fn get_id_and_setloc_read_deliver_mode2_sector_data() {
        let mut cd = Cdrom::new();
        let sectors = (0..32).map(|lba| make_mode2_sector(lba, (lba + 0x40) as u8)).collect();
        cd.insert_memory_disc(
            vec![Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end: 32 }],
            sectors,
        );

        // Enable all CD-ROM IRQs in HINTMSK (bank 1, offset 2).
        cd.write8(0, 1);
        cd.write8(2, 0x1F);

        // Send GetID (0x1A).
        cd.write8(0, 0);
        cd.write8(1, 0x1A);
        cd.step_to(30_000);
        assert!(cd.take_irq());
        let (irq, resp) = ack_int(&mut cd);
        assert_eq!(irq, 3);
        assert_eq!(resp, vec![0x02]);

        cd.step_to(60_000);
        assert!(cd.take_irq());
        let (irq, resp) = ack_int(&mut cd);
        assert_eq!(irq, 2);
        assert_eq!(resp, vec![0x02, 0x00, 0x20, 0x00, b'S', b'C', b'E', b'A']);

        // Setloc(00:02:16) -> LBA 16, then ReadN (0x06).
        cd.write8(0, 0);
        cd.write8(2, 0x00);
        cd.write8(2, 0x02);
        cd.write8(2, 0x16);
        cd.write8(1, 0x02);
        cd.step_to(100_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.write8(0, 0);
        cd.write8(1, 0x06);
        cd.step_to(130_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        // Advance one 1x sector period and receive INT1.
        cd.step_to(130_000 + CYCLES_PER_SECTOR_1X);
        let (irq, _) = ack_int(&mut cd);
        assert_eq!(irq, 1);

        // Set BFRD=1 and verify first 32-bit DMA word matches LBA 16 payload tag (0x50..0x53).
        cd.write8(0, 0);
        cd.write8(3, 0x80);
        assert_ne!(cd.read8(0) & (1 << 6), 0); // DRQSTS set
        assert_eq!(cd.read_dma_word(), 0x5352_5150);
    }

    #[test]
    fn xa_adpcm_sector_decodes_and_resamples_to_44100hz_without_int1() {
        let mut cd = Cdrom::new();
        let mut sector = [0u8; SECTOR];
        sector[15] = 2;
        sector[16] = 1; // file = 1
        sector[17] = 2; // channel = 2
        sector[18] = 0x64; // Form2 + Audio + RT
        sector[19] = 0x01; // 4-bit, 37.8 kHz, Stereo
        // Put non-zero nibbles in first sound group.
        sector[24 + 16] = 0x77;

        cd.insert_memory_disc(
            vec![Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end: 2 }],
            vec![sector, make_mode2_sector(1, 0xAA)],
        );

        // Setmode = 0xC8 (2x speed, XA-ADPCM enable, XA-Filter enable).
        cd.write8(0, 0);
        cd.write8(2, 0xC8);
        cd.write8(1, 0x0E);
        cd.step_to(30_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        // Setfilter(1, 2).
        cd.write8(0, 0);
        cd.write8(2, 1);
        cd.write8(2, 2);
        cd.write8(1, 0x0D);
        cd.step_to(60_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        // ReadS from LBA 0.
        cd.write8(0, 0);
        cd.write8(1, 0x1B);
        cd.step_to(90_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        // LBA 0 is XA-ADPCM: produces 44.1 kHz samples and NO INT1.
        cd.step_to(90_000 + CYCLES_PER_SECTOR_2X);
        cd.write8(0, 1);
        assert_eq!(cd.read8(3) & 7, 0);

        let mut count = 0usize;
        let mut non_zero = false;
        cd.drain_audio(|l, r| {
            count += 1;
            if l != 0 || r != 0 {
                non_zero = true;
            }
        });
        // 18 groups * 4 stereo blocks * 28 samples = 2016 samples @ 37.8 kHz -> 2352 @ 44.1 kHz.
        assert_eq!(count, 2352);
        assert!(non_zero);
    }

    #[test]
    fn msf_bcd_roundtrip_respects_two_second_lead_in() {
        assert_eq!(lba_to_bcd_msf(0), (0x00, 0x02, 0x00));
        assert_eq!(bcd_msf_to_lba(0x00, 0x02, 0x00), Some(0));
        assert_eq!(lba_to_bcd_msf(16), (0x00, 0x02, 0x16));
        assert_eq!(bcd_msf_to_lba(0x00, 0x02, 0x16), Some(16));
        assert_eq!(bcd_msf_to_lba(0x00, 0x60, 0x00), None);
        assert_eq!(bcd_msf_to_lba(0x00, 0x02, 0x75), None);
    }

    #[test]
    fn test_04_and_05_report_zero_scex_counters_outside_lead_in() {
        let mut cd = Cdrom::new();
        cd.insert_memory_disc(
            vec![Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end: 2 }],
            vec![make_mode2_sector(0, 0x11), make_mode2_sector(1, 0x22)],
        );

        // Test(0x04): Start SCEx reading and reset counters -> INT3(stat).
        cd.write8(0, 0);
        cd.write8(2, 0x04);
        cd.write8(1, 0x19);
        cd.step_to(30_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        // Test(0x05): Read SCEx counters on a normal data disc -> INT3(0, 0).
        cd.write8(0, 0);
        cd.write8(2, 0x05);
        cd.write8(1, 0x19);
        cd.step_to(60_000);
        assert_eq!(ack_int(&mut cd), (3, vec![0, 0]));
    }

    #[test]
    fn int1_pairs_each_sector_and_bfrd_reloads_after_partial_read() {
        let mut cd = Cdrom::new();
        cd.insert_memory_disc(
            vec![Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end: 3 }],
            vec![
                make_mode2_sector(0, 0x11),
                make_mode2_sector(1, 0x22),
                make_mode2_sector(2, 0x33),
            ],
        );

        // Setmode = 0x80 (2x speed) + ReadN.
        cd.write8(0, 0);
        cd.write8(2, 0x80);
        cd.write8(1, 0x0E);
        cd.step_to(30_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.write8(0, 0);
        cd.write8(1, 0x06);
        cd.step_to(60_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        // Let TWO sectors arrive before acknowledging the first INT1.
        cd.step_to(60_000 + CYCLES_PER_SECTOR_2X * 2 + 1_000);
        assert_eq!(ack_int(&mut cd).0, 1);

        // Load sector 0 with BFRD=1 and read only 4 bytes (partial read, never clearing BFRD=0).
        cd.write8(0, 0);
        cd.write8(3, 0x80);
        assert_eq!(cd.read8(2), 0x11);
        assert_eq!(cd.read8(2), 0x12);
        // Writing BFRD=1 again on the SAME sector must NOT reset data_pos.
        cd.write8(3, 0x80);
        assert_eq!(cd.read8(2), 0x13);

        // Promote queued INT1 for sector 1; writing BFRD=1 MUST load sector 1 even though BFRD was still 1.
        cd.step_to(60_000 + CYCLES_PER_SECTOR_2X * 2 + 5_000);
        assert_eq!(ack_int(&mut cd).0, 1);
        cd.write8(0, 0);
        cd.write8(3, 0x80);
        assert_eq!(cd.read8(2), 0x22);
    }

    #[test]
    fn hclrctl_ack_preserves_result_fifo_until_read() {
        let mut cd = Cdrom::new();
        cd.insert_memory_disc(
            vec![Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end: 1 }],
            vec![make_mode2_sector(0, 0x00)],
        );

        // Issue Nop (0x01) -> INT3(stat = 0x02).
        cd.write8(0, 0);
        cd.write8(1, 0x01);
        cd.step_to(30_000);

        // Acknowledge HINTSTS BEFORE reading RESULT (early PsyQ CD_intr order).
        cd.write8(0, 1);
        assert_eq!(cd.read8(3) & 0x07, 3);
        cd.write8(3, 0x07);

        // RSLRRDY (HSTS bit 5) must remain set and RESULT must still yield 0x02.
        assert_ne!(cd.read8(0) & 0x20, 0, "RSLRRDY must stay set after HCLRCTL ack");
        assert_eq!(cd.read8(1), 0x02);
        assert_eq!(cd.read8(0) & 0x20, 0, "RSLRRDY clears once all result bytes are read");
    }

    #[test]
    fn play_after_seekp_updates_autopause_track() {
        let mut cd = Cdrom::new();
        let mut audio_sector = [0u8; SECTOR];
        audio_sector[0] = 0x34;
        audio_sector[1] = 0x12;
        cd.insert_memory_disc(
            vec![
                Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end: 2 },
                Track { number: 2, kind: TrackKind::Audio, pause: 2, start: 2, end: 4 },
            ],
            vec![make_mode2_sector(0, 0), make_mode2_sector(1, 0), audio_sector, audio_sector],
        );

        // Setmode(0x03): CD-DA + AutoPause.
        cd.write8(0, 0);
        cd.write8(2, 0x03);
        cd.write8(1, 0x0E);
        cd.step_to(30_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        // Setloc(00:02:02 = LBA 2, start of track 2) then SeekP (0x16).
        cd.write8(0, 0);
        cd.write8(2, 0x00);
        cd.write8(2, 0x02);
        cd.write8(2, 0x02);
        cd.write8(1, 0x02);
        cd.step_to(60_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.write8(0, 0);
        cd.write8(1, 0x16);
        cd.step_to(90_000);
        assert_eq!(ack_int(&mut cd).0, 3);
        cd.step_to(140_000);
        assert_eq!(ack_int(&mut cd).0, 2);

        // Play() with no track parameter must adopt track 2 as play_track, not auto-pause on LBA 2.
        cd.write8(0, 0);
        cd.write8(1, 0x03);
        cd.step_to(170_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.step_to(170_000 + CYCLES_PER_SECTOR_1X + 1_000);
        assert_eq!(cd.current_lba(), 3, "Play after SeekP must advance instead of auto-pausing");
        let mut samples = Vec::new();
        cd.drain_audio(|l, r| samples.push((l, r)));
        assert_eq!(samples.len(), 588);
    }
}

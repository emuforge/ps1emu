//! PlayStation CXD1815Q CD-ROM controller state machine, Mode 2 Form 1/2
//! sector delivery, XA-ADPCM decoding, and CD-DA audio streaming.
//!
//! Hardware facts rest on `psx-spx` (`stable` commit `6d7d1bc1`), CDROM Drive
//! and CDROM Format.
#![forbid(unsafe_code)]

mod xa;

use std::collections::VecDeque;

pub use forge_disc::{
    Disc, SECTOR, SECTORS_PER_SECOND, SUBCODE, SUBQ, Track, TrackKind, encode_subq_interleaved,
    extract_subq_interleaved, subq_crc, subq_crc_valid,
};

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
/// What a seek takes for each sector of distance, on top of one sector's time. A seek across a
/// whole disc (about 330,000 sectors) then takes some 0.6 s.
const SEEK_CYCLES_PER_SECTOR: u64 = 60;
/// The longest distance a seek is charged for.
const SEEK_MAX_SECTORS: u64 = 330_000;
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

    fn has_subchannel(&self) -> bool {
        match self {
            Self::Forge(d) => d.has_subchannel(),
            Self::Shared { disc, .. } => disc.lock().expect("disc lock").has_subchannel(),
            Self::Memory { .. } => false,
        }
    }

    fn read_subq(&mut self, lba: u32) -> Option<[u8; SUBQ]> {
        match self {
            Self::Forge(d) => d.read_subq(lba).ok(),
            Self::Shared { disc, .. } => disc.lock().expect("disc lock").read_subq(lba).ok(),
            Self::Memory { .. } => None,
        }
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

/// Maximum HC05 response length in bytes (hardware result FIFO depth).
const MAX_RESPONSE_BYTES: usize = 16;
/// Number of pre-allocated 2352-byte sector buffers in the queued-response pool.
/// The CXD1815Q caps queued `INT1` sectors at 8; 16 slots give headroom for any
/// savestate without heap allocation.
const SECTOR_POOL_SIZE: usize = 16;
/// Pre-allocated stereo sample capacity in `audio_out` (covers the largest single
/// 18.9 kHz mono 4-bit XA-ADPCM sector of 9,408 pairs, plus headroom).
const AUDIO_OUT_CAPACITY: usize = 12_288;

/// Queued HC05 response waiting for delivery once `HINTSTS[2:0]` is clear.
#[derive(Clone, Copy, Debug, Default)]
struct QueuedResponse {
    irq: u8,
    bytes: [u8; MAX_RESPONSE_BYTES],
    len: u8,
    sector_slot: Option<u8>,
}

impl QueuedResponse {
    #[inline]
    fn new(irq: u8, src: &[u8], sector_slot: Option<u8>) -> Self {
        let mut bytes = [0u8; MAX_RESPONSE_BYTES];
        let len = src.len().min(MAX_RESPONSE_BYTES);
        bytes[..len].copy_from_slice(&src[..len]);
        Self { irq, bytes, len: len as u8, sector_slot }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }
}

/// Wire-layout mirror of `QueuedResponse` used only when probing savestate shape
/// (`StateIo::probe`), never allocated during normal save/load.
#[derive(Default)]
struct QueuedResponseWire {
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
forge_state::state_struct!(QueuedResponseWire { irq, bytes, sector });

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

    pending_sector: Box<[u8; SECTOR]>,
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
    /// Latched Subchannel Q position `(track, index, rmm, rss, rff, amm, ass, asect)` updated
    /// only when a sector's Subchannel Q passes ECMA-130 CRC-16 validation (per `psx-spx`).
    last_subq: [u8; 8],
    has_last_subq: bool,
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

    // Pre-allocated sector buffer pool for queued INT1 responses + reusable read scratch
    sector_pool: Box<[[u8; SECTOR]; SECTOR_POOL_SIZE]>,
    sector_pool_used: u16,
    sector_scratch: Box<[u8; SECTOR]>,

    // IRQ2 edge latch
    irq_line: bool,
    irq_requested: bool,

    // XA-ADPCM decoder & stereo 44.1 kHz output staging buffer for SPU
    xa: XaDecoder,
    audio_out: Vec<(i16, i16)>,
}

impl forge_state::Stateful for Cdrom {
    fn state(&mut self, io: &mut forge_state::StateIo) {
        let Self {
            disc: _,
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
            last_subq: _,
            has_last_subq: _,
            report_peak_right,
            current_cycle,
            pending_cmd,
            cmd_due_cycle,
            second_stage,
            second_due_cycle,
            sector_due_cycle,
            promote_due_cycle,
            response_queue,
            sector_pool,
            sector_pool_used,
            sector_scratch: _,
            irq_line,
            irq_requested,
            xa,
            audio_out,
        } = self;

        io.io(region);
        io.io(shell_open);
        io.io(shell_was_open);
        io.io(index);
        io.io(hintmsk);
        io.io(hintsts);
        io.io(hchpctl);
        io.io(adpctl);
        io.io(soundmap_ci);
        io.io(soundmap_buf);
        io.io(atv_pending);
        io.io(atv_active);
        io.io(param_fifo);
        io.io(result_fifo);
        io.io(result_len);
        io.io(result_pos);
        io.io(pending_sector);
        io.io(has_pending_sector);
        io.io(data_fifo);
        io.io(data_len);
        io.io(data_pos);
        io.io(mode);
        io.io(effective_whole_sector);
        io.io(filter_file);
        io.io(filter_channel);
        io.io(muted);
        io.io(motor_on);
        io.io(seeking);
        io.io(drive_mode);
        io.io(xa_playing);
        io.io(current_lba);
        io.io(setloc_lba);
        io.io(setloc_pending);
        io.io(play_track);
        io.io(last_header);
        io.io(has_last_header);
        io.io(report_peak_right);
        io.io(current_cycle);
        io.io(pending_cmd);
        io.io(cmd_due_cycle);
        io.io(second_stage);
        io.io(second_due_cycle);
        io.io(sector_due_cycle);
        io.io(promote_due_cycle);

        // Preserve exact `VecDeque<{ irq: u8, bytes: Vec<u8>, sector: Option<Vec<u8>> }>`
        // wire layout and probe shape with zero heap allocations during save/load.
        if !io.shape().is_empty() {
            io.io(&mut VecDeque::<QueuedResponseWire>::new());
        } else if io.loading() {
            response_queue.clear();
            *sector_pool_used = 0;
            let mut qlen = 0u64;
            io.io(&mut qlen);
            if io.failed().is_none() {
                if qlen > 1024 {
                    io.fail("CD-ROM response queue length too large");
                } else {
                    for _ in 0..qlen {
                        let mut irq = 0u8;
                        io.io(&mut irq);
                        let mut blen = 0u64;
                        io.io(&mut blen);
                        if io.failed().is_some() {
                            break;
                        }
                        if blen > 1024 {
                            io.fail("CD-ROM response length too large");
                            break;
                        }
                        let mut bytes = [0u8; MAX_RESPONSE_BYTES];
                        let keep = (blen as usize).min(MAX_RESPONSE_BYTES);
                        io.bytes(&mut bytes[..keep]);
                        let mut rem = (blen as usize).saturating_sub(keep);
                        let mut discard = [0u8; 16];
                        while rem > 0 {
                            let chunk = rem.min(discard.len());
                            io.bytes(&mut discard[..chunk]);
                            rem -= chunk;
                        }
                        let mut has_sec = false;
                        io.io(&mut has_sec);
                        if io.failed().is_some() {
                            break;
                        }
                        let sector_slot = if has_sec {
                            let mut slen = 0u64;
                            io.io(&mut slen);
                            if io.failed().is_some() {
                                break;
                            }
                            if slen == SECTOR as u64 {
                                let free = !*sector_pool_used;
                                if free == 0 {
                                    io.fail("CD-ROM sector pool exhausted while loading savestate");
                                    break;
                                }
                                let slot = free.trailing_zeros() as u8;
                                *sector_pool_used |= 1u16 << slot;
                                io.bytes(&mut sector_pool[usize::from(slot)]);
                                Some(slot)
                            } else if slen <= 65_536 {
                                let mut rem = slen as usize;
                                let mut discard = [0u8; 256];
                                while rem > 0 {
                                    let chunk = rem.min(discard.len());
                                    io.bytes(&mut discard[..chunk]);
                                    rem -= chunk;
                                }
                                None
                            } else {
                                io.fail("CD-ROM sector length too large");
                                break;
                            }
                        } else {
                            None
                        };
                        if io.failed().is_some() {
                            break;
                        }
                        response_queue.push_back(QueuedResponse {
                            irq,
                            bytes,
                            len: keep as u8,
                            sector_slot,
                        });
                    }
                }
            }
        } else {
            let mut qlen = response_queue.len() as u64;
            io.io(&mut qlen);
            for resp in response_queue.iter() {
                let mut irq = resp.irq;
                io.io(&mut irq);
                let mut blen = u64::from(resp.len);
                io.io(&mut blen);
                let mut bytes_copy = resp.bytes;
                io.bytes(&mut bytes_copy[..usize::from(resp.len)]);
                let mut has_sec = resp.sector_slot.is_some();
                io.io(&mut has_sec);
                if let Some(slot) = resp.sector_slot {
                    let mut slen = SECTOR as u64;
                    io.io(&mut slen);
                    io.bytes(&mut sector_pool[usize::from(slot)]);
                }
            }
        }

        io.io(irq_line);
        io.io(irq_requested);
        io.io(xa);
        io.io(audio_out);
    }
}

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
            pending_sector: Box::new([0; SECTOR]),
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
            last_subq: [0; 8],
            has_last_subq: false,
            report_peak_right: false,
            current_cycle: 0,
            pending_cmd: None,
            cmd_due_cycle: u64::MAX,
            second_stage: None,
            second_due_cycle: u64::MAX,
            sector_due_cycle: u64::MAX,
            promote_due_cycle: u64::MAX,
            response_queue: VecDeque::with_capacity(16),
            sector_pool: Box::new([[0; SECTOR]; SECTOR_POOL_SIZE]),
            sector_pool_used: 0,
            sector_scratch: Box::new([0; SECTOR]),
            irq_line: false,
            irq_requested: false,
            xa: XaDecoder::new(),
            audio_out: Vec::with_capacity(AUDIO_OUT_CAPACITY),
        }
    }

    /// Reset CD-ROM controller registers and queues in place without reallocating buffers,
    /// while keeping any inserted disc.
    pub fn reset(&mut self) {
        self.shell_open = false;
        self.shell_was_open = false;
        self.index = 0;
        self.hintmsk = 0;
        self.hintsts = 0;
        self.hchpctl = 0;
        self.adpctl = 0;
        self.soundmap_ci = 0;
        self.soundmap_buf.clear();
        self.atv_pending = [0x80, 0x00, 0x80, 0x00];
        self.atv_active = [0x80, 0x00, 0x80, 0x00];
        self.param_fifo.clear();
        self.result_fifo.fill(0);
        self.result_len = 0;
        self.result_pos = 0;
        self.pending_sector.fill(0);
        self.has_pending_sector = false;
        self.data_fifo.fill(0);
        self.data_len = 0;
        self.data_pos = 0;
        self.mode = 0;
        self.effective_whole_sector = false;
        self.filter_file = 0;
        self.filter_channel = 0;
        self.muted = false;
        self.motor_on = self.disc.is_some();
        self.seeking = false;
        self.drive_mode = DriveMode::Idle;
        self.xa_playing = false;
        self.current_lba = 0;
        self.setloc_lba = 0;
        self.setloc_pending = false;
        self.play_track = 1;
        self.last_header.fill(0);
        self.has_last_header = false;
        self.last_subq.fill(0);
        self.has_last_subq = false;
        self.report_peak_right = false;
        self.current_cycle = 0;
        self.pending_cmd = None;
        self.cmd_due_cycle = u64::MAX;
        self.second_stage = None;
        self.second_due_cycle = u64::MAX;
        self.sector_due_cycle = u64::MAX;
        self.promote_due_cycle = u64::MAX;
        self.response_queue.clear();
        self.sector_pool_used = 0;
        self.irq_line = false;
        self.irq_requested = false;
        self.xa.reset();
        self.audio_out.clear();
    }

    /// Bring the drive to rest the way a console's kernel leaves it after reading a file
    /// itself: nothing queued, no second response still to come, no interrupt waiting, and
    /// every interrupt cause enabled. The disc, the head position and the mode stay.
    pub fn settle(&mut self) {
        self.param_fifo.clear();
        self.result_len = 0;
        self.result_pos = 0;
        self.seeking = false;
        self.drive_mode = DriveMode::Idle;
        self.xa_playing = false;
        self.pending_cmd = None;
        self.cmd_due_cycle = u64::MAX;
        self.second_stage = None;
        self.second_due_cycle = u64::MAX;
        self.sector_due_cycle = u64::MAX;
        self.promote_due_cycle = u64::MAX;
        self.response_queue.clear();
        self.sector_pool_used = 0;
        self.hintmsk = 0x1F;
        self.hintsts = 0;
        self.irq_line = false;
        self.irq_requested = false;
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
        self.last_subq.fill(0);
        self.has_last_subq = false;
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
        self.last_subq.fill(0);
        self.has_last_subq = false;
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
        self.has_last_header = false;
        self.last_subq.fill(0);
        self.has_last_subq = false;
        self.second_stage = None;
        self.second_due_cycle = u64::MAX;
        self.sector_due_cycle = u64::MAX;
        if had_disc {
            self.enqueue_response(5, &[0x11, 0x08]);
        }
    }

    /// Open the drive lid and change the disc. It is read once [`Cdrom::close_lid`] is called.
    pub fn change_disc(&mut self, disc: Disc) {
        self.eject_disc();
        self.disc = Some(DiscImage::Forge(disc));
        self.current_lba = 0;
        self.xa.reset();
    }

    /// Close the drive lid: the disc under it spins up.
    pub fn close_lid(&mut self) {
        self.shell_open = false;
        self.motor_on = self.disc.is_some();
    }

    /// Whether the drive lid is open.
    #[must_use]
    pub fn lid_open(&self) -> bool {
        self.shell_open
    }

    /// Returns `true` if a disc is currently inserted and the lid is closed.
    #[inline]
    pub fn has_disc(&self) -> bool {
        self.disc.is_some() && !self.shell_open
    }

    /// Returns `true` if the inserted disc provides `.sbi` or embedded CHD subchannel data.
    #[inline]
    pub fn disc_has_subchannel(&self) -> bool {
        self.disc.as_ref().is_some_and(DiscImage::has_subchannel)
    }

    /// Serialize or restore the latched Subchannel Q fields (savestate `PS10` v2+).
    pub fn state_subq(&mut self, io: &mut forge_state::StateIo) {
        io.io(&mut self.last_subq);
        io.io(&mut self.has_last_subq);
    }

    /// Clear the latched Subchannel Q register (used when loading older v1 savestates).
    pub fn reset_subq_latch(&mut self) {
        self.last_subq.fill(0);
        self.has_last_subq = false;
    }

    /// Read a raw 2352-byte sector directly from the inserted disc (helper for BIOS/tools).
    pub fn read_raw_sector(&mut self, lba: u32, buf: &mut [u8; SECTOR]) -> bool {
        if self.shell_open {
            return false;
        }
        self.disc.as_mut().is_some_and(|d| d.read(lba, buf))
    }

    /// Read a raw 2352-byte sector into the reusable `sector_scratch` buffer without
    /// stack zero-initialization.
    #[inline]
    fn read_raw_sector_into_scratch(&mut self, lba: u32) -> bool {
        if self.shell_open {
            return false;
        }
        let buf = &mut *self.sector_scratch;
        self.disc.as_mut().is_some_and(|d| d.read(lba, buf))
    }

    /// Allocate a free 2352-byte slot from the pre-allocated sector pool.
    #[inline]
    fn alloc_sector_slot(&mut self) -> Option<u8> {
        let free = !self.sector_pool_used;
        if free == 0 {
            return None;
        }
        let idx = free.trailing_zeros() as u8;
        self.sector_pool_used |= 1u16 << idx;
        Some(idx)
    }

    /// Return a previously allocated sector pool slot to the free bitmap.
    #[inline]
    fn free_sector_slot(&mut self, slot: u8) {
        debug_assert!(usize::from(slot) < SECTOR_POOL_SIZE);
        self.sector_pool_used &= !(1u16 << slot);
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
    fn enqueue_response(&mut self, irq: u8, bytes: &[u8]) {
        if (self.hintsts & 0x07) == 0 && self.response_queue.is_empty() {
            self.deliver_response_bytes(irq, bytes);
        } else {
            if irq == 1 {
                self.evict_oldest_int1_if_full();
            }
            self.response_queue.push_back(QueuedResponse::new(irq, bytes, None));
        }
    }

    /// Push a response paired with the raw sector currently in `self.sector_scratch` (for `INT1`),
    /// capping queued `INT1` sectors at the CXD1815Q 8-sector hardware buffer depth.
    fn enqueue_response_with_scratch_sector(&mut self, irq: u8, bytes: &[u8]) {
        if (self.hintsts & 0x07) == 0 && self.response_queue.is_empty() {
            core::mem::swap(&mut self.pending_sector, &mut self.sector_scratch);
            self.has_pending_sector = true;
            self.deliver_response_bytes(irq, bytes);
        } else {
            if irq == 1 {
                self.evict_oldest_int1_if_full();
            }
            let slot = self.alloc_sector_slot();
            if let Some(idx) = slot {
                self.sector_pool[usize::from(idx)].copy_from_slice(&*self.sector_scratch);
            }
            self.response_queue.push_back(QueuedResponse::new(irq, bytes, slot));
        }
    }

    /// Evict the oldest queued `INT1` entry once 8 `INT1` responses are already pending.
    fn evict_oldest_int1_if_full(&mut self) {
        let queued_int1 = self.response_queue.iter().filter(|r| r.irq == 1).count();
        if queued_int1 >= 8
            && let Some(pos) = self.response_queue.iter().position(|r| r.irq == 1)
            && let Some(evicted) = self.response_queue.remove(pos)
            && let Some(slot) = evicted.sector_slot
        {
            self.free_sector_slot(slot);
        }
    }

    /// Load a queued response into the result FIFO, promote any paired sector, and assert `HINTSTS[2:0]`.
    fn deliver_response(&mut self, resp: QueuedResponse) {
        if let Some(slot) = resp.sector_slot {
            self.pending_sector.copy_from_slice(&self.sector_pool[usize::from(slot)]);
            self.has_pending_sector = true;
            self.free_sector_slot(slot);
        }
        self.deliver_response_bytes(resp.irq, resp.as_bytes());
    }

    /// Load response bytes directly into the result FIFO and assert `HINTSTS[2:0]`.
    #[inline]
    fn deliver_response_bytes(&mut self, irq: u8, bytes: &[u8]) {
        self.result_fifo.fill(0);
        let len = bytes.len().min(MAX_RESPONSE_BYTES);
        self.result_fifo[..len].copy_from_slice(&bytes[..len]);
        self.result_len = len;
        self.result_pos = 0;
        self.hintsts = (self.hintsts & !0x07) | (irq & 0x07);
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
    #[inline]
    pub fn read_data16(&mut self) -> u16 {
        if self.data_pos + 2 <= self.data_len {
            let p = self.data_pos;
            self.data_pos = p + 2;
            return u16::from_le_bytes([self.data_fifo[p], self.data_fifo[p + 1]]);
        }
        let lo = u16::from(self.read_data_byte());
        let hi = u16::from(self.read_data_byte());
        lo | (hi << 8)
    }

    /// Bulk-read `dst.len()` bytes (must be a multiple of 4) for DMA3 transfers from the
    /// active data sector buffer, matching repeated `read_dma_word` calls byte-for-byte.
    #[inline]
    pub fn read_dma_slice(&mut self, dst: &mut [u8]) {
        let len = dst.len();
        if self.data_pos + len <= self.data_len {
            let p = self.data_pos;
            dst.copy_from_slice(&self.data_fifo[p..p + len]);
            self.data_pos = p + len;
            return;
        }
        for chunk in dst.as_chunks_mut::<4>().0 {
            *chunk = self.read_dma_word().to_le_bytes();
        }
    }

    /// Read a 32-bit word for DMA3 transfers from the active data sector buffer.
    #[inline]
    pub fn read_dma_word(&mut self) -> u32 {
        if self.data_pos + 4 <= self.data_len {
            let p = self.data_pos;
            self.data_pos = p + 4;
            return u32::from_le_bytes([
                self.data_fifo[p],
                self.data_fifo[p + 1],
                self.data_fifo[p + 2],
                self.data_fifo[p + 3],
            ]);
        }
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

    /// How long a seek to `target` takes: the time of one sector at the drive's speed, for the
    /// head to find its place, and more the further it goes.
    fn seek_cycles(&self, target: u32) -> u64 {
        let distance = u64::from(self.current_lba.abs_diff(target)).min(SEEK_MAX_SECTORS);
        self.sector_period_cycles() + distance * SEEK_CYCLES_PER_SECTOR
    }

    /// A command that moves the drive came while a seek was underway: the seek ends here, with
    /// no answer of its own, and the drive is where the seek was going.
    fn supersede_seek(&mut self) {
        if let Some(SecondStage::SeekL(target) | SecondStage::SeekP(target)) = self.second_stage {
            self.second_stage = None;
            self.second_due_cycle = u64::MAX;
            self.seeking = false;
            self.current_lba = target;
            self.xa.reset();
        }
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
                self.enqueue_response(3, &[stat]);
                if !self.shell_open {
                    self.shell_was_open = false;
                }
            }
            // 0x02 Setloc(amm, ass, asect)
            0x02 => {
                if pcount < 3 {
                    self.enqueue_response(5, &[stat | 0x01, 0x20]);
                    return;
                }
                if let Some(lba) = bcd_msf_to_lba(params[0], params[1], params[2]) {
                    self.setloc_lba = lba;
                    self.setloc_pending = true;
                    self.enqueue_response(3, &[stat]);
                } else {
                    self.enqueue_response(5, &[stat | 0x01, 0x10]);
                }
            }
            // 0x03 Play([track_bcd])
            0x03 => {
                if !self.has_disc() {
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                }
                self.supersede_seek();
                let track_param = if pcount >= 1 { params[0] } else { 0 };
                if track_param != 0 {
                    let Some(tnum) = from_bcd(track_param) else {
                        self.enqueue_response(5, &[stat | 0x01, 0x10]);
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
                let new_stat = self.stat_byte();
                self.enqueue_response(3, &[new_stat]);
            }
            // 0x04 Forward / 0x05 Backward
            0x04 | 0x05 => {
                if !matches!(self.drive_mode, DriveMode::Playing { .. }) {
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                }
                let step = if cmd == 0x04 { 4 } else { -4 };
                self.drive_mode = DriveMode::Playing { speed_step: step };
                let new_stat = self.stat_byte();
                self.enqueue_response(3, &[new_stat]);
            }
            // 0x06 ReadN / 0x1B ReadS
            0x06 | 0x1B => {
                if !self.has_disc() {
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                }
                self.supersede_seek();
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
                let new_stat = self.stat_byte();
                self.enqueue_response(3, &[new_stat]);
            }
            // 0x07 MotorOn
            0x07 => {
                if !self.has_disc() {
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                }
                if self.motor_on {
                    self.enqueue_response(5, &[stat | 0x01, 0x20]);
                    return;
                }
                self.enqueue_response(3, &[stat]);
                self.second_stage = Some(SecondStage::MotorOn);
                self.second_due_cycle = self.current_cycle.saturating_add(40_000);
            }
            // 0x08 Stop
            0x08 => {
                self.supersede_seek();
                self.drive_mode = DriveMode::Idle;
                self.seeking = false;
                self.xa_playing = false;
                self.sector_due_cycle = u64::MAX;
                let first_stat = self.stat_byte();
                self.enqueue_response(3, &[first_stat]);
                self.second_stage = Some(SecondStage::Stop);
                self.second_due_cycle = self.current_cycle.saturating_add(50_000);
            }
            // 0x09 Pause
            0x09 => {
                self.supersede_seek();
                let first_stat = self.stat_byte();
                let was_active = self.drive_mode != DriveMode::Idle;
                self.drive_mode = DriveMode::Idle;
                self.seeking = false;
                self.xa_playing = false;
                self.sector_due_cycle = u64::MAX;
                self.enqueue_response(3, &[first_stat]);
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
                let new_stat = self.stat_byte();
                self.enqueue_response(3, &[new_stat]);
                self.second_stage = Some(SecondStage::Init);
                self.second_due_cycle = self.current_cycle.saturating_add(40_000);
            }
            // 0x0B Mute
            0x0B => {
                self.muted = true;
                self.enqueue_response(3, &[stat]);
            }
            // 0x0C Demute
            0x0C => {
                self.muted = false;
                self.enqueue_response(3, &[stat]);
            }
            // 0x0D Setfilter(file, channel)
            0x0D => {
                if pcount < 2 {
                    self.enqueue_response(5, &[stat | 0x01, 0x20]);
                    return;
                }
                self.filter_file = params[0];
                self.filter_channel = params[1];
                self.enqueue_response(3, &[stat]);
            }
            // 0x0E Setmode(mode)
            0x0E => {
                if pcount < 1 {
                    self.enqueue_response(5, &[stat | 0x01, 0x20]);
                    return;
                }
                self.mode = params[0];
                // Bit 4 (Ignore Bit) causes hardware to retain the previous sector size bit.
                if (self.mode & 0x10) == 0 {
                    self.effective_whole_sector = (self.mode & 0x20) != 0;
                }
                self.enqueue_response(3, &[stat]);
            }
            // 0x0F Getparam
            0x0F => {
                let resp = [stat, self.mode, 0x00, self.filter_file, self.filter_channel];
                self.enqueue_response(3, &resp);
            }
            // 0x10 GetlocL
            0x10 => {
                if !self.has_disc() || self.seeking || !self.has_last_header {
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                }
                let header = self.last_header;
                self.enqueue_response(3, &header);
            }
            // 0x11 GetlocP
            0x11 => {
                if !self.has_disc() {
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                }
                let (track, index, rmm, rss, rff, amm, ass, asect) = self.subq_position();
                self.enqueue_response(3, &[track, index, rmm, rss, rff, amm, ass, asect]);
            }
            // 0x12 SetSession(session)
            0x12 => {
                if pcount < 1 {
                    self.enqueue_response(5, &[stat | 0x01, 0x20]);
                    return;
                }
                let session = params[0];
                if session == 0 {
                    self.enqueue_response(5, &[stat | 0x01, 0x10]);
                    return;
                }
                if !self.has_disc() || self.drive_mode != DriveMode::Idle {
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                }
                self.seeking = true;
                let new_stat = self.stat_byte();
                self.enqueue_response(3, &[new_stat]);
                self.second_stage = Some(SecondStage::SetSession(session));
                self.second_due_cycle = self.current_cycle.saturating_add(40_000);
            }
            // 0x13 GetTN -> (stat, first_bcd, last_bcd)
            0x13 => {
                let Some(disc) = self.disc.as_ref().filter(|_| !self.shell_open) else {
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                };
                let tracks = disc.tracks();
                let first = tracks.first().map_or(1, |t| t.number);
                let last = tracks.last().map_or(1, |t| t.number);
                self.enqueue_response(3, &[stat, to_bcd(first), to_bcd(last)]);
            }
            // 0x14 GetTD(track_bcd) -> (stat, mm_bcd, ss_bcd)
            0x14 => {
                if pcount < 1 {
                    self.enqueue_response(5, &[stat | 0x01, 0x20]);
                    return;
                }
                let Some(disc) = self.disc.as_ref().filter(|_| !self.shell_open) else {
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                };
                let Some(tnum) = from_bcd(params[0]) else {
                    self.enqueue_response(5, &[stat | 0x01, 0x10]);
                    return;
                };
                let lba = if tnum == 0 {
                    disc.sectors()
                } else if let Some(tr) = disc.tracks().iter().find(|t| t.number == tnum) {
                    tr.start
                } else {
                    self.enqueue_response(5, &[stat | 0x01, 0x10]);
                    return;
                };
                let (mm, ss, _) = lba_to_bcd_msf(lba);
                self.enqueue_response(3, &[stat, mm, ss]);
            }
            // 0x15 SeekL / 0x16 SeekP
            0x15 | 0x16 => {
                if !self.has_disc() {
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                }
                self.supersede_seek();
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
                let new_stat = self.stat_byte();
                self.enqueue_response(3, &[new_stat]);
                self.second_stage = Some(if cmd == 0x15 {
                    SecondStage::SeekL(target)
                } else {
                    SecondStage::SeekP(target)
                });
                self.second_due_cycle = self.current_cycle.saturating_add(self.seek_cycles(target));
            }
            // 0x19 Test(sub, ...)
            0x19 => {
                if pcount < 1 {
                    self.enqueue_response(5, &[stat | 0x01, 0x20]);
                    return;
                }
                match params[0] {
                    // 19h,04h: Start SCEx reading and reset counters.
                    // 19h,05h: Read SCEx counters (total_read, scex_matched).
                    // On genuine unmodded hardware outside the lead-in wobble groove, no SCEx
                    // strings arrive, so both counters stay (0, 0). Returning non-zero mimics
                    // a modchip and triggers anti-modchip lockout in retail games.
                    0x04 => self.enqueue_response(3, &[stat]),
                    0x05 => self.enqueue_response(3, &[0, 0]),
                    // 10 Jan 1997, vC2 (PU-18 US/EUR retail)
                    0x20 => self.enqueue_response(3, &[0x97, 0x01, 0x10, 0xC2]),
                    // Switches: bit 0 = POS0, bit 1 = DoorOpen
                    0x21 => {
                        let sw = u8::from(self.current_lba == 0) | (u8::from(self.shell_open) << 1);
                        self.enqueue_response(3, &[sw]);
                    }
                    0x22 => self.enqueue_response(3, self.region.test22_string()),
                    0x23 => self.enqueue_response(3, b"CXD2545Q"),
                    0x24 => self.enqueue_response(3, b"CXD2510Q"),
                    0x25 => self.enqueue_response(3, b"CXD1815Q"),
                    _ => self.enqueue_response(5, &[stat | 0x01, 0x10]),
                }
            }
            // 0x1A GetID
            0x1A => {
                if self.shell_open {
                    self.enqueue_response(5, &[0x11, 0x80]);
                    return;
                }
                self.enqueue_response(3, &[stat]);
                self.second_stage = Some(SecondStage::GetId);
                self.second_due_cycle = self.current_cycle.saturating_add(19_000);
            }
            // 0x1C Reset
            0x1C => {
                self.enqueue_response(3, &[stat]);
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
                    self.enqueue_response(5, &[stat | 0x01, 0x80]);
                    return;
                }
                self.drive_mode = DriveMode::Idle;
                self.seeking = false;
                self.sector_due_cycle = u64::MAX;
                let new_stat = self.stat_byte();
                self.enqueue_response(3, &[new_stat]);
                self.second_stage = Some(SecondStage::ReadToc);
                self.second_due_cycle = self.current_cycle.saturating_add(40_000);
            }
            // Unsupported command
            _ => {
                self.enqueue_response(5, &[stat | 0x01, 0x40]);
            }
        }
    }

    fn complete_second_stage(&mut self, stage: SecondStage) {
        match stage {
            SecondStage::GetId => {
                let Some(disc) = &self.disc else {
                    // No disc inserted
                    self.enqueue_response(5, &[0x08, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
                    return;
                };
                if !disc.is_data_disc() {
                    // Audio-only CD
                    self.enqueue_response(5, &[0x0A, 0x90, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
                } else {
                    // Licensed Mode 2 PlayStation disc
                    let letter = self.region.scex_letter();
                    self.enqueue_response(2, &[0x02, 0x00, 0x20, 0x00, b'S', b'C', b'E', letter]);
                }
            }
            SecondStage::Pause | SecondStage::Init | SecondStage::ReadToc => {
                let stat = self.stat_byte();
                self.enqueue_response(2, &[stat]);
            }
            SecondStage::Stop => {
                self.motor_on = false;
                self.current_lba = 0;
                self.has_last_header = false;
                self.last_subq.fill(0);
                self.has_last_subq = false;
                let stat = self.stat_byte();
                self.enqueue_response(2, &[stat]);
            }
            SecondStage::MotorOn => {
                self.motor_on = true;
                let stat = self.stat_byte();
                self.enqueue_response(2, &[stat]);
            }
            SecondStage::SeekL(target) => {
                self.seeking = false;
                self.current_lba = target;
                self.xa.reset();
                let is_audio = self
                    .disc
                    .as_ref()
                    .and_then(|d| d.track_at(target))
                    .is_some_and(|t| t.kind == TrackKind::Audio);
                if is_audio {
                    self.motor_on = false;
                    let stat = self.stat_byte();
                    self.enqueue_response(5, &[stat | 0x04, 0x04]);
                    return;
                }
                self.latch_subq(target);
                if self.read_raw_sector_into_scratch(target) {
                    self.last_header.copy_from_slice(&self.sector_scratch[12..20]);
                    self.has_last_header = true;
                }
                let stat = self.stat_byte();
                self.enqueue_response(2, &[stat]);
            }
            SecondStage::SeekP(target) => {
                self.seeking = false;
                self.current_lba = target;
                self.xa.reset();
                self.latch_subq(target);
                let stat = self.stat_byte();
                self.enqueue_response(2, &[stat]);
            }
            SecondStage::SetSession(session) => {
                self.seeking = false;
                if session == 1 {
                    let stat = self.stat_byte();
                    self.enqueue_response(2, &[stat]);
                } else {
                    self.motor_on = false;
                    self.enqueue_response(5, &[0x06, 0x40]);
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
                    let stat = self.stat_byte();
                    self.enqueue_response(4, &[stat]);
                    return;
                }

                let lba = self.current_lba;
                self.current_lba = self.current_lba.saturating_add(1);
                self.latch_subq(lba);

                if !self.read_raw_sector_into_scratch(lba) {
                    let stat = self.stat_byte();
                    self.enqueue_response(5, &[stat | 0x04, 0x80]);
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
                    let stat = self.stat_byte();
                    self.enqueue_response(5, &[stat | 0x01, 0x40]);
                    return;
                }

                if !track_is_audio {
                    self.last_header.copy_from_slice(&self.sector_scratch[12..20]);
                    self.has_last_header = true;

                    let sector_mode = self.sector_scratch[15];
                    let file_num = self.sector_scratch[16];
                    let chan_num = self.sector_scratch[17];
                    let submode = self.sector_scratch[18];
                    let coding_info = self.sector_scratch[19];

                    let is_adpcm_sector = sector_mode == 2 && (submode & 0x44) == 0x44;
                    let filter_enabled = (self.mode & 0x08) != 0;
                    let filter_matches = !filter_enabled
                        || (file_num == self.filter_file && chan_num == self.filter_channel);

                    if (self.mode & 0x40) != 0 && is_adpcm_sector && filter_matches {
                        // Deliver to XA-ADPCM decoder (suppresses INT1 data delivery).
                        self.xa_playing = true;
                        let muted = self.muted || (self.adpctl & 1) != 0;
                        self.xa.decode_sector(
                            &self.sector_scratch[24..24 + 0x900],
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
                self.enqueue_response_with_scratch_sector(1, &[stat]);
            }
            DriveMode::Playing { speed_step } => {
                if self.current_lba >= total_sectors {
                    self.drive_mode = DriveMode::Idle;
                    self.motor_on = false;
                    self.sector_due_cycle = u64::MAX;
                    let stat = self.stat_byte();
                    self.enqueue_response(4, &[stat]);
                    return;
                }

                // AutoPause (Setmode.bit1): pause with INT4 on track transition.
                if (self.mode & 0x02) != 0
                    && let Some(tr) = self.disc.as_ref().and_then(|d| d.track_at(self.current_lba))
                    && tr.number != self.play_track
                {
                    self.drive_mode = DriveMode::Idle;
                    self.sector_due_cycle = u64::MAX;
                    let stat = self.stat_byte();
                    self.enqueue_response(4, &[stat]);
                    return;
                }

                let lba = self.current_lba;
                self.latch_subq(lba);
                let mut peak: u16 = 0;

                let is_audio = self
                    .disc
                    .as_ref()
                    .and_then(|d| d.track_at(lba))
                    .is_some_and(|t| t.kind == TrackKind::Audio);

                if is_audio && self.read_raw_sector_into_scratch(lba) {
                    // 588 stereo 16-bit PCM frames per CD-DA sector (588 * 4 = 2352 bytes).
                    self.audio_out.reserve(588);
                    let atv = self.atv_active;
                    let muted = self.muted;
                    let peak_right = self.report_peak_right;
                    for frame in self.sector_scratch.as_chunks::<4>().0 {
                        let l = i16::from_le_bytes([frame[0], frame[1]]);
                        let r = i16::from_le_bytes([frame[2], frame[3]]);
                        let ch_sample = if peak_right { r } else { l };
                        peak = peak.max(ch_sample.unsigned_abs().min(0x7FFF));
                        self.audio_out.push(mix_cd_volume(l, r, atv, muted));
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
                        let stat = self.stat_byte();
                        self.enqueue_response(
                            1,
                            &[
                                stat,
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

    /// Read Subchannel Q for `lba` from the inserted disc and latch it when its ECMA-130 CRC-16
    /// is valid and ADR == 1 (Mode-1 position data). Sectors whose Subchannel Q fails CRC leave
    /// `last_subq` unchanged, matching the CXD1815Q / HC05 behavior documented in `psx-spx`.
    fn latch_subq(&mut self, lba: u32) {
        if let Some(subq) = self.disc.as_mut().and_then(|d| d.read_subq(lba)) {
            if subq_crc_valid(&subq) && (subq[0] & 0x0F) == 1 {
                self.last_subq =
                    [subq[1], subq[2], subq[3], subq[4], subq[5], subq[7], subq[8], subq[9]];
                self.has_last_subq = true;
            }
        } else {
            let (track, index, rmm, rss, rff, amm, ass, asect) = self.synthetic_subq(lba);
            self.last_subq = [track, index, rmm, rss, rff, amm, ass, asect];
            self.has_last_subq = true;
        }
    }

    /// Return the latched BCD Subchannel Q position `(track, index, rmm, rss, rff, amm, ass, asect)`
    /// or synthesize it from `current_lba` before the first seek/read.
    fn subq_position(&self) -> (u8, u8, u8, u8, u8, u8, u8, u8) {
        if self.has_last_subq {
            let q = self.last_subq;
            return (q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
        }
        self.synthetic_subq(self.current_lba)
    }

    /// Compute synthetic BCD Subchannel Q position for `lba` from the disc TOC.
    fn synthetic_subq(&self, lba: u32) -> (u8, u8, u8, u8, u8, u8, u8, u8) {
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
        self.last_subq.fill(0);
        self.has_last_subq = false;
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
            pending_sector: self.pending_sector.clone(),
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
            last_subq: self.last_subq,
            has_last_subq: self.has_last_subq,
            report_peak_right: self.report_peak_right,
            current_cycle: self.current_cycle,
            pending_cmd: self.pending_cmd,
            cmd_due_cycle: self.cmd_due_cycle,
            second_stage: self.second_stage,
            second_due_cycle: self.second_due_cycle,
            sector_due_cycle: self.sector_due_cycle,
            promote_due_cycle: self.promote_due_cycle,
            response_queue: self.response_queue.clone(),
            sector_pool: self.sector_pool.clone(),
            sector_pool_used: self.sector_pool_used,
            sector_scratch: Box::new([0; SECTOR]),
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
        // The seek takes a sector's time and a little for the distance.
        let sought = 140_000 + CYCLES_PER_SECTOR_1X;
        cd.step_to(sought);
        assert_eq!(ack_int(&mut cd).0, 2);

        // Play() with no track parameter must adopt track 2 as play_track, not auto-pause on LBA 2.
        cd.write8(0, 0);
        cd.write8(1, 0x03);
        cd.step_to(sought + 30_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.step_to(sought + 30_000 + CYCLES_PER_SECTOR_1X + 1_000);
        assert_eq!(cd.current_lba(), 3, "Play after SeekP must advance instead of auto-pausing");
        let mut samples = Vec::new();
        cd.drain_audio(|l, r| samples.push((l, r)));
        assert_eq!(samples.len(), 588);
    }

    /// A drive with a data disc of `end` sectors, the first 32 of them real, and all
    /// interrupts on.
    fn drive_with_disc(end: u32) -> Cdrom {
        let mut cd = Cdrom::new();
        let sectors = (0..32).map(|lba| make_mode2_sector(lba, (lba + 0x40) as u8)).collect();
        cd.insert_memory_disc(
            vec![Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end }],
            sectors,
        );
        cd.write8(0, 1);
        cd.write8(2, 0x1F);
        cd
    }

    /// Sends `Setloc` to a BCD minute, second and sector and takes its answer.
    fn setloc(cd: &mut Cdrom, at: u64, msf: [u8; 3]) {
        cd.write8(0, 0);
        for b in msf {
            cd.write8(2, b);
        }
        cd.write8(1, 0x02);
        cd.step_to(at + 30_000);
        assert_eq!(ack_int(cd).0, 3);
    }

    /// How long a `SeekL` to `msf` takes from its first answer to its second.
    fn seek_time(msf: [u8; 3]) -> u64 {
        let mut cd = drive_with_disc(300_000);
        setloc(&mut cd, 0, msf);
        cd.write8(0, 0);
        cd.write8(1, 0x15);
        cd.step_to(60_000);
        assert_eq!(ack_int(&mut cd).0, 3);
        let mut now = 60_000;
        while cd.read8(3) & 7 == 0 {
            now += 10_000;
            assert!(now < 100_000_000, "the seek never ends");
            cd.step_to(now);
        }
        assert_eq!(ack_int(&mut cd).0, 2);
        now - 60_000
    }

    #[test]
    fn a_short_seek_is_still_underway_when_setmode_and_a_read_follow_it() {
        // Formula 1 Championship Edition seeks two sectors on, and sends Setmode 66,800 cycles
        // after the seek and ReadN 25,600 after that. It takes the next interrupt for Setmode's.
        let mut cd = drive_with_disc(32);
        setloc(&mut cd, 0, [0x00, 0x02, 0x02]);
        let t0 = 40_000;
        cd.step_to(t0);
        cd.write8(0, 0);
        cd.write8(1, 0x15);
        cd.step_to(t0 + 30_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.step_to(t0 + 66_800);
        cd.write8(0, 0);
        cd.write8(2, 0x80);
        cd.write8(1, 0x0E);
        cd.step_to(t0 + 92_400);
        assert_eq!(ack_int(&mut cd).0, 3, "Setmode's answer, not the end of the seek");
        cd.write8(0, 0);
        cd.write8(1, 0x06);
        cd.step_to(t0 + 122_400);
        assert_eq!(ack_int(&mut cd).0, 3);

        // The read runs at the double speed Setmode asked for, from where the seek was going.
        cd.step_to(t0 + 122_400 + CYCLES_PER_SECTOR_2X);
        assert_eq!(ack_int(&mut cd).0, 1);
        cd.write8(0, 0);
        cd.write8(3, 0x80);
        assert_eq!(cd.read_dma_word(), 0x4544_4342, "sector 2");
    }

    #[test]
    fn a_read_sent_during_a_seek_starts_at_the_seeks_target() {
        let mut cd = drive_with_disc(32);
        setloc(&mut cd, 0, [0x00, 0x02, 0x16]);
        cd.write8(0, 0);
        cd.write8(1, 0x15);
        cd.step_to(60_000);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.write8(0, 0);
        cd.write8(1, 0x06);
        cd.step_to(90_000);
        assert_eq!(ack_int(&mut cd).0, 3);
        cd.step_to(90_000 + CYCLES_PER_SECTOR_1X);
        assert_eq!(ack_int(&mut cd).0, 1, "a sector, and no end of the seek before it");
        cd.write8(0, 0);
        cd.write8(3, 0x80);
        assert_eq!(cd.read_dma_word(), 0x5352_5150, "sector 16");
    }

    #[test]
    fn a_seek_across_the_disc_takes_longer_than_one_to_the_next_sector() {
        let near = seek_time([0x00, 0x02, 0x02]);
        let far = seek_time([0x60, 0x00, 0x00]);
        assert!(near >= CYCLES_PER_SECTOR_1X, "a seek waits at least for a sector: {near}");
        assert!(far > near * 10, "near {near}, far {far}");
        assert!(far < CPU_CLOCK_HZ, "and less than a second: {far}");
    }

    #[test]
    fn sector_pool_cycles_past_16_sectors_with_eviction_and_zero_leaks() {
        let mut cd = Cdrom::new();
        let total = 48u32;
        let sectors = (0..total).map(|lba| make_mode2_sector(lba, (lba + 1) as u8)).collect();
        cd.insert_memory_disc(
            vec![Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end: total }],
            sectors,
        );

        // Setmode = 0x80 (2x speed) + ReadN.
        cd.write8(0, 0);
        cd.write8(2, 0x80);
        cd.write8(1, 0x0E);
        let mut cycle = 30_000u64;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.write8(0, 0);
        cd.write8(1, 0x06);
        cycle += 30_000;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 3);

        // Stream 20 sectors immediately (zero pool slots used, exercises direct scratch swap).
        for lba in 0..20u32 {
            cycle += CYCLES_PER_SECTOR_2X;
            cd.step_to(cycle);
            assert_eq!(cd.sector_pool_used, 0);
            assert_eq!(ack_int(&mut cd).0, 1);
            cd.write8(0, 0);
            cd.write8(3, 0x80); // BFRD=1
            let tag = (lba + 1) as u8;
            let expected_word = u32::from_le_bytes([
                tag,
                tag.wrapping_add(1),
                tag.wrapping_add(2),
                tag.wrapping_add(3),
            ]);
            assert_eq!(cd.read_dma_word(), expected_word);
            let expected_half = u16::from_le_bytes([tag.wrapping_add(4), tag.wrapping_add(5)]);
            assert_eq!(cd.read_data16(), expected_half);
        }

        // Now let 12 sectors arrive without acknowledging INT1:
        // LBA 20 is delivered immediately; LBAs 21..=31 queue with 8-sector cap, so 21, 22, 23 are
        // evicted and LBAs 24..=31 remain in the 8 queued INT1 slots.
        cycle += CYCLES_PER_SECTOR_2X * 12;
        cd.step_to(cycle);
        assert_eq!(cd.response_queue.len(), 8);
        assert_eq!(cd.sector_pool_used.count_ones(), 8);

        // Pause reading so no more sectors arrive while draining the queued burst.
        // Deliver all 9 sectors (LBA 20, then LBAs 24..=31) and verify each payload.
        let expected_lbas = [20u32, 24, 25, 26, 27, 28, 29, 30, 31];
        for (i, &lba) in expected_lbas.iter().enumerate() {
            let (irq, _) = ack_int(&mut cd);
            assert_eq!(irq, 1, "burst sector {i} (lba {lba})");
            cd.write8(0, 0);
            cd.write8(3, 0x80);
            let tag = (lba + 1) as u8;
            assert_eq!(cd.read8(2), tag, "payload mismatch for lba {lba}");
            if i + 1 < expected_lbas.len() {
                cycle += IRQ_PROMOTE_CYCLES;
                cd.step_to(cycle);
            }
        }
        assert!(cd.response_queue.is_empty());
        assert_eq!(cd.sector_pool_used, 0);

        // Queue another 10 sectors (LBAs 32..=41) to cycle pool slots well past 16 total allocations.
        cycle += CYCLES_PER_SECTOR_2X * 10;
        cd.step_to(cycle);
        assert_eq!(cd.response_queue.len(), 8);
        assert_eq!(cd.sector_pool_used.count_ones(), 8);
        let expected_lbas_2 = [32u32, 34, 35, 36, 37, 38, 39, 40, 41];
        for (i, &lba) in expected_lbas_2.iter().enumerate() {
            let (irq, _) = ack_int(&mut cd);
            assert_eq!(irq, 1);
            cd.write8(0, 0);
            cd.write8(3, 0x80);
            assert_eq!(cd.read8(2), (lba + 1) as u8);
            if i + 1 < expected_lbas_2.len() {
                cycle += IRQ_PROMOTE_CYCLES;
                cd.step_to(cycle);
            }
        }
        assert!(cd.response_queue.is_empty());
        assert_eq!(cd.sector_pool_used, 0);
    }

    #[test]
    fn xa_adpcm_decoding_matches_reference_across_all_modes_and_mute() {
        const POS_FILTER: [i32; 4] = [0, 60, 115, 98];
        const NEG_FILTER: [i32; 4] = [0, 0, -52, -55];

        struct RefXa {
            old: [i32; 2],
            older: [i32; 2],
            ring_l: [i16; 32],
            ring_r: [i16; 32],
            ring_pos: usize,
            sixstep: u8,
        }
        impl RefXa {
            fn new() -> Self {
                Self {
                    old: [0; 2],
                    older: [0; 2],
                    ring_l: [0; 32],
                    ring_r: [0; 32],
                    ring_pos: 0,
                    sixstep: 6,
                }
            }
            fn dec4(&mut self, group: &[u8], blk: usize, nibble: usize, ch: usize) -> [i16; 28] {
                let hdr = group[4 + blk * 2 + nibble];
                let mut shift_raw = hdr & 0x0F;
                if shift_raw > 12 {
                    shift_raw = 9;
                }
                let shift = 12 - shift_raw;
                let filter = usize::from((hdr >> 4) & 3);
                let mut out = [0i16; 28];
                for (j, slot) in out.iter_mut().enumerate() {
                    let raw_nib = (group[16 + blk + j * 4] >> (nibble * 4)) & 0x0F;
                    let signed_nib = i32::from((raw_nib << 4) as i8 >> 4);
                    let s = ((signed_nib << shift)
                        + ((self.old[ch] * POS_FILTER[filter]
                            + self.older[ch] * NEG_FILTER[filter]
                            + 32)
                            >> 6))
                        .clamp(-0x8000, 0x7FFF);
                    *slot = s as i16;
                    self.older[ch] = self.old[ch];
                    self.old[ch] = s;
                }
                out
            }
            fn dec8(&mut self, group: &[u8], blk: usize, ch: usize) -> [i16; 28] {
                let hdr = group[4 + blk];
                let mut shift_raw = hdr & 0x0F;
                if shift_raw > 12 {
                    shift_raw = 9;
                }
                let filter = usize::from((hdr >> 4) & 3);
                let mut out = [0i16; 28];
                for (j, slot) in out.iter_mut().enumerate() {
                    let byte = i32::from(group[16 + blk + j * 4] as i8);
                    let scaled = (byte << 8) >> shift_raw;
                    let s = (scaled
                        + ((self.old[ch] * POS_FILTER[filter]
                            + self.older[ch] * NEG_FILTER[filter]
                            + 32)
                            >> 6))
                        .clamp(-0x8000, 0x7FFF);
                    *slot = s as i16;
                    self.older[ch] = self.old[ch];
                    self.old[ch] = s;
                }
                out
            }
            fn push(
                &mut self,
                l: i16,
                r: i16,
                atv: [u8; 4],
                muted: bool,
                out: &mut Vec<(i16, i16)>,
            ) {
                self.ring_l[self.ring_pos & 31] = l;
                self.ring_r[self.ring_pos & 31] = r;
                self.ring_pos = self.ring_pos.wrapping_add(1);
                self.sixstep -= 1;
                if self.sixstep == 0 {
                    self.sixstep = 6;
                    for table in &ps1_tables::XA_ZIGZAG {
                        let mut sum_l = 0i32;
                        let mut sum_r = 0i32;
                        for (idx, &coeff) in table.iter().enumerate() {
                            let ri = self.ring_pos.wrapping_sub(idx + 1) & 31;
                            sum_l += (i32::from(self.ring_l[ri]) * i32::from(coeff)) >> 15;
                            sum_r += (i32::from(self.ring_r[ri]) * i32::from(coeff)) >> 15;
                        }
                        let sl = sum_l.clamp(-0x8000, 0x7FFF) as i16;
                        let sr = sum_r.clamp(-0x8000, 0x7FFF) as i16;
                        out.push(mix_cd_volume(sl, sr, atv, muted));
                    }
                }
            }
            fn decode(
                &mut self,
                payload: &[u8],
                ci: u8,
                atv: [u8; 4],
                muted: bool,
                out: &mut Vec<(i16, i16)>,
            ) {
                let stereo = (ci & 0x01) != 0;
                let half_rate = (ci & 0x04) != 0;
                let bits8 = (ci & 0x10) != 0;
                for group in payload[..18 * 128].as_chunks::<128>().0 {
                    if bits8 {
                        if stereo {
                            for blk in 0..2 {
                                let l = self.dec8(group, blk * 2, 0);
                                let r = self.dec8(group, blk * 2 + 1, 1);
                                for i in 0..28 {
                                    self.push(l[i], r[i], atv, muted, out);
                                    if half_rate {
                                        self.push(l[i], r[i], atv, muted, out);
                                    }
                                }
                            }
                        } else {
                            for blk in 0..4 {
                                let m = self.dec8(group, blk, 0);
                                for s in m {
                                    self.push(s, s, atv, muted, out);
                                    if half_rate {
                                        self.push(s, s, atv, muted, out);
                                    }
                                }
                            }
                        }
                    } else if stereo {
                        for blk in 0..4 {
                            let l = self.dec4(group, blk, 0, 0);
                            let r = self.dec4(group, blk, 1, 1);
                            for i in 0..28 {
                                self.push(l[i], r[i], atv, muted, out);
                                if half_rate {
                                    self.push(l[i], r[i], atv, muted, out);
                                }
                            }
                        }
                    } else {
                        for blk in 0..4 {
                            for nib in 0..2 {
                                let m = self.dec4(group, blk, nib, 0);
                                for s in m {
                                    self.push(s, s, atv, muted, out);
                                    if half_rate {
                                        self.push(s, s, atv, muted, out);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Deterministic pseudo-random 0x900-byte XA payload covering all filters and shift ranges.
        let mut payload = [0u8; 0x900];
        let mut rng = 0x1234_5678u32;
        for b in &mut payload {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (rng >> 24) as u8;
        }
        let atv = [0x60, 0x20, 0x70, 0x10];

        for muted in [false, true] {
            for ci in [0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15] {
                let mut fast = XaDecoder::new();
                let mut reference = RefXa::new();
                let mut out_fast = Vec::with_capacity(AUDIO_OUT_CAPACITY);
                let mut out_ref = Vec::with_capacity(AUDIO_OUT_CAPACITY);
                // Decode two consecutive sectors to verify cross-sector predictor and ring carry-over.
                for _ in 0..2 {
                    fast.decode_sector(&payload, ci, atv, muted, &mut out_fast);
                    reference.decode(&payload, ci, atv, muted, &mut out_ref);
                }
                assert_eq!(out_fast, out_ref, "XA mismatch for ci=0x{ci:02X} muted={muted}");
                if !muted {
                    assert!(out_fast.iter().any(|&(l, r)| l != 0 || r != 0));
                }
            }
        }
    }

    #[test]
    fn forge_state_wire_format_matches_legacy_layout_and_roundtrips_queued_responses() {
        let make_sectors = || -> Vec<[u8; SECTOR]> {
            (0..12).map(|lba| make_mode2_sector(lba, (lba + 0x30) as u8)).collect()
        };
        let make_tracks =
            || vec![Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end: 12 }];

        let mut cd = Cdrom::new();
        cd.insert_memory_disc(make_tracks(), make_sectors());

        // Start 2x ReadN and let 4 sectors arrive so 1 is delivered and 3 sit in response_queue.
        cd.write8(0, 0);
        cd.write8(2, 0x80);
        cd.write8(1, 0x0E);
        let mut cycle = 30_000u64;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.write8(0, 0);
        cd.write8(1, 0x06);
        cycle += 30_000;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 3);

        cycle += CYCLES_PER_SECTOR_2X * 4;
        cd.step_to(cycle);
        // Also queue a sector-less response behind the queued INT1 sectors.
        cd.enqueue_response(3, b"CXD1815Q");
        assert_eq!(cd.response_queue.len(), 4);
        assert_eq!(cd.sector_pool_used.count_ones(), 3);

        // 1. Verify probe shape keeps the exact legacy `seq(1,seq(1,)opt(seq(1,)))` signature.
        let mut probe = forge_state::StateIo::probe();
        forge_state::Stateful::state(&mut cd, &mut probe);
        assert!(
            probe.shape().contains("seq(1,seq(1,)opt(seq(1,)))"),
            "probe shape drifted: {}",
            probe.shape()
        );

        // 2. Save state and verify the queued responses serialize byte-for-byte identically to
        // `VecDeque<QueuedResponseWire>`.
        let mut save_io = forge_state::StateIo::save();
        forge_state::Stateful::state(&mut cd, &mut save_io);
        let saved = save_io.into_bytes();

        let mut expected_wire = VecDeque::new();
        for resp in &cd.response_queue {
            expected_wire.push_back(QueuedResponseWire {
                irq: resp.irq,
                bytes: resp.as_bytes().to_vec(),
                sector: resp.sector_slot.map(|s| cd.sector_pool[usize::from(s)].to_vec()),
            });
        }
        let mut wire_io = forge_state::StateIo::save();
        forge_state::Stateful::state(&mut expected_wire, &mut wire_io);
        let wire_bytes = wire_io.into_bytes();
        assert!(
            saved.windows(wire_bytes.len()).any(|w| w == wire_bytes.as_slice()),
            "saved Cdrom stream does not contain exact legacy QueuedResponse wire bytes"
        );

        // 3. Load into a dirty Cdrom (with pre-occupied pool bits) and verify bit-exact playback.
        let mut loaded = Cdrom::new();
        loaded.insert_memory_disc(make_tracks(), make_sectors());
        loaded.sector_pool_used = 0xFFFF; // must be cleared and rebuilt from state

        let mut load_io = forge_state::StateIo::load(saved.clone());
        forge_state::Stateful::state(&mut loaded, &mut load_io);
        assert_eq!(load_io.failed(), None);
        assert_eq!(loaded.response_queue.len(), 4);
        assert_eq!(loaded.sector_pool_used.count_ones(), 3);

        // Re-saving loaded must produce the exact same bytes.
        let mut resave_io = forge_state::StateIo::save();
        forge_state::Stateful::state(&mut loaded, &mut resave_io);
        assert_eq!(resave_io.into_bytes(), saved);

        // Drain all 5 pending/queued responses (4 INT1 with sectors + 1 INT3 without sector)
        // in lockstep and verify identical IRQs, response bytes, and sector payloads.
        for step in 0..5 {
            let orig_resp = ack_int(&mut cd);
            let load_resp = ack_int(&mut loaded);
            assert_eq!(orig_resp, load_resp, "response mismatch at step {step}");
            if orig_resp.0 == 1 {
                cd.write8(0, 0);
                cd.write8(3, 0x80);
                loaded.write8(0, 0);
                loaded.write8(3, 0x80);
                for _ in 0..512 {
                    assert_eq!(cd.read_dma_word(), loaded.read_dma_word());
                }
            }
            cycle += IRQ_PROMOTE_CYCLES;
            cd.step_to(cycle);
            loaded.step_to(cycle);
        }
        assert_eq!(cd.sector_pool_used, 0);
        assert_eq!(loaded.sector_pool_used, 0);

        // 4. Truncated savestate must fail cleanly without panicking.
        let mut bad_io = forge_state::StateIo::load(saved[..saved.len() / 2].to_vec());
        forge_state::Stateful::state(&mut loaded, &mut bad_io);
        assert!(bad_io.failed().is_some());
    }

    #[test]
    fn reset_in_place_matches_fresh_cdrom_state_and_keeps_capacities() {
        let mut cd = Cdrom::new();
        cd.set_region(CdRegion::Pal);
        cd.insert_memory_disc(
            vec![Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end: 4 }],
            (0..4).map(|lba| make_mode2_sector(lba, lba as u8)).collect(),
        );
        cd.write8(0, 0);
        cd.write8(2, 0x80);
        cd.write8(1, 0x0E);
        cd.step_to(30_000);
        let _ = ack_int(&mut cd);
        cd.write8(0, 0);
        cd.write8(1, 0x06);
        cd.step_to(60_000 + CYCLES_PER_SECTOR_2X * 3);

        cd.reset();
        assert_eq!(cd.sector_pool_used, 0);
        assert!(cd.audio_out.capacity() >= AUDIO_OUT_CAPACITY);
        assert!(cd.response_queue.capacity() >= 16);

        let mut fresh = Cdrom::new();
        fresh.set_region(CdRegion::Pal);
        fresh.insert_memory_disc(
            vec![Track { number: 1, kind: TrackKind::Data, pause: 0, start: 0, end: 4 }],
            (0..4).map(|lba| make_mode2_sector(lba, lba as u8)).collect(),
        );

        let mut io_a = forge_state::StateIo::save();
        forge_state::Stateful::state(&mut cd, &mut io_a);
        let mut io_b = forge_state::StateIo::save();
        forge_state::Stateful::state(&mut fresh, &mut io_b);
        assert_eq!(io_a.into_bytes(), io_b.into_bytes());
    }

    #[test]
    fn getlocp_retains_last_valid_subq_across_bad_crc_sbi_sectors() {
        // Build a 10-sector Mode 2 disc with an .sbi marking LBA 4 (00:02:04) as bad-CRC.
        let mut raw_bin = Vec::with_capacity(10 * SECTOR);
        for lba in 0..10u32 {
            raw_bin.extend_from_slice(&make_mode2_sector(lba, lba as u8));
        }
        let mut sbi = Vec::from(&b"SBI\0"[..]);
        sbi.extend([0x00, 0x02, 0x04, 1]);
        sbi.extend([0x41, 0x01, 0x01, 0x20, 0x00, 0x04, 0x00, 0x00, 0x02, 0x00]);

        let sheet = "FILE \"disc.bin\" BINARY\nTRACK 01 MODE2/2352\nINDEX 01 00:00:00\n";
        let disc = Disc::from_cue(sheet, |_| Ok(Box::new(std::io::Cursor::new(raw_bin.clone()))))
            .expect("cue disc")
            .with_sbi_bytes(&sbi)
            .expect("sbi attach");

        let mut cd = Cdrom::new();
        cd.insert_disc(disc);
        assert!(cd.disc_has_subchannel());

        // Setloc(00:02:02 = LBA 2) and ReadS (0x1B) at 1x speed.
        let mut cycle = 0u64;
        cd.write8(0, 0);
        cd.write8(2, 0x00);
        cd.write8(2, 0x02);
        cd.write8(2, 0x02);
        cd.write8(1, 0x02); // Setloc
        cycle += 30_000;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.write8(0, 0);
        cd.write8(1, 0x1B); // ReadS
        cycle += 30_000;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 3);

        let query_getlocp = |cd: &mut Cdrom, cycle: &mut u64| -> Vec<u8> {
            cd.write8(0, 0);
            cd.write8(1, 0x11); // GetlocP
            *cycle += 30_000;
            cd.step_to(*cycle);
            let (irq, resp) = ack_int(cd);
            assert_eq!(irq, 3);
            resp
        };

        // Read LBA 2 (valid) -> GetlocP reports 00:02:02.
        cycle += CYCLES_PER_SECTOR_1X;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 1);
        assert_eq!(query_getlocp(&mut cd, &mut cycle), vec![1, 1, 0, 0, 2, 0, 2, 2]);

        // Read LBA 3 (valid) -> GetlocP reports 00:02:03.
        cycle += CYCLES_PER_SECTOR_1X;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 1);
        assert_eq!(query_getlocp(&mut cd, &mut cycle), vec![1, 1, 0, 0, 3, 0, 2, 3]);

        // Read LBA 4 (bad SubQ CRC from .sbi) -> GetlocP retains 00:02:03!
        cycle += CYCLES_PER_SECTOR_1X;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 1);
        assert_eq!(query_getlocp(&mut cd, &mut cycle), vec![1, 1, 0, 0, 3, 0, 2, 3]);

        // Read LBA 5 (valid) -> GetlocP advances to 00:02:05.
        cycle += CYCLES_PER_SECTOR_1X;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 1);
        assert_eq!(query_getlocp(&mut cd, &mut cycle), vec![1, 1, 0, 0, 5, 0, 2, 5]);

        // SeekP directly to bad-CRC LBA 4 also retains the previously latched 00:02:05.
        cd.write8(0, 0);
        cd.write8(2, 0x00);
        cd.write8(2, 0x02);
        cd.write8(2, 0x04);
        cd.write8(1, 0x02); // Setloc(LBA 4)
        cycle += 30_000;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 3);

        cd.write8(0, 0);
        cd.write8(1, 0x16); // SeekP
        cycle += 30_000;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 3);
        cycle += 60_000 + CYCLES_PER_SECTOR_1X;
        cd.step_to(cycle);
        assert_eq!(ack_int(&mut cd).0, 2);
        assert_eq!(query_getlocp(&mut cd, &mut cycle), vec![1, 1, 0, 0, 5, 0, 2, 5]);
    }

    #[test]
    fn a_changed_disc_is_seen_by_its_lid_and_read_once_it_is_closed() {
        let disc = |mark: u8| {
            let raw: Vec<u8> = (0..32).flat_map(|lba| make_mode2_sector(lba, mark)).collect();
            let sheet = "FILE \"disc.bin\" BINARY\nTRACK 01 MODE2/2352\nINDEX 01 00:00:00\n";
            Disc::from_cue(sheet, |_| Ok(Box::new(std::io::Cursor::new(raw.clone()))))
                .expect("a disc")
        };
        let mut cycle = 0u64;
        let mut command = |cd: &mut Cdrom, number: u8, params: &[u8]| {
            cd.write8(0, 0);
            for &param in params {
                cd.write8(2, param);
            }
            cd.write8(1, number);
            cycle += 60_000;
            cd.step_to(cycle);
            ack_int(cd)
        };
        let mut cd = Cdrom::new();
        cd.insert_disc(disc(1));
        assert_eq!(command(&mut cd, 0x01, &[]), (3, vec![0x02]), "the motor is on");

        cd.change_disc(disc(2));
        assert!(cd.lid_open() && !cd.has_disc());
        // What was going on is broken off with the lid.
        let (irq, said) = command(&mut cd, 0x01, &[]);
        assert_eq!((irq, &said[..]), (5, &[0x11, 0x08][..]));
        for _ in 0..3 {
            let (_, said) = command(&mut cd, 0x01, &[]);
            assert_eq!(said[0] & 0x12, 0x10, "the lid is open and the motor is off");
        }
        let mut raw = [0; SECTOR];
        assert!(!cd.read_raw_sector(0, &mut raw));

        cd.close_lid();
        let seen: Vec<u8> = (0..3).map(|_| command(&mut cd, 0x01, &[]).1[0]).collect();
        assert_eq!(seen.iter().filter(|stat| **stat & 0x10 != 0).count(), 1, "once more: {seen:?}");
        assert_eq!(seen[2], 0x02);
        assert!(cd.read_raw_sector(3, &mut raw) && cd.has_disc());
        assert_eq!(raw[..], make_mode2_sector(3, 2)[..], "the new disc's");
    }
}

//! ps1emu's standalone mode. The app is forge's: this describes the Sony PlayStation (PS1)
//! and joins the core to it.
#![deny(unsafe_code)]

use forge_app::screen::Screen;
#[cfg(all(unix, not(target_arch = "wasm32")))]
use forge_app::screen::{
    DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR, DmabufPicture, SharedBuffer, SharedPicture,
};
use forge_app::standalone::{
    Axis, Button, Console, Core, Emulator, Input, Memory, Opens, PLAYERS, Setting, Start, Values,
};
#[cfg(feature = "autofire")]
use forge_extra_autofire::{Autofire, TurboRate};
#[cfg(feature = "ntsc")]
use forge_extra_ntsc::{NtscFilter, NtscMode};
#[cfg(feature = "overscan")]
use forge_extra_overscan::OverscanPreset;
use ps1_cdrom::CdRegion;
#[cfg(feature = "deinterlace")]
use ps1_deinterlace::{DeinterlaceMode, Deinterlacer};
#[cfg(feature = "downsample")]
use ps1_downsample::DownsampleMode;
#[cfg(feature = "truecolor")]
use ps1_gpu::ColorPrecision;
#[cfg(feature = "downsample")]
use ps1_gpu::DisplayDownsample;
#[cfg(not(target_arch = "wasm32"))]
use ps1_gpu::GpuBackend;
#[cfg(feature = "deinterlace")]
use ps1_gpu::PostDeinterlaceMode;
#[cfg(feature = "ntsc")]
use ps1_gpu::PostNtscMode;
use ps1_gpu::{RenderConfig, TexFilter};
use ps1_gpu_packet::{PS1G_FORMAT, PacketGpuBackend};
#[cfg(not(target_arch = "wasm32"))]
use ps1_gpu_vk::VulkanGpu;
#[cfg(feature = "mdec_chroma")]
use ps1_mdec_chroma::ChromaSmoothing;
#[cfg(feature = "pgxp")]
use ps1_pgxp::{PgxpConfig, PgxpMode, PgxpState};
#[cfg(all(target_arch = "x86_64", unix))]
use ps1_r3000_jit::R3000Jit;
#[cfg(feature = "ram8m")]
use ps1_ram8m::RamMode;
#[cfg(feature = "texfilter")]
use ps1_texfilter::ExtraTexFilter;
#[cfg(feature = "truecolor")]
use ps1_truecolor::ColorMode;
use ps1emu_core::{
    ControllerKind, EXPANDED_RAM_BYTES, MAIN_RAM_BYTES, PowerOn, Region, System, buttons,
    detect_disc_region, disc_id_data,
};

const fn btn(name: &'static str, pad: &'static str) -> Button {
    Button { name, pad }
}

/// All 16 PlayStation DualShock / Digital Pad buttons, and the DualShock's ANALOG, which turns its
/// sticks on and off in a game that leaves that to the player.
static BUTTONS: [Button; 17] = [
    btn("up", "up"),
    btn("down", "down"),
    btn("left", "left"),
    btn("right", "right"),
    btn("cross", "south"),
    btn("circle", "east"),
    btn("square", "west"),
    btn("triangle", "north"),
    btn("l1", "l1"),
    btn("r1", "r1"),
    btn("l2", "l2"),
    btn("r2", "r2"),
    btn("l3", "l3"),
    btn("r3", "r3"),
    btn("select", "select"),
    btn("start", "start"),
    btn("analog", "none"),
];

/// The place of `analog` in [`BUTTONS`].
const ANALOG: u32 = 16;

const BUTTON_BITS: [u16; 16] = [
    buttons::UP,
    buttons::DOWN,
    buttons::LEFT,
    buttons::RIGHT,
    buttons::CROSS,
    buttons::CIRCLE,
    buttons::SQUARE,
    buttons::TRIANGLE,
    buttons::L1,
    buttons::R1,
    buttons::L2,
    buttons::R2,
    buttons::L3,
    buttons::R3,
    buttons::SELECT,
    buttons::START,
];

/// DualShock left and right analog stick axes.
static AXES: [Axis; 4] = [
    Axis { names: ["left_x_left", "left_x_right"], pad: "left_x", keys: i16::MAX },
    Axis { names: ["left_y_down", "left_y_up"], pad: "left_y", keys: i16::MAX },
    Axis { names: ["right_x_left", "right_x_right"], pad: "right_x", keys: i16::MAX },
    Axis { names: ["right_y_down", "right_y_up"], pad: "right_y", keys: i16::MAX },
];

/// Memory regions exposed to tools and scripts (stock 2 MiB and expanded 8 MiB).
static MEMORY: [Memory; 1] =
    [Memory { name: "ram", size: MAIN_RAM_BYTES as u64, about: "2 MiB Main RAM" }];
static MEMORY_8M: [Memory; 1] =
    [Memory { name: "ram", size: EXPANDED_RAM_BYTES as u64, about: "8 MiB Main RAM" }];

/// How long the drive's lid stays open when the disc is changed: two seconds, which every game's
/// own question about the lid falls into.
const LID_FRAMES: u32 = 120;

const PORT1_DEVICES: Values = Values::Choice(&["DualShock (Analog)", "Digital Pad", "None"]);
const PORT2_DEVICES: Values = Values::Choice(&["None", "DualShock (Analog)", "Digital Pad"]);

const fn setting(
    name: &'static str,
    label: &'static str,
    values: Values,
    default: i32,
    at_reset: bool,
    on_controls: bool,
) -> Setting {
    Setting { name, label, values, default, at_reset, on_controls, excludes: "", per_game: false }
}

/// Flat settings list ordered from common player options to video and controller options.
static SETTINGS: &[Setting] = &[
    #[cfg(all(target_arch = "x86_64", unix))]
    setting("cpu", "CPU", Values::Choice(&["Automatic", "JIT", "Interpreter"]), 0, false, false),
    #[cfg(not(target_arch = "wasm32"))]
    setting(
        "gpu",
        "GPU",
        Values::Choice(&["Automatic", "GPU (Vulkan)", "CPU (Software)"]),
        0,
        false,
        false,
    ),
    setting(
        "render_scale",
        "Render scale",
        Values::Choice(&[
            "1x",
            "2x",
            "3x (720p)",
            "4x",
            "5x (1080p)",
            "6x (1440p)",
            "8x",
            "9x (4K)",
        ]),
        0,
        false,
        false,
    ),
    setting(
        "tex_filter",
        "Texture filtering",
        Values::Choice(&["Nearest", "Bilinear"]),
        0,
        false,
        false,
    ),
    #[cfg(feature = "texfilter")]
    setting(
        ps1_texfilter::SETTING_NAME,
        ps1_texfilter::SETTING_LABEL,
        Values::Choice(ps1_texfilter::CHOICES),
        0,
        false,
        false,
    ),
    setting(
        "anisotropy",
        "Anisotropic filtering",
        Values::Choice(&["Off", "2x", "4x", "8x", "16x"]),
        0,
        false,
        false,
    ),
    setting("fxaa", "Anti-aliasing (FXAA)", Values::Toggle, 0, false, false),
    #[cfg(feature = "downsample")]
    setting(
        ps1_downsample::SETTING_NAME,
        ps1_downsample::SETTING_LABEL,
        Values::Choice(ps1_downsample::CHOICES),
        0,
        false,
        false,
    ),
    #[cfg(feature = "truecolor")]
    setting(
        ps1_truecolor::SETTING_NAME,
        ps1_truecolor::SETTING_LABEL,
        Values::Choice(ps1_truecolor::CHOICES),
        0,
        false,
        false,
    ),
    #[cfg(feature = "pgxp")]
    setting("pgxp", "PGXP", Values::Choice(&PgxpMode::CHOICES), 0, false, false),
    #[cfg(feature = "pgxp")]
    setting("pgxp_perspective", "PGXP perspective correction", Values::Toggle, 0, false, false),
    #[cfg(feature = "pgxp")]
    setting("pgxp_culling", "PGXP culling correction", Values::Toggle, 0, false, false),
    #[cfg(feature = "pgxp")]
    setting(
        "pgxp_depth_buffer",
        "PGXP depth buffer (experimental)",
        Values::Toggle,
        0,
        false,
        false,
    ),
    setting(
        "region",
        "Region",
        Values::Choice(&["Auto", "NTSC (60 Hz)", "PAL (50 Hz)"]),
        0,
        true,
        false,
    ),
    #[cfg(feature = "ram8m")]
    setting(
        ps1_ram8m::SETTING_NAME,
        ps1_ram8m::SETTING_LABEL,
        Values::Choice(ps1_ram8m::CHOICES),
        0,
        true,
        false,
    ),
    setting("port_1", "Port 1", PORT1_DEVICES, 0, false, true),
    setting("port_2", "Port 2", PORT2_DEVICES, 0, false, true),
    setting(
        "analog_mode",
        "Analog mode",
        Values::Choice(&["Auto (Game)", "Force Analog", "Force Digital"]),
        0,
        false,
        true,
    ),
    #[cfg(feature = "autofire")]
    setting("turbo_cross", "Turbo Cross", Values::Choice(&TurboRate::CHOICES), 0, false, true),
    #[cfg(feature = "autofire")]
    setting("turbo_circle", "Turbo Circle", Values::Choice(&TurboRate::CHOICES), 0, false, true),
    #[cfg(feature = "overscan")]
    setting(
        "overscan",
        "Overscan",
        Values::Choice(forge_extra_overscan::STANDARD_CHOICES),
        0,
        false,
        false,
    ),
    #[cfg(feature = "ntsc")]
    setting(
        "ntsc_blend",
        "NTSC / Composite blend",
        Values::Choice(forge_extra_ntsc::BLEED_CHOICES),
        0,
        false,
        false,
    ),
    #[cfg(feature = "mdec_chroma")]
    setting(
        ps1_mdec_chroma::SETTING_NAME,
        ps1_mdec_chroma::SETTING_LABEL,
        Values::Choice(ps1_mdec_chroma::CHOICES),
        0,
        false,
        false,
    ),
    #[cfg(feature = "deinterlace")]
    setting(
        ps1_deinterlace::SETTING_NAME,
        ps1_deinterlace::SETTING_LABEL,
        Values::Choice(ps1_deinterlace::CHOICES),
        0,
        false,
        false,
    ),
];

fn setting_index(name: &str) -> Option<usize> {
    SETTINGS.iter().position(|s| s.name == name)
}

fn setting_value(settings: &[i32], name: &str) -> i32 {
    setting_index(name)
        .map(|i| settings.get(i).copied().unwrap_or(SETTINGS[i].default))
        .unwrap_or(0)
}

/// What forge-app runs.
pub static EMULATOR: Emulator = Emulator {
    name: "ps1emu",
    version: env!("CARGO_PKG_VERSION"),
    commit: option_env!("EMUFORGE_BUILD_COMMIT"),
    files: &["exe"],
    buttons: &BUTTONS,
    own_screen: false,
    settings: SETTINGS,
    help: "\
Gamepad: D-pad / Left & Right sticks, Cross (south), Circle (east), Square (west),
Triangle (north), L1/R1/L2/R2, L3/R3, Select, Start",
    load: |game, start| Ok(Box::new(Game::load_exe(game, start)?)),
};

fn region_from_name(name: &str) -> Option<Region> {
    let lower = name.to_ascii_lowercase();
    if lower.contains("(europe)") || lower.contains("(e)") || lower.contains("(pal)") {
        Some(Region::Pal)
    } else if lower.contains("(usa)")
        || lower.contains("(u)")
        || lower.contains("(japan)")
        || lower.contains("(j)")
    {
        Some(Region::Ntsc)
    } else {
        None
    }
}

fn port1_kind(choice: i32) -> ControllerKind {
    match choice {
        1 => ControllerKind::Digital,
        2 => ControllerKind::None,
        _ => ControllerKind::DualShock,
    }
}

fn port2_kind(choice: i32) -> ControllerKind {
    match choice {
        1 => ControllerKind::DualShock,
        2 => ControllerKind::Digital,
        _ => ControllerKind::None,
    }
}

/// Radial gain modeling a physical PlayStation DualShock (SCPH-1200) stick potentiometer,
/// which saturates to `0x00`/`0xFF` before hitting its circular collar so cardinals and
/// 45-degree diagonals reach full deflection on modern unit-circle gamepads.
const DUALSHOCK_STICK_GAIN: f32 = 1.33;

/// Convert a signed `forge-app` X axis (`-32767..=32767`, right > 0) to PS1 DualShock byte
/// (`0x00` left, `0x80` center, `0xFF` right) using DualShock radial scaling and rounding
/// so Linux `evdev` `-32768` (`-32766` via `gilrs`) reaches `0x00` symmetrically with `0xFF`.
#[inline]
fn axis_x_to_ps1(v: i16) -> u8 {
    let scaled = ((f32::from(v) / 32_767.0) * 128.0 * DUALSHOCK_STICK_GAIN).round() as i32;
    (128 + scaled).clamp(0, 255) as u8
}

/// Convert a signed `forge-app` Y axis (`-32767..=32767`, up > 0) to PS1 DualShock byte
/// (`0x00` up, `0x80` center, `0xFF` down) using DualShock radial scaling and rounding
/// so Linux `evdev` `-32768` (`+32766` via `gilrs`) reaches `0x00` symmetrically with `0xFF`.
#[inline]
fn axis_y_to_ps1(v: i16) -> u8 {
    let scaled = ((f32::from(v) / 32_767.0) * 128.0 * DUALSHOCK_STICK_GAIN).round() as i32;
    (128 - scaled).clamp(0, 255) as u8
}

struct Game {
    system: System,
    id_data: Vec<u8>,
    is_disc: bool,
    exe_backup: Option<Vec<u8>>,
    /// How many frames the drive's lid stays open, after the disc was changed.
    lid_frames: u32,
    port_kinds: [ControllerKind; 2],
    analog_override: i32,
    /// Whether each port's ANALOG button is held.
    analog_held: [bool; 2],
    /// Whether the game had the sticks of the first controller on since it was started.
    sticks_used: bool,
    rumble_enabled: bool,
    frame_buf: Vec<u8>,
    #[cfg(all(target_arch = "x86_64", unix))]
    cpu_mode: i32,
    #[cfg(not(target_arch = "wasm32"))]
    gpu_mode: i32,
    /// True when the host receives `PS1G` GPU command packets via [`PacketGpuBackend`].
    host_gpu_packet: bool,
    render_config: RenderConfig,
    base_tex_filter: TexFilter,
    #[cfg(feature = "texfilter")]
    extra_tex_filter: ExtraTexFilter,
    #[cfg(not(target_arch = "wasm32"))]
    gpu_label: Option<String>,
    #[cfg(any(target_os = "android", target_os = "macos"))]
    pictures: forge_app::gpu_picture::GpuPictures,
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    sharing_state: u8, // 0 = unknown, 1 = active zero-copy, 2 = unavailable/failed
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    dmabuf_state: u8, // 0 = unknown, 1 = active zero-copy DMA-BUF, 2 = unavailable/failed
    #[cfg(feature = "overscan")]
    overscan: OverscanPreset,
    #[cfg(feature = "ntsc")]
    ntsc_mode: NtscMode,
    #[cfg(feature = "ntsc")]
    ntsc_filter: NtscFilter,
    #[cfg(feature = "mdec_chroma")]
    mdec_chroma: ChromaSmoothing,
    #[cfg(feature = "deinterlace")]
    deinterlacer: Deinterlacer,
    #[cfg(feature = "autofire")]
    turbo_cross: TurboRate,
    #[cfg(feature = "autofire")]
    turbo_circle: TurboRate,
    #[cfg(feature = "autofire")]
    autofire: [Autofire; PLAYERS],
    #[cfg(feature = "ram8m")]
    ram_mode: RamMode,
    #[cfg(feature = "pgxp")]
    pgxp_config: PgxpConfig,
}

impl Game {
    fn init_common(
        mut system: System,
        id_data: Vec<u8>,
        is_disc: bool,
        exe_backup: Option<Vec<u8>>,
        start: &Start,
    ) -> Result<Self, String> {
        for port in 0..2 {
            if let Some(card) = start.card(port)? {
                system.load_memcard(port, &card);
            }
        }
        let settings = start.settings();
        let port_kinds = [
            port1_kind(setting_value(settings, "port_1")),
            port2_kind(setting_value(settings, "port_2")),
        ];
        system.set_controller_kind(0, port_kinds[0]);
        system.set_controller_kind(1, port_kinds[1]);

        let mut game = Self {
            system,
            id_data,
            is_disc,
            exe_backup,
            lid_frames: 0,
            port_kinds,
            analog_override: 0,
            analog_held: [false; 2],
            sticks_used: false,
            rumble_enabled: true,
            // Pre-allocate for the maximum PlayStation display resolution (640x512 RGBA8)
            // so interlaced PAL/NTSC mode switches never reallocate during frame presentation.
            frame_buf: Vec::with_capacity(640 * 512 * 4),
            #[cfg(all(target_arch = "x86_64", unix))]
            cpu_mode: -1,
            #[cfg(not(target_arch = "wasm32"))]
            gpu_mode: -1,
            host_gpu_packet: false,
            render_config: RenderConfig::default(),
            base_tex_filter: TexFilter::Nearest,
            #[cfg(feature = "texfilter")]
            extra_tex_filter: ExtraTexFilter::Off,
            #[cfg(not(target_arch = "wasm32"))]
            gpu_label: None,
            #[cfg(any(target_os = "android", target_os = "macos"))]
            pictures: forge_app::gpu_picture::GpuPictures::default(),
            #[cfg(all(unix, not(target_arch = "wasm32")))]
            sharing_state: 0,
            #[cfg(all(unix, not(target_arch = "wasm32")))]
            dmabuf_state: 0,
            #[cfg(feature = "overscan")]
            overscan: OverscanPreset::Off,
            #[cfg(feature = "ntsc")]
            ntsc_mode: NtscMode::Off,
            #[cfg(feature = "ntsc")]
            ntsc_filter: NtscFilter::new(),
            #[cfg(feature = "mdec_chroma")]
            mdec_chroma: ChromaSmoothing::Off,
            #[cfg(feature = "deinterlace")]
            deinterlacer: Deinterlacer::new(),
            #[cfg(feature = "autofire")]
            turbo_cross: TurboRate::Off,
            #[cfg(feature = "autofire")]
            turbo_circle: TurboRate::Off,
            #[cfg(feature = "autofire")]
            autofire: [Autofire::new(); PLAYERS],
            #[cfg(feature = "ram8m")]
            ram_mode: Self::resolve_ram_mode(settings),
            #[cfg(feature = "pgxp")]
            pgxp_config: PgxpConfig {
                mode: PgxpMode::Off,
                perspective_correct: false,
                culling_correction: false,
                preserve_projection: true,
                vertex_cache: false,
                depth_buffer: false,
            },
        };
        for (idx, s) in SETTINGS.iter().enumerate() {
            if !s.at_reset {
                let value = settings.get(idx).copied().unwrap_or(s.default);
                game.set(idx, value);
            }
        }
        Ok(game)
    }

    fn resolve_region(settings: &[i32], name: Option<&str>, disc_region: Option<Region>) -> Region {
        match setting_value(settings, "region") {
            1 => Region::Ntsc,
            2 => Region::Pal,
            _ => disc_region.or_else(|| name.and_then(region_from_name)).unwrap_or(Region::Ntsc),
        }
    }

    #[cfg(feature = "ram8m")]
    fn resolve_ram_mode(settings: &[i32]) -> RamMode {
        RamMode::from_index(
            usize::try_from(setting_value(settings, ps1_ram8m::SETTING_NAME)).unwrap_or(0),
        )
    }

    fn resolve_ram_bytes(settings: &[i32]) -> usize {
        #[cfg(feature = "ram8m")]
        {
            Self::resolve_ram_mode(settings).bytes()
        }
        #[cfg(not(feature = "ram8m"))]
        {
            let _ = settings;
            MAIN_RAM_BYTES
        }
    }

    fn load_disc(mut disc: forge_disc::Disc, start: &Start) -> Result<Box<dyn Console>, String> {
        let id_data = disc_id_data(&mut disc);
        let disc_region = detect_disc_region(&mut disc);
        let region = Self::resolve_region(start.settings(), start.game_name(), disc_region);
        let ram_bytes = Self::resolve_ram_bytes(start.settings());

        let mut system = System::new_with_ram(region, PowerOn::default(), ram_bytes);
        system.bus.cdrom.set_region(match region {
            Region::Ntsc => CdRegion::NtscU,
            Region::Pal => CdRegion::Pal,
        });
        system.insert_disc(disc);
        Ok(Box::new(Self::init_common(system, id_data, true, None, start)?))
    }

    fn load_exe(game: &[u8], start: &Start) -> Result<Self, String> {
        let region = Self::resolve_region(start.settings(), start.game_name(), None);
        let ram_bytes = Self::resolve_ram_bytes(start.settings());
        let mut system = System::new_with_ram(region, PowerOn::default(), ram_bytes);
        system.load_psx_exe(game)?;
        Self::init_common(system, game.to_vec(), false, Some(game.to_vec()), start)
    }

    fn active_low_buttons(bits: u32) -> u16 {
        let mut pressed = 0u16;
        for (i, &mask) in BUTTON_BITS.iter().enumerate() {
            if (bits & (1u32 << i)) != 0 {
                pressed |= mask;
            }
        }
        !pressed
    }

    fn cpu_postprocess_active(&self) -> bool {
        // When a hardware Vulkan GPU backend is attached, NTSC/Composite filtering and
        // 480i deinterlacing execute directly on the GPU so zero-copy presentation stays active.
        if self.system.bus.gpu.has_backend() {
            return false;
        }
        #[cfg(feature = "deinterlace")]
        if self.deinterlacer.mode().needs_postprocess()
            && self.system.display_info().is_interlaced_480i()
        {
            return true;
        }
        #[cfg(feature = "ntsc")]
        if !self.ntsc_mode.is_off() {
            return true;
        }
        false
    }

    fn video_postprocess_active(&self) -> bool {
        if self.cpu_postprocess_active() {
            return true;
        }
        #[cfg(feature = "overscan")]
        if !self.overscan.is_off() {
            return true;
        }
        false
    }

    /// What the overscan setting leaves of a picture: its corner and its size.
    #[cfg(any(target_os = "android", target_os = "macos"))]
    #[cfg_attr(not(feature = "overscan"), allow(clippy::missing_const_for_fn))]
    fn shown_part(
        #[cfg(feature = "overscan")] overscan: OverscanPreset,
        size: (u32, u32),
    ) -> ((u32, u32), (u32, u32)) {
        #[cfg(feature = "overscan")]
        if !overscan.is_off() && size.0 > 0 && size.1 > 0 {
            let (w, h) = (size.0 as usize, size.1 as usize);
            let crop = overscan.crop_for_dimensions(w, h);
            let crop = forge_extra_overscan::clamp_crop(w, h, crop);
            let shown = (w - crop.left - crop.right, h - crop.top - crop.bottom);
            return ((crop.left as u32, crop.top as u32), (shown.0 as u32, shown.1 as u32));
        }
        ((0, 0), size)
    }

    /// Apply active overscan crop to a zero-copy GPU [`SharedPicture`] purely via buffer offset
    /// and dimensions, avoiding any GPU-to-CPU readback or row copy.
    #[cfg(all(unix, not(target_arch = "wasm32")))]
    fn crop_dmabuf_picture(
        #[cfg(feature = "overscan")] overscan: OverscanPreset,
        mut picture: DmabufPicture,
    ) -> DmabufPicture {
        #[cfg(feature = "overscan")]
        if !overscan.is_off() && picture.size.0 > 0 && picture.size.1 > 0 {
            let w = picture.size.0 as usize;
            let h = picture.size.1 as usize;
            let crop = overscan.crop_for_dimensions(w, h);
            if !crop.is_empty() {
                let clamped = forge_extra_overscan::clamp_crop(w, h, crop);
                let cw = w - clamped.left - clamped.right;
                let ch = h - clamped.top - clamped.bottom;
                picture.offset +=
                    (clamped.top as u64) * u64::from(picture.stride) + (clamped.left as u64) * 4;
                picture.size = (cw as u32, ch as u32);
            }
        }
        picture
    }

    #[cfg(all(unix, not(target_arch = "wasm32")))]
    fn crop_shared_picture(
        #[cfg(feature = "overscan")] overscan: OverscanPreset,
        mut picture: SharedPicture,
    ) -> SharedPicture {
        #[cfg(feature = "overscan")]
        if !overscan.is_off() && picture.size.0 > 0 && picture.size.1 > 0 {
            let w = picture.size.0 as usize;
            let h = picture.size.1 as usize;
            let crop = overscan.crop_for_dimensions(w, h);
            if !crop.is_empty() {
                let clamped = forge_extra_overscan::clamp_crop(w, h, crop);
                let cw = w - clamped.left - clamped.right;
                let ch = h - clamped.top - clamped.bottom;
                picture.offset +=
                    (clamped.top as u64) * u64::from(picture.stride) + (clamped.left as u64) * 4;
                picture.size = (cw as u32, ch as u32);
            }
        }
        picture
    }

    #[cfg(feature = "pgxp")]
    fn apply_pgxp(&mut self) {
        if self.pgxp_config.mode.is_off() {
            if self.system.has_pgxp() {
                self.system.set_pgxp(None);
            }
            self.render_config.pgxp_perspective = false;
            self.render_config.pgxp_depth_buffer = false;
            self.system.set_render_config(self.render_config);
        } else {
            let mut pgxp = PgxpState::new(self.pgxp_config);
            pgxp.set_ram_bytes(self.system.ram_bytes());
            self.system.set_pgxp(Some(Box::new(pgxp)));
            self.render_config.pgxp_perspective = self.pgxp_config.perspective_correct;
            self.render_config.pgxp_depth_buffer = self.pgxp_config.depth_buffer;
            self.system.set_render_config(self.render_config);
        }
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    fn apply_cpu_mode(&mut self, mode: i32) {
        if mode == self.cpu_mode {
            return;
        }
        self.cpu_mode = mode;
        if mode == 2 {
            self.system.set_cpu_runner(None);
            return;
        }
        match R3000Jit::new() {
            Ok(jit) => self.system.set_cpu_runner(Some(Box::new(jit))),
            Err(e) => {
                eprintln!("ps1emu: R3000A JIT unavailable ({e}), using interpreter");
                self.system.set_cpu_runner(None);
            }
        }
    }

    fn sync_tex_filter(&mut self) {
        #[cfg(feature = "texfilter")]
        let filter = if self.extra_tex_filter.is_off() {
            self.base_tex_filter
        } else {
            TexFilter::from_code(self.extra_tex_filter.filter_code())
        };
        #[cfg(not(feature = "texfilter"))]
        let filter = self.base_tex_filter;
        self.render_config.filter = filter;
        self.system.set_render_config(self.render_config);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn apply_gpu_mode(&mut self, mode: i32) {
        if mode == self.gpu_mode {
            return;
        }
        self.gpu_mode = mode;
        #[cfg(unix)]
        {
            self.sharing_state = 0;
            #[cfg(any(target_os = "android", target_os = "macos"))]
            {
                self.pictures = forge_app::gpu_picture::GpuPictures::default();
            }
            self.dmabuf_state = 0;
        }
        if mode == 2 {
            self.system.set_gpu_backend(None);
            self.system.set_render_config(self.render_config);
            self.gpu_label = None;
            return;
        }
        // Automatic (0): prefer a hardware (non-CPU) Vulkan GPU; fall back to exact CPU software
        // when only a software Vulkan driver (llvmpipe) or no Vulkan loader is present.
        // GPU (Vulkan) (1): open the highest-priority Vulkan compute device available.
        let picked = ps1_gpu_vk::enumerate_devices().ok().and_then(|devs| {
            let iter = devs.into_iter().filter(|d| mode == 1 || !d.is_cpu());
            iter.max_by_key(|d| d.auto_priority()).map(|d| d.index)
        });
        match picked.and_then(|idx| VulkanGpu::new(Some(idx)).ok()) {
            Some(mut vk) => {
                let name = vk.device_info().name.clone();
                vk.set_config(self.render_config);
                self.system.set_gpu_backend(Some(Box::new(vk)));
                self.gpu_label = Some(name);
            }
            None => {
                self.system.set_gpu_backend(None);
                self.system.set_render_config(self.render_config);
                self.gpu_label = None;
            }
        }
    }
}

impl Console for Game {
    fn data(&self) -> Vec<u8> {
        self.id_data.clone()
    }

    fn about(&self) -> (&'static str, String) {
        let region = match self.system.bus.region {
            Region::Ntsc => "NTSC 60 Hz",
            Region::Pal => "PAL 50 Hz",
        };
        let media = if self.is_disc { "CD-ROM" } else { "PS-X EXE" };
        let ram = if self.system.ram_bytes() > MAIN_RAM_BYTES { ", 8 MiB RAM" } else { "" };
        let cpu = if self.system.has_cpu_runner() { ", CPU: JIT" } else { "" };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref gpu) = self.gpu_label {
            #[cfg(unix)]
            let mode = match self.sharing_state {
                1 => ", zero-copy",
                2 => ", host copy",
                _ => "",
            };
            #[cfg(not(unix))]
            let mode = "";
            return (
                "System",
                format!("PlayStation ({region}, {media}{ram}{cpu}, Vulkan: {gpu}{mode})"),
            );
        }
        ("System", format!("PlayStation ({region}, {media}{ram}{cpu})"))
    }

    fn axes(&self) -> &'static [Axis] {
        &AXES
    }

    /// The DualShock once the game had its sticks on, also while it has them off, as in its menus.
    fn controller(&self) -> Option<String> {
        let sticks = self.sticks_used && self.analog_override != 2;
        match self.port_kinds[0] {
            ControllerKind::None => None,
            ControllerKind::DualShock if sticks => Some("dualshock".into()),
            _ => Some("digital".into()),
        }
    }

    fn rumbles(&self) -> bool {
        true
    }

    fn set_rumble(&mut self, on: bool) {
        self.rumble_enabled = on;
    }

    fn motors(&self, player: usize) -> [f32; 2] {
        if !self.rumble_enabled {
            return [0.0, 0.0];
        }
        self.system.rumble_motors(player)
    }

    fn step(&mut self, input: &[Input; PLAYERS]) -> Result<(), String> {
        if self.lid_frames > 0 {
            self.lid_frames -= 1;
            if self.lid_frames == 0 {
                self.system.bus.cdrom.close_lid();
            }
        }
        for (port, src) in input.iter().take(2).enumerate() {
            let mut btn_bits = src.buttons;
            #[cfg(feature = "autofire")]
            if !self.turbo_cross.is_off() || !self.turbo_circle.is_off() {
                // Cross is bit 4, Circle is bit 5 in BUTTONS.
                let rates = [(1u32 << 4, self.turbo_cross), (1u32 << 5, self.turbo_circle)];
                btn_bits = self.autofire[port].apply_per_button(btn_bits, &rates);
            }

            let active_low = Self::active_low_buttons(btn_bits);
            // Input::axes order: [left_x, left_y, right_x, right_y].
            // PS1 DualShock wire order: [right_x, right_y, left_x, left_y].
            let axes = [
                axis_x_to_ps1(src.axes[2]),
                axis_y_to_ps1(src.axes[3]),
                axis_x_to_ps1(src.axes[0]),
                axis_y_to_ps1(src.axes[1]),
            ];
            self.system.set_controller_state(port, active_low, axes);
            let analog = btn_bits >> ANALOG & 1 != 0;
            if analog && !self.analog_held[port] {
                self.system.set_analog_mode(port, !self.system.analog_mode(port));
            }
            self.analog_held[port] = analog;
            match self.analog_override {
                1 => self.system.set_analog_mode(port, true),
                2 => self.system.set_analog_mode(port, false),
                _ => {}
            }
        }

        self.system.step_frame();
        self.sticks_used |= self.system.analog_mode(0);
        Ok(())
    }

    fn changes_discs(&self) -> bool {
        self.is_disc
    }

    fn insert_disc(&mut self, mut disc: forge_disc::Disc) -> Result<(), String> {
        self.id_data = disc_id_data(&mut disc);
        self.system.bus.cdrom.change_disc(disc);
        self.lid_frames = LID_FRAMES;
        Ok(())
    }

    fn reset(&mut self) -> bool {
        if self.lid_frames > 0 {
            self.lid_frames = 0;
            self.system.bus.cdrom.close_lid();
        }
        #[cfg(feature = "ram8m")]
        if self.system.ram_bytes() != self.ram_mode.bytes() {
            self.system.set_ram_bytes(self.ram_mode.bytes());
            #[cfg(feature = "pgxp")]
            if !self.pgxp_config.mode.is_off() {
                self.apply_pgxp();
            }
        }
        if let Some(exe) = self.exe_backup.as_deref() {
            let _ = self.system.load_psx_exe(exe);
        } else {
            self.system.reset();
        }
        self.system.set_controller_kind(0, self.port_kinds[0]);
        self.system.set_controller_kind(1, self.port_kinds[1]);
        #[cfg(feature = "autofire")]
        for af in &mut self.autofire {
            af.reset();
        }
        #[cfg(feature = "deinterlace")]
        self.deinterlacer.reset();
        if let Some(backend) = self.system.bus.gpu.backend_mut() {
            backend.reset_postprocess_history();
        }
        true
    }

    fn present(&mut self, screen: &mut Screen<'_>) -> Result<(), String> {
        if screen.accepts_gpu_packet(PS1G_FORMAT) {
            if !self.host_gpu_packet {
                let backend = PacketGpuBackend::new(self.render_config);
                self.system.set_gpu_backend(Some(Box::new(backend)));
                self.host_gpu_packet = true;
            }
            let info = self.system.display_info();
            if let Some(buf) =
                screen.gpu_packet(PS1G_FORMAT, (info.width as u32, info.height as u32))
                && let Some(backend) = self.system.bus.gpu.backend_mut()
                && let Some(pkt_gpu) = backend.as_any_mut().downcast_mut::<PacketGpuBackend>()
            {
                pkt_gpu.write_packet(info, buf);
                return Ok(());
            }
        } else if self.host_gpu_packet {
            self.host_gpu_packet = false;
            self.system.set_gpu_backend(None);
            #[cfg(not(target_arch = "wasm32"))]
            {
                let mode = self.gpu_mode;
                self.gpu_mode = -1;
                if mode >= 0 {
                    self.apply_gpu_mode(mode);
                }
            }
        }

        if !self.cpu_postprocess_active() {
            #[cfg(feature = "deinterlace")]
            if self.deinterlacer.mode().needs_postprocess() {
                // Left 480i mode: clear temporal field history so returning later starts fresh.
                self.deinterlacer.reset();
            }
            #[cfg(any(target_os = "android", target_os = "macos"))]
            if self.pictures.wanted(screen) {
                let info = self.system.display_info();
                #[cfg(feature = "overscan")]
                let overscan = self.overscan;
                if let Some(backend) = self.system.bus.gpu.backend_mut()
                    && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGpu>()
                    && vk.shows_pictures()
                {
                    let part = |size| {
                        Self::shown_part(
                            #[cfg(feature = "overscan")]
                            overscan,
                            size,
                        )
                    };
                    let shown = match vk.present_picture(info, part) {
                        Ok(Some(picture)) => self.pictures.show(screen, picture),
                        Ok(None) => Ok(()),
                        Err(e) => {
                            self.pictures.give_up(screen);
                            Err(e)
                        }
                    };
                    match shown {
                        Ok(()) => return Ok(()),
                        Err(e) => eprintln!("ps1emu: pictures are copied from now on: {e}"),
                    }
                }
            }

            #[cfg(all(unix, not(target_arch = "wasm32")))]
            if self.dmabuf_state != 2 && screen.accepts_dmabuf() {
                let info = self.system.display_info();
                if let Some(backend) = self.system.bus.gpu.backend_mut()
                    && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGpu>()
                {
                    if !vk.supports_dmabuf() {
                        if self.dmabuf_state == 0 {
                            eprintln!(
                                "ps1emu: Vulkan DMA-BUF export unavailable for {}, using host copy",
                                vk.device_info().name
                            );
                        }
                        self.dmabuf_state = 2;
                    } else {
                        let use_ring = screen.accepts_dmabuf_ring();
                        match vk.present_dmabuf(info, |id| {
                            if use_ring {
                                screen.dmabuf_wait(id);
                            }
                        }) {
                            Ok(None) => {
                                if self.dmabuf_state == 0 {
                                    eprintln!(
                                        "ps1emu: Vulkan zero-copy DMA-BUF active ({})",
                                        vk.device_info().name
                                    );
                                    self.dmabuf_state = 1;
                                }
                                return Ok(());
                            }
                            Ok(Some(frame)) => {
                                #[cfg(feature = "overscan")]
                                let overscan = self.overscan;
                                let pic = Self::crop_dmabuf_picture(
                                    #[cfg(feature = "overscan")]
                                    overscan,
                                    DmabufPicture {
                                        fd: frame.fd,
                                        size: frame.size,
                                        offset: frame.offset,
                                        stride: frame.stride,
                                        drm_format: DRM_FORMAT_ABGR8888,
                                        modifier: DRM_FORMAT_MOD_LINEAR,
                                    },
                                );
                                let sent = if use_ring {
                                    screen.dmabuf_push(frame.id, pic)
                                } else {
                                    screen.dmabuf(pic)
                                };
                                if sent.is_ok() {
                                    if self.dmabuf_state == 0 {
                                        eprintln!(
                                            "ps1emu: Vulkan zero-copy DMA-BUF active ({})",
                                            vk.device_info().name
                                        );
                                        self.dmabuf_state = 1;
                                    }
                                    return Ok(());
                                }
                                if use_ring {
                                    screen.dmabuf_wait(0);
                                }
                                vk.disable_dmabuf();
                                self.dmabuf_state = 2;
                            }
                            Err(e) => {
                                eprintln!(
                                    "ps1emu: Vulkan DMA-BUF present failed ({e}), falling back to host copy"
                                );
                                if use_ring {
                                    screen.dmabuf_wait(0);
                                }
                                vk.disable_dmabuf();
                                self.dmabuf_state = 2;
                            }
                        }
                    }
                }
            }

            #[cfg(all(unix, not(target_arch = "wasm32")))]
            if self.sharing_state != 2
                && let Some(sharing) = screen.sharing()
            {
                let info = self.system.display_info();
                if let Some(backend) = self.system.bus.gpu.backend_mut()
                    && let Some(vk) = backend.as_any_mut().downcast_mut::<VulkanGpu>()
                {
                    let accepted = vk.supports_sharing()
                        && sharing
                            .accepts(vk.device_info().device_uuid, vk.device_info().driver_uuid);
                    if !accepted {
                        if self.sharing_state == 0 {
                            eprintln!(
                                "ps1emu: Vulkan/OpenGL zero-copy sharing unavailable for {}, using host copy",
                                vk.device_info().name
                            );
                        }
                        self.sharing_state = 2;
                    } else {
                        match vk.present_shared(info) {
                            Ok(present) => {
                                let mut ok = true;
                                if !present.new_buffers.is_empty() {
                                    let exported: Vec<SharedBuffer> = present
                                        .new_buffers
                                        .into_iter()
                                        .map(|b| SharedBuffer {
                                            id: b.id,
                                            memory: b.memory,
                                            allocation: b.allocation,
                                            size: b.size,
                                            dedicated: b.dedicated,
                                            ready: b.ready,
                                            released: b.released,
                                        })
                                        .collect();
                                    if let Err(e) = screen.share(exported) {
                                        eprintln!(
                                            "ps1emu: Vulkan/OpenGL buffer import failed ({e}), falling back to host copy"
                                        );
                                        ok = false;
                                    }
                                }
                                #[cfg(feature = "overscan")]
                                let overscan = self.overscan;
                                let shared_pic = Self::crop_shared_picture(
                                    #[cfg(feature = "overscan")]
                                    overscan,
                                    SharedPicture {
                                        id: present.frame.id,
                                        size: present.frame.size,
                                        offset: present.frame.offset,
                                        stride: present.frame.stride,
                                    },
                                );
                                if ok && screen.shared(shared_pic).is_ok() {
                                    if self.sharing_state == 0 {
                                        eprintln!(
                                            "ps1emu: Vulkan/OpenGL zero-copy buffer sharing active ({})",
                                            vk.device_info().name
                                        );
                                        self.sharing_state = 1;
                                    }
                                    return Ok(());
                                }
                                vk.disable_sharing();
                                self.sharing_state = 2;
                            }
                            Err(e) => {
                                eprintln!(
                                    "ps1emu: Vulkan zero-copy present failed ({e}), falling back to host copy"
                                );
                                vk.disable_sharing();
                                self.sharing_state = 2;
                            }
                        }
                    }
                }
            }

            if !self.video_postprocess_active() {
                let (w, h) = self.system.output_resolution();
                let dst = screen.pixels(w as u32, h as u32);
                self.system.present_rgba_into(dst);
                return Ok(());
            }
        }

        let (w, h) = self.system.present_rgba(&mut self.frame_buf);
        let run_cpu_filters = !self.system.bus.gpu.has_backend();

        #[cfg(feature = "deinterlace")]
        if run_cpu_filters {
            let disp = self.system.display_info();
            if self.deinterlacer.mode().needs_postprocess() {
                let scale = h.checked_div(disp.height).unwrap_or(1).max(1);
                self.deinterlacer.process_rgba8(
                    &mut self.frame_buf,
                    w,
                    h,
                    scale,
                    disp.is_interlaced_480i(),
                    disp.interlace_field,
                );
            }
        }

        #[cfg(feature = "ntsc")]
        if run_cpu_filters && !self.ntsc_mode.is_off() {
            self.ntsc_filter.apply_rgba(&mut self.frame_buf, w, h, self.ntsc_mode);
        }

        #[cfg(feature = "overscan")]
        if !self.overscan.is_off() && w > 0 && h > 0 {
            let crop = self.overscan.crop_for_dimensions(w, h);
            if !crop.is_empty() {
                let clamped = forge_extra_overscan::clamp_crop(w, h, crop);
                let cw = w - clamped.left - clamped.right;
                let ch = h - clamped.top - clamped.bottom;
                let dst = screen.pixels(cw as u32, ch as u32);
                let src_stride = w * 4;
                let copy_bytes = cw * 4;
                let x_offset = clamped.left * 4;
                for (dy, dst_row) in dst.chunks_exact_mut(copy_bytes).enumerate() {
                    let src_start = (clamped.top + dy) * src_stride + x_offset;
                    dst_row.copy_from_slice(&self.frame_buf[src_start..src_start + copy_bytes]);
                }
                return Ok(());
            }
        }

        let dst = screen.pixels(w as u32, h as u32);
        dst.copy_from_slice(&self.frame_buf);
        Ok(())
    }

    fn square(&self) -> f64 {
        4.0 / 3.0
    }

    fn sound(&self) -> &[i16] {
        self.system.audio()
    }

    fn sound_rate(&self) -> f64 {
        self.system.sound_rate()
    }

    fn frame_rate(&self) -> f64 {
        self.system.frame_rate()
    }

    fn set(&mut self, setting: usize, value: i32) {
        let Some(info) = SETTINGS.get(setting) else {
            return;
        };
        match info.name {
            #[cfg(all(target_arch = "x86_64", unix))]
            "cpu" => {
                self.apply_cpu_mode(value);
            }
            #[cfg(not(target_arch = "wasm32"))]
            "gpu" => {
                self.apply_gpu_mode(value);
            }
            "render_scale" => {
                self.render_config.scale = match value {
                    1 => 2,
                    2 => 3,
                    3 => 4,
                    4 => 5,
                    5 => 6,
                    6 => 8,
                    7 => 9,
                    _ => 1,
                };
                self.system.set_render_config(self.render_config);
            }
            "tex_filter" => {
                self.base_tex_filter =
                    if value == 1 { TexFilter::Bilinear } else { TexFilter::Nearest };
                self.sync_tex_filter();
            }
            #[cfg(feature = "texfilter")]
            "tex_filter_extra" => {
                self.extra_tex_filter =
                    ExtraTexFilter::from_index(usize::try_from(value).unwrap_or(0));
                self.sync_tex_filter();
            }
            "anisotropy" => {
                self.render_config.anisotropy = match value {
                    1 => 2,
                    2 => 4,
                    3 => 8,
                    4 => 16,
                    _ => 1,
                };
                self.system.set_render_config(self.render_config);
            }
            "fxaa" => {
                self.render_config.fxaa = value != 0;
                self.system.set_render_config(self.render_config);
            }
            #[cfg(feature = "downsample")]
            ps1_downsample::SETTING_NAME => {
                let mode = DownsampleMode::from_index(usize::try_from(value).unwrap_or(0));
                self.render_config.downsample = match mode {
                    DownsampleMode::Off => DisplayDownsample::Off,
                    DownsampleMode::Box => DisplayDownsample::Box,
                    DownsampleMode::Adaptive => DisplayDownsample::Adaptive,
                };
                self.system.set_render_config(self.render_config);
            }
            #[cfg(feature = "truecolor")]
            ps1_truecolor::SETTING_NAME => {
                let mode = ColorMode::from_index(usize::try_from(value).unwrap_or(0));
                self.render_config.color_precision = match mode {
                    ColorMode::Native15Bit => ColorPrecision::Native15Bit,
                    ColorMode::ScaledDither => ColorPrecision::ScaledDither,
                    ColorMode::NoDither15Bit => ColorPrecision::NoDither15Bit,
                    ColorMode::TrueColor24Bit => ColorPrecision::TrueColor24Bit,
                };
                self.system.set_render_config(self.render_config);
            }
            #[cfg(feature = "pgxp")]
            "pgxp" => {
                let mode = PgxpMode::from_choice_index(usize::try_from(value).unwrap_or(0));
                if self.pgxp_config.mode != mode {
                    self.pgxp_config.mode = mode;
                    self.apply_pgxp();
                }
            }
            #[cfg(feature = "pgxp")]
            "pgxp_perspective" => {
                let on = value != 0;
                if self.pgxp_config.perspective_correct != on {
                    self.pgxp_config.perspective_correct = on;
                    if !self.pgxp_config.mode.is_off() {
                        self.apply_pgxp();
                    }
                }
            }
            #[cfg(feature = "pgxp")]
            "pgxp_culling" => {
                let on = value != 0;
                if self.pgxp_config.culling_correction != on {
                    self.pgxp_config.culling_correction = on;
                    if !self.pgxp_config.mode.is_off() {
                        self.apply_pgxp();
                    }
                }
            }
            #[cfg(feature = "pgxp")]
            "pgxp_depth_buffer" => {
                let on = value != 0;
                if self.pgxp_config.depth_buffer != on {
                    self.pgxp_config.depth_buffer = on;
                    if !self.pgxp_config.mode.is_off() {
                        self.apply_pgxp();
                    }
                }
            }
            "port_1" => {
                self.port_kinds[0] = port1_kind(value);
                self.system.set_controller_kind(0, self.port_kinds[0]);
            }
            "port_2" => {
                self.port_kinds[1] = port2_kind(value);
                self.system.set_controller_kind(1, self.port_kinds[1]);
            }
            "analog_mode" => {
                self.analog_override = value;
                match value {
                    1 => {
                        self.system.set_analog_mode(0, true);
                        self.system.set_analog_mode(1, true);
                    }
                    2 => {
                        self.system.set_analog_mode(0, false);
                        self.system.set_analog_mode(1, false);
                    }
                    _ => {}
                }
            }
            #[cfg(feature = "autofire")]
            "turbo_cross" => {
                self.turbo_cross = TurboRate::from_index(usize::try_from(value).unwrap_or(0));
                if self.turbo_cross.is_off() && self.turbo_circle.is_off() {
                    for af in &mut self.autofire {
                        af.reset();
                    }
                }
            }
            #[cfg(feature = "autofire")]
            "turbo_circle" => {
                self.turbo_circle = TurboRate::from_index(usize::try_from(value).unwrap_or(0));
                if self.turbo_cross.is_off() && self.turbo_circle.is_off() {
                    for af in &mut self.autofire {
                        af.reset();
                    }
                }
            }
            #[cfg(feature = "overscan")]
            "overscan" => {
                self.overscan =
                    OverscanPreset::from_standard_index(usize::try_from(value).unwrap_or(0));
            }
            #[cfg(feature = "ntsc")]
            "ntsc_blend" => {
                self.ntsc_mode = NtscMode::from_bleed_index(usize::try_from(value).unwrap_or(0));
                if self.ntsc_mode.is_off() {
                    self.ntsc_filter.reset();
                }
                self.render_config.ntsc = match self.ntsc_mode {
                    NtscMode::Off => PostNtscMode::Off,
                    NtscMode::ColorBleed => PostNtscMode::ColorBleed,
                    NtscMode::Composite => PostNtscMode::Composite,
                    NtscMode::SVideo => PostNtscMode::SVideo,
                    NtscMode::Rgb => PostNtscMode::Rgb,
                    NtscMode::Monochrome => PostNtscMode::Monochrome,
                };
                self.system.set_render_config(self.render_config);
            }
            #[cfg(feature = "mdec_chroma")]
            ps1_mdec_chroma::SETTING_NAME => {
                self.mdec_chroma = ChromaSmoothing::from_index(usize::try_from(value).unwrap_or(0));
                let hook = if self.mdec_chroma.is_enabled() {
                    Some(ps1_mdec_chroma::yuv_to_rgb_bilinear as ps1emu_core::YuvToRgbHook)
                } else {
                    None
                };
                self.system.set_mdec_yuv_hook(hook);
            }
            #[cfg(feature = "deinterlace")]
            ps1_deinterlace::SETTING_NAME => {
                let mode = DeinterlaceMode::from_index(usize::try_from(value).unwrap_or(0));
                self.deinterlacer.set_mode(mode);
                self.system.set_force_progressive(mode.forces_progressive());
                self.render_config.deinterlace = match mode {
                    DeinterlaceMode::Bob => PostDeinterlaceMode::Bob,
                    DeinterlaceMode::Weave => PostDeinterlaceMode::Weave,
                    DeinterlaceMode::Adaptive => PostDeinterlaceMode::Adaptive,
                    DeinterlaceMode::Off | DeinterlaceMode::ForceProgressive => {
                        PostDeinterlaceMode::Off
                    }
                };
                self.system.set_render_config(self.render_config);
            }
            #[cfg(feature = "ram8m")]
            ps1_ram8m::SETTING_NAME => {
                self.ram_mode = RamMode::from_index(usize::try_from(value).unwrap_or(0));
            }
            _ => {}
        }
    }

    fn save_state(&mut self) -> Vec<u8> {
        self.system.save_state()
    }

    fn load_state(&mut self, state: &[u8]) -> Result<(), String> {
        let res = self.system.load_state(state);
        if res.is_ok() {
            // A state made while the lid was open goes on with closing it.
            self.lid_frames = if self.system.bus.cdrom.lid_open() { LID_FRAMES } else { 0 };
        }
        #[cfg(feature = "autofire")]
        if res.is_ok() {
            for af in &mut self.autofire {
                af.reset();
            }
        }
        #[cfg(feature = "deinterlace")]
        if res.is_ok() {
            self.deinterlacer.reset();
        }
        res
    }

    fn battery(&self) -> Option<&[u8]> {
        None
    }

    fn card(&self, port: usize) -> Option<&[u8]> {
        self.system.memcard_bytes(port)
    }

    fn memory(&self) -> &'static [Memory] {
        if self.system.ram_bytes() > MAIN_RAM_BYTES { &MEMORY_8M } else { &MEMORY }
    }

    fn read_memory(&mut self, region: usize, at: u64, into: &mut [u8]) -> Result<(), String> {
        if region != 0 {
            return Err("unknown memory region".into());
        }
        let ram = self.system.ram();
        let start = usize::try_from(at).map_err(|_| "address out of range")?;
        let end = start.checked_add(into.len()).ok_or("address out of range")?;
        let slice = ram.get(start..end).ok_or("read runs past Main RAM")?;
        into.copy_from_slice(slice);
        Ok(())
    }

    fn write_memory(&mut self, region: usize, at: u64, from: &[u8]) -> Result<(), String> {
        if region != 0 {
            return Err("unknown memory region".into());
        }
        let ram = self.system.ram_mut();
        let start = usize::try_from(at).map_err(|_| "address out of range")?;
        let end = start.checked_add(from.len()).ok_or("address out of range")?;
        let slice = ram.get_mut(start..end).ok_or("write runs past Main RAM")?;
        slice.copy_from_slice(from);
        Ok(())
    }

    fn system_ram(&mut self) -> Option<&mut [u8]> {
        Some(self.system.ram_mut())
    }
}

/// The core as a front end takes it: PS-X EXEs are read whole, and discs are opened.
pub static CORE: Core = Core { emulator: &EMULATOR, opens: Opens::Discs(Game::load_disc) };

/// Desktop metadata (icon and desktop entry).
pub const DESKTOP: forge_app::desktop::App = forge_app::desktop::App {
    id: "ps1emu",
    icon: Some(include_bytes!("../../../packaging/linux/ps1emu.png")),
    entry: Some(include_str!("../../../packaging/linux/ps1emu.desktop")),
};

/// Desktop standalone entry point.
#[cfg(not(target_os = "android"))]
pub fn main() -> std::process::ExitCode {
    forge_app::desktop::set(DESKTOP);
    forge_app::standalone::main_with_discs(&EMULATOR, Game::load_disc)
}

/// Android entry point.
#[cfg(all(target_os = "android", feature = "activity"))]
#[allow(unsafe_code, reason = "the activity finds the app by this name")]
#[unsafe(no_mangle)]
fn android_main(app: forge_app::standalone::AndroidApp) {
    forge_app::standalone::android_main_with_discs(&EMULATOR, Game::load_disc, app);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_values() -> Vec<i32> {
        SETTINGS.iter().map(|s| s.default).collect()
    }

    fn minimal_psx_exe() -> Vec<u8> {
        let mut exe = vec![0u8; 2048 + 16];
        exe[0..8].copy_from_slice(b"PS-X EXE");
        // initial_pc = 0x8001_0000, load_addr = 0x8001_0000, file_size = 16
        exe[0x10..0x14].copy_from_slice(&0x8001_0000u32.to_le_bytes());
        exe[0x18..0x1C].copy_from_slice(&0x8001_0000u32.to_le_bytes());
        exe[0x1C..0x20].copy_from_slice(&16u32.to_le_bytes());
        // beq $0, $0, -4 (self-loop) + nop
        exe[2048..2052].copy_from_slice(&0x1000_FFFFu32.to_le_bytes());
        exe
    }

    #[test]
    fn defaults_are_zero_and_exe_loads_with_2mb_system_ram() {
        for s in SETTINGS {
            match s.values {
                Values::Range(_, _, _, _) => assert_eq!(s.default, 100, "{}", s.name),
                _ => assert_eq!(s.default, 0, "{}", s.name),
            }
        }
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        assert_eq!(game.system_ram().unwrap().len(), MAIN_RAM_BYTES);
        assert!(!game.video_postprocess_active());

        let mut input = [Input::default(); PLAYERS];
        input[0].buttons = 1 << 4; // Cross
        input[0].axes = [i16::MAX, i16::MAX, -i16::MAX, -i16::MAX];
        game.step(&input).expect("step");

        let c = &game.system.bus.sio0.controllers[0];
        assert_eq!(c.buttons & buttons::CROSS, 0);
        // Left stick (+X right, +Y up) -> (0xFF, 0x00); Right stick (-X left, -Y down) -> (0x00, 0xFF).
        assert_eq!(c.axes, [0x00, 0xFF, 0xFF, 0x00]);
    }

    #[test]
    fn the_controller_is_the_dualshock_once_the_sticks_were_on() {
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        let press = |game: &mut Game, buttons: u32| {
            let mut input = [Input::default(); PLAYERS];
            input[0].buttons = buttons;
            game.step(&input).expect("step");
            (game.controller().unwrap_or_default(), game.system.analog_mode(0))
        };
        let (digital, dualshock) = ("digital".to_owned(), "dualshock".to_owned());
        assert_eq!(press(&mut game, 0), (digital.clone(), false));
        assert_eq!(press(&mut game, 1 << ANALOG), (dualshock.clone(), true));
        assert_eq!(press(&mut game, 1 << ANALOG), (dualshock.clone(), true), "it is held");
        press(&mut game, 0);
        assert_eq!(press(&mut game, 1 << ANALOG), (dualshock.clone(), false), "it stays");
        let port = |name| SETTINGS.iter().position(|s| s.name == name).expect("a setting");
        game.set(port("port_1"), 1);
        assert_eq!(press(&mut game, 0).0, digital);
        game.set(port("port_1"), 0);
        game.set(port("analog_mode"), 1);
        assert_eq!(press(&mut game, 0), (dualshock, true));
    }

    #[test]
    fn dualshock_stick_scaling_hits_endpoints_for_evdev_and_circular_diagonals() {
        // Exact center stays 0x80.
        assert_eq!(axis_x_to_ps1(0), 0x80);
        assert_eq!(axis_y_to_ps1(0), 0x80);

        // Linux evdev -32768 arrives via gilrs/controls as +/-32766 and must reach 0x00.
        assert_eq!(axis_x_to_ps1(-32_766), 0x00);
        assert_eq!(axis_y_to_ps1(32_766), 0x00);
        assert_eq!(axis_x_to_ps1(32_767), 0xFF);
        assert_eq!(axis_y_to_ps1(-32_767), 0xFF);

        // Half tilt stays proportional inside the analog walk range.
        assert_eq!(axis_x_to_ps1(16_384), 0xD5);
        assert_eq!(axis_y_to_ps1(16_384), 0x2B);

        // 45-degree full circular diagonal (~0.707 * 32767 = 23170) reaches near-corner deflection.
        assert!(axis_x_to_ps1(-23_170) <= 0x0A);
        assert!(axis_y_to_ps1(23_170) <= 0x0A);
        assert!(axis_x_to_ps1(23_170) >= 0xF5);
        assert!(axis_y_to_ps1(-23_170) >= 0xF5);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_gpu_and_render_scale_settings_switch_live() {
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        let gpu_idx = setting_index("gpu").expect("gpu setting on native");
        let scale_idx = setting_index("render_scale").expect("render_scale setting on native");
        let filter_idx = setting_index("tex_filter").expect("tex_filter setting on native");
        let aniso_idx = setting_index("anisotropy").expect("anisotropy setting on native");
        let fxaa_idx = setting_index("fxaa").expect("fxaa setting on native");

        // Switch live to CPU (Software) and verify 1x presentation.
        game.set(gpu_idx, 2);
        assert!(!game.system.bus.gpu.has_backend());
        let (mut mem, mut scratch) = (Vec::new(), Vec::new());
        let mut screen = Screen::in_memory(&mut mem, &mut scratch);
        game.present(&mut screen).expect("present cpu");
        assert_eq!(screen.pixels_put(), Some((256, 240)));

        // Switch live back to Automatic (Vulkan if hardware GPU available) and test 2x/4x scale.
        game.set(gpu_idx, 0);
        game.set(scale_idx, 1); // 2x
        game.set(filter_idx, 1); // Bilinear
        game.set(aniso_idx, 2); // 4x AF
        game.set(fxaa_idx, 1); // FXAA On
        let expected_scale = if game.system.bus.gpu.has_backend() { 2 } else { 1 };
        let mut screen2 = Screen::in_memory(&mut mem, &mut scratch);
        game.present(&mut screen2).expect("present 2x");
        assert_eq!(screen2.pixels_put(), Some((256 * expected_scale, 240 * expected_scale)));

        #[cfg(feature = "downsample")]
        {
            let ds_idx =
                setting_index(ps1_downsample::SETTING_NAME).expect("downsample setting on native");
            game.set(ds_idx, DownsampleMode::Box.to_index() as i32);
            let mut screen_ssaa = Screen::in_memory(&mut mem, &mut scratch);
            game.present(&mut screen_ssaa).expect("present 2x box ssaa");
            assert_eq!(screen_ssaa.pixels_put(), Some((256, 240)));

            game.set(ds_idx, DownsampleMode::Adaptive.to_index() as i32);
            let mut screen_adaptive = Screen::in_memory(&mut mem, &mut scratch);
            game.present(&mut screen_adaptive).expect("present 2x adaptive ssaa");
            assert_eq!(screen_adaptive.pixels_put(), Some((256, 240)));

            game.set(ds_idx, DownsampleMode::Off.to_index() as i32);
            let mut screen_off = Screen::in_memory(&mut mem, &mut scratch);
            game.present(&mut screen_off).expect("present 2x downsample off");
            assert_eq!(screen_off.pixels_put(), Some((256 * expected_scale, 240 * expected_scale)));
        }

        // Live switch through odd 3x (720p) scale too, then back to 1x and CPU.
        game.set(scale_idx, 2); // 3x (720p)
        let expected_3x = if game.system.bus.gpu.has_backend() { 3 } else { 1 };
        let mut screen_3x = Screen::in_memory(&mut mem, &mut scratch);
        game.present(&mut screen_3x).expect("present 3x");
        assert_eq!(screen_3x.pixels_put(), Some((256 * expected_3x, 240 * expected_3x)));

        game.set(scale_idx, 0);
        game.set(fxaa_idx, 0);
        game.set(gpu_idx, 2);
        assert!(!game.system.bus.gpu.has_backend());
    }

    #[cfg(all(feature = "texfilter", not(target_arch = "wasm32")))]
    #[test]
    fn native_advanced_texfilter_switches_live_and_restores_base_when_off() {
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        let base_idx = setting_index("tex_filter").expect("tex_filter setting on native");
        let extra_idx =
            setting_index(ps1_texfilter::SETTING_NAME).expect("tex_filter_extra setting on native");
        assert!(!SETTINGS[extra_idx].at_reset);
        assert_eq!(SETTINGS[extra_idx].default, 0);
        assert_eq!(game.render_config.filter, TexFilter::Nearest);

        // With extra Off, base setting switches cleanly between Nearest and Bilinear.
        game.set(base_idx, 1);
        assert_eq!(game.render_config.filter, TexFilter::Bilinear);

        // Enabling each advanced mode overrides base live.
        let expected = [
            (1, TexFilter::BilinearNoEdgeBleed),
            (2, TexFilter::Bilinear3dOnly),
            (3, TexFilter::ThreePoint),
            (4, TexFilter::Xbr),
            (5, TexFilter::Jinc2),
        ];
        for (choice, filter) in expected {
            game.set(extra_idx, choice);
            assert_eq!(game.render_config.filter, filter);
        }

        // Turning advanced filter back Off restores the active base setting (Bilinear).
        game.set(extra_idx, 0);
        assert_eq!(game.render_config.filter, TexFilter::Bilinear);
        game.set(base_idx, 0);
        assert_eq!(game.render_config.filter, TexFilter::Nearest);
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    #[test]
    fn native_cpu_mode_switches_live() {
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        let cpu_idx = setting_index("cpu").expect("cpu setting on x86_64 unix");
        assert!(game.system.has_cpu_runner(), "Automatic enables JIT on x86_64 unix");

        let input = [Input::default(); PLAYERS];
        game.step(&input).expect("step jit");

        // Switch live to Interpreter and step.
        game.set(cpu_idx, 2);
        assert!(!game.system.has_cpu_runner());
        game.step(&input).expect("step interp");

        // Switch live back to JIT and step.
        game.set(cpu_idx, 1);
        assert!(game.system.has_cpu_runner());
        game.step(&input).expect("step jit again");
    }

    #[cfg(feature = "mdec_chroma")]
    #[test]
    fn mdec_chroma_setting_toggles_live_and_smooths_macroblock_edges() {
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        let idx = setting_index(ps1_mdec_chroma::SETTING_NAME).expect("mdec_chroma setting");
        assert!(!game.system.has_mdec_yuv_hook());
        assert!(!game.video_postprocess_active());

        // Upload flat quant tables and standard PS1 cosine scale table to MDEC.
        let standard_scale: [i16; 64] = [
            0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x7D8A, 0x6A6D, 0x471C,
            0x18F8, -0x18F8, -0x471C, -0x6A6D, -0x7D8A, 0x7641, 0x30FB, -0x30FB, -0x7641, -0x7641,
            -0x30FB, 0x30FB, 0x7641, 0x6A6D, -0x18F8, -0x7D8A, -0x471C, 0x471C, 0x7D8A, 0x18F8,
            -0x6A6D, 0x5A82, -0x5A82, -0x5A82, 0x5A82, 0x5A82, -0x5A82, -0x5A82, 0x5A82, 0x471C,
            -0x7D8A, 0x18F8, 0x6A6D, -0x6A6D, -0x18F8, 0x7D8A, -0x471C, 0x30FB, -0x7641, 0x7641,
            -0x30FB, -0x30FB, 0x7641, -0x7641, 0x30FB, 0x18F8, -0x471C, 0x6A6D, -0x7D8A, 0x7D8A,
            -0x6A6D, 0x471C, -0x18F8,
        ];
        let decode_step_macroblock = |sys: &mut System| -> Vec<u8> {
            let m = &mut sys.bus.mdec;
            m.write_control(0x8000_0000);
            m.write_command(0x4000_0001);
            for _ in 0..32 {
                m.write_command(0x0101_0101);
            }
            m.write_command(0x6000_0000);
            for i in 0..32 {
                let w = u32::from(standard_scale[i * 2] as u16)
                    | (u32::from(standard_scale[i * 2 + 1] as u16) << 16);
                m.write_command(w);
            }
            // Cr: q_scale=0, DC=0, horizontal AC (k=1) = +200 -> strong +69..-69 left-to-right gradient.
            // Cb: q_scale=0, DC=0, horizontal AC (k=1) = -200 -> strong -69..+69 left-to-right gradient.
            // Y1..Y4: flat DC=0.
            // 24-bit unsigned macroblock: Cr(3) + Cb(3) + 4*Y(2) = 14 halfwords = 7 words.
            let hws: [u16; 14] = [
                0x0000, 0x00C8, 0xFE00, // Cr: q=0, dc=0; skip=0, ac=+200; EOB
                0x0000, 0x0338, 0xFE00, // Cb: q=0, dc=0; skip=0, ac=-200; EOB
                0x0000, 0xFE00, // Y1
                0x0000, 0xFE00, // Y2
                0x0000, 0xFE00, // Y3
                0x0000, 0xFE00, // Y4
            ];
            m.write_command(0x3000_0007);
            for pair in hws.as_chunks::<2>().0 {
                m.write_command(u32::from(pair[0]) | (u32::from(pair[1]) << 16));
            }
            let mut rgb = Vec::with_capacity(768);
            while m.has_output() {
                rgb.extend_from_slice(&m.read_data().to_le_bytes());
            }
            rgb
        };

        let stock_rgb = decode_step_macroblock(&mut game.system);
        assert_eq!(stock_rgb.len(), 768);
        // Stock 2x2 nearest: px=6 and px=7 share identical chroma -> identical R channel.
        assert_eq!(stock_rgb[6 * 3], stock_rgb[7 * 3]);

        // Toggle ON live; postprocess remains inactive and reset preserves the hook.
        game.set(idx, 1);
        assert!(game.system.has_mdec_yuv_hook());
        assert!(!game.video_postprocess_active());
        assert!(game.reset());
        assert!(game.system.has_mdec_yuv_hook());

        let smooth_rgb = decode_step_macroblock(&mut game.system);
        assert_eq!(smooth_rgb.len(), 768);
        // Bilinear chroma produces distinct smoothly decreasing R values across px=6 -> px=7 -> px=8.
        assert!(smooth_rgb[6 * 3] > smooth_rgb[7 * 3]);
        assert!(smooth_rgb[7 * 3] > smooth_rgb[8 * 3]);

        // Toggle OFF live restores bit-exact stock MDEC output.
        game.set(idx, 0);
        assert!(!game.system.has_mdec_yuv_hook());
        assert_eq!(decode_step_macroblock(&mut game.system), stock_rgb);
    }

    #[cfg(feature = "deinterlace")]
    #[test]
    fn deinterlace_setting_preserves_fast_path_for_240p_and_force_progressive() {
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(gpu_idx) = setting_index("gpu") {
            game.set(gpu_idx, 2); // deterministic 1x CPU software readout
        }
        let deint_idx = setting_index(ps1_deinterlace::SETTING_NAME).expect("deinterlace setting");

        // Configure 240p initially: Bob/Weave/Adaptive must stay off the CPU postprocess path.
        assert!(!game.system.display_info().is_interlaced_480i());
        game.set(deint_idx, DeinterlaceMode::Bob.to_index() as i32);
        assert!(!game.video_postprocess_active(), "240p frames stay on fast path");

        // Switch GPU into 640x480i with alternating red/black scanlines.
        game.system.bus.gpu.write_gp1(0x0300_0000); // enable display
        game.system.bus.gpu.write_gp1(0x0800_0027); // 640x480i
        // Draw even row 0 = pure red, odd row 1 = black, even row 2 = pure red.
        game.system.bus.gpu.write_gp0(0x0200_00FF);
        game.system.bus.gpu.write_gp0(0);
        game.system.bus.gpu.write_gp0((1 << 16) | 16);
        game.system.bus.gpu.write_gp0(0x0200_00FF);
        game.system.bus.gpu.write_gp0(2 << 16);
        game.system.bus.gpu.write_gp0((1 << 16) | 16);

        assert!(game.system.display_info().is_interlaced_480i());
        assert!(game.video_postprocess_active(), "Bob activates postprocess on 480i frames");

        let (mut mem, mut scratch) = (Vec::new(), Vec::new());
        let mut screen = Screen::in_memory(&mut mem, &mut scratch);
        game.present(&mut screen).expect("present bob 480i");
        assert_eq!(screen.pixels_put(), Some((640, 480)));
        // Even field active: odd row 1 is bob-interpolated from red row 0 and red row 2.
        let row1_off = 640 * 4;
        assert_eq!(&mem[row1_off..row1_off + 4], &[255, 0, 0, 255]);

        // Force Progressive disables GPU interlace and stays on the zero-copy fast path.
        game.set(deint_idx, DeinterlaceMode::ForceProgressive.to_index() as i32);
        assert!(game.system.force_progressive());
        assert!(!game.system.display_info().is_interlaced_480i());
        assert!(!game.video_postprocess_active(), "Force Progressive stays on fast path");

        // Off restores stock 480i behavior.
        game.set(deint_idx, DeinterlaceMode::Off.to_index() as i32);
        assert!(!game.system.force_progressive());
        assert!(game.system.display_info().is_interlaced_480i());
        assert!(!game.video_postprocess_active());
    }

    #[cfg(feature = "truecolor")]
    #[test]
    fn truecolor_setting_switches_live_across_all_modes() {
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        let idx = setting_index(ps1_truecolor::SETTING_NAME).expect("true_color setting");
        assert!(!SETTINGS[idx].at_reset, "true_color must be live-switchable");
        assert_eq!(SETTINGS[idx].default, 0);
        assert_eq!(game.system.render_config().color_precision, ColorPrecision::Native15Bit);

        for (choice, expected) in [
            (1, ColorPrecision::ScaledDither),
            (2, ColorPrecision::NoDither15Bit),
            (3, ColorPrecision::TrueColor24Bit),
            (0, ColorPrecision::Native15Bit),
        ] {
            game.set(idx, choice);
            assert_eq!(game.system.render_config().color_precision, expected);
        }
    }

    #[cfg(feature = "ram8m")]
    #[test]
    fn ram8m_setting_defaults_to_stock_and_switches_at_reset() {
        let ram_idx = setting_index(ps1_ram8m::SETTING_NAME).expect("ram_size setting");
        assert!(SETTINGS[ram_idx].at_reset);
        assert_eq!(SETTINGS[ram_idx].default, 0);

        // Stock default: 2 MiB Main RAM.
        let mut stock = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads stock");
        assert_eq!(stock.system_ram().unwrap().len(), MAIN_RAM_BYTES);
        assert_eq!(stock.memory()[0].size, MAIN_RAM_BYTES as u64);
        assert!(!stock.about().1.contains("8 MiB RAM"));
        assert!(stock.write_memory(0, 0x007F_FFFC, &[1, 2, 3, 4]).is_err());

        // Expanded 8 MiB at boot.
        let mut vals = default_values();
        vals[ram_idx] = 1;
        let mut expanded =
            Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&vals)).expect("loads 8 MiB");
        assert_eq!(expanded.system_ram().unwrap().len(), EXPANDED_RAM_BYTES);
        assert_eq!(expanded.memory()[0].size, EXPANDED_RAM_BYTES as u64);
        assert!(expanded.about().1.contains("8 MiB RAM"));
        expanded.write_memory(0, 0x007F_FFFC, &[0xDE, 0xAD, 0xBE, 0xEF]).expect("write top 8 MiB");
        let mut buf = [0u8; 4];
        expanded.read_memory(0, 0x007F_FFFC, &mut buf).expect("read top 8 MiB");
        assert_eq!(buf, [0xDE, 0xAD, 0xBE, 0xEF]);

        // Switching back to stock via set + reset shrinks to 2 MiB cleanly.
        expanded.set(ram_idx, 0);
        assert!(expanded.reset());
        assert_eq!(expanded.system_ram().unwrap().len(), MAIN_RAM_BYTES);
        assert_eq!(expanded.memory()[0].size, MAIN_RAM_BYTES as u64);
        assert!(!expanded.about().1.contains("8 MiB RAM"));
    }

    #[cfg(feature = "pgxp")]
    #[test]
    fn pgxp_settings_switch_live_and_detach_when_off() {
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        let pgxp_idx = setting_index("pgxp").expect("pgxp setting");
        let persp_idx = setting_index("pgxp_perspective").expect("pgxp_perspective setting");
        let cull_idx = setting_index("pgxp_culling").expect("pgxp_culling setting");
        let depth_idx = setting_index("pgxp_depth_buffer").expect("pgxp_depth_buffer setting");

        // Disabled by default: zero PGXP hook attached.
        assert!(!game.system.has_pgxp());

        // Switch live to Memory mode + perspective + culling + depth buffer.
        game.set(pgxp_idx, 1);
        assert!(game.system.has_pgxp());
        game.set(persp_idx, 1);
        game.set(cull_idx, 1);
        game.set(depth_idx, 1);
        #[cfg(not(target_arch = "wasm32"))]
        {
            assert!(game.render_config.pgxp_perspective);
            assert!(game.render_config.pgxp_depth_buffer);
        }

        // Switch live to Memory + CPU mode and step.
        game.set(pgxp_idx, 2);
        assert!(game.system.has_pgxp());
        let input = [Input::default(); PLAYERS];
        game.step(&input).expect("step pgxp memory+cpu");

        // Switch back to Off: detaches hook completely.
        game.set(pgxp_idx, 0);
        assert!(!game.system.has_pgxp());
        #[cfg(not(target_arch = "wasm32"))]
        {
            assert!(!game.render_config.pgxp_perspective);
            assert!(!game.render_config.pgxp_depth_buffer);
        }
    }

    #[cfg(all(unix, feature = "overscan", not(target_arch = "wasm32")))]
    #[test]
    fn overscan_crops_zero_copy_shared_picture_without_cpu_postprocess() {
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        let ov_idx = setting_index("overscan").expect("overscan setting");
        let full = SharedPicture { id: 7, size: (2048, 960), offset: 0, stride: 2048 * 4 };

        // Off: untouched and no CPU postprocess.
        assert!(!game.cpu_postprocess_active());
        assert_eq!(Game::crop_shared_picture(game.overscan, full), full);

        // Both: still keeps cpu_postprocess_active() == false so zero-copy sharing stays active,
        // and adjusts offset/size cleanly while preserving the buffer stride.
        game.set(ov_idx, 3);
        assert!(!game.cpu_postprocess_active());
        assert!(game.video_postprocess_active());
        let cropped = Game::crop_shared_picture(game.overscan, full);
        assert_eq!(cropped.id, 7);
        assert_eq!(cropped.stride, 2048 * 4);
        assert!(cropped.size.0 < 2048 && cropped.size.1 < 960);
        assert!(cropped.offset > 0 && cropped.offset.is_multiple_of(4));
    }

    #[cfg(all(feature = "ntsc", feature = "deinterlace", not(target_arch = "wasm32")))]
    #[test]
    fn gpu_ntsc_and_deinterlace_match_cpu_bit_for_bit_and_keep_zero_copy() {
        let Ok(vk_backend) = VulkanGpu::new(None) else {
            eprintln!("skipping gpu_ntsc_and_deinterlace parity test: no Vulkan device");
            return;
        };

        // Verify zero-copy stays active when Vulkan GPU is attached with NTSC + Deinterlace + Overscan.
        let mut game = Game::load_exe(&minimal_psx_exe(), &Start::for_tests(&default_values()))
            .expect("loads");
        let gpu_idx = setting_index("gpu").expect("gpu");
        let ntsc_idx = setting_index("ntsc_blend").expect("ntsc_blend");
        let deint_idx = setting_index(ps1_deinterlace::SETTING_NAME).expect("deinterlace");
        game.set(gpu_idx, 1); // GPU (Vulkan)
        game.set(ntsc_idx, 2); // Composite
        game.set(deint_idx, 3); // Adaptive
        if game.system.bus.gpu.has_backend() {
            assert!(
                !game.cpu_postprocess_active(),
                "Vulkan backend must run NTSC and deinterlace on GPU so zero-copy stays active"
            );
        }

        // Bit-exact GPU vs CPU parity for all 5 NTSC modes (including 4-frame Composite phase).
        let mut gpu = ps1_gpu::Gpu::new();
        gpu.set_backend(Some(Box::new(vk_backend)));
        gpu.write_gp1(0x0300_0000);
        gpu.write_gp1(0x0800_0001); // 320x240
        gpu.write_gp1(0x0500_0000);
        gpu.write_gp0(0xE300_0000);
        gpu.write_gp0(0xE400_0000 | (239 << 10) | 319);
        gpu.write_gp0(0xE500_0000);

        // Draw a colorful patterned scene (stripes + dithered Gouraud triangle) for sharp edge stress.
        gpu.write_gp0(0x6000_0000);
        gpu.write_gp0(0);
        gpu.write_gp0((240 << 16) | 320);
        for x in (0u32..320).step_by(2) {
            let color = if (x & 2) == 0 { 0x00FF_00FF } else { 0x0000_FF80 };
            gpu.write_gp0(0x6000_0000 | color);
            gpu.write_gp0(x);
            gpu.write_gp0((120 << 16) | 1);
        }
        gpu.write_gp0(0x30FF_0000); // Gouraud triangle
        gpu.write_gp0((130 << 16) | 10);
        gpu.write_gp0(0x0000_FF00);
        gpu.write_gp0((130 << 16) | 310);
        gpu.write_gp0(0x0000_00FF);
        gpu.write_gp0((235 << 16) | 160);

        for scale in [1u32, 3] {
            gpu.set_render_config(RenderConfig { scale, ..RenderConfig::default() });
            let mut raw = Vec::new();
            let (w, h) = gpu.present_rgba(&mut raw);
            assert_eq!((w, h), (320 * scale as usize, 240 * scale as usize));

            for (post_mode, cpu_mode, frames) in [
                (PostNtscMode::ColorBleed, NtscMode::ColorBleed, 1usize),
                (PostNtscMode::Composite, NtscMode::Composite, 4),
                (PostNtscMode::SVideo, NtscMode::SVideo, 1),
                (PostNtscMode::Rgb, NtscMode::Rgb, 1),
                (PostNtscMode::Monochrome, NtscMode::Monochrome, 1),
            ] {
                if let Some(b) = gpu.backend_mut() {
                    b.reset_postprocess_history();
                }
                gpu.set_render_config(RenderConfig {
                    scale,
                    ntsc: post_mode,
                    ..RenderConfig::default()
                });
                let mut cpu_filter = NtscFilter::new();
                let mut gpu_out = Vec::new();
                for f in 0..frames {
                    let (gw, gh) = gpu.present_rgba(&mut gpu_out);
                    assert_eq!((gw, gh), (w, h));
                    let mut cpu_out = raw.clone();
                    cpu_filter.apply_rgba(&mut cpu_out, w, h, cpu_mode);
                    assert_eq!(
                        gpu_out, cpu_out,
                        "GPU ntsc.comp mismatch at scale={scale}x mode={post_mode:?} frame={f}"
                    );
                }
            }
        }

        // Bit-exact GPU vs CPU parity for 480i Bob, Weave, and 3-field Adaptive deinterlacing
        // across 4 alternating fields with both static and moving bands (at 1x and 2x scale).
        gpu.write_gp1(0x0800_0025); // 320x480i (hres=320, vres_480=1, interlace=1)
        gpu.write_gp0(0xE400_0000 | (479 << 10) | 319);

        let draw_480i_field = |g: &mut ps1_gpu::Gpu, frame_idx: usize| {
            // Top half: alternating static even/odd stripes (tests Weave & static Adaptive).
            // Bottom half: moving band whose brightness shifts every frame (tests Bob & motion Adaptive).
            let mut raw_vram = vec![0u16; 320 * 480];
            for y in 0..480usize {
                let c5: u16 = if y < 240 {
                    if (y & 1) == 0 { 31 } else { 31 << 5 }
                } else {
                    let v = ((frame_idx * 9 + (y & 7) * 2) & 31) as u16;
                    v | (v << 5) | (v << 10)
                };
                for x in 0..320 {
                    raw_vram[y * 320 + x] = c5;
                }
            }
            g.write_gp0(0xE600_0000);
            g.write_gp0(0xA000_0000);
            g.write_gp0(0);
            g.write_gp0((480 << 16) | 320);
            for pair in raw_vram.as_chunks::<2>().0 {
                g.write_gp0(u32::from(pair[0]) | (u32::from(pair[1]) << 16));
            }
        };

        for scale in [1u32, 2] {
            // Pre-render the 4 raw 480i frames once so GPU deinterlace runs uninterrupted across fields.
            gpu.set_render_config(RenderConfig { scale, ..RenderConfig::default() });
            let mut raw_frames: Vec<(Vec<u8>, usize, usize, bool)> = Vec::new();
            for f in 0..4usize {
                draw_480i_field(&mut gpu, f);
                gpu.set_scanline_status(240, true, true);
                let disp = gpu.display_info();
                assert!(disp.is_interlaced_480i());
                let mut raw = Vec::new();
                let (rw, rh) = gpu.present_rgba(&mut raw);
                raw_frames.push((raw, rw, rh, disp.interlace_field));
            }

            for (post_deint, cpu_deint) in [
                (PostDeinterlaceMode::Bob, DeinterlaceMode::Bob),
                (PostDeinterlaceMode::Weave, DeinterlaceMode::Weave),
                (PostDeinterlaceMode::Adaptive, DeinterlaceMode::Adaptive),
            ] {
                if let Some(b) = gpu.backend_mut() {
                    b.reset_postprocess_history();
                }
                gpu.set_render_config(RenderConfig {
                    scale,
                    deinterlace: post_deint,
                    ..RenderConfig::default()
                });
                let mut cpu_deinterlacer = Deinterlacer::with_mode(cpu_deint);
                let mut gpu_out = Vec::new();

                for (f, (raw, rw, rh, expected_field)) in raw_frames.iter().enumerate() {
                    draw_480i_field(&mut gpu, f);
                    gpu.set_scanline_status(240, true, true);
                    let disp = gpu.display_info();
                    assert_eq!(disp.interlace_field, *expected_field);

                    let mut cpu_out = raw.clone();
                    cpu_deinterlacer.process_rgba8(
                        &mut cpu_out,
                        *rw,
                        *rh,
                        scale as usize,
                        true,
                        disp.interlace_field,
                    );

                    let (gw, gh) = gpu.present_rgba(&mut gpu_out);
                    assert_eq!((gw, gh), (*rw, *rh));
                    assert_eq!(
                        gpu_out, cpu_out,
                        "GPU deinterlace.comp mismatch at scale={scale}x mode={post_deint:?} frame={f}"
                    );
                }
            }
        }

        // Exercise full 3-stage GPU post-processing chain (Deinterlace + FXAA + NTSC) at 2x.
        gpu.set_render_config(RenderConfig {
            scale: 2,
            fxaa: true,
            deinterlace: PostDeinterlaceMode::Adaptive,
            ntsc: PostNtscMode::Composite,
            ..RenderConfig::default()
        });
        let mut combo = Vec::new();
        for _ in 0..3 {
            gpu.set_scanline_status(240, true, true);
            let (cw, ch) = gpu.present_rgba(&mut combo);
            assert_eq!((cw, ch), (640, 960));
            assert!(combo.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
        }
    }
}

//! The ps1emu compatibility lab: forge's lab of stepped consoles for the Sony PlayStation (PS1).
#![forbid(unsafe_code)]

use std::path::Path;
use std::process::ExitCode;

use forge_app::files;
use forge_sweep::serde_json::json;
use forge_sweep::{Buttons, Lab, Machine, NotStarted, Notes, Picture};
use ps1_cdrom::CdRegion;
use ps1emu_core::{PowerOn, Region, System, buttons, detect_disc_region, disc_id_data};

static LAB: Lab = Lab {
    emulator: "ps1emu",
    system: "ps1",
    commit: env!("LAB_COMMIT"),
    games: include_str!("../games.tsv"),
    kinds: &["chd", "cue", "disk1", "disk2", "exe"],
    identify,
    start,
};

fn is_exe(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("exe"))
}

fn identify(path: &Path) -> Result<String, String> {
    if is_exe(path) {
        let raw = files::read_game(path, &["exe"])?;
        return Ok(files::game_id(&raw));
    }
    let mut disc = forge_disc::Disc::open_start(path)?;
    Ok(files::game_id(&disc_id_data(&mut disc)))
}

fn start(path: &Path) -> Result<Box<dyn Machine>, NotStarted> {
    if is_exe(path) {
        let raw = files::read_game(path, &["exe"]).map_err(|_| NotStarted::File)?;
        let mut system = System::new(Region::Ntsc, PowerOn::default());
        system.load_psx_exe(&raw).map_err(NotStarted::Game)?;
        return Ok(Box::new(Console { system }));
    }
    let mut disc = forge_disc::Disc::open(path).map_err(|_| NotStarted::File)?;
    let region = detect_disc_region(&mut disc).unwrap_or(Region::Ntsc);
    let mut system = System::new(region, PowerOn::default());
    system.bus.cdrom.set_region(match region {
        Region::Ntsc => CdRegion::NtscU,
        Region::Pal => CdRegion::Pal,
    });
    system.insert_disc(disc);
    Ok(Box::new(Console { system }))
}

struct Console {
    system: System,
}

fn active_low_buttons(b: Buttons) -> u16 {
    let mut pressed = 0u16;
    if b.start {
        pressed |= buttons::START;
    }
    if b.yes {
        pressed |= buttons::CROSS;
    }
    if b.no {
        pressed |= buttons::CIRCLE;
    }
    if b.up {
        pressed |= buttons::UP;
    }
    if b.down {
        pressed |= buttons::DOWN;
    }
    if b.left {
        pressed |= buttons::LEFT;
    }
    if b.right {
        pressed |= buttons::RIGHT;
    }
    !pressed
}

impl Machine for Console {
    fn rate(&self) -> f64 {
        self.system.frame_rate()
    }

    fn run_frame(&mut self, buttons: Buttons) -> Result<(), String> {
        self.system.set_controller_state(0, active_low_buttons(buttons), [0x80; 4]);
        self.system.step_frame();
        Ok(())
    }

    fn picture(&self) -> Picture {
        let (w, h) = self.system.bus.gpu.display_resolution();
        let mut rgb = Vec::with_capacity(w * h * 3);
        let (width, height) = self.system.read_display_rgb24(&mut rgb);
        Picture { width, height, rgb }
    }

    fn save_state(&mut self) -> Vec<u8> {
        self.system.save_state()
    }

    fn load_state(&mut self, state: &[u8]) -> Result<(), String> {
        self.system.load_state(state)
    }

    fn notes(&self) -> Option<Notes> {
        let region = match self.system.bus.region {
            Region::Ntsc => "NTSC",
            Region::Pal => "PAL",
        };
        let (w, h) = self.system.bus.gpu.display_resolution();
        Some(Notes {
            look: false,
            what: json!({
                "region": region,
                "resolution": format!("{w}x{h}"),
            }),
        })
    }
}

fn main() -> ExitCode {
    forge_sweep::main(&LAB)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn games_list_is_valid() {
        forge_sweep::games::check(LAB.games).unwrap();
    }

    #[test]
    fn each_lab_button_maps_to_a_distinct_active_low_bit() {
        let press = |f: fn(&mut Buttons)| {
            let mut b = Buttons::default();
            f(&mut b);
            !active_low_buttons(b)
        };
        let all = [
            press(|b| b.start = true),
            press(|b| b.yes = true),
            press(|b| b.no = true),
            press(|b| b.up = true),
            press(|b| b.down = true),
            press(|b| b.left = true),
            press(|b| b.right = true),
        ];
        let mut mask = 0u16;
        for bits in all {
            assert_eq!(bits.count_ones(), 1);
            assert_eq!(mask & bits, 0);
            mask |= bits;
        }
        assert_eq!(mask.count_ones(), 7);
    }
}

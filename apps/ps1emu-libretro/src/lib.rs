//! ps1emu as a dual-export core library: `forge-libretro` (`retro_*`) and `forge-c` (`emuforge_*`).

use std::path::Path;

use forge_c::{Assets, Identity};
use ps1emu_core::disc_id_data;

fn is_disc_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("cue") || e.eq_ignore_ascii_case("chd"))
}

fn identify(path: &Path) -> Result<Identity, String> {
    if is_disc_path(path) {
        let mut disc = forge_disc::Disc::open_start(path)?;
        return Ok(Identity {
            id: forge_c::forge_app::files::game_id(&disc_id_data(&mut disc)),
            ..Identity::default()
        });
    }
    let raw = forge_c::forge_app::files::read_game(path, ps1emu::EMULATOR.files)?;
    Ok(Identity { id: forge_c::forge_app::files::game_id(&raw), ..Identity::default() })
}

const ASSETS: Assets = Assets {
    system_id: "ps1",
    system_name: "Sony PlayStation",
    controller_svg: None,
    controller_layout: None,
    icon_png: Some(include_bytes!("../../../packaging/linux/ps1emu.png")),
    license: "MPL-2.0",
    repository: "emuforge/ps1emu",
    identify: Some(identify),
};

forge_libretro::export!(ps1emu::CORE);
forge_c::export!(ps1emu::CORE, ASSETS);

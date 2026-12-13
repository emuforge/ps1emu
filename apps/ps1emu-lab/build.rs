//! Records the commit the lab is built from (`LAB_COMMIT`): 12 digits, with `-dirty` when the
//! sources differ from it.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok().filter(|o| o.status.success())?;
    String::from_utf8(out.stdout).ok().map(|s| s.trim().to_owned())
}

fn main() {
    if let Some(log) = git(&["rev-parse", "--path-format=absolute", "--git-path", "logs/HEAD"]) {
        println!("cargo:rerun-if-changed={log}");
    }
    let sources = ["apps", "crates", "Cargo.toml", "Cargo.lock"];
    for source in sources {
        println!("cargo:rerun-if-changed=../../{source}");
    }
    let commit = git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let changes: Vec<String> = sources.iter().map(|s| format!(":/{s}")).collect();
    let mut status = vec!["status", "--porcelain", "--"];
    status.extend(changes.iter().map(String::as_str));
    let clean = git(&status).is_some_and(|s| s.is_empty());
    println!("cargo:rustc-env=LAB_COMMIT={commit}{}", if clean { "" } else { "-dirty" });
}

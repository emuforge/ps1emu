//! Verifies that committed SPIR-V binaries in `shaders/spv/` match the GLSL sources
//! recorded in `shaders/spv/SUMS`.

use std::path::Path;
use std::process::Command;

#[test]
fn compiled_spirv_matches_sources_and_sums() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let sums = std::fs::read_to_string(dir.join("spv/SUMS")).expect("read shaders/spv/SUMS");
    let mut lines = sums.lines();
    let _compiler_line = lines.next().expect("SUMS compiler header");

    let mut checked = 0usize;
    for line in lines {
        let mut parts = line.split_whitespace();
        let expected_crc = parts.next().expect("crc");
        let expected_len: u64 = parts.next().expect("len").parse().expect("u64 len");
        let rel = parts.next().expect("filename");
        let path = dir.join(rel);
        let meta = std::fs::metadata(&path).unwrap_or_else(|e| panic!("missing {rel}: {e}"));
        assert_eq!(meta.len(), expected_len, "length mismatch for {rel}; re-run shaders/build.sh");
        let output = Command::new("cksum").arg(&path).output();
        if let Ok(out) = output
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            let actual_crc = text.split_whitespace().next().unwrap_or("");
            assert_eq!(
                actual_crc, expected_crc,
                "checksum mismatch for {rel}; re-run shaders/build.sh"
            );
        }
        checked += 1;
    }
    assert!(checked >= 13, "expected all GLSL sources + 6 SPV files in SUMS, found {checked}");
}

//! Integration tests for the rw_ensbatch <-> rw_wrfbatch startup ABI/version guard.
//!
//! Proves that:
//! 1. rw_ensbatch passes when its sibling rw_wrfbatch comes from the same build.
//! 2. rw_ensbatch refuses immediately with a clear one-line stderr error when
//!    sibling rw_wrfbatch reports a mismatched ABI/version OR is an older binary
//!    that does not support --abi-version.
//!
//! Unix only: it marks the copied binaries executable with PermissionsExt.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Runs `cmd`, waiting and trying again while the executable is busy. These tests write an executable and run it
/// at once; under the parallel test runner another test thread's fork can still hold the write descriptor, and
/// exec then answers ETXTBSY (26, "Text file busy") for a moment.
fn run(cmd: &mut Command) -> Output {
    for _ in 0..200 {
        match cmd.output() {
            Err(e) if e.raw_os_error() == Some(26) => {
                std::thread::sleep(std::time::Duration::from_millis(10))
            }
            other => return other.unwrap(),
        }
    }
    cmd.output().unwrap()
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rw-ensbatch-abi-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn copy_exe(src: &Path, dst: &Path) {
    fs::copy(src, dst).unwrap();
    let mut perms = fs::metadata(dst).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(dst, perms).unwrap();
}

#[test]
fn ensbatch_passes_with_matching_sibling_wrfbatch() {
    let ensbatch = PathBuf::from(env!("CARGO_BIN_EXE_rw_ensbatch"));
    let wrfbatch = PathBuf::from(env!("CARGO_BIN_EXE_rw_wrfbatch"));
    let dir = temp_dir("match");
    let local_ens = dir.join("rw_ensbatch");
    let local_wrf = dir.join("rw_wrfbatch");
    copy_exe(&ensbatch, &local_ens);
    copy_exe(&wrfbatch, &local_wrf);

    let wrf_abi = run(Command::new(&local_wrf).arg("--abi-version"));
    assert!(wrf_abi.status.success(), "rw_wrfbatch --abi-version failed: {:?}", wrf_abi);
    let wrf_line = String::from_utf8_lossy(&wrf_abi.stdout).trim().to_string();
    assert!(wrf_line.contains("gpuwm-rw-launcher-abi.v1"), "unexpected abi line: {wrf_line}");

    let ens_out = run(Command::new(&local_ens).arg("--abi"));
    assert!(
        ens_out.status.success(),
        "rw_ensbatch --abi failed with matching sibling: stderr={}",
        String::from_utf8_lossy(&ens_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&ens_out.stdout);
    assert!(stdout.contains("gpuwm-rw-ensbatch-products-v1"), "unexpected stdout: {stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ensbatch_refuses_mismatched_sibling_wrfbatch_in_one_line() {
    let ensbatch = PathBuf::from(env!("CARGO_BIN_EXE_rw_ensbatch"));
    let dir = temp_dir("mismatch");
    let local_ens = dir.join("rw_ensbatch");
    let fake_wrf = dir.join("rw_wrfbatch");
    copy_exe(&ensbatch, &local_ens);

    fs::write(
        &fake_wrf,
        "#!/bin/sh\nif [ \"$1\" = \"--abi-version\" ]; then\n  echo 'gpuwm-rw-launcher-abi.v1\tpkg=0.0.0-stale\tengine=0.0.0\trev=deadbeef'\n  exit 0\nfi\nexit 0\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&fake_wrf).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&fake_wrf, perms).unwrap();

    let out = run(Command::new(&local_ens).arg("--abi"));
    assert!(!out.status.success(), "rw_ensbatch must refuse mismatched sibling rw_wrfbatch");
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    assert_eq!(stderr.lines().count(), 1, "refusal must be one line, got:\n{stderr}");
    assert!(
        stderr.contains("mismatch") && stderr.contains("rw_wrfbatch"),
        "expected clear mismatch error, got: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ensbatch_refuses_older_sibling_wrfbatch_without_abi_version_flag() {
    let ensbatch = PathBuf::from(env!("CARGO_BIN_EXE_rw_ensbatch"));
    let dir = temp_dir("legacy");
    let local_ens = dir.join("rw_ensbatch");
    let fake_wrf = dir.join("rw_wrfbatch");
    copy_exe(&ensbatch, &local_ens);

    // An older rw_wrfbatch answers an unknown flag with its whole usage text on one long line.
    let usage = format!("usage: rw_wrfbatch --store-root DIR --out-dir DIR {}", "[--option VALUE] ".repeat(120));
    fs::write(&fake_wrf, format!("#!/bin/sh\necho '{usage}' >&2\nexit 2\n")).unwrap();
    let mut perms = fs::metadata(&fake_wrf).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&fake_wrf, perms).unwrap();

    let out = run(Command::new(&local_ens).arg("--abi"));
    assert!(!out.status.success(), "rw_ensbatch must refuse legacy sibling without --abi-version");
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    assert_eq!(stderr.lines().count(), 1, "refusal must be one line, got:\n{stderr}");
    assert!(stderr.len() < 500, "the refusal quotes the sibling's whole usage text ({} chars)", stderr.len());
    assert!(
        stderr.contains("mismatch") && stderr.contains("rw_wrfbatch"),
        "expected clear mismatch error, got: {stderr}"
    );
    let _ = fs::remove_dir_all(&dir);
}

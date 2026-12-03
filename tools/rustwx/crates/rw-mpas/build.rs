//! Inject the source revision every bridge artifact embeds.
//!
//! The release cut refuses to pin a bundle whose binaries do not carry
//! `GPUWM_BRIDGE_SOURCE_REV=<40-hex commit>` naming the exact commit
//! being released (`tools/build_bridge_bundle.py pin --source-rev`).
//! The stamp is read out of the built binary as plain bytes -- never by
//! executing it -- so it must be a literal the compiler embeds, which
//! is what the `GPUWM_BRIDGE_SOURCE_REV` env this script emits is for.
//!
//! Resolution order:
//! * `GPUWM_BRIDGE_SOURCE_REV` set in the environment and shaped like a
//!   full commit wins (a build farm that knows better than the checkout);
//! * otherwise the checkout's HEAD, but only when the workspace tree is
//!   clean -- a binary built from modified sources is NOT that commit,
//!   and a stamp that lies is worse than none;
//! * otherwise `unknown`, which the cut refuses with a message naming
//!   the remedy.  Local development builds are unaffected: nothing
//!   outside the release cut reads the stamp.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=GPUWM_BRIDGE_SOURCE_REV");
    let rev = std::env::var("GPUWM_BRIDGE_SOURCE_REV")
        .ok()
        .filter(|value| is_commit(value))
        .or_else(head_of_clean_checkout)
        .unwrap_or_else(|| String::from("unknown"));
    println!("cargo:rustc-env=GPUWM_BRIDGE_SOURCE_REV={rev}");
}

fn is_commit(value: &str) -> bool {
    value.len() == 40
        && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The crate lives at `crates/<name>` inside the vendored renderer
/// workspace; the tree that must be clean is the workspace root, since
/// the binary is built from crates and vendored dependencies across it.
fn workspace_dir() -> Option<String> {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").ok()?;
    let root = std::path::Path::new(&manifest).parent()?.parent()?;
    Some(root.to_string_lossy().into_owned())
}

fn git(args: &[&str]) -> Option<String> {
    let dir = workspace_dir()?;
    let output = Command::new("git")
        .arg("-C")
        .arg(&dir)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8(output.stdout).ok()?.trim().to_string())
}

fn head_of_clean_checkout() -> Option<String> {
    // Re-run when any source of the workspace changes, not only when HEAD
    // moves.  THE BREAKAGE THIS PREVENTS: a build from a clean tree stamps
    // HEAD; the sources are then edited and built again, and with only HEAD
    // watched this script did not run again, so the binary of the edited
    // tree kept the clean commit's stamp (rw_mpas_levels of 27 Nov named
    // 8ec7a07f9b, a commit with no level code).  Watching the workspace's
    // own entries (not `target/` or dot entries) makes an edit re-run it,
    // and the dirty tree is then stamped `unknown`.
    if let Some(dir) = workspace_dir() {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name == "target" || name.starts_with('.') {
                    continue;
                }
                println!("cargo:rerun-if-changed={}", entry.path().display());
            }
        }
    }
    // Re-run when HEAD moves so an incremental target directory cannot
    // hold yesterday's stamp.  `--git-path` resolves worktrees too.
    for tracked in ["HEAD", "packed-refs", "index"] {
        if let Some(path) = git(&[
            "rev-parse",
            "--path-format=absolute",
            "--git-path",
            tracked,
        ]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    if let Some(reference) = git(&["symbolic-ref", "-q", "HEAD"]) {
        if let Some(path) = git(&[
            "rev-parse",
            "--path-format=absolute",
            "--git-path",
            &reference,
        ]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    // Tracked modifications under this workspace mean the binary is not
    // HEAD, whatever HEAD says.  Untracked files (target/, dist output)
    // do not enter the build of tracked sources and are ignored.
    //
    // One pathspec, unlike the decoder crates' scripts: nothing under
    // `tools/grib1_bridge` is compiled into this crate, so naming it
    // would make a modified GRIB decoder unstamp a mesh binary it has no
    // part in.
    let dirty = git(&["status", "--porcelain", "-uno", "--", "."])?;
    if !dirty.is_empty() {
        return None;
    }
    let rev = git(&["rev-parse", "HEAD"])?.to_ascii_lowercase();
    is_commit(&rev).then_some(rev)
}

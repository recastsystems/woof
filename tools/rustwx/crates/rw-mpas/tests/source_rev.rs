//! The source revision the bridge binaries carry tells the truth about the tree they were built from (build.rs): a
//! clean checkout's HEAD, or `unknown` for a modified one. rw_mpas_levels of 27 Nov 2026 was built from an edited
//! tree and still named the clean commit it was edited from.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent()?.parent()?;
    let out = Command::new("git").arg("-C").arg(workspace).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[test]
fn the_stamp_names_the_tree_it_was_built_from() {
    // (Not skipped when GPUWM_BRIDGE_SOURCE_REV is set: cargo sets the build script's value in a test's environment
    // too, and a commit named by hand that is not the tree's is the lie this test is for.)
    let Some(head) = git(&["rev-parse", "HEAD"]) else { return }; // not a checkout
    let dirty = git(&["status", "--porcelain", "-uno", "--", "."]).is_none_or(|s| !s.is_empty());
    let stamp = env!("GPUWM_BRIDGE_SOURCE_REV");
    if dirty {
        assert_eq!(stamp, "unknown", "built from a modified tree, yet stamped {stamp}");
    } else {
        assert_eq!(stamp, head, "built from a clean tree at {head}, stamped {stamp}");
    }
}

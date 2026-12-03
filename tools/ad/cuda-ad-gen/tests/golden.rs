// SPDX-License-Identifier: Apache-2.0
// Golden files: the generator's output for small kernels of our own is
// committed beside them, and any change to the output fails here.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("golden")
}

fn run(stem: &str, out: &Path) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_cuda-ad-gen"));
    let spec = golden_dir().join(format!("{}.spec.json", stem));
    if spec.exists() {
        cmd.arg("--spec").arg(spec);
    }
    cmd.arg("--input")
        .arg(golden_dir().join(format!("{}.cu", stem)))
        .arg("--out-dir")
        .arg(out)
        .arg("--source-label")
        .arg(format!("tools/ad/cuda-ad-gen/tests/golden/{}.cu", stem))
        .arg("--source-sha256")
        .arg("0".repeat(64))
        .arg("--notice")
        .arg("Apache-2.0, this repository")
        .output()
        .expect("run cuda-ad-gen")
}

fn check(stem: &str) {
    let out = std::env::temp_dir().join(format!("cuda-ad-gen-golden-{}-{}", stem, std::process::id()));
    let _ = fs::remove_dir_all(&out);
    let o = run(stem, &out);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    for suffix in ["_tl.cu", "_ad.cu", "_ad_meta.json"] {
        let got = fs::read_to_string(out.join(format!("{}{}", stem, suffix))).unwrap();
        let want_path = golden_dir().join("expected").join(format!("{}{}", stem, suffix));
        let want = fs::read_to_string(&want_path)
            .unwrap_or_else(|_| panic!("missing golden file {}", want_path.display()));
        assert_eq!(got, want, "{}{} differs from its golden file", stem, suffix);
    }
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn column_kernel_matches_golden() {
    check("column_relax");
}

#[test]
fn stencil_kernel_matches_golden() {
    check("stencil3");
}

#[test]
fn passive_typedef_pointer_is_named_through_the_detail_namespace() {
    check("passive_typedef");
    let tl = fs::read_to_string(golden_dir().join("expected").join("passive_typedef_tl.cu")).unwrap();
    assert!(tl.contains("const ad_passive_typedef_tl_detail::real* __restrict__ mask"), "{}", tl);
}

#[test]
fn inout_views_are_not_restrict() {
    // The minimal kernel of the sm_89 fault (25 Nov 2026): an in-out word read back after
    // this thread stored to it. With `_ad_vin_a` const and restrict, NVRTC read it through
    // the non-coherent path and an RTX 4090 returned the incoming word (every primal word
    // wrong); tests/test_ad_restrict_gpu.py runs these files on the card.
    check("inout_rw");
    for suffix in ["_tl.cu", "_ad.cu"] {
        let code = fs::read_to_string(golden_dir().join("expected").join(format!("inout_rw{}", suffix))).unwrap();
        for view in ["_ad_vin_a", "_ad_din_a", "_ad_vout_a", "_ad_dout_a", "_ad_gy_a", "_ad_gx_a"] {
            assert!(!code.contains(&format!("__restrict__ {}", view)), "{}", code);
        }
    }
}

#[test]
fn clamp_kernels_call_the_forwards_own_min_and_max() {
    // A clamp of a NaN: the compiled forward gives 0, and the generated kernels must reach
    // the same fminf/fmaxf calls (ad_dual_rev.cuh computes their value with them) rather than
    // a hand-written select; tests/test_ad_clamp_nan_gpu.py runs these files on the card.
    check("clamp_nan");
    for suffix in ["_tl.cu", "_ad.cu"] {
        let code = fs::read_to_string(golden_dir().join("expected").join(format!("clamp_nan{}", suffix))).unwrap();
        assert!(code.contains("y[i] = fmaxf(0.0f, fminf(1.0f, x[i]));"), "{}", code);
        assert!(!code.contains("isnan"), "{}", code);
    }
}

#[test]
fn cast_kernel_is_refused_and_writes_nothing() {
    let out = std::env::temp_dir().join(format!("cuda-ad-gen-refused-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out);
    let o = run("refused_cast", &out);
    assert_eq!(o.status.code(), Some(3));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("refused_cast.cu:10"), "{}", err);
    assert!(!out.join("refused_cast_tl.cu").exists());
}

#[test]
fn absolute_source_label_is_rejected() {
    let o = Command::new(env!("CARGO_BIN_EXE_cuda-ad-gen"))
        .arg("--input")
        .arg(golden_dir().join("stencil3.cu"))
        .arg("--source-label")
        .arg("/abs/stencil3.cu")
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn strip_comments_keeps_only_the_banner_comments() {
    let out = std::env::temp_dir().join(format!("cuda-ad-gen-strip-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out);
    let o = Command::new(env!("CARGO_BIN_EXE_cuda-ad-gen"))
        .arg("--input")
        .arg(golden_dir().join("column_relax.cu"))
        .arg("--out-dir")
        .arg(&out)
        .arg("--strip-comments")
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let tl = fs::read_to_string(out.join("column_relax_tl.cu")).unwrap();
    assert!(!tl.contains("golden files"), "a forward comment was copied");
    assert!(tl.starts_with("// Generated by cuda-ad-gen (TL mode) from column_relax.cu."));
    assert!(tl.contains("column_relax_tl"));
    let _ = fs::remove_dir_all(&out);
}

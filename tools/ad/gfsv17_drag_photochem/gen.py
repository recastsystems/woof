#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the tangent-linear and adjoint kernels of two GFS v17 schemes (suite gfs_v17; experimental).

    python tools/ad/gfsv17_drag_photochem/gen.py --generator PATH [--check]

Reads the engine's own forward kernels exactly as the gfs_v17 group compiles them:

- ``woof/core/kernels/ugwpv1_gsldrag.cu`` with ``-DREAL_T=double -DREAL_IS_DOUBLE=1`` (the strict binary64
  build ``GfsV17Drag(precision="double")`` loads): kernels ``gfs_drag_suite_psl`` (GSL large-scale gravity-wave
  drag, blocking and turbulent form drag) and ``gfs_ugwpv1_ngw`` (UGWP v1 non-stationary drag, solver 2);
- ``woof/core/kernels/gfs_photochem.cu``: ``gfs_photochem_d64`` (NRL 2015 ozone and h2o photochemistry, the
  entry ``gfs_v17_bind.GfsV17Bindings.photochemistry`` launches) and ``gfs_photochem_engine_f64`` (the same
  scheme on the column route's FP32 state, binary64 arithmetic).

For the derivative copies only, the C preprocessor resolves the build's macros (``cpp -P``), so the generator sees
the code NVRTC compiles; then ``tools/ad/cuda-ad-gen`` writes ``<stem>_tl.cu``, ``<stem>_ad.cu`` and
``<stem>_ad_meta.json`` into ``woof/ad/gfsv17_drag_photochem/generated``.  For ``ugwpv1_gsldrag_ad.cu``,
``_opt_drag_ad.optimize_drag_ad`` applies deterministic checkpointed-reverse & tape-hygiene transforms (verified
against exact anchors in the generated code).  The forward kernels are never changed: the forward that runs is
always the engine's.  ``MANIFEST.json`` pins each forward source by sha256;
tests/test_ad_gfsv17_drag_photochem_pins.py fails when a forward source changes under its twin (regenerate and
re-prove).

A developer tool; nothing is generated at run time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KDIR = ROOT / "woof" / "core" / "kernels"
OUT = ROOT / "woof" / "ad" / "gfsv17_drag_photochem" / "generated"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _opt_drag_ad import optimize_drag_ad  # noqa: E402

_DRAG_SPEC = {
    "gfs_drag_suite_psl": {"args": {
        **{n: "in" for n in ("u1", "v1", "t1", "q1", "prsl", "prslk", "phil", "prsi", "br1", "hpbl")},
        **{n: "passive" for n in ("var", "oc1", "oa4", "ol4", "varss", "oc1ss", "oa4ss", "ol4ss", "elvmax",
                                  "slmsk", "dx")},
        "diag3": "out", "diag2": "out", "rdxzb": "out",
        **{n: "out" for n in ("dudt", "dvdt", "dtdt", "dusfc", "dvsfc")},
        "scr": "workspace"}},
    "gfs_ugwpv1_ngw": {"args": {
        **{n: "in" for n in ("um", "vm", "tm", "qm", "prsl", "prslk", "zmet", "prsi", "zmeti", "rain")},
        **{n: "passive" for n in ("xlatd", "sinlat", "zci", "zdci", "zcosang", "zsinang", "kvg", "kion", "kc")},
        "zngw": "out",
        **{n: "out" for n in ("pdudt", "pdvdt", "pdtdt", "dked", "tau_out")},
        "scr": "workspace"}},
}
_PHOTO_SPEC = {
    "gfs_photochem_d64": {"args": {
        **{n: "in" for n in ("p", "dp", "t", "oz_in", "q_in")},
        **{n: "out" for n in ("ten_oz", "ten_q")},
        **{n: "passive" for n in ("lat_deg", "oz_lat", "oz_plog", "oz_data", "h_lat", "h_plog", "h_data",
                                  "d_prd", "d_ozmx", "d_temp", "d_ohoz", "d_qprd", "d_qqv")}}},
}

#: stem -> (forward file, cpp defines, kernels kept, spec, notice)
ENTRIES = {
    "ugwpv1_gsldrag": ("ugwpv1_gsldrag.cu", {"REAL_T": "double", "REAL_IS_DOUBLE": "1"},
                       ("gfs_drag_suite_psl", "gfs_ugwpv1_ngw"), _DRAG_SPEC,
                       "generated from woof's port of ccpp-physics 8b1a00854f drag_suite.F90 / cires_ugwpv1_*.F90 "
                       "(Apache-2.0, NOAA, UCAR/NCAR, CU/CIRES; NOAA-GSL physics is also US government code)"),
    "gfs_photochem": ("gfs_photochem.cu", {}, ("gfs_photochem_d64",), _PHOTO_SPEC,
                      "generated from woof's port of ccpp-physics 8b1a00854f module_ozphys.F90 / module_h2ophys.F90 "
                      "(Apache-2.0, NOAA, UCAR/NCAR, CU/CIRES)"),
}


def engine_spelling(text: str) -> str:
    """Recast WOOF: a label, notice or binding source as the engine spells it (woof -> gpuwm, WOOF_ -> GPUWM_).

    The committed derivatives keep the engine's bytes (WOOF's rename leaves CUDA sources and these records alone),
    so the source label, notice and manifest they carry name the engine's paths, and the pins the engine took on a
    renamed module are read back this way; the rename moves only these names, so read back the text is the engine's
    byte for byte (tools/ad/regional/gen_thompson.py does the same).  Without it regenerating named sources WOOF
    cannot have.
    """
    text = re.sub(r"(?<![\w-])woof\b", "gpuwm", text)
    return re.sub(r"(?<![A-Za-z0-9_])WOOF_", "GPUWM_", text)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detemplate_photochem(text: str) -> str:
    """The photochemistry derivative copy without templates (the generator differentiates plain functions):
    S and R are double (the d64 entry the group launches), gp_vertical's MAXCF is the forcing's ncf (6 for ozone,
    3 for water vapour, the sizes the forward's two instantiations use), the optional diagnostics (null in the
    bound forward) and the column-route entry (gp_engine, FP32 state) are dropped."""
    import re
    nl = chr(10)
    cut = text.find("void gp_engine(")
    if cut >= 0:
        text = text[: text.rfind(nl, 0, text.rfind("template", 0, cut)) + 1]
    text = re.sub(r"template\s*<typename R>\s*__device__ __forceinline__ R gp_log\(R x\);\s*", "", text)
    text = re.sub(r"template\s*<>\s*__device__ __forceinline__ (double|float) gp_log<\1>\(\1 x\) \{[^}]*\}\s*", "", text)
    text = re.sub(r"template\s*<typename S, typename R>\s*", "", text)
    text = re.sub(r"template\s*<typename R, int MAXCF>\s*", "", text)
    text = re.sub(r"template\s*<typename R>\s*", "", text)
    text = text.replace("c < MAXCF", "c < ncf")
    text = re.sub(r"(gp_\w+)<[^<>()]*>\(", r"\1(", text)
    text = re.sub(r"^\s*if \(d_\w+\)\s*d_\w+\[ik\]\s*=.*;\s*$", "", text, flags=re.M)
    text = re.sub(r"\bS\b", "double", text)
    text = re.sub(r"\bR\b", "double", text)
    return "__device__ __forceinline__ double gp_log(double x) { return log(x); }" + nl + text


def preprocess(src: Path, defines: dict, keep: tuple[str, ...]) -> str:
    cmd = ["cpp", "-P", "-x", "c++"] + [f"-D{k}={v}" for k, v in defines.items()] + [str(src)]
    text = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    out = []
    for line in text.splitlines():
        s = line.lstrip()
        if s.startswith('extern "C" __global__') and not any(f" {k}(" in s for k in keep):
            continue
        out.append(line)
    text = "\n".join(out) + "\n"
    if src.name == "gfs_photochem.cu":
        text = detemplate_photochem(text)
    else:
        import re
        text = re.sub(r"\breal_t\b", "real", text)
    return text


#: The large-scale drag taper of the tangent kernel, as cuda-ad-gen writes it (binary64 ``sin``).
_TAPER_TL = ("            ls_taper = ((ad_t)(0.5)) * (sin(pi * (dxc - ((ad_t)(0.5)) * (dxmax_ls + dxmin_ls)) / "
             "(dxmax_ls - dxmin_ls)) + ((ad_t)(1.)));\n")
#: Under ``-DAD_PURE_FP32`` (the opt-in binary32 build, woof.ad.gfsv17_drag_photochem.drag_fast) the taper's sine
#: is the single-precision intrinsic on the primal value. Its argument depends only on ``dx`` (passive in
#: _DRAG_SPEC) and constants, so its tangent is zero in both builds and no derivative changes.
_TAPER_TL_FP32 = ("            #ifdef AD_PURE_FP32\n"
                  "            ls_taper = ((ad_t)(0.5f)) * (ad_t(::__sinf((pi * (dxc - ((ad_t)(0.5f)) * (dxmax_ls + "
                  "dxmin_ls)) / (dxmax_ls - dxmin_ls)).v)) + ((ad_t)(1.f)));\n#else\n" + _TAPER_TL + "#endif\n")


def fp32_taper(text: str) -> str:
    """The tangent kernel with the binary32 build's taper beside the binary64 one. THE BREAKAGE THIS PREVENTS: the
    committed tangent carried this block and the generator did not write it, so ``--check`` failed on a shipped file
    the generator could not reproduce. A generator output without the line exactly once stops here, by name."""
    if text.count(_TAPER_TL) != 1:
        raise SystemExit("gen.py: the drag tangent's ls_taper line is not found exactly once")
    return text.replace(_TAPER_TL, _TAPER_TL_FP32, 1)


def generate(generator: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"what": ("Tangent-linear and adjoint kernels of the GFS v17 drag (ugwpv1_gsldrag) and photochemistry "
                         "(GFS_photochemistry), generated by tools/ad/gfsv17_drag_photochem/gen.py with tools/ad/cuda-ad-gen from the "
                         "engine's forward kernels; tests/test_ad_gfsv17_drag_photochem_pins.py fails when a forward source changes."),
                "entries": []}
    with tempfile.TemporaryDirectory() as tmp:
        for stem, (fname, defines, keep, spec, notice) in ENTRIES.items():
            src = KDIR / fname
            pp = Path(tmp) / f"{stem}_pp.cu"
            pp.write_text(preprocess(src, defines, keep), encoding="utf-8")
            sp = Path(tmp) / f"{stem}_spec.json"
            sp.write_text(json.dumps({"kernels": spec}), encoding="utf-8")
            cmd = [str(generator), "--input", str(pp), "--all", "--spec", str(sp), "--out-dir", str(out),
                   "--scalar-type", "auto", "--stem", stem,
                   "--source-label", engine_spelling(f"woof/core/kernels/{fname}"),
                   "--source-sha256", sha256(src), "--notice", engine_spelling(notice), "--strip-comments"]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            if stem == "ugwpv1_gsldrag":
                ad_path = out / f"{stem}_ad.cu"
                _tl_p = out / f"{stem}_tl.cu"
                if _tl_p.exists():
                    _tl_p.write_text(fp32_taper(_tl_p.read_text(encoding="utf-8").replace(
                        "typedef double real;", "typedef ad_scalar_t real;", 1)), encoding="utf-8")
                ad_path.write_text(optimize_drag_ad(ad_path.read_text(encoding="utf-8")), encoding="utf-8")
            manifest["entries"].append({"stem": stem, "forward": engine_spelling(f"woof/core/kernels/{fname}"),
                                        "forward_sha256": sha256(src), "defines": defines, "kernels": list(keep)})
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--generator", required=True, type=Path, help="a built tools/ad/cuda-ad-gen")
    ap.add_argument("--check", action="store_true", help="regenerate into a temporary folder; fail on any byte that differs")
    a = ap.parse_args(argv)
    if not a.check:
        generate(a.generator, OUT)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        generate(a.generator, Path(tmp))
        bad = [p.name for p in sorted(Path(tmp).iterdir())
               if not (OUT / p.name).is_file() or (OUT / p.name).read_bytes() != p.read_bytes()]
    if bad:
        print("gfsv17 derivative kernels differ from a fresh generation:", ", ".join(bad))
        return 1
    print("gfsv17 derivative kernels match a fresh generation")
    return 0


if __name__ == "__main__":
    sys.exit(main())

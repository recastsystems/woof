"""Regenerate the kernel licence scope lists from the shipped source tree.

Arm table carriers are discovered from coefficient symbols. FDLIBM carriers
are audited below because routine names alone do not establish provenance;
the licence gate independently detects unclassified routine definitions.
Run ``python -m tools.update_kernel_license_scopes`` after moving kernels.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import textwrap

ROOT = Path(__file__).resolve().parents[1]
ARM_TABLE = re.compile(
    r"exp2f_tab|logf_tab|logf_invc|powf_log2_tab|powf_invc|gt_sincos_table", re.I)

FDLIBM_FILES: tuple[str, ...] = (
    # GFS v17 Noah-MP (ccpp-physics noahmpdrv): nmp_log10 transcribes FDLIBM e_log10.c in the strict
    # build; its nmp_atan and nmp_tanh call CUDA atan and tanh.
    "noahmp_gfs/noahmp_gfs_gen.cuh",
    # P3 strict MP52/53 replay: the FDLIBM expm1f its header already credits
    # (licenses/LICENSE-FDLIBM-SunPro.txt).
    "p3_gnu239.cuh",
    # km_opt=5 reuses the ruc.cu expm1f and tanhf reductions.
    "km5_math.cuh",
    # Native mp=55 strict log10f, expm1f and tanhf reductions.
    "flt32_log10_tanh.cuh",
    "mynn_pbl.cu", "noahmp_bareflux.cu",
    "noahmp_energy.cu", "noahmp_fluxprep.cu", "noahmp_glacier.cu",
    "noahmp_leaves.cu", "noahmp_vegeflux.cu", "ruc.cu",
    # gfk_log10, the Milbrandt-Yau units' log10 (the same reduction as
    # mynn_pbl.cu's), development branch.
    "log10_flt32.cuh",
    # Shipped in 2.8.8/2.8.9 outside the notice while the gate below was
    # deleted (7f00a76db); joined the list for 2.9.0.
    # mp28: binary32 log10f (e_log10f.c); binary64 log10 (e_log10.c),
    # log1p (s_log1p.c), atan (s_atan.c) and atan2 (e_atan2.c).
    "thompson_aerosol_libm.cuh",
    # MYNN surface layer: mynn_pbl.cu's atanf (s_atanf.c, glibc's 2**25
    # threshold), character for character.
    "mynn_libm.cuh",
    # MM5 surface layers, options 1 and 91: the same atanf and table words
    # (sf_atan / SFC_ATANF_TAB, sfc_classic_atanf).
    "sfclay.cu", "sfclay_classic.cuh",
    # YSU get_pblh: mynn_pbl.cu's expm1f and tanhf (ysu_expm1f, ysu_tanhf).
    "ysu_480_topo.cuh",
    # Found by the 2.9.0 verifier after the five above, same defect class.
    # Dudhia shortwave's dsw_log10f is e_log10f.c's reduction (FDLIBM's
    # log10(2) split 0x3e9a2080/0x355427db and ivln10 0x3ede5bd9), the same
    # code as gfk_log10 in log10_flt32.cuh; it had been excused below as
    # WOOF's own.  New on the 2.9.0 line.
    "dudhia_sw.cu",
    # TEMPO's device log10 (tempo_device_log10) is FDLIBM's binary64
    # e_log10.c line for line; shipped in 2.8.9 unlisted, below the top level.
    "tempo/tempo_common.cuh",
    # The TEMPO v3.2.5 generation (tempo_version = "v3.2.5") carries the same
    # tempo_device_log10 (e_log10.c), copied from tempo/tempo_common.cuh.
    "tempo325/tempo_common.cuh",
    # The Rust libm transcription's log1p (log1p.rs, from s_log1p.c) and
    # glibc's s_log1pf.c (plm_log1p, plm_log1pf); the root NOTICE gives the
    # file its own paragraph and its header carries the Sun notices.
    "portable_libm64.cuh",
    # The 2.9.1 intake of the WRF exact chain: FDLIBM's atanf (the
    # sfclay table words) in atan_scalar_flt32.cuh, mynn_surface_libm.cuh
    # and terrain_drag.cu; s_expm1f.c in gf_wrf_normalization.cuh; expm1f
    # and tanhf in shinhong.cu; e_log10f.c's reduction in nssl2_diagnostics.cu and
    # thompson_fork.cu; e_log10.c in thompson_classic.cu.
    "atan_scalar_flt32.cuh", "gf_wrf_normalization.cuh",
    "mynn_surface_libm.cuh", "nssl2_diagnostics.cu", "shinhong.cu",
    "terrain_drag.cu", "thompson_classic.cu", "thompson_fork.cu",
    # PX selector 7 reuses the same s_atanf.c reduction and coefficient words.
    "scalar_atan.cuh",
    # Shape-aware NSSL retains e_log10f.c reduction/coefficient words.
    "nssl2_shape_diagnostics.cu",
)


def arm_files(root: Path) -> list[str]:
    kernels = root / "woof/core/kernels"
    return sorted(p.relative_to(kernels).as_posix()
                  for pattern in ("*.cu", "*.cuh") for p in kernels.rglob(pattern)
                  if ARM_TABLE.search(p.read_text(encoding="utf-8")))


def _between(text: str, start: str, end: str, replacement: str) -> str:
    first = text.index(start)
    last = text.index(end, first)
    return text[:first] + textwrap.fill(replacement, width=78) + "\n\n" + text[last:]


def generated_notices(root: Path) -> dict[Path, str]:
    arm = arm_files(root)
    kernels = root / "woof/core/kernels"
    missing = [name for name in FDLIBM_FILES if not (kernels / name).is_file()]
    if missing:
        raise ValueError(f"FDLIBM audited carriers are missing: {missing}")
    fdlibm = sorted(FDLIBM_FILES)
    kernel_path = kernels / "LICENSE-third-party.txt"
    notice_path = root / "NOTICE"
    kernel = kernel_path.read_text(encoding="utf-8")
    notice = notice_path.read_text(encoding="utf-8")
    kernel = _between(kernel, "Scope in this directory:", "wrf_vi_pressure_log helper",
        "Scope in this directory: generated by tools/update_kernel_license_scopes.py. "
        f"Arm table carriers ({len(arm)} files): {', '.join(arm)}. "
        f"FDLIBM audited carriers ({len(fdlibm)} files): {', '.join(fdlibm)}.")
    kernel = kernel.replace("\n\nwrf_vi_pressure_log helper", "\n\nThe wrf_vi_pressure_log helper")
    # Remove the former duplicate FDLIBM enumeration while retaining provenance.
    if "The expm1f / tanhf / atanf /" in kernel:
        first = kernel.index("The expm1f / tanhf / atanf /")
        last = kernel.index("The binary64 log10", first)
        kernel = kernel[:first] + kernel[last:]
    notice = _between(notice, "transcriptions appear", "vert_interp.cu's wrf_vi_pressure_log",
        "transcriptions appear under woof/core/kernels/ in "
        f"{len(arm)} files: {', '.join(arm)}. "
        "The scope is generated by tools/update_kernel_license_scopes.py from the "
        "coefficient tables. The Python log/exp/pow copy in "
        "woof/core/noahmp_libm.py is separate.")
    notice = notice.replace("This adds one trig header to the seventeen log/exp/pow kernel files above;\n"
                            "the Python log/exp/pow copy remains separate.",
                            "The generated scope above includes this trig header.")
    notice = _between(notice, "Sun's code. They appear", "woof/core/ruc.py. thompson_aerosol_libm.cuh",
        "Sun's code. They appear under woof/core/kernels/ in "
        f"{len(fdlibm)} audited files: {', '.join(fdlibm)}. "
        "The scope is generated by tools/update_kernel_license_scopes.py. "
        "The Python copies are woof/core/noahmp_libm.py, woof/core/mynn_pbl.py and")
    notice = notice.replace("woof/core/mynn_pbl.py and\n\nwoof/core/ruc.py.",
                            "woof/core/mynn_pbl.py and\nwoof/core/ruc.py.")
    notice = _between(notice, "below is unchanged and still required by", "(log10_flt32.cuh joined",
        "below is unchanged and still required by the carriers listed above.")
    return {notice_path: notice, kernel_path: kernel}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    stale = []
    for path, text in generated_notices(ROOT).items():
        if path.read_text(encoding="utf-8") != text:
            stale.append(path.relative_to(ROOT).as_posix())
            if not args.check:
                path.write_text(text, encoding="utf-8", newline="\n")
    print(("DRIFT: " if args.check else "Updated: ") + ", ".join(stale))
    return int(args.check and bool(stale))


if __name__ == "__main__":
    raise SystemExit(main())

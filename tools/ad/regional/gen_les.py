#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the tangent-linear and adjoint kernels of the regional large-eddy family (smag2d, Kessler, advance_uv).

    python tools/ad/regional/gen_les.py [--generator PATH]           write them into the package
    python tools/ad/regional/gen_les.py --check [--generator PATH]   regenerate into a temporary
                                                                     folder and fail on any byte
                                                                     that differs

Writes woof/ad/regional/families/les/generated/: smag2d_{tl,ad}.cu,
smag2d_ad_meta.json, kessler_{tl,ad}.cu, kessler_ad_meta.json,
acoustic_{tl,ad}.cu, acoustic_ad_meta.json (advance_uv only).  The input of
each module is the exact text the engine compiles
(woof.core.kernels.module_source), as tools/ad/regen.py takes it; each
generated header names that module, the text's sha256 and its notice.  Only
the temporary copy handed to cuda-ad-gen is prepared (the engine's kernels are
never changed): the arms of #ifdef GPUWM_USE_THETA_M / GPUWM_WRF_EXACT, which
the default build does not take, are dropped (their #else arms kept), and
smag2d's WRF_SMAG_GRID_ARGS / WRF_SMAG_MAKE_GRID macros are written out, since
the generator does not expand macros.  cuda-ad-gen (tools/ad/cuda-ad-gen) is
built with cargo unless --generator names a built binary.

The committed files are this tree's tools/ad/cuda-ad-gen output, compiled
against woof/ad/headers/ad_dual_rev.cuh like every generated family;
tools/ad/regional/regen.py calls this script with the generator it builds.  A
developer and CI tool, never run on a user's machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
CRATE = ROOT / "tools" / "ad" / "cuda-ad-gen"
OUT_DIR = ROOT / "woof" / "ad" / "regional" / "families" / "les" / "generated"

_WRF = ("generated from gpuwm's transcription of WRF v4.6.1 {} (public domain; "
        "licenses/LICENSE-WRF-public-domain.txt) and carries that notice")

#: one generator call per entry: the module's text, the kernels taken from it, an argument spec
ENTRIES = (
    {
        "stem": "smag2d",
        "module": "smag2d",
        "kernels": [
            "smag2d_km", "smag_hd_s", "smag_hd_u", "smag_hd_v", "smag_hd_w",
            "wrf_smag_deform", "wrf_smag2d_km", "wrf_smag_km_bc", "wrf_calc_n2", "wrf_smag3d_km",
            "wrf_tke_km", "wrf_tke_rhs", "wrf_smag_hd_u", "wrf_smag_hd_v", "wrf_smag_hd_w",
            "wrf_smag_flux_s", "wrf_smag_hd_s", "wrf_smag_vd_u", "wrf_smag_vd_v", "wrf_smag_vd_w",
            "wrf_smag_vd_s", "wrf_smag_surface_u_cd0", "wrf_smag_surface_v_cd0",
            "wrf_smag_surface_heat_const", "wrf_smag_surface_scalars",
        ],
        "notice": _WRF.format("module_diffusion_em.F / module_big_step_utilities_em.F"),
        # wrf_smag_km_bc copies interior eddy viscosities into the halo of the same arrays
        "spec": {"kernels": {"wrf_smag_km_bc": {"xkmh": "inout", "xkhh": "inout"}}},
    },
    {
        "stem": "kessler",
        "module": "kessler",
        "kernels": ["kessler_column"],
        "notice": _WRF.format("module_mp_kessler.F"),
    },
    {
        "stem": "acoustic",
        "module": "acoustic",
        "kernels": ["advance_uv"],
        "notice": _WRF.format("module_small_step_em.F"),
    },
)

#: macros the default build leaves undefined; their #if arms are dropped from the generator's copy
INACTIVE_MACROS = ("GPUWM_USE_THETA_M", "GPUWM_WRF_EXACT")

#: smag2d.cu's grid macros, written out (the generator reads no #define)
SMAG_GRID_ARGS = (
    "const real* u, const real* v, const real* w, "
    "const real* php, const real* phb, const real* alt, const real* qv, "
    "const real* msft, const real* msfu, const real* msfv, "
    "const real* fnm, const real* fnp, const real* dn, const real* dnw, "
    "real rdx, real rdy, real dx, real dy, real cf1, real cf2, real cf3, "
    "int moist"
)
SMAG_MAKE_GRID = (
    "WrfSmagGrid q = wrf_grid(u, v, w, php, phb, alt, qv, msft, msfu, msfv, "
    "fnm, fnp, dn, dnw, rdx, rdy, dx, dy, cf1, cf2, cf3, nz, ny, nx, phb3d, "
    "boundary_x, boundary_y, moist)"
)


def forward_text(module: str) -> str:
    sys.path.insert(0, str(ROOT))
    from woof.core.kernels import module_source
    return module_source(module)


def strip_inactive_ifdef(text: str, macros=INACTIVE_MACROS) -> str:
    """Drop the arm of `#ifdef M` / `#if M` / `#if defined(M)` for each undefined M, keep its #else arm;
    every other directive is left as it is."""
    out: list[str] = []
    stack: list[list[bool]] = []  # [emit, tracked]
    for ln in text.splitlines(keepends=True):
        s = ln.strip()
        if s.startswith("#if"):
            tracked = any(s in (f"#ifdef {m}", f"#if {m}", f"#if defined({m})") for m in macros)
            emit = all(st[0] for st in stack)
            stack.append([False, True] if tracked else [emit, False])
            if not tracked and emit:
                out.append(ln)
            continue
        if s.startswith("#else") and stack:
            parent = all(st[0] for st in stack[:-1])
            if stack[-1][1]:
                stack[-1][0] = parent
            elif parent:
                out.append(ln)
            continue
        if s.startswith("#endif") and stack:
            top = stack.pop()
            if not top[1] and all(st[0] for st in stack):
                out.append(ln)
            continue
        if all(st[0] for st in stack):
            out.append(ln)
    return "".join(out)


def prepare(module: str, text: str) -> str:
    """The temporary copy handed to cuda-ad-gen."""
    text = strip_inactive_ifdef(text)
    if module == "smag2d":
        for name, body in (("WRF_SMAG_GRID_ARGS", SMAG_GRID_ARGS), ("WRF_SMAG_MAKE_GRID", SMAG_MAKE_GRID)):
            text, n = re.subn(rf"#define\s+{name}(?:\\\n|[^\n])*\n", "", text)
            if n != 1:
                raise RuntimeError(f"gen_les: smag2d defines {name} {n} times; its expansion needs review")
            text = text.replace(f"#undef {name}", "").replace(name, body)
    return text


def build_generator(target_dir: Path) -> Path:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise SystemExit("gen_les: cargo is not on PATH; pass --generator PATH to a built cuda-ad-gen")
    subprocess.run([cargo, "build", "--release", "--locked", "--offline", "--quiet",
                    "--manifest-path", str(CRATE / "Cargo.toml")],
                   check=True, env={**os.environ, "CARGO_TARGET_DIR": str(target_dir)})
    exe = target_dir / "release" / ("cuda-ad-gen.exe" if os.name == "nt" else "cuda-ad-gen")
    if not exe.exists():
        raise SystemExit(f"gen_les: cargo built no {exe}")
    return exe


def generate(generator: Path, out_dir: Path, entries=ENTRIES) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    with tempfile.TemporaryDirectory(prefix="gpuwm-ad-les-") as tmp:
        for e in entries:
            text = forward_text(e["module"])
            src = Path(tmp) / f"{e['stem']}.cu"
            src.write_bytes(prepare(e["module"], text).encode("utf-8"))
            cmd = [str(generator), "--input", str(src), "--out-dir", str(out_dir), "--stem", e["stem"],
                   "--source-label", f"gpuwm/core/kernels/{e['module']}.cu",
                   "--source-sha256", hashlib.sha256(text.encode("utf-8")).hexdigest(),
                   "--notice", e["notice"]]
            if e.get("spec"):
                spec = Path(tmp) / f"{e['stem']}_spec.json"
                spec.write_text(json.dumps(e["spec"]), encoding="utf-8")
                cmd += ["--spec", str(spec)]
            for k in e["kernels"]:
                cmd += ["--kernel", k]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise SystemExit(f"gen_les: cuda-ad-gen refused {e['stem']} (exit {res.returncode}):\n"
                                 f"{res.stderr.strip()}")
            written += [f"{e['stem']}_tl.cu", f"{e['stem']}_ad.cu", f"{e['stem']}_ad_meta.json"]
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="fail if regenerating changes any committed byte")
    ap.add_argument("--generator", type=Path, help="a built cuda-ad-gen (default: build it with cargo)")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default: the family's generated/)")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="gpuwm-ad-les-gen-") as tmp:
        generator = args.generator or build_generator(Path(tmp) / "target")
        if not args.check:
            names = generate(generator, args.out)
            print(f"gen_les: wrote {len(names)} files to {args.out}")
            return 0
        made = Path(tmp) / "out"
        names = generate(generator, made)
        bad = [n for n in names
               if not (args.out / n).exists() or (args.out / n).read_bytes() != (made / n).read_bytes()]
        stale = (sorted(p.name for p in args.out.glob("*") if p.is_file() and p.name not in names)
                 if args.out.exists() else [])
        for n in bad:
            print(f"gen_les --check: {n} differs from what the generator writes now")
        for n in stale:
            print(f"gen_les --check: {n} is in {args.out.name}/ but no entry writes it")
        if bad or stale:
            print("gen_les --check: run python tools/ad/regional/gen_les.py and commit the result")
            return 1
        print(f"gen_les --check: {len(names)} generated files match the committed bytes")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env bash
# Every native program of the Windows wheel, cross-built on Linux from the revisions and recipes the Linux wheel uses.
#
#   tools/build_windows_programs.sh ENGINES OUT_DIR [PART...]
#
# ENGINES holds a woof source tree for each revision src/hexcore/data/engine-bridges.json names, in a folder called by
# its 40-hex commit (`git archive REV | tar x -C ENGINES/REV`).  OUT_DIR/programs receives the .exe and .dll files, which
# tools/build_windows_wheel.py puts into the wheel.  PARTs: netcdf crates maths bridges static converter renderer store
# surface energy scorer series (default all).  The scorer also needs HEX_SCORER_REV, the engine revision the Linux
# wheel's scorer is built from, in ENGINES.
#
# It needs rustc with the x86_64-pc-windows-gnu target, `pip install ziglang cargo-zigbuild cmake ninja`, and nothing
# from Windows: zig brings the C compiler, the headers and the import libraries.  Not built, because the forecast on
# Windows is one card in one process: hex_gpmetis (it needs GKlib's LGPL regex there), ad-binder and libhexad_phys.
set -euo pipefail
engines=$(cd "${1:?ENGINES}" && pwd); out=$(mkdir -p "${2:?OUT_DIR}/programs" && cd "$2" && pwd); shift 2
tree=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
parts=" ${*:-netcdf crates maths bridges static converter renderer store surface energy scorer series} "
export HEX_REAL_CARGO=${HEX_REAL_CARGO:-$(command -v cargo)} HEX_WINDOWS_PROGRAMS="$out/programs"
export HEX_WINDOWS_NETCDF="$out/netcdf4-windows" CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-16}
export PATH="$tree/tools/windows_cargo:$PATH" ZIG_GLOBAL_CACHE_DIR=${ZIG_GLOBAL_CACHE_DIR:-$out/zig-cache}
want() { case "$parts" in *" $1 "*) ;; *) return 1 ;; esac; echo "== $1"; }
revision() { python3 - "$tree/src/hexcore/data/engine-bridges.json" "$1" <<'PY'
import json, sys
pins, name = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2]
kept = pins["source_prebuilts"]
row = pins["bridges"].get(name) or kept["files"].get(name) or {}
print(row.get("gpuwm_source_rev") or (kept if name in kept["files"] else pins)["gpuwm_source_rev"])
PY
}
# A pinned revision as the Windows build reads it: a hard-linked copy with tools/windows_source_fixes.py applied.
engine() { engine_at "$(revision "$1")" "$1"; }
engine_at() {   # REV [NAME]
  local rev=$1 fixed="$out/engines-windows/$1"
  [ -d "$engines/$rev/tools/rustwx" ] || { echo "$engines has no $rev (for ${2:-$rev})" >&2; return 1; }
  if [ ! -d "$fixed" ]; then         # a part folder of this process's own: two builds may start together
    mkdir -p "$out/engines-windows"; cp -al "$engines/$rev" "$fixed.part$$"
    python3 "$tree/tools/windows_source_fixes.py" "$fixed.part$$"
    mv -T "$fixed.part$$" "$fixed" 2>/dev/null || rm -rf "$fixed.part$$"
  fi
  echo "$fixed"
}
windows_only() { HEX_WINDOWS_ONLY=1 "$@"; }
# The Windows linker keeps every function of the crates a program names (the scorer: 75 MB, 13 on Linux), and with them the
# wheel passes PyPI's 100 MiB for one file; optimised as one unit, a program holds what it calls (9 MB).
whole() { CARGO_PROFILE_RELEASE_LTO=fat CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 "$@"; }

if want netcdf; then bash "$tree/tools/build_netcdf4_windows.sh" "$HEX_WINDOWS_NETCDF"; fi
if want crates; then
  for crate in host-prep physics-tables physics-pool chem-sources ugwp-oro wave-products netcdf-copy; do
    windows_only cargo build --release --locked --manifest-path "$tree/rust/$crate/Cargo.toml" --target-dir "$out/target/$crate"
  done
fi
if want maths; then       # the strict start geometry's float functions: geometry_math_build.py's sources and flags
  maths="$tree/src/hexcore/data/mpasphys-maths" zig=${ZIG:-"python3 -m ziglang"} flags="-target x86_64-windows-gnu -O2 -ffp-contract=off -fno-fast-math"
  $zig cc $flags -c "$maths/core-math/atan2f.c" -o "$out/atan2f.o"
  $zig c++ -std=c++17 $flags -shared -I "$maths" "$maths/geometry_host_math.cpp" "$out/atan2f.o" -o "$out/programs/hex_geometry_math.dll"
  rm -f "$out/programs"/*.lib "$out/programs"/*.pdb
fi
if want bridges; then
  for name in rw_mpas_geometry rw_mpas_stream rw_mpas_lbc rw_mpas_mesh rw_mpas_rrfs_connectivity rw_mpas_rrfs_damping \
              rw_mpas_rrfs_deformation; do
    source=$(engine "$name")
    (cd "$source/tools/rustwx" && CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_TARGET_DIR="$out/target/$(basename "$source")" \
      GPUWM_BRIDGE_SOURCE_REV=$(basename "$source") \
      windows_only cargo build --release --locked --offline -p rw-mpas --features system-netcdf --bin "$name")
  done
  source=$(engine rw_igra2)
  (cd "$source/tools/rustwx" && CARGO_TARGET_DIR="$out/target/$(basename "$source")" \
    windows_only cargo build --release --locked --offline -p rw-obs --bin rw_igra2)
fi
if want static; then windows_only bash "$tree/tools/build_static_bridge.sh" "$(engine rw_mpas_static)" "$out/static"; fi
if want converter; then windows_only bash "$tree/tools/build_chemistry_converter.sh" "$(engine rw_mpas_convert)" "$out/converter"; fi
# The renderer's recipe reads its colour tables and its abi out of the program it built, so this one builds for this host too.
if want renderer; then whole bash "$tree/tools/build_s2s_diagnostics.sh" "$(engine rw_wrfbatch)" "$out/renderer"; fi
if want store; then windows_only bash "$tree/tools/build_store_writer.sh" "$(engine rw_mpas_store)" "$out/store"; fi
if want surface; then windows_only bash "$tree/tools/build_surface_reader.sh" "$out/surface" --features static-netcdf; fi
if want energy; then bash "$tree/tools/build_s2s_energy.sh" "$(engine rw_wrfbatch)" "$out/energy"; fi
if want scorer; then
  # The engine the Linux wheel's scorer is built from (setup.py: GPUWM_HEX_ENGINE_SOURCE), which
  # rust/obs-scorecard/Cargo.lock is resolved against; another revision's crates do not match the lock.
  whole windows_only python3 "$tree/tools/build_obs_scorecard.py" --out "$out/scorer" \
    --engine "$(engine_at "${HEX_SCORER_REV:?HEX_SCORER_REV: the woof revision rust/obs-scorecard/Cargo.lock resolves against}")"
fi
if want series; then whole windows_only bash "$tree/tools/build_sfc_series.sh" "$(engine rw_sfc_series)" "$out/series"; fi
(cd "$out/programs" && ls -l && [ ! -e FAILED ])

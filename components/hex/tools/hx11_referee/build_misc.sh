#!/bin/bash
# HX11 referees, "misc" family: KIM GWDO, IAU (pristine v8.4.2), LES dissipation, regional boundary oracles.
#
# usage: build_misc.sh OUT
#   env MPAS_REF   pinned MPAS-A v8.4.2 tree (f34984b2) with its externals; physics_noahmp is never opened
#       HEX_TREE   the hex tree/ folder whose tests/ hold the harness (the tree under test)
#       PYTHON     a python with numpy and the woof hex wheel under test (writes the LES reference npz)
#       JOBS       make jobs (default 2)
# Writes OUT/<part>/..., OUT/env.sh (export lines, paths relative to the env.sh folder), OUT/env-strict.sh
# (the KIM bitwise test asks for strict numerics) and OUT/receipt.json. A referee is built only to compare
# against; nothing here is copied into the package.
#
# Not built, by name: WOOF_HEX_IAU_NATIVE_CORRECT needs MPAS's mpas_atm_iau.F patched for config_physics_mode, a
# patched tree no pinned source provides; MPAS_REGIONAL_REAL_ORACLE/_MANIFEST and MPAS_REGIONAL_TAP_ORACLE replay
# published real initial/LBC columns and f1 native pool captures; WOOF_HEX_IAU_REAL_COLUMNS needs captured native
# real columns. Their tests keep skipping by name.
set -euo pipefail
OUT=$(realpath -m "${1:?usage: build_misc.sh OUT}")
: "${MPAS_REF:?}" "${HEX_TREE:?}"
PYTHON=${PYTHON:-python3}
JOBS=${JOBS:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(realpath "$HEX_TREE")
T=$TREE/tests
M=$(realpath "$MPAS_REF")
mkdir -p "$OUT"
cd "$OUT"
[ -d "$M/src/core_atmosphere/physics/physics_mmm" ] || { echo "MPAS_REF lacks its externals (physics_mmm)" >&2; exit 2; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
SRC=$OUT/sources.sha256; : > "$SRC"
src() { echo "$(sha "$1")  ${1#$M/}" >> "$SRC"; }   # upstream file consumed, path relative to MPAS_REF
gfortran --version | head -1 > toolchain.txt
rustc --version >> toolchain.txt 2>/dev/null || true
echo "MPAS_REF commit $(git -C "$M" rev-parse HEAD 2>/dev/null || echo unknown)" >> toolchain.txt

# ---- KIM GWDO (tests/kim_gwdo_2026/BUILD.md)
MMM_KIM=63c806deef6a5fe75f808866fcdc6a22596076ce          # NCAR/MMM-physics tag 20260319-WRFv4.8.0, BSD-3
rm -rf kim && mkdir kim && cd kim
curl -fsSL -o bl_gwdo.F90 "https://raw.githubusercontent.com/NCAR/MMM-physics/$MMM_KIM/bl_gwdo.F90"
echo "$(sha bl_gwdo.F90)  NCAR/MMM-physics@$MMM_KIM:bl_gwdo.F90" >> "$SRC"
cp "$M/src/core_atmosphere/physics/physics_wrf/module_bl_gwdo.F" .; src "$M/src/core_atmosphere/physics/physics_wrf/module_bl_gwdo.F"
check() { local got; got=$(sha "$1"); case $got in $2*$3) ;; *) echo "$1 sha256 $got is not the BUILD.md pin $2...$3" >&2; exit 3;; esac; }
check bl_gwdo.F90 d6211b83 12f0
check module_bl_gwdo.F 9784f201 52e6
patch -s module_bl_gwdo.F < "$T/kim_gwdo_2026/module_bl_gwdo.pr1409.diff"
check module_bl_gwdo.F 3b11d30d 777b
cp "$T/ysu_gwdo_v842/kinds.F90" "$T/kim_gwdo_2026/oracle.F90" .
F="-O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-line-length-none -fPIC"
gfortran $F -c kinds.F90 && gfortran $F -c bl_gwdo.F90 && gfortran $F -ffree-form -c module_bl_gwdo.F
gfortran $F -c oracle.F90 && gfortran -shared -o libkim_oracle.so kinds.o bl_gwdo.o module_bl_gwdo.o oracle.o
rm -f ./*.o ./*.mod; cd "$OUT"

# ---- IAU, pristine v8.4.2 (ABI v2; tests/native_iau_v842/Makefile) and the oracle reader
rm -rf iau && mkdir iau && cd iau
cp "$T/native_iau_v842/"{framework.f90,wrapper.f90,Makefile,oracle_reader.mk,oracle_reader.rs} .
for f in src/core_atmosphere/dynamics/mpas_atm_iau.F src/framework/mpas_constants.F; do cp "$M/$f" .; src "$M/$f"; done
make -j"$JOBS" > build.log 2>&1
make -f oracle_reader.mk libiau_oracle_reader.so >> build.log 2>&1 || echo "oracle reader not built (rustc)" >> build.log
rm -f ./*.o ./*.mod; cd "$OUT"

# ---- LES dissipation (tests/native_les_v842) and its native reference records
rm -rf les && mkdir les && cd les
cp "$T/native_les_v842/"{Makefile,stubs.f90,wrappers.f90} .
for f in src/core_atmosphere/dynamics/mpas_atm_dissipation_models.F src/framework/mpas_constants.F; do
  cp "$M/$f" .; src "$M/$f"
  cmp -s "$(basename "$f")" "$T/native_les_v842/$(basename "$f")" || echo "note: the tree's copy of $(basename "$f") differs from MPAS_REF" >> build.log
done
make -j"$JOBS" libles.so >> build.log 2>&1
(cd "$T" && PYTHONPATH="$T:${PYTHONPATH:-}" "$PYTHON" replay_les_v842.py native "$OUT/les/libles.so" "$OUT/les/les-native.npz") >> build.log 2>&1
(cd "$T" && PYTHONPATH="$T:${PYTHONPATH:-}" "$PYTHON" replay_les_boundary_v842.py native "$OUT/les/libles.so" "$OUT/les/les-boundary.npz") >> build.log 2>&1
cd "$OUT"

# ---- regional boundary oracles: seven direct routines + LBC slices, and the whole boundary module
rm -rf regional regional-module
HEX_TREE_TESTS=$T PYTHONPATH="$T:${PYTHONPATH:-}" "$PYTHON" "$HERE/misc/regional_native_v842_build.py" "$M" "$OUT/regional"
(cd regional && make -j"$JOBS" > build.log 2>&1 && ./oracle . >> run.log 2>&1)
HEX_TREE_TESTS=$T PYTHONPATH="$T:${PYTHONPATH:-}" "$PYTHON" "$HERE/misc/regional_native_v842_module_build.py" "$M" "$OUT/regional-module"
(cd regional-module && make -j"$JOBS" > build.log 2>&1 && ./oracle >> run.log 2>&1)
for f in src/core_atmosphere/dynamics/mpas_atm_boundaries.F src/core_atmosphere/dynamics/mpas_atm_time_integration.F src/core_atmosphere/mpas_atm_core.F; do src "$M/$f"; done

# ---- UGWP non-orographic GWD oracle (tests/ugwp_ngw_native; UGWP at the MPAS pin, treated as US government code)
rm -rf ugwp && mkdir -p ugwp/native && cd ugwp/native
cp "$T/ugwp_ngw_native/"{Makefile,stubs.F90,wrapper.F90,wrapper_modes.F90,writeback.F90} .
U=src/core_atmosphere/physics/physics_noaa/UGWP
for f in cires_ugwpv1_initialize.F cires_tauamf_data.F cires_ugwpv1_module.F cires_ugwpv1_triggers.F cires_ugwpv1_solv2.F bl_ugwpv1_ngw.F; do
  cp "$M/$U/$f" .; src "$M/$U/$f"
done
make -j"$JOBS" > build.log 2>&1
rm -f ./*.o ./*.mod; cd "$OUT"

# ---- rw-surface reader (the tree's own crate and build script)
rm -rf rw-surface librw_surface.so
CARGO_BUILD_JOBS=$JOBS bash "$TREE/tools/build_surface_reader.sh" "$OUT/rw-surface" > rw-surface.log 2>&1 \
  || echo "rw-surface not built; see rw-surface.log" >&2
SURF=$(find "$OUT/rw-surface/target/release" -maxdepth 1 -name "librw_surface*.so" -print -quit 2>/dev/null || true)
[ -n "$SURF" ] && cp "$SURF" "$OUT/librw_surface.so"
rm -rf "$OUT/rw-surface/target"

# ---- env files: paths relative to this folder, so the folder may be copied anywhere
cat > env.sh <<'ENV'
_d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "${OUT:-${TMPDIR:-/tmp}}/receipts"
_r=${OUT:-${TMPDIR:-/tmp}}/receipts
export KIM_GWDO_ORACLE=$_d/kim/libkim_oracle.so
export WOOF_HEX_IAU_NATIVE=$_d/iau/libiau_reference.so
[ -f "$_d/iau/libiau_oracle_reader.so" ] && export WOOF_HEX_IAU_ORACLE_READER=$_d/iau/libiau_oracle_reader.so
export WOOF_HEX_IAU_RECEIPT=$_r/iau.json WOOF_HEX_IAU_CORRECT_RECEIPT=$_r/iau-correct.json
export MPAS_LES_NATIVE_REPLAY=$_d/les/les-native.npz MPAS_LES_NATIVE_BOUNDARY=$_d/les/les-boundary.npz
export MPAS_LES_RECEIPT=$_r/les.json MPAS_LES_BOUNDARY_RECEIPT=$_r/les-boundary.json MPAS_LES_SUBNORMAL_RECEIPT=$_r/les-subnormal.json
export MPAS_REGIONAL_ORACLE=$_d/regional MPAS_REGIONAL_MODULE_ORACLE=$_d/regional-module MPAS_REGIONAL_RECEIPTS=$_r/regional
mkdir -p "$_r/regional"
export MPAS_UGWP_ORACLE_WORK=$_d/ugwp
[ -f "$_d/librw_surface.so" ] && export WOOF_HEX_SURFACE_READER=$_d/librw_surface.so
ENV
cat > env-strict.sh <<'ENV'
export WOOF_HEX_NUMERICS=strict
ENV

# ---- receipt
"$PYTHON" - "$OUT" <<'PY'
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
products = ["kim/libkim_oracle.so", "iau/libiau_reference.so", "iau/libiau_oracle_reader.so", "les/libles.so",
            "les/les-native.npz", "les/les-boundary.npz", "regional/oracle", "regional/source-pins.json",
            "regional-module/oracle", "regional-module/source-pins.json",
            "ugwp/native/liboracle.so", "librw_surface.so"]
rec = {"schema": "gpuwm-hex.hx11-referee/v1", "family": "misc",
       "toolchain": (out / "toolchain.txt").read_text().splitlines(),
       "sources": [l.split("  ", 1)[::-1] for l in (out / "sources.sha256").read_text().splitlines()],
       "outputs": {p: h(out / p) for p in products if (out / p).is_file()},
       "fixture_files": {d: len([f for f in (out / d).rglob("*.bin")]) for d in ("regional", "regional-module")},
       "not_built": {"WOOF_HEX_IAU_NATIVE_CORRECT": "needs a config_physics_mode-patched mpas_atm_iau.F; no pinned source",
                     "MPAS_REGIONAL_REAL_ORACLE": "needs published real initial/LBC columns",
                     "MPAS_REGIONAL_TAP_ORACLE": "needs f1 native pool captures",
                     "WOOF_HEX_IAU_REAL_COLUMNS": "needs captured native real columns"}}
(out / "receipt.json").write_text(json.dumps(rec, indent=1) + "\n")
print(json.dumps(rec["outputs"], indent=1))
PY
echo BUILD-MISC-OK

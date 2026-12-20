#!/bin/bash
# HX11 radiation referees: the strict standalone MPAS-A v8.4.2 RRTMG LW and SW oracles that
# tests/test_mpas_rrtmg_lw_v842.py (MPAS_LW_ORACLE_DIR) and tests/test_mpas_rrtmg_sw_*.py and
# tests/test_mpas_sw_chunk_memory.py (MPAS_RRTMG_SW_ORACLE) compare against.
#
# usage: build_radiation.sh OUT
#   MPAS_REF   pinned MPAS-A v8.4.2 source root (f34984b2, MPAS-Data c57dbc7b tables in physics_wrf/files)
#   HEX_TREE   the hex tree/ folder whose test harness is built (tests/oracles/rrtmg_lw_v842, tests/mpas_rrtmg_sw_oracle)
#   JOBS       parallel compile jobs (default 2)
#   HX11_LW_DECODER  optional: the release rw_mpas_rrtmg_lw_tables decoder (fetch_resources.sh names it); when set,
#                    its output for the native RRTMG_LW_DATA is written as lw/native-raw-tables.bin
#   (the export matrices: radiation_exports.py measure on two hosts, then census, into the HX11_LW_PUBLISHED layout)
#   HX11_LW_PUBLISHED optional: a folder of published native LW inputs that the tree cannot regenerate on its own:
#       real/primary.raw, real/setN.raw   real-column carriers (rw_mpas_rrtmg_lw_columns INIT.nc RAW MAX_COLUMNS); each
#                                         is run through this build's real_columns into native-real-columns(-setN).bin
#       native-f1-driver.bin              a published f1 driver sample (oracle_sample.rs), copied as is
#       short-exports/                    fixture_words exports of the measured short-column matrix (manifest.json)
#       vinterp-edges/, one-level-ozone/  fixture_words exports of the two-host native matrices (summary.json, exports/)
# Writes OUT/lw (LW fixture files), OUT/sw (SW oracle: its executables, tables and fixtures, run in place by the
# tests), OUT/env.sh (relocatable exports) and OUT/receipt.json (sha256 of every upstream file used, compiler,
# outputs). Only the upstream files named below are copied; physics_noahmp is never opened. Nothing built here is
# shipped: these are comparison referees for the test suite.
set -euo pipefail
OUT=$1
: "${MPAS_REF:?set MPAS_REF to the pinned MPAS-A v8.4.2 source}" "${HEX_TREE:?set HEX_TREE to the hex tree/ folder}"
JOBS=${JOBS:-2}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); MPAS_REF=$(cd "$MPAS_REF" && pwd); HEX_TREE=$(cd "$HEX_TREE" && pwd)
T0=$(date +%s)
NICE="nice -n 10"
SRC=$MPAS_REF/src
PHYS=$SRC/core_atmosphere/physics

# ---- LW: prepare.py copies the unchanged sources; the Makefile holds the strict flags --------------------------
rm -rf "$OUT/lw-build" "$OUT/lw"; mkdir -p "$OUT/lw"
python3 "$HEX_TREE/tests/oracles/rrtmg_lw_v842/prepare.py" --mpas "$MPAS_REF" --build "$OUT/lw-build"
LWP="columns randoms mcica mcica_multi solver setcoef_columns diffusivity optional_columns extended_solver"
( cd "$OUT/lw-build" && $NICE make -s -j"$JOBS" $LWP fatal_paths subnormal_pressure vinterp_columns \
    short_mcica one_level_ozone_columns vinterp_edges fixture_words )
# the one-model-layer wrapper of the short-column matrix: columns.F90 with nm=1 (short-lw-wrapper.diff), its own build
rm -rf "$OUT/lw-wrapper-build"; mkdir -p "$OUT/lw-wrapper-build"
cp -r "$OUT/lw-build/src" "$OUT/lw-build/Makefile" "$OUT/lw-build/RRTMG_LW_DATA" "$OUT/lw-wrapper-build/"
( cd "$OUT/lw-wrapper-build" && patch -s -p1 < "$(dirname "$0")/short-lw-wrapper.diff" && $NICE make -s -j"$JOBS" columns )
for p in $LWP; do ( cd "$OUT/lw-build" && $NICE ./"$p" "$OUT/lw" > "$OUT/lw-build/$p.log" 2>&1 ); done
( cd "$OUT/lw" && "$OUT/lw-build/subnormal_pressure" > "$OUT/lw-build/subnormal_pressure.log" 2>&1 )
( cd "$OUT/lw" && "$OUT/lw-build/vinterp_columns" > "$OUT/lw-build/vinterp_columns.log" 2>&1 )
python3 - "$OUT/lw-build" "$OUT/lw/native-fatal-paths.json" <<'PY'
import json, subprocess, sys
build, dest = sys.argv[1], sys.argv[2]
rows = {}
for case in range(14):  # fatal_paths CASE: the 14 invalid-input native stops, each in its own process
    p = subprocess.run(["./fatal_paths", str(case)], cwd=build, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rows[str(case)] = {"returncode": p.returncode, "output": p.stdout}
open(dest, "w").write(json.dumps(rows, indent=2) + "\n")
PY
if [ -n "${HX11_LW_DECODER:-}" ]; then
  "$HX11_LW_DECODER" "$OUT/lw-build/RRTMG_LW_DATA" > "$OUT/lw/native-raw-tables.bin"
fi
rm -rf "$OUT/lw-short-exports" "$OUT/lw-vinterp-edges" "$OUT/lw-one-level-ozone"
if [ -n "${HX11_LW_PUBLISHED:-}" ]; then
  P=$(cd "$HX11_LW_PUBLISHED" && pwd)
  ( cd "$OUT/lw-build" && $NICE make -s -j"$JOBS" real_columns )
  for raw in "$P"/real/*.raw; do
    [ -e "$raw" ] || continue
    name=$(basename "$raw" .raw); tmp=$OUT/lw-build/real-$name; rm -rf "$tmp"; mkdir -p "$tmp"
    ( cd "$OUT/lw-build" && $NICE ./real_columns "$tmp" "$raw" > "$tmp/run.log" 2>&1 )
    if [ "$name" = primary ]; then mv "$tmp/native-real-columns.bin" "$OUT/lw/native-real-columns.bin"
    else mv "$tmp/native-real-columns.bin" "$OUT/lw/native-real-columns-$name.bin"; fi
  done
  if [ -f "$P/native-f1-driver.bin" ]; then cp "$P/native-f1-driver.bin" "$OUT/lw/"; fi
  if [ -f "$P/short-exports/manifest.json" ]; then
    # the test reads absolute directories from manifest.json: keep a template that env.sh fills for this folder
    cp -r "$P/short-exports" "$OUT/lw-short-exports"
    python3 - "$OUT/lw-short-exports" <<'PY2'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]); m = json.loads((root / "manifest.json").read_text())
old = pathlib.Path(m["wrapper"]["directory"]).parent
def fix(node):
    if isinstance(node, dict):
        return {k: ("@ROOT@/" + str(pathlib.Path(v).relative_to(old)) if k == "directory" else fix(v)) for k, v in node.items()}
    return [fix(x) for x in node] if isinstance(node, list) else node
(root / "manifest.template.json").write_text(json.dumps(fix(m), indent=1) + "\n")
(root / "manifest.json").unlink()
PY2
  fi
  if [ -f "$P/vinterp-edges/summary.json" ]; then cp -r "$P/vinterp-edges" "$OUT/lw-vinterp-edges"; fi
  if [ -f "$P/one-level-ozone/summary.json" ]; then cp -r "$P/one-level-ozone" "$OUT/lw-one-level-ozone"; fi
fi

# ---- SW: the tests run oracle_fatal and oracle_aerosol_fatal from the oracle folder, so it is the build folder --
rm -rf "$OUT/sw"; mkdir -p "$OUT/sw"
SWSRC="framework/mpas_kind_types.F framework/mpas_constants.F
core_atmosphere/physics/mpas_atmphys_constants.F core_atmosphere/physics/mpas_atmphys_functions.F
core_atmosphere/physics/mpas_atmphys_rrtmg_swinit.F
core_atmosphere/physics/physics_wrf/module_ra_rrtmg_vinterp.F core_atmosphere/physics/physics_wrf/module_ra_rrtmg_lw.F
core_atmosphere/physics/physics_wrf/module_ra_rrtmg_sw.F core_atmosphere/physics/physics_wrf/module_ra_rrtmg_sw_aerosols.F
core_atmosphere/physics/physics_wrf/module_mp_thompson_aerosols.F
core_atmosphere/physics/physics_wrf/files/RRTMG_SW_DATA core_atmosphere/physics/physics_wrf/files/RRTMG_LW_DATA"
for rel in $SWSRC; do cp "$SRC/$rel" "$OUT/sw/"; done
H=$HEX_TREE/tests/mpas_rrtmg_sw_oracle
cp "$H"/*.F90 "$H"/*.rs "$H/Makefile" "$OUT/sw/"
SWP="sw_dump_tables sw_fixture_driver sw_driver_fixture oracle_aer3_mpas oracle_aerosol_options oracle_aerosol_fatal
oracle_solar oracle_cloud oracle_fatal oracle_mcica oracle_mcica_single oracle_kiss_fatal oracle_ozone_batch
oracle_composition oracle_reftra oracle_reftra_subnormal oracle_driver_controls oracle_ozone_boundary oracle_mcica_boundary"
( cd "$OUT/sw" && $NICE make -s -j"$JOBS" $SWP )
cd "$OUT/sw"
./sw_dump_tables tables.swd > sw_dump_tables.log 2>&1
PYTHONPATH="$HEX_TREE/tests" python3 -c 'import sys; from mpas_rrtmg_sw_oracle import fixtures as f; print(f.sw_columns(sys.argv[1])); print(len(f.run_native_aerosols(sys.argv[1])))' "$OUT/sw" > fixtures.log 2>&1
./sw_fixture_driver columns.txt columns.swd > sw_fixture_driver.log 2>&1
./sw_driver_fixture columns.txt driver.swd > sw_driver_fixture.log 2>&1
for mode in ozone-edges ozone-one-above ozone-one-below; do
  mkdir -p "$mode"; ./sw_fixture_driver columns.txt "$mode/columns.swd" "$mode" > "$mode/run.log" 2>&1
done
cp tables.swd ozone-edges/tables.swd
./oracle_solar > oracle_solar.log 2>&1
./oracle_cloud > oracle_cloud.log 2>&1
for mode in large-ice zero-path other-ice snow-other-ice no-ice no-liquid negative-inflag; do ./oracle_cloud "$mode" >> oracle_cloud.log 2>&1; done
./oracle_mcica > oracle_mcica.log 2>&1
./oracle_mcica_single > oracle_mcica_single.log 2>&1
./oracle_composition > oracle_composition.log 2>&1
./oracle_composition unsupported-aerosol >> oracle_composition.log 2>&1
./oracle_reftra > oracle_reftra.log 2>&1
./oracle_reftra_subnormal > oracle_reftra_subnormal.log 2>&1
./oracle_driver_controls > oracle_driver_controls.log 2>&1
./oracle_ozone_batch > oracle_ozone_batch.log 2>&1
python3 - <<'PY'
import json, subprocess  # the native KISS pressure-order stop, kept as its own text witness
p = subprocess.run(["./oracle_kiss_fatal"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
open("kiss-pressure-fatal.json", "w").write(json.dumps({"returncode": p.returncode, "output": p.stdout}, indent=2) + "\n")
PY
cd "$OUT"

# ---- env and receipt ---------------------------------------------------------------------------------------------
cat > "$OUT/env.sh" <<'ENV'
# HX11 radiation referees (written by build_radiation.sh); paths follow this file's folder
_hx11_rad=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MPAS_LW_ORACLE_DIR=$_hx11_rad/lw
export MPAS_RRTMG_SW_ORACLE=$_hx11_rad/sw
if [ -f "$_hx11_rad/lw-short-exports/manifest.template.json" ]; then
  sed "s#@ROOT@#$_hx11_rad/lw-short-exports#g" "$_hx11_rad/lw-short-exports/manifest.template.json" > "$_hx11_rad/lw-short-exports/manifest.json"
  export MPAS_LW_SHORT_EXPORTS=$_hx11_rad/lw-short-exports
fi
if [ -f "$_hx11_rad/lw-vinterp-edges/summary.json" ]; then export MPAS_LW_VINTERP_EDGE_EXPORTS=$_hx11_rad/lw-vinterp-edges; fi
if [ -f "$_hx11_rad/lw-one-level-ozone/summary.json" ]; then export MPAS_LW_ONE_LEVEL_OZONE_EXPORTS=$_hx11_rad/lw-one-level-ozone; fi
ENV
python3 - "$OUT" "$MPAS_REF" "$HEX_TREE" "$(( $(date +%s) - T0 ))" "$SWSRC" <<'PY'
import hashlib, json, pathlib, subprocess, sys
out, ref, tree, seconds, swsrc = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
lwsrc = ["framework/mpas_kind_types.F", "framework/mpas_constants.F",
         "core_atmosphere/physics/physics_wrf/module_ra_rrtmg_lw.F", "core_atmosphere/physics/physics_wrf/module_ra_rrtmg_vinterp.F",
         "core_atmosphere/physics/mpas_atmphys_rrtmg_lwinit.F", "core_atmosphere/physics/physics_wrf/files/RRTMG_LW_DATA"]
def commit(path):
    try: return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except OSError: return None
outputs = {}
for sub in ("lw", "sw", "lw-short-exports", "lw-vinterp-edges", "lw-one-level-ozone"):
    if not (out / sub).is_dir(): continue
    for p in sorted((out / sub).rglob("*")):
        if p.is_file() and (p.suffix in (".bin", ".swd", ".json") or sub != "sw"):
            outputs[str(p.relative_to(out))] = sha(p)
harness = {}
for d in ("tests/oracles/rrtmg_lw_v842", "tests/mpas_rrtmg_sw_oracle"):
    for p in sorted((tree / d).rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            harness[str(p.relative_to(tree))] = sha(p)
receipt = {"schema": "gpuwm-hex.hx11-referee/v1", "family": "radiation",
           "mpas_commit": commit(ref), "upstream": {r: sha(ref / "src" / r) for r in sorted(set(lwsrc + swsrc))},
           "harness": harness, "compiler": subprocess.run(["gfortran", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
           "build_seconds": seconds, "outputs": outputs}
(out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print(json.dumps({"outputs": len(outputs), "build_seconds": seconds}))
PY

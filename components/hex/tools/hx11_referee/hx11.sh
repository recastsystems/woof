#!/bin/bash
# HX11 gate leg: woof hex's device tests with every native MPAS referee present, on the release under test (NEW) and
# on the last release (OLD), from pinned sources, with no Noah-MP v5 anywhere (see pins.json).
#
# usage: hx11.sh WORK VENV_NEW TREE_NEW VENV_OLD TREE_OLD [LIST]
#   WORK      scratch folder (sources, referees, runs, verdict)
#   VENV_*    a venv with that release's woof hex wheel and its woof pair (run.sh runs the tree's tests in it)
#   TREE_*    that release's tree/ folder (its tests/ run; its harness builds the fixtures)
#   LIST      test files (default: list.txt here); files absent from a tree are left out for that tree
# env:
#   HX11_INPUTS   the hx11-referee-inputs dataset (MANIFEST.json): the MPAS init files, the dycore and LW real-column
#                 carriers. Required.
#   MPAS_REF, RRFS_MPAS_REF  existing pinned clones (checked by sources.sh --check); else fetched into WORK/src
#   JOBS          compile jobs per build (default 3); CUDA_VISIBLE_DEVICES chooses the card (hold it: pool lease)
#   HX11_SECOND_HOST  optional ssh host with the same toolchain for the LW export census; else this host twice
#   HX11_STUB_OVERLAY  optional folder of tree-relative files laid over a copy of each TREE before anything is built
#                 (the clean-room Noah-MP licence stubs, tools/native_physics_reference/backend/{,rrfs/}
#                 licence_stub_noahmp.F90): every stub-linking referee then links that stub, not the stub of the
#                 release under test. The copies are WORK/tree-new and WORK/tree-old; the overlay's sha256 go in hx11.json.
#   HX11_CARD_CMD optional command prefix that holds the card for each GPU run only (a pool lease, for example
#                 `run.sh hx11 --cards 1 --vram-mib 16000 --host-mib 16000 --est 7200 --`); builds take no card
# Host: every native referee is compiled and loaded on THIS host (glibc and libm are part of the referee), so build
# and run on the same host. gfortran, make, rustc/cargo (PATH or ~/.cargo/bin), curl and uv's python are needed.
# Verdict: WORK/hx11-new.json and WORK/hx11-old.json (compose.py), and WORK/hx11.json (both, plus the outcome changes).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(mkdir -p "$1" && cd "$1" && pwd); VN=$(cd "$2" && pwd); TN=$(cd "$3" && pwd); VO=$(cd "$4" && pwd); TO=$(cd "$5" && pwd)
LIST=${6:-$HERE/list.txt}
if [ -n "${HX11_STUB_OVERLAY:-}" ]; then
  OV=$(cd "$HX11_STUB_OVERLAY" && pwd)
  for side in new old; do
    src=$TN; [ $side = old ] && src=$TO
    rm -rf "$W/tree-$side"; cp -a "$src" "$W/tree-$side"; cp -a "$OV"/. "$W/tree-$side"/
  done
  TN=$W/tree-new TO=$W/tree-old
  (cd "$OV" && find . -type f -exec sha256sum {} \;) > "$W/stub-overlay.sha256"
fi
: "${HX11_INPUTS:?set HX11_INPUTS to the hx11-referee-inputs dataset}"
export PATH=$HOME/.cargo/bin:$PATH JOBS=${JOBS:-3}
log() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$W/hx11.log"; }

# 0. Sources: pinned, digest-checked, physics_noahmp never on disk.
if [ -z "${MPAS_REF:-}" ] || [ -z "${RRFS_MPAS_REF:-}" ]; then eval "$(bash "$HERE/sources.sh" "$W/src")" || exit 3
else bash "$HERE/sources.sh" --check "$MPAS_REF" "$RRFS_MPAS_REF" > "$W/sources-check.txt" || exit 3; fi
export MPAS_REF RRFS_MPAS_REF
python3 - "$HX11_INPUTS" <<'PY' || exit 3
import hashlib, json, pathlib, sys
d = pathlib.Path(sys.argv[1]); m = json.loads((d / "MANIFEST.json").read_text())
bad = [f for f, h in m["files"].items() if hashlib.sha256((d / f).read_bytes()).hexdigest() != h]
sys.exit(f"hx11 inputs differ from their MANIFEST: {bad}" if bad else 0)
PY

# 1. Stage the inputs in the layouts the builders read.
S=$W/inputs; rm -rf "$S"; mkdir -p "$S/lw/real"
CARRIERS=""
for c in "$HX11_INPUTS"/dycore-carriers/*; do
  name=$(basename "$c"); size=${name%%-*}; date=${name#*-}
  mesh=x1.2562; [ "$size" = medium ] && mesh=x1.10242
  for state in dry moist; do mkdir -p "$S/dycore/$name/$state/columns"; ln -s "$c/$state"/* "$S/dycore/$name/$state/columns/"; done
  CARRIERS="$CARRIERS $name=$S/dycore/$name:$HX11_INPUTS/inits/$mesh/$date/$mesh.init.nc"
done
ln -s "$HX11_INPUTS"/lw-carriers/set*.raw "$S/lw/real/"
INIT_2562=$HX11_INPUTS/inits/x1.2562/2023-03-31/x1.2562.init.nc

# 2. Build every referee for each release's harness (a family that fails is logged; its tests then skip by name).
build_side() {  # side venv tree
  local side=$1 V=$2 T=$3 R=$W/ref-$1
  mkdir -p "$R"; export HEX_TREE=$T PYTHON=$V/bin/python HX11_PYTHON=$V/bin/python
  step() { local name=$1; shift; log "$side $name"; "$@" > "$R/$name.log" 2>&1 || log "$side $name FAILED (rc $?): $R/$name.log"; }
  step data      bash "$HERE/fetch_data.sh" "$R/data"
  step resources bash "$HERE/fetch_resources.sh" "$V" "$R/res"
  step radiation-first bash "$HERE/build_radiation.sh" "$R/radiation-first"
  step lw-measure-a "$PYTHON" "$HERE/radiation_exports.py" measure "$R/radiation-first" "$R/lw-meas-a"
  if [ -n "${HX11_SECOND_HOST:-}" ]; then
    step lw-measure-b ssh "$HX11_SECOND_HOST" "$PYTHON" "$HERE/radiation_exports.py" measure "$R/radiation-first" "$R/lw-meas-b"
  else step lw-measure-b "$PYTHON" "$HERE/radiation_exports.py" measure "$R/radiation-first" "$R/lw-meas-b"; fi
  # The census writes its exports (manifests name their own folder) into a new folder; the published layout the LW
  # build reads is the carriers plus links to those exports.
  rm -rf "$R/lw-exports" "$R/lw-published"
  step lw-census "$PYTHON" "$HERE/radiation_exports.py" census "$R/radiation-first" "$R/lw-meas-a" "$R/lw-meas-b" "$R/lw-exports"
  cp -as "$S/lw" "$R/lw-published"
  for x in "$R"/lw-exports/*/; do ln -s "${x%/}" "$R/lw-published/"; done
  step radiation env HX11_LW_PUBLISHED="$R/lw-published" bash "$HERE/build_radiation.sh" "$R/radiation"
  step dycore    env HX11_REAL_CARRIERS="$CARRIERS" bash "$HERE/build_dycore.sh" "$R/dycore"
  step physics   env HX11_X1_2562_INIT="$INIT_2562" bash "$HERE/build_physics.sh" "$R/physics"
  step physics-tap env HX11_PARTS=tap bash "$HERE/build_physics.sh" "$R/physics-tap"
  local mpi pnc
  mpi=$(dirname "$(dirname "$(find "$R/physics/resources/native" -path '*install/bin/mpif90' | head -1)")")
  pnc=$(dirname "$(dirname "$(find "$R/physics/resources/native" -path '*install/lib/libpnetcdf.a' | head -1)")")
  step transport env HX11_MPI="$mpi" HX11_PNETCDF="$pnc" HX11_X1_2562_INIT="$INIT_2562" bash "$HERE/build_transport.sh" "$R/transport"
  step rrfs      bash "$HERE/build_rrfs.sh" "$R/rrfs"
  step misc      bash "$HERE/build_misc.sh" "$R/misc"
}

# 3. Run: one pass over every file with every referee named; the dycore fixture sets and the f1 tap library each get
#    their own runs (they replace the same test ids). Then compose one verdict per release.
run_side() {  # side venv tree
  local side=$1 V=$2 T=$3 R=$W/ref-$1 O=$W/out-$1
  grep -v '^\s*#' "$LIST" | grep . | while read -r f; do [ -f "$T/$f" ] && echo "$f"; done > "$W/list-$side.txt"
  local envs=()
  for e in data/env.sh res/env.sh radiation/env.sh physics/env.sh transport/env.sh rrfs/env.sh misc/env.sh; do
    [ -s "$R/$e" ] && envs+=("$R/$e")
  done
  log "$side main pass (${#envs[@]} referee env files)"
  ${HX11_CARD_CMD:-} bash "$HERE/run.sh" "$V" "$T" "$W/list-$side.txt" "$O/main" "${envs[@]}"
  log "$side dycore fixture sets"
  ${HX11_CARD_CMD:-} bash "$HERE/run_dycore.sh" "$V" "$T" "$R/dycore" "$O/dycore"
  log "$side f1 tap seam"
  echo tests/test_mpas_native_backend.py > "$W/list-tap.txt"
  ${HX11_CARD_CMD:-} bash "$HERE/run.sh" "$V" "$T" "$W/list-tap.txt" "$O/tap" "${envs[@]}" "$R/physics-tap/env.sh"
  python3 "$HERE/compose.py" "$W/hx11-$side.json" "$O/main" "tap=$O/tap" \
    "dycore*=$(ls -d "$O"/dycore/*/ | sed 's#/$##' | paste -sd,)"
}

for side in new old; do
  V=$VN T=$TN; [ $side = old ] && V=$VO T=$TO
  build_side $side "$V" "$T"
  run_side $side "$V" "$T"
done
python3 - "$W" <<'PY'
import json, sys
w = sys.argv[1]
n, o = (json.load(open(f"{w}/hx11-{s}.json")) for s in ("new", "old"))
new_only = sorted(set(n["failed"]) - set(o["failed"]))
verdict = "GREEN" if not n["failed"] else "RED"
import os
ov = f"{w}/stub-overlay.sha256"
overlay = open(ov).read().split("\n") if os.path.exists(ov) else []
json.dump({"stub_overlay": [l for l in overlay if l], "verdict": verdict, "new": n["totals"], "old": o["totals"], "new_failures": n["failed"],
           "red_on_new_only": new_only}, open(f"{w}/hx11.json", "w"), indent=1)
print(verdict, "new", n["totals"], "old", o["totals"], "red on new only:", len(new_only))
PY

#!/bin/bash
# HX11 dycore referees: the D1 native module fixtures the dycore device tests replay.
#
# usage: build_dycore.sh OUT
#   env MPAS_REF   pinned MPAS-A v8.4.2 source root (f34984b2); only dynamics and framework files are read
#       HEX_TREE   the hex tree/ folder whose tests/dycore_options_native harness is built
#       JOBS       make jobs (default 2)
#       HX11_REAL_CASES  optional: space-separated NAME=INIT.nc:CELLS:EDGES real-column cases (see below)
#       RW_MPAS_DYCORE_COLUMNS  the compiled rw_mpas_dycore_columns carrier writer (needed only for HX11_REAL_CASES)
#       HX11_REAL_CARRIERS  optional: space-separated NAME=DIR[:INIT.nc] real cases from carriers already written by
#                   rw_mpas_dycore_columns (DIR/{dry,moist}/columns/real-columns.{bin,json}); with INIT.nc, the
#                   carrier's recorded input_sha256 must equal that file's sha256
# Writes, under OUT:
#   native/                       the synthetic 256-combination deck (./deck), and length.bin (./length-deck)
#   native-zero-seed-negative/    the companion every replay also checks (./deck 0 0 -1)
#   subnormal/native/             the subnormal corpus (./deck 37.5 0 1 '' '' subnormal; ./subnormal-deck)
#   upper/                        upper-input.bin / upper-output.bin from the native CAM and Rayleigh blocks
#   real/NAME/{dry,moist}/{columns,native}  real 55-level columns at the module boundary
#   env.sh, env-subnormal.sh, env-real-NAME-STATE.sh   relocatable: paths are taken from the file's own folder
#   receipt.json                  sha256 of every upstream file read, compiler, outputs
set -euo pipefail
OUT=${1:?usage: build_dycore.sh OUT}
: "${MPAS_REF:?set MPAS_REF to the pinned MPAS-A v8.4.2 source}" "${HEX_TREE:?set HEX_TREE to the hex tree/ folder}"
JOBS=${JOBS:-2}
HERE=$(cd "$(dirname "$0")" && pwd)
H=$HEX_TREE/tests/dycore_options_native
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
PIN=f34984b2c89353cf31c235b08d3b4acd96b37bb3
if git -C "$MPAS_REF" rev-parse HEAD >/dev/null 2>&1; then
  [ "$(git -C "$MPAS_REF" rev-parse HEAD)" = "$PIN" ] || { echo "MPAS_REF is not at $PIN" >&2; exit 2; }
fi
UPSTREAM=(src/core_atmosphere/dynamics/mpas_atm_dissipation_models.F src/framework/mpas_constants.F
          src/core_atmosphere/dynamics/mpas_atm_time_integration.F src/core_atmosphere/mpas_atm_core.F)

stage() {  # stage DIR [D1_CPPFLAGS]: the harness plus the unchanged pinned sources, compiled
  local d=$1 flags=${2:-}
  [ ! -e "$d/deck" ] || { echo "$d is built; fixtures are immutable, use a new OUT" >&2; exit 2; }
  mkdir -p "$d"
  cp "$H/deck.f90" "$H/stubs.f90" "$H/subnormal_deck.f90" "$H/Makefile" "$d/"
  cp "$MPAS_REF/src/core_atmosphere/dynamics/mpas_atm_dissipation_models.F" "$MPAS_REF/src/framework/mpas_constants.F" "$d/"
  python3 "$HERE/dycore/extract_upper.py" "$MPAS_REF/src/core_atmosphere/dynamics/mpas_atm_time_integration.F" "$d/upper_blocks.f90"
  python3 "$H/extract_length.py" "$MPAS_REF/src/core_atmosphere/mpas_atm_core.F" "$d/core_length.f90"
  nice -n 10 make -s -j"$JOBS" -C "$d" D1_CPPFLAGS="$flags" deck length-deck subnormal-deck
}

t0=$(date +%s)
stage "$OUT/native";                    (cd "$OUT/native" && ./deck && ./length-deck)
stage "$OUT/native-zero-seed-negative"; (cd "$OUT/native-zero-seed-negative" && ./deck 0 0 -1)
stage "$OUT/subnormal/native";          (cd "$OUT/subnormal/native" && ./deck && ./length-deck && ./deck 37.5 0 1 '' '' subnormal && ./subnormal-deck)
# Upper-damping deck (WOOF_HEX_NATIVE_UPPER_FIXTURE): the same extracted native blocks, driven by dycore/upper_deck.f90.
mkdir -p "$OUT/upper"
cp "$OUT/native/stubs.f90" "$OUT/native/upper_blocks.f90" "$HERE/dycore/upper_deck.f90" "$OUT/upper/"
(cd "$OUT/upper" && F="-O3 -ffp-contract=off -fno-tree-vectorize -fno-unsafe-math-optimizations -ffree-form -ffree-line-length-none -fconvert=big-endian -fPIC -cpp" \
  && gfortran $F -c stubs.f90 && gfortran $F -c upper_blocks.f90 && gfortran $F -o upper-deck upper_deck.f90 upper_blocks.o stubs.o && ./upper-deck)

ENVHEAD='HX11_DYCORE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)'
{ echo "$ENVHEAD"
  echo 'export HX11_DYCORE_SETS=$HX11_DYCORE'     # card_gate.py: the other env-*.sh here, one run each
  echo 'export WOOF_HEX_NATIVE_D1_FIXTURE=$HX11_DYCORE/native'
  echo 'export WOOF_HEX_D1_LENGTH_FIXTURE=$HX11_DYCORE/native'
  echo 'export WOOF_HEX_NATIVE_UPPER_FIXTURE=$HX11_DYCORE/upper'; } > "$OUT/env.sh"
{ echo "$ENVHEAD"
  echo 'export WOOF_HEX_NATIVE_D1_FIXTURE=$HX11_DYCORE/subnormal/native'; } > "$OUT/env-subnormal.sh"

# Real columns: state columns from a real MPAS init file, carried by rw_mpas_dycore_columns; topology,
# deformation weights and diagnostics stay synthetic (a module-boundary proof, not a forecast).
for row in ${HX11_REAL_CASES:-}; do
  name=${row%%=*}; spec=${row#*=}; init=${spec%%:*}; rest=${spec#*:}; cells=${rest%%:*}; edges=${rest#*:}
  : "${RW_MPAS_DYCORE_COLUMNS:?set RW_MPAS_DYCORE_COLUMNS for real cases}"
  for state in dry moist; do
    r=$OUT/real/$name/$state
    mkdir -p "$r"
    "$RW_MPAS_DYCORE_COLUMNS" "$init" "$r/columns" "$cells" "$edges"
    levels=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["levels"])' "$r/columns/real-columns.json")
    stage "$r/native" "-DD1_LEVELS=$levels"
    (cd "$r/native" && ./deck 37.5 0.000001 1 ../columns/real-columns.bin "$state")
    { echo "$ENVHEAD"; echo "export WOOF_HEX_NATIVE_D1_REAL_FIXTURE=\$HX11_DYCORE/real/$name/$state/native"; } > "$OUT/env-real-$name-$state.sh"
  done
  echo "$name $(sha256sum "$init" | cut -c1-64) cells=$cells edges=$edges" >> "$OUT/real-cases.txt"
done

# The same, from carriers already written (the writer is not rebuilt; its record names the init file and digest).
for row in ${HX11_REAL_CARRIERS:-}; do
  name=${row%%=*}; spec=${row#*=}; src=${spec%%:*}; init=; [ "$spec" != "$src" ] && init=${spec#*:}
  for state in dry moist; do
    r=$OUT/real/$name/$state
    mkdir -p "$r/columns"
    cp "$src/$state/columns/real-columns.bin" "$src/$state/columns/real-columns.json" "$r/columns/"
    python3 - "$r/columns/real-columns.json" "$init" <<'PY2'
import hashlib, json, sys
meta = json.load(open(sys.argv[1]))
assert meta["levels"] > 0 and meta["scope"].startswith("real state columns"), "not a real-column carrier"
if sys.argv[2]:
    got = hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
    assert got == meta["input_sha256"], f"carrier names init {meta['input_sha256'][:12]}, file is {got[:12]}"
PY2
    levels=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["levels"])' "$r/columns/real-columns.json")
    stage "$r/native" "-DD1_LEVELS=$levels"
    (cd "$r/native" && ./deck 37.5 0.000001 1 ../columns/real-columns.bin "$state")
    { echo "$ENVHEAD"; echo "export WOOF_HEX_NATIVE_D1_REAL_FIXTURE=\$HX11_DYCORE/real/$name/$state/native"; } > "$OUT/env-real-$name-$state.sh"
  done
  echo "$name carrier $(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["input_sha256"])' "$OUT/real/$name/dry/columns/real-columns.json") init-checked=${init:+yes}" >> "$OUT/real-cases.txt"
done

python3 - "$OUT" "$MPAS_REF" "$H" "$(( $(date +%s) - t0 ))" "${UPSTREAM[@]}" <<'PY'
import hashlib, json, subprocess, sys, pathlib
out, ref, harness, secs, ups = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
rec = {"schema": "hx11.referee/v1", "family": "dycore", "mpas_pin": "f34984b2c89353cf31c235b08d3b4acd96b37bb3",
       "upstream": {u: h(ref / u) for u in ups},
       "harness": {p.name: h(p) for p in sorted(harness.iterdir()) if p.suffix in (".f90", ".py") or p.name == "Makefile"},
       "compiler": subprocess.run(["gfortran", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
       "build_seconds": secs,
       "outputs": {str(p.relative_to(out)): h(p) for p in sorted(out.rglob("*")) if p.is_file() and p.suffix in (".bin", ".txt", ".json") and p.name != "receipt.json"}}
(out / "receipt.json").write_text(json.dumps(rec, indent=1) + "\n")
print("receipt", len(rec["outputs"]), "outputs", secs, "s")
PY

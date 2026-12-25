#!/usr/bin/env bash
# One hrrrv5 forecast by native RRFS-MPAS and by hex, every stored value compared: the deck, both runs and the count.
#
# Usage: whole_forecast.sh native|hex|compare CASE OUT
#   native    render NOAA's deck and run the native model, one process (OUT/native; kept: a later release compares with it)
#   hex       the same deck and start through `woof hex forecast --physics-mode exact --numerics strict` (OUT/hex)
#   compare   every value of every history, diag and restart file; exit 1 when one differs or is absent (OUT/compare.json)
#
# CASE is a folder with init.nc, grid.nc (the mesh or static file hex reads), ugwp_oro_data.nc, invariant.nc on a global
# mesh, lbc.*.nc on a region, and case.env:
#   MESH=x1.2562 START=2023-03-31_12:00:00 HOURS=6 DT=720 SUBSTEPS=4 RADT=60 REGION=0
# RRFS44_NATIVE   the build folder rebuild.sh made, WORK/build (native)
# RRFS44_TABLES   the three TEMPO tables, ccn_activate.bin and QNWFA_QNIFA_SIGMA_MONTHLY.dat of the guide's steps 2 and 4
# HEX             the command that runs hex (default woof hex; it may be several words, a card lease first)
set -euo pipefail
WHAT=$1; CASE=$(realpath "$2"); OUT=$(realpath -m "$3"); HERE=$(dirname "$(realpath "$0")")
REGION=0; SUBSTEPS=4; RADT=60
# shellcheck disable=SC1091
. "$CASE/case.env"
REGIONAL=(); [ "$REGION" = 1 ] && REGIONAL=(--limited-area)
case $WHAT in
native)
    : "${RRFS44_NATIVE:?}" "${RRFS44_TABLES:?}"
    N=$OUT/native; rm -rf "$N" "$OUT/deck"; mkdir -p "$OUT"
    python3 "$HERE/make_deck.py" "$OUT/deck" --mesh "$MESH" --start "$START" --hours "$HOURS" --dt "$DT" \
        --substeps "$SUBSTEPS" --radt "$RADT" "${REGIONAL[@]}"
    mkdir "$N"; cp -r "$OUT/deck/." "$N/"
    for f in init.nc invariant.nc ugwp_oro_data.nc; do [ -e "$CASE/$f" ] && ln -s "$CASE/$f" "$N/$f"; done
    for f in "$CASE"/lbc.*.nc; do [ -e "$f" ] && ln -s "$f" "$N/"; done
    for f in "$RRFS44_NATIVE"/src/core_atmosphere/physics/physics_wrf/files/* "$RRFS44_TABLES"/*; do ln -sf "$(realpath "$f")" "$N/"; done
    sha256sum "$RRFS44_NATIVE/atmosphere_model" "$CASE"/*.nc > "$OUT/inputs.sha256"
    ( cd "$N"; ulimit -s unlimited; OMP_NUM_THREADS=1 "$RRFS44_NATIVE/atmosphere_model" > native.stdout.log 2>&1 ) || {
        tail -20 "$N/native.stdout.log" "$N"/log.atmosphere.*.err 2>/dev/null; exit 1; }
    grep -q "Finished running the atmosphere core" "$N/log.atmosphere.0000.out"
    echo "NATIVE-OK $(ls "$N"/history.*.nc | wc -l) history files" ;;
hex)
    N=$OUT/native; H=$OUT/hex; rm -rf "$H"
    MORE=(); [ -e "$CASE/invariant.nc" ] && MORE+=(--stream-input "invariant=$CASE/invariant.nc")
    [ "$REGION" = 1 ] && MORE+=(--lbc-dir "$CASE")
    ${HEX:-gpuwm-hex} forecast --mesh "$MESH" --grid "$CASE/grid.nc" --init "$CASE/init.nc" \
        --physics-namelist "$OUT/deck/namelist.atmosphere" --streams "$OUT/deck/streams.atmosphere" \
        --stream-list-directory "$OUT/deck" --physics-backend mpasphys --physics-pin-set rrfs-44c0849 \
        --orographic-statistics "$CASE/ugwp_oro_data.nc" --hours "$HOURS" --physics-mode exact --numerics strict \
        --no-products --native-physics-tables "$N" --out "$H" "${MORE[@]}" ;;
compare)
    python3 "$HERE/compare_outputs.py" "$OUT/native" "$OUT/hex" "$OUT/compare.json"
    python3 - "$OUT/compare.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"{r['different_words']:,} of {r['words']:,} stored values differ in {len(r['files'])} files"
      + ("" if r['complete'] else "; some files or fields are absent on one side"))
sys.exit(0 if r['complete'] and r['words'] and not r['different_words'] else 1)
PY
    ;;
*) sed -n '2,20p' "$0" >&2; exit 2 ;;
esac

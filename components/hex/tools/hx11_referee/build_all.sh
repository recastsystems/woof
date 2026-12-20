#!/bin/bash
# HX11: build every native referee and fixture the device tests read, from the pinned sources.
#
# usage: build_all.sh OUT [FAMILY...]
#   env MPAS_REF / RRFS_MPAS_REF  pinned source roots (from sources.sh; checked against pins.json first)
#   env HEX_TREE                  the hex tree/ folder whose test harness the fixtures are built for
#   env JOBS                      parallel compile jobs per family (default 2)
# Each family's build_<family>.sh writes OUT/<family>/env.sh and OUT/<family>/receipt.json. This script writes
# OUT/referee.env (every family's exports, in order) and OUT/build.json (each family's rc and wall time).
# A family that fails is recorded and the rest still build: a missing referee leaves its tests skipped by name.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd); shift
: "${MPAS_REF:?set MPAS_REF (sources.sh)}" "${RRFS_MPAS_REF:?set RRFS_MPAS_REF (sources.sh)}" "${HEX_TREE:?set HEX_TREE}"
export MPAS_REF RRFS_MPAS_REF HEX_TREE JOBS=${JOBS:-2}
bash "$HERE/sources.sh" --check "$MPAS_REF" "$RRFS_MPAS_REF" > "$OUT/sources-check.txt" 2>&1 \
  || { echo "sources do not match pins.json; see $OUT/sources-check.txt" >&2; exit 3; }
FAMS=("$@")
if [ ${#FAMS[@]} -eq 0 ]; then
  for f in "$HERE"/build_*.sh; do b=$(basename "$f" .sh); [ "$b" = build_all ] || FAMS+=("${b#build_}"); done
fi
: > "$OUT/referee.env"
echo "{" > "$OUT/build.json"
first=1
for fam in "${FAMS[@]}"; do
  t0=$(date +%s)
  mkdir -p "$OUT/$fam"
  bash "$HERE/build_$fam.sh" "$OUT/$fam" > "$OUT/$fam/build.log" 2>&1
  rc=$?
  [ $first = 1 ] || echo "," >> "$OUT/build.json"; first=0
  printf ' "%s": {"rc": %d, "seconds": %d}' "$fam" "$rc" "$(( $(date +%s) - t0 ))" >> "$OUT/build.json"
  if [ -s "$OUT/$fam/env.sh" ]; then echo "# $fam (rc $rc)" >> "$OUT/referee.env"; cat "$OUT/$fam/env.sh" >> "$OUT/referee.env"; fi
  echo "$fam rc=$rc $(( $(date +%s) - t0 ))s"
done
echo; echo "}" >> "$OUT/build.json"

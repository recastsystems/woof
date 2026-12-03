#!/usr/bin/env bash
# One command: the store replay bench (no card). Keeps and tiles one real hour per shape with `woof hex globe`,
# every tool call timed from its own output, then hashes every store hour file and tile file.
#
#   tools/bench/store_replay/run.sh --engine-bin DIR --hex-tree DIR [--work DIR] [--rows g60,mesh,l127]
#        [--threads 16 | 4,8,16,24] [--label NAME] [--route frame|keep] [--follow] [--hex-args "..."]
#        [--reference LABEL] [--python PY] [--stage tiles [--hours 3]]
#
# --engine-bin  a folder holding rw_mpas_convert, rw_wrfbatch, rw_wxtiles (and rw_mpas_keepplan once it exists)
# --hex-tree    a hex worktree's tree/ (its src/ is the hexcore measured)
# --reference   compare every row's files, byte for byte, with an earlier label's run of the same row and threads
# Results: WORK/results.jsonl (schema store-replay.v1), WORK/<label>/<row>-t<T>/ (calls, hashes.json); a table.
# Runs on a compute node, never the desktop. No card, nothing rented.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ENGINE=; TREE=; WORK=${WORK:-$PWD/store-replay-work}; ROWS=g60; THREADS=16; LABEL=run; REF=; PY=python3; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --engine-bin) ENGINE=$2; shift 2;;
    --hex-tree) TREE=$2; shift 2;;
    --work) WORK=$2; shift 2;;
    --rows) ROWS=$2; shift 2;;
    --threads) THREADS=$2; shift 2;;
    --label) LABEL=$2; shift 2;;
    --reference) REF=$2; shift 2;;
    --python) PY=$2; shift 2;;
    --route) EXTRA+=(--route "$2"); shift 2;;
    --hex-args) EXTRA+=("--hex-args=$2"); shift 2;;
    --follow) EXTRA+=(--follow); shift;;
    --keep) EXTRA+=(--keep); shift;;
    --guard-gib) EXTRA+=(--guard-gib "$2"); shift 2;;
    --stage) EXTRA+=(--stage "$2"); shift 2;;
    --hours) EXTRA+=(--hours "$2"); shift 2;;
    --store) EXTRA+=(--store "$2"); shift 2;;
    --rows-file) EXTRA+=(--rows-file "$2"); shift 2;;
    --basemap) EXTRA+=(--basemap "$2"); shift 2;;
    *) echo "store_replay: unknown option $1" >&2; exit 2;;
  esac
done
[ -n "$ENGINE" ] && [ -n "$TREE" ] || { echo "store_replay: --engine-bin and --hex-tree are required" >&2; exit 2; }
mkdir -p "$WORK"
"$PY" "$HERE/replay.py" --row "$ROWS" --engine-bin "$ENGINE" --hex-tree "$TREE" --work "$WORK" --label "$LABEL" \
    --threads "$THREADS" --python "$PY" "${EXTRA[@]}"
"$PY" "$HERE/summarize.py" "$WORK/results.jsonl" --label "$LABEL" ${REF:+--reference "$REF"}

#!/usr/bin/env bash
# One command: the history replay bench for one frame, every case, three repeats, plus the disk and codec ceilings.
#
#   tools/bench/history_replay/run.sh FRAME.nc GRID.nc WORK [PYTHON]
#
# FRAME  a cuda-history.*.nc history frame (the engine-column route's writer, write_snapshot_netcdf)
# GRID   its mesh grid file (x1.N.grid.nc), for the rank layouts
# WORK   a folder on the disk to measure; the frame's raw words are cached under WORK/cache (once)
# PYTHON an interpreter whose hexcore is the code to measure (default: python3 on PATH)
#
# Environment (all optional):
#   CASES="1:1 8:1 16:2"  ranks:hosts; 16:2 sends the second host's 8 ranks over TCP (loopback here)
#   REPEATS=3
#   CACHE=dir             an existing raw-word cache of FRAME (default WORK/cache/<frame name>)
#   BENCH_ARGS="--max-load 45"   added to every replay (a shared host: wait for its load before each repeat)
#   R1_ARGS="--mapped"           added to the 1-rank case (a host that cannot hold the words as process memory)
#   MULTI_ARGS="--batch-gib 4"   added to the several-rank cases (a host that cannot hold the frame twice)
#   WOOF_HEX_HISTORY_SPOOL      the writer's own knob (default /dev/shm); a folder on the disk when RAM is short
# Results: WORK/results.jsonl (one row per repeat), WORK/ceilings.jsonl, then a table (summarize.py).
set -euo pipefail
FRAME=$1; GRID=$2; WORK=$3; PY=${4:-python3}
HERE=$(cd "$(dirname "$0")" && pwd)
CASES=${CASES:-"1:1 8:1 16:2"}
REPEATS=${REPEATS:-3}
mkdir -p "$WORK"
CACHE=${CACHE:-"$WORK/cache/$(basename "$FRAME" .nc)"}
"$PY" "$HERE/replay.py" --frame "$FRAME" --cache "$CACHE" --grid "$GRID" --ranks 1 --repeats 0 \
    --work "$WORK" --results "$WORK/results.jsonl"
for case in $CASES; do
  ranks=${case%%:*}; hosts=${case##*:}
  if [ "$ranks" = 1 ]; then extra=${R1_ARGS:-}; else extra=${MULTI_ARGS:-}; fi
  # shellcheck disable=SC2086
  "$PY" "$HERE/replay.py" --cache "$CACHE" --grid "$GRID" --ranks "$ranks" --hosts "$hosts" \
      --repeats "$REPEATS" --work "$WORK" --results "$WORK/results.jsonl" ${BENCH_ARGS:-} $extra
done
BYTES=$(stat -c %s "$FRAME")
"$PY" "$HERE/ceilings.py" --cache "$CACHE" --work "$WORK" --results "$WORK/ceilings.jsonl" --file-bytes "$BYTES" \
    --repeats "$REPEATS"
"$PY" "$HERE/summarize.py" "$WORK/results.jsonl"

#!/bin/bash
# Several large-eddy probe runs sharing one card (THROUGHPUT.md).
#
# usage: les_throughput_shared_card.sh N NX NZ PHYSICS WALL_S OUT.jsonl TAG [mps]
#
# Starts N independent `python -m tools.les_throughput probe` processes on
# the current card. They all start timing at the same moment, so their
# timed windows overlap and the sum of their model seconds per wall second
# is what the card did. With "mps" a private CUDA multi-process service is
# started for the set (socket folder under /tmp) and ended afterwards.
# Card memory per process is sampled once a second into OUT.jsonl.smi-TAG-nN.
# Sum the set with: python -m tools.les_throughput summarize OUT.jsonl
set -u
N=$1; NX=$2; NZ=$3; PHYS=$4; WALL=$5; OUT=$6; TAG=$7; MODE=${8:-}
PY=${PYTHON:-python}
if [ "$MODE" = mps ]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/les-throughput-mps-$$ CUDA_MPS_LOG_DIRECTORY=/tmp/les-throughput-mps-log-$$
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  # Foreground daemon, owned by this script (a -d daemon started under a
  # job runner was reaped before any client connected).
  nvidia-cuda-mps-control -f > /dev/null 2>&1 &
  sleep 2
fi
( while true; do
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | sed "s/^/$(date +%s) /"
    sleep 1
  done ) > "$OUT.smi-$TAG-n$N" 2>&1 &
POLL=$!
START=$(( $(date +%s) + 18 + 2 * N ))
pids=()
for i in $(seq 1 "$N"); do
  "$PY" -m tools.les_throughput probe --nx "$NX" --nz "$NZ" --physics "$PHYS" \
    --wall-s "$WALL" --start-at "$START" --tag "$TAG-n$N-p$i" --out "$OUT" > /dev/null &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill "$POLL" 2>/dev/null
if [ "$MODE" = mps ]; then
  echo quit | nvidia-cuda-mps-control
  sleep 1
  rm -rf "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
fi
exit $rc

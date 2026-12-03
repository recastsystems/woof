#!/usr/bin/env bash
# Two-host gather replay over the home LAN: rank 0 and its same-host ranks on THIS host (the RTX 5090 host), the TCP ranks on
# a second host started over ssh.  Usage:
#   lan.sh REMOTE_HOST REMOTE_DIR SLABS_HERE SLABS_THERE RANKS_THERE(csv) PORT LABEL PATH(new|old) [extra run args]
# REMOTE_DIR holds tree/ (src + tools) and venv/ (python with numpy); SLABS_THERE holds the remote ranks' slabs.
set -euo pipefail
remote=$1 rdir=$2 slabs=$3 rslabs=$4 ranks=$5 port=$6 label=$7 path=$8
shift 8
here=$(cd "$(dirname "$0")" && pwd)
bind=$(hostname -I | cut -d' ' -f1)
work=${WORK:-$(dirname "$slabs")}
python=${PYTHON:-python3}
count=$(echo "$ranks" | tr ',' '\n' | wc -l)
log=${LOG:-$work/lan-$label.log}
"$python" "$here/gather_bench.py" run --slabs "$slabs" --work "$work" --tcp-ranks "$count" --bind "$bind" \
    --port "$port" --external --path "$path" --label "$label" "$@" > "$log" 2>&1 &
rank0=$!
for _ in $(seq 1 600); do grep -q tcp_listening "$log" 2>/dev/null && break; kill -0 $rank0 || break; sleep 0.5; done
pids=""
for rank in ${ranks//,/ }; do
  ssh -o BatchMode=yes "$remote" "cd $rdir/tree && PYTHONPATH=$rdir/tree/src $rdir/venv/bin/python tools/bench/gather_replay/gather_bench.py sender --slabs $rslabs --ranks $rank --family tcp --connect $bind:$port ${NAMES:+--names $NAMES}" &
  pids="$pids $!"
done
wait $rank0
rc=$?
for pid in $pids; do wait "$pid" || true; done
grep '^{"path"' "$log" || true
grep 'wire:' "$log" | tail -3 || true
exit $rc

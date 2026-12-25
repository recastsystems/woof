#!/bin/bash
# HX11 device leg: run hex device test files with every card grant and program switch set and the native referees named.
#
# usage: run.sh VENV TREE LIST OUT [ENVFILE...]
#   VENV     a venv holding the woof hex wheel under test and its woof pair
#   TREE     the hex source tree whose tests/ match that wheel (the tree/ folder of the release)
#   LIST     test files, one per line, relative to TREE (blank lines and # comments are skipped)
#   OUT      output folder: junit/<file>.xml, logs/<file>.log, progress.txt, summary.json
#   ENVFILE  env.sh files written by build_*.sh (export VAR=value lines); later files win
# The caller holds the card (pool lease); CUDA_VISIBLE_DEVICES chooses it. One pytest process per file, so a
# crash or hang in one file costs only that file (HX11_FILE_TIMEOUT seconds, default 3600).
set -u
VENV=$(cd "$1" && pwd) TREE=$(cd "$2" && pwd) LIST=$3 OUT=$4; shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/junit" "$OUT/logs" "$OUT/home" "$OUT/tmp"
OUT=$(cd "$OUT" && pwd)
ENVS=()
for e in "$@"; do ENVS+=("$(cd "$(dirname "$e")" && pwd)/$(basename "$e")"); done
GR=$(cat "$HERE/grants.txt" "$HERE/programs.txt" | grep -v '^#' | grep '=' | tr '\n' ' ')
NCARD=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | grep -c .)
[ "$NCARD" -ge 2 ] && GR="$GR HEX_TWO_CARD_GPU=1"
NV=$(find -L "$VENV/lib" -path '*/nvidia/cu13/lib' -type d -print -quit 2>/dev/null)
HP=$(find "$VENV/lib" -path '*/hexcore/libexec/hex_contract_hostprep' -print -quit 2>/dev/null)
TOOLPATH=$VENV/bin:$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin
"$VENV/bin/python" -c 'import importlib.metadata as m;print("recast-woof",m.version("recast-woof"))' > "$OUT/versions.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES%%,*}" >> "$OUT/versions.txt" 2>/dev/null
grep -v '^\s*#' "$LIST" | grep . | while read -r f; do
  n=$(echo "$f" | tr '/' '_')
  [ -s "$OUT/junit/$n.xml" ] && continue
  t0=$(date +%s)
  (
    cd "$TREE" || exit 2
    for e in "${ENVS[@]}"; do . "$e"; done
    # The wheel's installed physics resources (fetch_resources.sh), seen from this run's own HOME: tests that resolve
    # 'physics-resources' (woof hex physics-resources fetch) read HOME/.cache/gpuwm-hex/physics-resources.
    if [ -n "${HX11_PHYSICS_RESOURCES:-}" ]; then
      mkdir -p "$OUT/home/.cache/gpuwm-hex"
      ln -sfn "$HX11_PHYSICS_RESOURCES" "$OUT/home/.cache/gpuwm-hex/physics-resources"
    fi
    exec env HOME="$OUT/home" PATH="$TOOLPATH" TMPDIR="$OUT/tmp" PYTHONPATH="$TREE/tools" \
      WOOF_HEX_CONTRACT_HOSTPREP="$HP" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
      CUPY_CACHE_DIR="$OUT/home/cache/cupy" ${NV:+LD_LIBRARY_PATH=$NV} $GR \
      timeout "${HX11_FILE_TIMEOUT:-3600}" "$VENV/bin/python" -m pytest "$f" -q -p no:cacheprovider \
        -m "gpu and not slow and not network" -rfEs --basetemp="$OUT/tmp/pt-$n" --junitxml="$OUT/junit/$n.xml"
  ) > "$OUT/logs/$n.log" 2>&1
  rc=$?
  echo "$f rc=$rc $(( $(date +%s) - t0 ))s $(tail -1 "$OUT/logs/$n.log" | cut -c1-160)" >> "$OUT/progress.txt"
  chmod -R u+w "$OUT/tmp/pt-$n" 2>/dev/null; rm -rf "$OUT/tmp/pt-$n"
done
"$VENV/bin/python" "$HERE/summarize.py" "$OUT" > "$OUT/summary.json"

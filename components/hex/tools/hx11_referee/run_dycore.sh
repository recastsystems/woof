#!/bin/bash
# HX11 dycore leg: replay every D1 fixture build_dycore.sh wrote, one run.sh folder per fixture.
#
# usage: run_dycore.sh VENV TREE REF OUT
#   REF  the build_dycore.sh output folder; OUT gets synthetic/, subnormal/ and real-NAME-STATE/ run folders
# The synthetic fixture (with its zero-seed-negative companion) serves the options and options_cuda files; the
# subnormal fixture serves the subnormal file; each real fixture serves the two real-column files.
set -u
VENV=$1 TREE=$2 REF=$3 OUT=$4
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
lst() { local f=$OUT/$1.list; shift; printf '%s\n' "$@" > "$f"; echo "$f"; }
"$HERE/run.sh" "$VENV" "$TREE" "$(lst synthetic tests/test_dycore_options_v842.py tests/test_dycore_options_cuda_v842.py)" "$OUT/synthetic" "$REF/env.sh"
"$HERE/run.sh" "$VENV" "$TREE" "$(lst subnormal tests/test_dycore_subnormal_v842.py)" "$OUT/subnormal" "$REF/env-subnormal.sh"
for e in "$REF"/env-real-*.sh; do
  [ -e "$e" ] || continue
  n=$(basename "$e" .sh); n=${n#env-}
  "$HERE/run.sh" "$VENV" "$TREE" "$(lst real tests/test_dycore_real_columns_v842.py tests/test_dycore_real_columns_cuda_v842.py)" "$OUT/$n" "$e"
done
for d in "$OUT"/*/; do
  python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(sys.argv[2], d["totals"], len(d["failed"]))' "$d/summary.json" "$(basename "$d")" 2>/dev/null
done | tee "$OUT/totals.txt"

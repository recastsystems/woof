#!/bin/bash
# G0, the tier-1 battery as the release gate runs it: two legs, the Rust test programs, and the engine tests that
# wait for this package.
#
#   G0_VENV=<venv from test_env.sh>  G0_CUPY_VENV=<venv from HEX_TEST_ENV_CUPY=1 test_env.sh> \
#   G0_ENGINE=<woof checkout at the paired commit>  [G0_LEASE="<card lease command> --"] \
#   bash tools/battery/g0.sh <out-dir>
#
# Leg A  the CPU leg: cpu_files.txt, -m "not gpu and not bigcard and not assets", WOOF_HEX_NO_LOCAL_GPU=1, no
#        CuPy (what a GitHub-hosted runner runs).
# Leg B  the same files and selector in a venv with cupy-cuda13x and torch, with a CUDA card visible (G0_LEASE
#        wraps the command, e.g. a pool runner: "run.sh g0-cupy --vram-mib 4000 --est 1500 --"). The tests that
#        need CuPy or torch only to import, or a small device array, run here instead of skipping.
# Pair   the engine tests in engine_pair_tests.txt, run from G0_ENGINE with this tree's src first on the path, in
#        the CuPy venv: they skip in the engine's own battery ("the hex package gate runs it"), so this is the
#        only place they run.
# Both legs and the pairing get the Rust programs from rust_test_tools.sh (built from G0_ENGINE and rust/).
# The verdict is g0_summary.py over all three junit files: failed in any leg = failed; skipped only when every
# leg skipped it.
#
# THE BREAKAGE THIS PREVENTS: 0.7.1's G0 (3 Dec 2026) ran one CPU leg with no CuPy, no torch and no Rust programs
# exported: about 94 tests skipped for CuPy, 15 for torch, 88 for Rust programs, and 4 engine tests ran nowhere,
# on every gate, while the gate read green.
set -u
out=$(mkdir -p "${1:?usage: g0.sh <out-dir>}" && cd "$1" && pwd)
tree=$(cd "$(dirname "$0")/../.." && pwd)
: "${G0_VENV:?set G0_VENV}" "${G0_CUPY_VENV:?set G0_CUPY_VENV}" "${G0_ENGINE:?set G0_ENGINE}"
lease=${G0_LEASE:-}
jobs_a=${G0_JOBS_A:-8} jobs_b=${G0_JOBS_B:-4}
export TMPDIR=${TMPDIR:-$out/tmp}; mkdir -p "$TMPDIR"
cd "$tree"
git rev-parse HEAD > "$out/head.txt" 2>/dev/null
echo "engine $(git -C "$G0_ENGINE" rev-parse HEAD 2>/dev/null || cat "$G0_ENGINE/.engine-commit" 2>/dev/null)" >> "$out/head.txt"

bash tools/battery/rust_test_tools.sh "$G0_ENGINE" "$out/rust" > "$out/rust.txt" 2>&1
echo "rust_test_tools rc $?" >> "$out/rust.txt"
. "$out/rust/g0-rust-env.sh"

files=$(grep -v '^#' tools/battery/cpu_files.txt | grep -v '^$')
sel="not gpu and not bigcard and not assets"
xd() { "$1/bin/python" -c "import xdist" 2>/dev/null && echo "-n $2"; }  # parallel only where pytest-xdist is installed

# Leg B starts first and waits for its card while leg A runs. Each leg has its own temporary root: two pytest
# sessions under one root number their folders from one counter and prune each other's.
tmp0=$TMPDIR; mkdir -p "$tmp0/legA" "$tmp0/legB"
: > "$out/legB.txt"
"$G0_CUPY_VENV/bin/python" -c "import cupy, torch" 2>/dev/null \
    || echo "leg B: cupy or torch does not import in $G0_CUPY_VENV" >> "$out/legB.txt"
( $lease env -u WOOF_HEX_NO_LOCAL_GPU -u GPUWM_NO_LOCAL_GPU TMPDIR="$tmp0/legB" timeout 5400 nice -n 10 \
    "$G0_CUPY_VENV/bin/python" -m pytest -q -rs -p no:cacheprovider $(xd "$G0_CUPY_VENV" "$jobs_b") -m "$sel" \
    --junitxml="$out/legB.junit.xml" $files >> "$out/legB.txt" 2>&1; echo "exit $?" >> "$out/legB.txt" ) &
legb=$!

TMPDIR="$tmp0/legA" WOOF_HEX_NO_LOCAL_GPU=1 timeout 5400 nice -n 10 "$G0_VENV/bin/python" -m pytest -q -rs \
    -p no:cacheprovider $(xd "$G0_VENV" "$jobs_a") -m "$sel" --junitxml="$out/legA.junit.xml" $files > "$out/legA.txt" 2>&1
echo "exit $?" >> "$out/legA.txt"
wait $legb

pair=$(grep -v '^#' tools/battery/engine_pair_tests.txt | grep -v '^$')
(cd "$G0_ENGINE" && PYTHONPATH="$tree/src:$G0_ENGINE" timeout 1800 "$G0_CUPY_VENV/bin/python" -m pytest -q -rs \
    -p no:cacheprovider --junitxml="$out/pair.junit.xml" $pair) > "$out/pair.txt" 2>&1
echo "exit $?" >> "$out/pair.txt"

"$G0_VENV/bin/python" tools/battery/g0_summary.py "$out/legA.junit.xml" "$out/legB.junit.xml" "$out/pair.junit.xml" \
    --json "$out/g0.json" > "$out/g0.txt" 2>&1
rc=$?
cat "$out/g0.txt" | head -12
exit $rc

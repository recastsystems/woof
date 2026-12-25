#!/bin/bash
# HX11 referees, "columns" family: the MM5 surface layer, the mixed-layer ocean and the cloud, potential-vorticity and
# sounding diagnostics, MPAS-A's own Fortran as libraries.
#
# usage: build_columns.sh OUT
#   env MPAS_REF   pinned MPAS-A v8.4.2 tree (f34984b2) with its externals
#       HEX_TREE   the hex tree/ folder whose tests/ hold the harness (the tree under test)
#       PYTHON     a python with numpy, woof and the tree's own requirements
#       JOBS       make jobs (default 2)
# Writes OUT/surface, OUT/ocean, OUT/diagnostics, OUT/env.sh (paths relative to its folder) and OUT/receipt.json. The two tests that hold
# a port inside the native physics library take that library from the physics family, whose env.sh is read first.
#
# THE BREAKAGE THIS PREVENTS (21 Dec 2026): no part of the kit built these, so 172 comparisons of the card list
# (tests/test_sfclay_mm5_v842.py, tests/test_mpas_oml_v842.py, tests/test_mpasdiag_v842.py) were left out of every release's card run.
set -euo pipefail
OUT=$(realpath -m "${1:?usage: build_columns.sh OUT}")
: "${MPAS_REF:?}" "${HEX_TREE:?}"
PYTHON=${PYTHON:-python3} JOBS=${JOBS:-2} HERE=$(cd "$(dirname "$0")" && pwd)
T=$(realpath "$HEX_TREE")/tests M=$(realpath "$MPAS_REF")
export PYTHONPATH="$(dirname "$T")/src:$T${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES=
rm -rf "$OUT/surface" "$OUT/ocean" "$OUT/diagnostics"; mkdir -p "$OUT"; cd "$OUT"
"$PYTHON" "$T/sfclay_mm5_oracle/prepare.py" --source "$M" --output "$OUT/surface"
"$PYTHON" "$T/oml_native_oracle.py" --source "$M" --output "$OUT/ocean"
"$PYTHON" "$HERE/physics/diagnostics_replay.py" "$M" "$OUT/diagnostics"
make -C "$OUT/diagnostics" reference.so > "$OUT/diagnostics/build.log" 2>&1 || { tail -n 20 "$OUT/diagnostics/build.log" >&2; exit 1; }
for part in surface ocean; do
  sed -i 's/ --coverage//g; s/ -fdump-tree-[a-z]*//g' "$part/Makefile"      # the libraries, without coverage files
  make -C "$part" -j"$JOBS" > "$part/build.log" 2>&1 || { tail -n 20 "$part/build.log" >&2; exit 1; }
  rm -f "$part"/*.o "$part"/*.mod
done
cat > env.sh <<'ENV'
_d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export MPAS_MM5_ORACLE=$_d/surface MPAS_OML_ORACLE=$_d/ocean/liboml_oracle.so
export MPAS_DIAG_REFERENCE=$_d/diagnostics/reference.so
if [ -n "${MPAS_NATIVE_LIBRARY:-}" ]; then
  export MPAS_MM5_NATIVE_LIBRARY=$MPAS_NATIVE_LIBRARY MPAS_OML_NATIVE_LIBRARY=$MPAS_NATIVE_LIBRARY
fi
ENV
"$PYTHON" - "$OUT" <<'PY'
import hashlib, json, pathlib, subprocess, sys
out = pathlib.Path(sys.argv[1])
products = ["surface/liboracle.so", "surface/libhost.so", "ocean/liboml_oracle.so", "ocean/liboml_witness.so",
            "ocean/liboml_shared_math_witness.so", "diagnostics/reference.so"]
rec = {"schema": "gpuwm-hex.hx11-referee/v1", "family": "columns",
       "toolchain": subprocess.run(["gfortran", "--version"], capture_output=True, text=True).stdout.splitlines()[:1],
       "outputs": {p: hashlib.sha256((out / p).read_bytes()).hexdigest() for p in products}}
(out / "receipt.json").write_text(json.dumps(rec, indent=1) + "\n")
PY
echo BUILD-COLUMNS-OK

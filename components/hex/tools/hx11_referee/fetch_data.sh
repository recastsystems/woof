#!/bin/bash
# HX11 test data: public MPAS meshes, each checked against its pin, and the variables naming the wheel's helpers.
#
# usage: fetch_data.sh OUT
#   env HEX_TREE  the hex tree/ folder under test (its pins are read from it)
#       PYTHON    the venv python holding the woof hex wheel under test and its woof pair
#       X1_2562_STATIC  optional: an x1.2562.static.nc to place beside the grid (checked against the tree's pin)
# Writes OUT/meshes/<mesh>/..., OUT/env.sh (paths relative to its own
# folder) and OUT/receipt.json. Nothing here is committed; the data comes from its public source every time.
set -euo pipefail
OUT=$(realpath -m "${1:?usage: fetch_data.sh OUT}")
: "${HEX_TREE:?}" "${PYTHON:?}"
TREE=$(realpath "$HEX_TREE")
mkdir -p "$OUT/meshes" && cd "$OUT"
BASE=https://www2.mmm.ucar.edu/projects/mpas/atmosphere_meshes
sha() { sha256sum "$1" | cut -d' ' -f1; }

# x1.40962 (120 km): archive and grid pinned in the package's own global-runs registry
read -r A40 G40 < <("$PYTHON" -c 'import json,sys;m=json.load(open(sys.argv[1]))["meshes"]["x1.40962"];print(m["archive_sha256"],m["grid_sha256"])' "$TREE/src/hexcore/data/global-runs.v1.json")
mkdir -p meshes/x1.40962 && cd meshes/x1.40962
[ "$(sha x1.40962.grid.nc 2>/dev/null)" = "$G40" ] || {
  curl -fsSL -o x1.40962.tar.gz "$BASE/x1.40962.tar.gz"
  [ "$(sha x1.40962.tar.gz)" = "$A40" ] || { echo "x1.40962.tar.gz differs from the registry pin" >&2; exit 3; }
  tar -xzf x1.40962.tar.gz x1.40962.grid.nc && rm -f x1.40962.tar.gz
  [ "$(sha x1.40962.grid.nc)" = "$G40" ] || { echo "x1.40962.grid.nc differs from the registry pin" >&2; exit 3; }
}
cd "$OUT"

# x1.2562 (480 km): the grid pinned in tools/run_real_gfs_cuda_forecast.py; the static only when supplied
read -r G25 S25 < <("$PYTHON" - "$TREE/tools/run_real_gfs_cuda_forecast.py" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
pick = lambda k: re.search(k + r'"\s*:\s*InputPin\(\s*"[^"]+",\s*[\d_]+,\s*"([0-9a-f]{64})"', t).group(1)
print(pick("x1_2562_grid"), pick("x1_2562_static"))
PY
)
mkdir -p meshes/x1.2562 && cd meshes/x1.2562
[ "$(sha x1.2562.grid.nc 2>/dev/null)" = "$G25" ] || {
  curl -fsSL -o x1.2562.tar.gz "$BASE/x1.2562.tar.gz"
  tar -xzf x1.2562.tar.gz x1.2562.grid.nc && rm -f x1.2562.tar.gz
  [ "$(sha x1.2562.grid.nc)" = "$G25" ] || { echo "x1.2562.grid.nc differs from the tree's pin" >&2; exit 3; }
}
STATIC=absent
if [ -n "${X1_2562_STATIC:-}" ]; then
  [ "$(sha "$X1_2562_STATIC")" = "$S25" ] || { echo "X1_2562_STATIC differs from the tree's pin $S25" >&2; exit 3; }
  cp "$X1_2562_STATIC" x1.2562.static.nc; STATIC=pinned
fi
cd "$OUT"

# env.sh: the mesh search path; the x1.2562 pair when its static is supplied; and the helpers the wheel bundles.
# tests/conftest.py puts the tree's own src/ first, and a source tree's woof/hex/libexec holds no helper, so a test
# run finds them only by variable: each is named from the wheel under test ($VENV, set by run.sh), so the run uses
# the exact bytes that release ships.
"$PYTHON" - "$STATIC" <<'PY' > env.sh
import sys
from woof.hex import engines
static = sys.argv[1]
print('_d=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)')
print('export WOOF_HEX_AD_MESH_PATH=$_d/meshes')
if static == "pinned":
    print('# tools/run_cuda_v841_numeric_ruler.py reads TREE/data/meshes/x1.2562; run.sh runs inside TREE')
    print('[ -e data/meshes/x1.2562 ] || { mkdir -p data/meshes && ln -s "$_d/meshes/x1.2562" data/meshes/x1.2562; }')
print('_lx=$(ls -d "${VENV:?run.sh sets VENV}"/lib/python3*/site-packages/hexcore/libexec 2>/dev/null | head -1)')
for spec in engines.ENGINES:
    if spec.env_names:
        print(f'[ -x "$_lx/{spec.name}" ] && export {spec.env_names[0]}=$_lx/{spec.name}')
PY
"$PYTHON" - "$OUT" "$STATIC" "$A40" "$G40" "$G25" "$S25" <<'PY'
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
rec = {"schema": "gpuwm-hex.hx11-referee/v1", "family": "data",
       "meshes": {p.relative_to(out).as_posix(): h(p) for p in sorted(out.glob("meshes/*/*.nc"))},
       "pins": {"x1.40962.tar.gz": sys.argv[3], "x1.40962.grid.nc": sys.argv[4], "x1.2562.grid.nc": sys.argv[5],
                "x1.2562.static.nc": sys.argv[6]},
       "x1.2562.static": sys.argv[2],
       "env": (out / "env.sh").read_text().splitlines()}
(out / "receipt.json").write_text(json.dumps(rec, indent=1) + "\n")
print(json.dumps({k: rec[k] for k in ("meshes", "x1.2562.static")}, indent=1))
PY
echo FETCH-DATA-OK

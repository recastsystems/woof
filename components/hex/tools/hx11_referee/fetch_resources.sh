#!/bin/bash
# HX11: fetch the wheel's own physics resources (woof hex physics-resources fetch) into OUT and name them for the
# device tests: MPAS_RRTMG_SW_PACKET (the packet's rrtmg_sw entry with absolute paths: the aerosol-pass test hands it
# to load_shortwave_resources unchanged), MPAS_RRTMG_SW_TABLES_BRIDGE (its SW decoder), MPAS_LW_TABLE_ASSET and
# MPAS_LW_TABLE_DECODER (its rrtmg_lw entry). Run once per wheel under test.  usage: fetch_resources.sh VENV OUT
set -euo pipefail
VENV=$(cd "$1" && pwd); mkdir -p "$2"; OUT=$(cd "$2" && pwd -P)
( cd "$OUT" && env -i HOME="$OUT/home" PATH="$VENV/bin:/usr/bin:/bin" TMPDIR="${TMPDIR:-/tmp}" \
    "$VENV/bin/gpuwm-hex" physics-resources fetch > fetch.json 2> fetch.err )
"$VENV/bin/python" - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1]).resolve()
packet = pathlib.Path(json.loads((out / "fetch.json").read_text())["resources"]["physics-resources"]["path"]).resolve()
doc = json.loads(packet.read_text())
lw, sw = doc["rrtmg_lw"], doc["rrtmg_sw"]
rel = lambda p: str((packet.parent / p).resolve().relative_to(out))
def anchor(node):
    if isinstance(node, dict):
        return {k: ("@ROOT@/" + rel(v) if k in ("path", "cache_root") else anchor(v)) for k, v in node.items()}
    return node
(out / "rrtmg-sw-entry.template.json").write_text(json.dumps({"rrtmg_sw": anchor(sw)}, indent=1) + "\n")
(out / "env.sh").write_text(
    "# HX11 physics resources (fetch_resources.sh); paths follow this file's folder\n"
    '_hx11_res=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)\n'
    'sed "s#@ROOT@#$_hx11_res#g" "$_hx11_res/rrtmg-sw-entry.template.json" > "$_hx11_res/rrtmg-sw-entry.json"\n'
    "export MPAS_RRTMG_SW_PACKET=$_hx11_res/rrtmg-sw-entry.json\n"
    "export HX11_PHYSICS_RESOURCES=$_hx11_res/home/.cache/gpuwm-hex/physics-resources\n"
    f"export MPAS_RRTMG_SW_TABLES_BRIDGE=$_hx11_res/{rel(sw['decoder']['path'])}\n"
    f"export MPAS_LW_TABLE_ASSET=$_hx11_res/{rel(lw['table']['path'])}\n"
    f"export MPAS_LW_TABLE_DECODER=$_hx11_res/{rel(lw['decoder']['path'])}\n")
print((out / "env.sh").read_text())
PY

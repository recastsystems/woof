#!/usr/bin/env bash
# Rebuild using a private copy of the sources make_ref.sh fetched, each checked against its pin.
# Usage: rebuild.sh REF NEW_WORK atmosphere|init_atmosphere      (make REF first with make_ref.sh REF)
set -euo pipefail
REF=$(realpath "$1")
WORK=$(realpath -m "$2")
CORE=$3
HERE=$(dirname "$(realpath "$0")")
mkdir -p "$WORK/input/src"
python3 - "$REF" "$WORK/input" <<'PY'
import json,shutil,subprocess,sys
from pathlib import Path
ref,dst=map(Path,sys.argv[1:])
pins=json.loads((ref/'SOURCE-PINS.json').read_text())
def at(folder,commit):
    head=subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()
    if head!=commit: raise SystemExit(f'rebuild.sh: {folder} is at {head}, not the pin {commit}')
# A copy, not a clone: the model's checkout holds no Noah-MP blobs, and a clone of it would ask for them.
shutil.copytree(ref/'src/MPAS-Model',dst/'src/MPAS-Model',symlinks=True)
at(dst/'src/MPAS-Model',pins['model_commit'])
for row in pins['submodules']:
    at(dst/'src/MPAS-Model'/row['path'],row['commit'])
if 'mpas_data_commit' in pins and (ref/'MPAS-Data').is_dir():
    shutil.copytree(ref/'MPAS-Data',dst/'MPAS-Data',symlinks=True)
    at(dst/'MPAS-Data',pins['mpas_data_commit'])
shutil.copy2(ref/'SOURCE-PINS.json',dst/'SOURCE-PINS.json')
PY
bash "$HERE/build.sh" "$WORK/input" "$WORK/build" "$CORE"

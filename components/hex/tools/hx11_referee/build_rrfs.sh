#!/bin/bash
# HX11: the RRFS-fork referees the device tests replay against (test-only; nothing here ships).
#
# usage: build_rrfs.sh OUT
#   env RRFS_MPAS_REF   the pinned fork checkout (RRFSx/MPAS-Model 1d6e370e, submodules initialised; physics_noahmp
#                       may be absent and is never read)
#       HEX_TREE        the hex tree whose tests/ will be run
#       PYTHON          a python with the woof hex under test (default python3), JOBS (default 3)
# Writes OUT/<module>-oracle/{oracle.f90,oracle.so}, OUT/record-bridge/bridge.so, OUT/validate-base/,
# OUT/env.sh (relocatable) and OUT/receipt.json.
# Oracle bodies are extracted from the fork's own dynamics source, checked byte-for-byte against the pinned git
# object, and compiled with strict GNU flags. Licence: MPAS dynamics is BSD; physics_noahmp (Noah-MP v5, UCAR terms)
# is never opened; stochastic_physics (LGPL) is not in the fork at this pin and the build refuses if it appears.
set -euo pipefail
OUT=$(realpath -m "${1:?OUT required}")
: "${RRFS_MPAS_REF:?RRFS_MPAS_REF must name the pinned fork checkout}" "${HEX_TREE:?HEX_TREE must name the hex tree}"
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
pin() { python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));[d:=d[k] for k in sys.argv[2:]];print(d)' "$HERE/rrfs/pins.json" "$@"; }
PIN=$(pin rrfs_fork commit)
[ "$(git -C "$RRFS_MPAS_REF" rev-parse HEAD)" = "$PIN" ] || { echo "fork is not at $PIN" >&2; exit 2; }
if git -C "$RRFS_MPAS_REF" ls-files | grep -qi 'stochastic_physics'; then
  echo "refused: the fork carries stochastic_physics (LGPL); this kit does not build it" >&2; exit 3
fi
rm -rf "$OUT"; mkdir -p "$OUT/receipts"
export RRFS_NATIVE_WORK="$OUT/work" RRFS_MPAS_SOURCE=$(realpath "$RRFS_MPAS_REF")
t0=$(date +%s)
# 1. fork dynamics oracles
MODULES="acoustic transport dynamics damping deformation connectivity"
for m in $MODULES; do
  PYTHONPATH="$HEX_TREE/tests/rrfs_native" python3 "$HERE/rrfs/prepare_${m}_oracle.py"
  if [ "$m" = dynamics ]; then
    # The extracted dyn_tend horizontal path reads a local before it is set when horizontal mixing is off
    # (case: mixing off, cam 0, visc 0, vertical 0.07, full). Under the strict flags alone the native words then
    # change from run to run, while the hex words never do (16 runs, one hash). Zeroing locals makes the referee
    # deterministic; with it the native words equal the hex words on every repeat. Recorded in
    # receipts/dynamics-flags.txt.
    sed -i "s/-fPIC -cpp/-fPIC -finit-local-zero -cpp/" "$OUT/work/scratch/${m}-oracle/Makefile"
    grep -o "gfortran.*" "$OUT/work/scratch/${m}-oracle/Makefile" > "$OUT/receipts/dynamics-flags.txt"
  fi
  nice -n 10 make -j"${JOBS:-3}" -C "$OUT/work/scratch/${m}-oracle" > "$OUT/receipts/${m}-build.log" 2>&1
  mkdir -p "$OUT/${m}-oracle"
  cp "$OUT/work/scratch/${m}-oracle/oracle.f90" "$OUT/work/scratch/${m}-oracle/oracle.so" "$OUT/${m}-oracle/"
done
cp "$OUT/work/receipts/"*.json "$OUT/receipts/"
rm -rf "$OUT/work"
# 2. the record bridge (the tree writes its own bridge source; built as a cdylib)
(cd "$HEX_TREE" && PYTHONPATH="src:tests" "$PY" tests/rrfs_driver_dump_replay.py --prepare "$OUT/record-bridge") > "$OUT/receipts/bridge-prepare.log" 2>&1
nice -n 10 make -C "$OUT/record-bridge" > "$OUT/receipts/bridge-build.log" 2>&1
# 2b. the fork's driver arithmetic (selector control, tendency coupling, number carriers) and its alarm clock and reset
for part in numeric alarm; do
  RRFS_MPAS_REF=$RRFS_MPAS_SOURCE JOBS=${JOBS:-3} "$PY" "$HERE/physics/${part}_rrfs.py" "$OUT/driver-$part" \
    > "$OUT/receipts/driver-$part-build.log" 2>&1
done
# 3. the column-parallel validate base (published woof hex 0.4.9, by sha256)
VB=$OUT/work-vb; mkdir -p "$VB" "$OUT/validate-base"
WHEEL=$(pin validate_base wheel)
python3 -m pip download -q --no-deps -d "$VB" "woof hex==$(pin validate_base version)"
echo "$(pin validate_base sha256)  $VB/$WHEEL" | sha256sum -c --quiet
for f in woof/hex/cuda_dynamics_v841.py woof/hex/cuda_physics_prep_v841.py; do
  unzip -p "$VB/$WHEEL" "$f" > "$OUT/validate-base/$(basename "$f")"
done
rm -rf "$VB"
# No RRFS_DRIVER_INTERFACE_BANK: the only sealed MPAS_to_physics capture was taken from a native fork build that
# contained Noah-MP v5, and HX11 uses no fixture captured from a build it did not make with the Noah-MP stub
# (rrfs/pins.json, interface_bank). tests/test_mpasphys_interface_rrfs.py skips by name without it.
cat > "$OUT/env.sh" <<'ENV'
# HX11 RRFS-fork referees; source this file. Paths are taken from this file's own folder.
_hx11_rrfs=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export RRFS_ACOUSTIC_ORACLE=$_hx11_rrfs/acoustic-oracle/oracle.so
export RRFS_TRANSPORT_ORACLE=$_hx11_rrfs/transport-oracle/oracle.so
export RRFS_DYNAMICS_ORACLE=$_hx11_rrfs/dynamics-oracle/oracle.so
export RRFS_DAMPING_ORACLE=$_hx11_rrfs/damping-oracle/oracle.so
export RRFS_DEFORMATION_ORACLE=$_hx11_rrfs/deformation-oracle/oracle.so
export RRFS_CONNECTIVITY_ORACLE=$_hx11_rrfs/connectivity-oracle/oracle.so
export RRFS_DRIVER_RECORD_LIBRARY=$_hx11_rrfs/record-bridge/bridge.so
export RRFS_PHYSICS_REFERENCE_DIR=$_hx11_rrfs/driver-numeric
export RRFS_ALARM_REFERENCE_DIR=$_hx11_rrfs/driver-alarm
export RRFS_VALIDATE_BASE_SRC=$_hx11_rrfs/validate-base
# The fork dycore's Rust bridges come bundled in the wheel under test (woof/hex/libexec). tests/conftest.py puts the
# tree's src first, where libexec does not exist, so name them from the venv run.sh is running (VENV).
_hx11_lx=$(ls -d "${VENV:-/nonexistent}"/lib/python3*/site-packages/hexcore/libexec 2>/dev/null | head -1)
for _b in connectivity damping deformation; do
  _B=$(echo "$_b" | tr a-z A-Z)
  [ -x "$_hx11_lx/rw_mpas_rrfs_$_b" ] && export RW_MPAS_RRFS_$_B=$_hx11_lx/rw_mpas_rrfs_$_b
done
ENV
python3 - "$OUT" "$RRFS_MPAS_SOURCE" "$PIN" "$(( $(date +%s) - t0 ))" "$MODULES" <<'PY'
import hashlib, json, subprocess, sys, pathlib
out, ref, pin, secs, mods = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5].split()
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
sub = subprocess.run(["git", "-C", ref, "submodule", "status", "--recursive"], capture_output=True, text=True).stdout.split("\n")
src = "src/core_atmosphere/dynamics/mpas_atm_time_integration.F"
outs = {f"{m}-oracle/{n}": sha(out / f"{m}-oracle" / n) for m in mods for n in ("oracle.f90", "oracle.so")}
outs.update({f"record-bridge/{n}": sha(out / "record-bridge" / n) for n in ("bridge.rs", "bridge.so")})
outs.update({n: sha(out / n) for n in ("driver-numeric/librrfs.so", "driver-numeric/libnumbers.so",
                                        "driver-alarm/libclock.so", "driver-alarm/libreset.so")})
outs.update({f"validate-base/{p.name}": sha(p) for p in sorted((out / "validate-base").glob("*.py"))})
rec = {"schema": "hx11.referee/v1", "family": "rrfs", "fork_commit": pin,
       "physics_noahmp_on_disk": (pathlib.Path(ref) / "src/core_atmosphere/physics/physics_noahmp").exists(),
       "submodules": [s.strip() for s in sub if s.strip()],
       "upstream_files": {src: sha(pathlib.Path(ref) / src)},
       "compilers": [subprocess.run([c, "--version"], capture_output=True, text=True).stdout.splitlines()[0] for c in ("gfortran", "rustc")],
       "build_seconds": secs, "outputs": outs,
       "interface_bank": None}
for p in sorted((out / "receipts").glob("*-source.json")):
    rec.setdefault("extracted", {})[p.name] = json.loads(p.read_text())
(out / "receipt.json").write_text(json.dumps(rec, indent=1) + "\n")
PY
echo "built in $OUT"

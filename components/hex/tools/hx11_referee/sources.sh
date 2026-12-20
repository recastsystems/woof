#!/bin/bash
# HX11: provide the pinned upstream sources the referees build from, without Noah-MP v5.
#
# usage: sources.sh DEST            fetch MPAS-A v8.4.2 (+ MMM-physics, UGWP, MPAS-Data tables) and the RRFS fork by commit
#        sources.sh --check MPAS_REF RRFS_MPAS_REF   verify existing clones against pins.json instead
# Prints the two export lines (MPAS_REF=..., RRFS_MPAS_REF=...) and writes DEST/sources.json.
# The sparse checkout leaves src/core_atmosphere/physics/physics_noahmp out of both trees (UCAR terms forbid selling
# any work that contains Noah-MP v5): it is never on disk, never read and never compiled.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
pin() { python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d[sys.argv[2]][sys.argv[3]])' "$HERE/pins.json" "$1" "$2"; }
NOAHMP=src/core_atmosphere/physics/physics_noahmp

check_tree() {  # check_tree ROOT COMMIT NAME
  local got; got=$(git -C "$1" rev-parse HEAD)
  [ "$got" = "$2" ] || { echo "$3 at $1 is $got, pinned $2" >&2; exit 3; }
  if [ -n "$(git -C "$1" status --porcelain --untracked-files=no -- . ":(exclude)$NOAHMP" 2>/dev/null)" ]; then
    echo "$3 at $1 has local changes" >&2; exit 3
  fi
}

digest() {  # digest ROOT : the src_digest of pins.json
  (cd "$1" && find src -type f -not -path '*/.git/*' -not -name .git -not -path "$NOAHMP/*" | LC_ALL=C sort \
     | xargs -d '\n' sha256sum | sha256sum | cut -c1-64)
}
check_digest() {  # check_digest ROOT KEY NAME
  local got want; got=$(digest "$1"); want=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]]["src_digest"]["sha256"])' "$HERE/pins.json" "$2")
  [ "$got" = "$want" ] || { echo "$3 at $1: src digest $got, pinned $want" >&2; exit 3; }
  echo "$3 src digest $got matches the pin"
}

if [ "${1:-}" = "--check" ]; then
  M=$2 R=$3
  check_tree "$M" "$(pin mpas commit)" MPAS-A
  check_tree "$M/$(pin mmm_physics path)" "$(pin mmm_physics commit)" MMM-physics
  check_tree "$M/$(pin ugwp path)" "$(pin ugwp commit)" UGWP
  check_tree "$R" "$(pin rrfs_fork commit)" "RRFS fork"
  git -C "$R" submodule status --recursive | sed 's/^/rrfs submodule /'
  check_digest "$M" mpas MPAS-A >&2
  check_digest "$R" rrfs_fork "RRFS fork" >&2
  echo "export MPAS_REF=$M"; echo "export RRFS_MPAS_REF=$R"
  exit 0
fi

D=$(mkdir -p "$1" && cd "$1" && pwd)
sparse_clone() {  # sparse_clone URL COMMIT DIR : a checkout of COMMIT with physics_noahmp never materialised
  local url=$1 commit=$2 dir=$3
  if [ ! -d "$dir/.git" ]; then
    git clone -q --filter=blob:none --no-checkout "$url" "$dir"
  fi
  git -C "$dir" sparse-checkout set --no-cone '/*' "!/$NOAHMP/"
  git -C "$dir" fetch -q origin "$commit" 2>/dev/null || true
  git -C "$dir" -c advice.detachedHead=false checkout -q "$commit"
  [ ! -e "$dir/$NOAHMP" ] || { echo "$dir/$NOAHMP is on disk; refusing" >&2; exit 4; }
}
plain_clone() {  # plain_clone URL COMMIT DIR
  [ -d "$3/.git" ] || git clone -q --filter=blob:none --no-checkout "$1" "$3"
  git -C "$3" fetch -q origin "$2" 2>/dev/null || true
  git -C "$3" -c advice.detachedHead=false checkout -q "$2"
}

M=$D/MPAS-Model-v8.4.2
sparse_clone "$(pin mpas url)" "$(pin mpas commit)" "$M"
plain_clone "$(pin mmm_physics url)" "$(pin mmm_physics commit)" "$M/$(pin mmm_physics path)"
plain_clone "$(pin ugwp url)" "$(pin ugwp commit)" "$M/$(pin ugwp path)"
plain_clone "$(pin mpas_data url)" "$(pin mpas_data commit)" "$D/MPAS-Data"
mkdir -p "$M/$(pin mpas_data path)"
cp --update=none "$D/MPAS-Data/$(pin mpas_data from)"/* "$M/$(pin mpas_data path)/"

R=$D/MPAS-Model-rrfs
sparse_clone "$(pin rrfs_fork url)" "$(pin rrfs_fork commit)" "$R"
git -C "$R" submodule update -q --init --recursive --filter=blob:none

check_digest "$M" mpas MPAS-A >&2
check_digest "$R" rrfs_fork "RRFS fork" >&2
python3 - "$D" "$M" "$R" <<'PY'
import json, subprocess, sys
d, m, r = sys.argv[1:]
head = lambda p: subprocess.run(["git", "-C", p, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
subs = subprocess.run(["git", "-C", r, "submodule", "status", "--recursive"], capture_output=True, text=True).stdout.split("\n")
json.dump({"mpas": head(m), "rrfs_fork": head(r), "rrfs_submodules": [s.strip() for s in subs if s.strip()],
           "physics_noahmp_on_disk": False}, open(d + "/sources.json", "w"), indent=1)
PY
echo "export MPAS_REF=$M"; echo "export RRFS_MPAS_REF=$R"

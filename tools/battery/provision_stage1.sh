#!/usr/bin/env bash
# Provision a Linux checkout for the release's stage 1 the way CI's Linux leg does (.github/workflows/ci.yml,
# job "the CPU-runnable estate"), so stage 1 means the same on every node.
#
# THE BREAKAGE THIS PREVENTS
#   Stage 1's Linux selection runs the native integration tests (stage1_native_files.txt names each file's
#   artifact). Without the native estate built from the tree under test, woof finds nothing, or finds older
#   copies under ~/.woof/bridges, and stage 1 reads hundreds of reds that say nothing about the tree: on a development machine
#   at 3.0.8 candidate 034eb68f88, 365 of 382 reds were unbuilt or stale native libraries and 15 were Thompson
#   tables never staged. A node that sets CARGO_TARGET_DIR builds the libraries where woof does not look, which
#   is the same failure.
#
# WHAT IT DOES (CI's steps, in order)
#   1. .github/actions/build-native: cargo build --release --locked --offline, toolchain 1.94.0, in each workspace
#      it names, into the workspace's own target/ (CARGO_TARGET_DIR is cleared for it).
#   2. woof fetch-tables: the declared external Thompson tables, pin-checked by the rw_fetch just built.
#
# usage: tools/battery/provision_stage1.sh [PYTHON]     (from anywhere; it works on the tree that holds it)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${1:-python}"
TOOLCHAIN=1.94.0
cd "$ROOT"
mapfile -t WORKSPACES < <(sed -n 's/^ *for workspace in \(.*\); do$/\1/p' .github/actions/build-native/action.yml | tr ' ' '\n')
if [ "${#WORKSPACES[@]}" -eq 0 ]; then
  echo "provision_stage1: could not read the workspace list from .github/actions/build-native/action.yml" >&2
  exit 2
fi
RUSTUP="$(command -v rustup || echo "$HOME/.cargo/bin/rustup")"
"$RUSTUP" run "$TOOLCHAIN" rustc --version
for workspace in "${WORKSPACES[@]}"; do
  echo "provision_stage1: building $workspace"
  (cd "$workspace" && env -u CARGO_TARGET_DIR "$RUSTUP" run "$TOOLCHAIN" cargo build --release --locked --offline)
done
GPUWM_NO_LOCAL_GPU=1 "$PY" -m woof.cli fetch-tables
"$PY" -m tools.battery.native_abi_preflight --tree "$ROOT" --check-env --require-nonempty
echo "provision_stage1: done (${WORKSPACES[*]}; Thompson tables staged; native ELF ABI verified)"

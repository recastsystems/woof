#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reproducibly extract, generate, and compile MYNN-EDMF v6.1.1 derivative modules.
#   usage: build_v611.sh <out_dir> <libnvrtc.so.13> [arch=sm_120] [extra gen_whole.py flags...]
# Default extra flags: --freeze none --l2-quot exact --frame inline1
# (pass --freeze closure for the closure-frozen build).
# Host memory: the compile (p3-mynn build, three NVRTC modules one after another) peaked at 29,807,940 KiB
# resident and took 8 min wall on 3 Dec 2026 (NVRTC 13.4.92, sm_120, default flags, generated source sha256
# 3d285f13...); it was killed on a 30 GB host. Run it on a host with about 32 GiB free.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"   # the repository root: HERE is tree/ad/phys/mynn
OUT="${1:?out_dir}"
NVRTC="${2:?libnvrtc.so.13}"
ARCH="${3:-sm_120}"
shift $(( $# >= 3 ? 3 : $# ))
if [ "$#" -eq 0 ]; then
  FLAGS=(--freeze none --l2-quot exact --frame inline1)
else
  FLAGS=("$@")
fi
PY="${ENGINE_PY:-python3}"
mkdir -p "$OUT/cubins"
SRC="$OUT/bl_mynnedmf_v611.cu"
PYTHONPATH="$REPO/tree/src" "$PY" - <<PYEOF
import hashlib
from pathlib import Path
from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
from woof.hex.mynn_glibc_math import mynn_glibc_source
from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as m
src = CUDA_FTZ_HELPERS + mynn_glibc_source() + m.ARRAY_SUPPORT + m.MODULE_CUDA
sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
want = "32544ea956c34f8faa5a246481b38b93cf381af08392e8a16539f83f53a72a2d"
assert sha == want, f"v6.1.1 source sha256 {sha} != {want}"
Path("$SRC").write_text(src, encoding="utf-8", newline="\\n")
print("extracted v6.1.1 source:", sha)
PYEOF
"$PY" "$HERE/gen_whole.py" "${FLAGS[@]}" "$SRC" "$OUT/mynn_whole_v611.gen.cu" > "$OUT/gen-info.json"
export CARGO_TARGET_DIR="$OUT/target-p3"
(cd "$HERE/harness" && cargo build --release --offline -q)
"$OUT/target-p3/release/p3-mynn" build \
  --src "$OUT/mynn_whole_v611.gen.cu" \
  --include "$HERE/cuda" \
  --nvrtc "$NVRTC" \
  --arch "$ARCH" \
  --out "$OUT/cubins/rel" > "$OUT/build.json"
sha256sum "$SRC" "$OUT/mynn_whole_v611.gen.cu" "$OUT/cubins"/rel.*.cubin | tee "$OUT/build.txt"

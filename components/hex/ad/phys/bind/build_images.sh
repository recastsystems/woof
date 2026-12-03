#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# L2 bindings (ad/window-L2-bindings): derivative images of P3 (MYNN-EDMF whole launch) and P4 (MYNN surface layer,
# GSL drag) from their committed recipes, the forward strict options, sm_120. Build time only.
# The compilers of the published images (each image's own toolkit note, 'Cuda compilation tools, release ...'):
#   P3 p3/rel.0-2: NVRTC 13.4.92; P4 p4/*: NVRTC 13.2.51; P6 p6_seaice: NVRTC 13.4.92; p6_bind: nvcc 13.5.37;
#   p8 and l2_rules: nvcc 13.2.86. An image for another card family is built with the same release as the image it
#   stands in for: tools/ad_arch_pack.py --like refuses one that is not (a 13.2.86 sea-ice image for 9.0 cards
#   stopped the 120 km reverse at 'oracle_ice_ruc_ice adjoint refused (failure code 1)').
# usage: NVRTC=<libnvrtc.so.13 of the release above> build_images.sh SCRATCH
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); phys=$(cd "$here/.." && pwd)
S=${1:?scratch}; NVRTC=${NVRTC:?libnvrtc.so.13 (P3 13.4.92, P4 13.2.51)}; C=${CAPTURES:?capture root (the captures the recorder wrote)}
export PATH=$HOME/.cargo/bin:$PATH CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-8}
mkdir -p "$S/p3" "$S/p4"
SRC=$C/hrrrv5_mynn_dd_c6/objects/70da4af74192b47fef6dd002101d64a22659b38a93c496a7832ec49071689727.cu
python3 "$phys/mynn/gen_whole.py" "$SRC" "$S/p3/mynn_whole.gen.cu" > "$S/p3/gen-info.json"
(cd "$phys/mynn/harness" && CARGO_TARGET_DIR="$S/target-p3" cargo build --release --offline -q)
( "$S/target-p3/release/p3-mynn" build --src "$S/p3/mynn_whole.gen.cu" --include "$phys/mynn/cuda" --nvrtc "$NVRTC" \
    --arch sm_120 --out "$S/p3/rel" > "$S/p3/build.json" 2> "$S/p3/build.log" ) &
p3=$!
( bash "$phys/p4/build.sh" "$C/hrrrv5_x1.2562" "$S/p4" "$NVRTC" sm_120 > "$S/p4/build.out" 2>&1 ) &
p4=$!
rc=0; wait $p3 || rc=1; wait $p4 || rc=$((rc+2))
sha256sum "$S"/p3/rel.*.cubin "$S"/p4/cubins/*.cubin > "$S/images.sha256" || true
echo "rc=$rc"; exit $rc

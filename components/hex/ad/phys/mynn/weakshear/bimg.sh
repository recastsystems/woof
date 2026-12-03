#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Build boundary-layer derivative images of one composed source folder (integrated/compose.sh OUT). Processors only, no
# card: a reverse or count build takes 39 to 43 GB of host memory and about 18 minutes; run one at a time.
#   P3_MYNN=<harness binary p3-mynn> NVRTC=<libnvrtc.so.13> [ARCH=sm_120] bimg.sh SRC_DIR ENTRIES [DEFINE...]
#   ENTRIES 0 = the tangent; 1,2 = the taped reverse and the tape count (built with M9_EXT)
# Same builder and options as the row's own boundary-layer images: MW_TILE=8, for the card family ARCH names (sm_120
# unless given; sm_90 for compute capability 9.0 cards). build.rc records the family, the compiler the library says it
# is, and the note the compiler left in the first image it built.
# THE COMPILER. The shipped images are NVRTC 13.4.92's (each image carries its note: strings IMAGE | grep 'compilation
# tools'). THE BREAKAGE THE REFUSAL BELOW PREVENTS, measured on a compute capability 9.0 card over two 15 s steps of the
# 3 km storm row (38,278 columns, `woof hex sensitivity --steps 2 --self-dot`): the taped reverse and tape count that
# NVRTC 13.2 builds for sm_90 are wrong. Built with M9_EXT (by 13.2.51 and by 13.2.86), the taped reverse stops with
# CUDA status 716 in the fused stage's record function; built without it (by 13.2.86), it runs and the window's
# whole-state dot reads +355.9 single-precision roundings where the bar is 4. NVRTC 13.4.92 builds the same source for
# sm_90 into images that read +0.15 roundings on the same plan, with M9_EXT and without it, and with the 13.2.86
# tangent beside them: so the tangent (entry 0) of 13.2 is not refused, and neither is any sm_120 build.
set -u
S=$(cd "${1:?composed source folder}" && pwd); E=${2:?entries: 0 or 1,2}; shift 2
: "${P3_MYNN:?the harness binary (harness/, cargo build --release)}" "${NVRTC:?libnvrtc.so.13}"
D=""; [ "$E" != 0 ] && D="--define M9_EXT"; for d in "$@"; do D="$D --define $d"; done
ARCH=${ARCH:-sm_120}
case "$ARCH" in sm_[0-9]*) ;; *) echo "bimg: ARCH=$ARCH is not a card family (sm_120, sm_90)" >&2; exit 2;; esac
# The compiler's version: the resolved library's file name when it carries one (libnvrtc.so.13.4.92), else what the
# library answers itself (nvrtcVersion gives 13.2: a library installed as plain libnvrtc.so.13, as pip installs it,
# says nothing in its name, and that is how the 13.2.86 above was installed).
NVV=$(basename "$(readlink -f "$NVRTC")" | sed -n 's/^libnvrtc\.so\.\([0-9][0-9]*\.[0-9][0-9.]*\)$/\1/p')
[ -n "$NVV" ] || NVV=$(python3 -c '
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1]); major = ctypes.c_int(); minor = ctypes.c_int()
if lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) == 0: print("%d.%d" % (major.value, minor.value))' \
  "$(readlink -f "$NVRTC")" 2>/dev/null)
NVV=${NVV:-unknown}
refuse() {
  echo "bimg: refused: NVRTC $1 builds the taped reverse and the tape count of this source wrongly for sm_90 (measured on a compute capability 9.0 card: with M9_EXT, by 13.2.51 and by 13.2.86, the taped reverse stops with CUDA status 716; without it, by 13.2.86, the two-step whole-state dot reads +355.9 roundings where the bar is 4). Build entries 1 and 2 for sm_90 with NVRTC 13.4.92, the compiler of the shipped images (+0.15 roundings on the same plan)." >&2
  exit 3
}
is_13_2() { case "$1" in 13.2|13.2.*) return 0;; esac; return 1; }
if [ "$ARCH" = sm_90 ] && [ "$E" != 0 ] && is_13_2 "$NVV"; then refuse "$NVV"; fi
O=$S/rel-$E; mkdir -p "$O"; t0=$(date +%s)
env CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH="$(dirname "$NVRTC")" P3_ENTRIES=$E nice -n 10 "$P3_MYNN" build \
  --src "$S/mynn_whole.gen.cu" --include "$S/inc" --nvrtc "$NVRTC" --arch "$ARCH" --define MW_TILE=8 $D \
  --out "$O/rel" > "$O/build.json" 2> "$O/build.err"
rc=$?
# what the compiler wrote into the first image it built (release and full version); empty when no image was made
NOTE=$(for f in "$O"/rel.*.cubin; do [ -f "$f" ] && grep -a -o -m1 'Cuda compilation tools, release [0-9.]*, V[0-9.]*' "$f" | head -1 && break; done)
NOTEV=${NOTE##*V}
if [ "$ARCH" = sm_90 ] && { is_13_2 "$NVV" || is_13_2 "$NOTEV"; }; then
  # a library that could not be asked before the build: its images say what built them, and they are not kept
  if [ "$E" != 0 ]; then rm -f "$O"/rel.*.cubin; refuse "$NOTEV"; fi
  # the harness writes all three entries whatever ENTRIES says, so a tangent build leaves a reverse and a count built
  # without M9_EXT beside the tangent: for sm_90 by this compiler that is the pair that read +355.9 roundings
  rm -f "$O/rel.1.cubin" "$O/rel.2.cubin"
  echo "bimg: NVRTC ${NOTEV:-$NVV} for sm_90: the tangent rel.0.cubin is kept; this build's rel.1.cubin and rel.2.cubin (a reverse and a count without M9_EXT, which this compiler builds wrongly for sm_90) are removed" >&2
fi
echo "rc=$rc wall=$(( $(date +%s) - t0 ))s entries $E arch $ARCH nvrtc $NVV image note: ${NOTE:-none} defines:$D" > "$O/build.rc"
( cd "$O" && sha256sum rel.*.cubin > SHA256SUMS 2>/dev/null )
cat "$O/build.rc"; exit $rc

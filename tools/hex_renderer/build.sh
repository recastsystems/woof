#!/usr/bin/env bash
# Build the programs of gpuwm-hex 0.7.13's renderer family with WOOF's own map patches.
#
#   tools/hex_renderer/build.sh HEX_REPO ENGINE_SOURCE OUT [plain]
#
# HEX_REPO       a checkout of gpuwm-hex at v0.7.13 (its tools/build_s2s_diagnostics.sh does the build)
# ENGINE_SOURCE  a checkout of gpuwm at 724766dafff50777128d79bc2004f4654ec474ff, the commit hex's pins name
# OUT            an empty folder; `plain` builds without WOOF's patches, for comparing with hex's pinned programs
#
# THE BREAKAGE THIS PREVENTS (1.2.10, a real 3 km case): `woof hex render` draws with the renderer of the hex helper
# archive, so a change to WOOF's other renderer (tools/rustwx) alone does not reach a hex map. gpuwm-hex 0.7.13 has
# the height lines, the frame and the wind arrows itself; patches/0001 leaves out an arrow that would touch another,
# as tools/rustwx does.
#
# in_image.sh runs it in the image woof/hex/data/engine-bridges.json names, with rustc 1.99.0 and 16 build jobs, at
# /out/renderer, because the programs hold their build path. Built so, every program but rw_wrfbatch repeats byte for
# byte; rw_wrfbatch does not repeat, in hex's releases either, and its pin is the bytes of the staged build.
# woof/hex/data/engine-bridges.json pins each program and each patch.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
hex=$(cd "${1:?hex repository}" && pwd); engine=$(cd "${2:?engine source}" && pwd); out=${3:?output folder}; mode=${4:-woof}
recipe=$hex/tools/build_s2s_diagnostics.sh
step=$(mktemp); joined=$(mktemp --tmpdir="$hex/tools" .woof-renderer.XXXXXX.sh); trap 'rm -f "$step" "$joined"' EXIT
cat > "$step" <<'STEP'
# WOOF's map work, after hex's own patches. Both projects' files mix line endings; a file a patch touches is first
# put on one, which the compiler reads the same.
for patch_file in "$WOOF_RENDERER_PATCHES"/*.patch; do
  grep '^+++ b/' "$patch_file" | cut -c7- | (cd "$out/source" && while read -r f; do [ ! -f "$f" ] || sed -i "s/\r$//" "$f"; done)
  (cd "$out/source" && patch -p1 --fuzz=0 < "$patch_file") || { echo "$patch_file does not apply" >&2; exit 1; }
done
STEP
[ "$mode" = plain ] && : > "$step"
# the step goes in front of the recipe's first cargo build, which starts with a `(cd` line
awk -v step="$step" '
  { line[NR] = $0 }
  END { for (i = 1; i <= NR; i++) if (line[i] ~ /^cargo build --config "profile.release.package.rw-wrfbatch/) { at = i - 1; break }
        if (!at || line[at] !~ /^\(cd /) exit 3
        for (i = 1; i <= NR; i++) { if (i == at) while ((getline l < step) > 0) print l; print line[i] } }' "$recipe" > "$joined" \
  || { echo "$recipe has no renderer build step to add WOOF's patches to" >&2; exit 1; }
WOOF_RENDERER_PATCHES=$here/patches bash "$joined" "$engine" "$out"

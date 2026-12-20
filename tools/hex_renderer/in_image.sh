#!/usr/bin/env bash
# Run build.sh in the pinned image, on a Linux host with docker or podman.
#
#   tools/hex_renderer/in_image.sh HEX_REPO ENGINE_SOURCE OUT [plain]
#
# The arguments are build.sh's. OUT/renderer holds the programs, their SHA256SUMS and provenance.json. It needs about
# 6 GB of disk and 4 GB of memory, and the network for the Rust toolchain.
set -euo pipefail
image=quay.io/pypa/manylinux_2_28_x86_64@sha256:4131ddd7acb9c6c966af02fe7e71edc51e078c2d41f475966697676430bfa2ae
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
hex=$(cd "${1:?hex repository}" && pwd); engine=$(cd "${2:?engine source}" && pwd)
mkdir -p "${3:?output folder}"; out=$(cd "$3" && pwd); mode=${4:-woof}
[ ! -e "$out/renderer" ] || { echo "$out/renderer exists" >&2; exit 1; }
cat > "$out/job.sh" <<'JOB'
set -euo pipefail
export CARGO_BUILD_JOBS=16 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_TARGET_DIR=/out/cargo-target
mkdir -p /out/netcdf4-static; ln -s /out/netcdf4-static /opt/netcdf4-static
cp -a /hex /hexcopy; cp -a /engine /build
bash /hexcopy/tools/build_netcdf4_static.sh /opt/netcdf4-static > /out/netcdf.log 2>&1
export LIBRARY_PATH=/opt/netcdf4-static/lib
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.0 > /dev/null
export PATH="$HOME/.cargo/bin:$PATH"
cd / && bash /recipe/build.sh /hexcopy /build /out/renderer "$1"
programs="rw_wrfbatch rw_ensbatch rw_hex_points rw_soundings rw_wxtiles rw_mpas_columns rw_hexpath rw_s2s"
cd /out/renderer && sha256sum $programs > SHA256SUMS
for program in $programs; do
  ! ldd $program | grep -E "not found|libnetcdf|libhdf5|libz\." || { echo "$program needs a library of this image" >&2; exit 1; }
done
JOB
"$(command -v podman || command -v docker)" run --rm -v "$hex:/hex:ro" -v "$engine:/engine:ro" -v "$here:/recipe:ro" \
  -v "$out:/out" "$image" bash /out/job.sh "$mode"

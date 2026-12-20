#!/bin/bash
# Build the Rust programs the tier-1 battery drives, and write the environment that points the tests at them.
#
#   bash tools/battery/rust_test_tools.sh <engine-checkout> <out-dir>
#   . <out-dir>/g0-rust-env.sh            # then run tier 1 (tools/battery/g0.sh does both)
#
# <engine-checkout> is a woof source tree at the commit this tree is paired with (its tools/rustwx and
# tools/grib1_bridge are built; nothing in it is written: the build goes to <out-dir>/target).  The hex crates
# under rust/ are built from this tree.
#
# THE BREAKAGE THIS PREVENTS: the tier-1 battery of 0.7.1 (G0, 3 Dec 2026, 15,924 passed, 1,305 skipped) skipped
# about 88 tests only because no gate exported these programs: 50 rw_mpas_geometry tests (25 hex-vertical-v1,
# 25 bit proofs of the derived geometry), 3 rw_mpas_mesh --geometry dry runs, the CDF5 vertical-template transport,
# the stored-word comparator, the stochastic GRIB and NetCDF transport checks.  The first two-leg run (3 Dec 2026) built
# host-prep and history-deflate into <out-dir>/target without naming them, and built no rw_mpas_stream: 183 tests
# that pass beside the wheel's libexec copies skipped instead (rw_mpas_stream 164, host-prep 14, the encoder 5).  The S2S reducer's 15 NetCDF integration
# tests (rw_s2s) skipped on every gate for want of RW_S2S_TEST_BINARY.  A test that skips on every gate
# for want of an export is a test that does not exist.  Each program that fails to build is named on stderr and
# in the env file, and its tests keep skipping by name; nothing falls back to another binary.
#
# Toolchain: RUSTUP_TOOLCHAIN when set; otherwise the default.  The engine workspace states its own floor
# (rust-version), and cargo refuses below it by name.
set -u
eng=$(cd "${1:?usage: rust_test_tools.sh <engine-checkout> <out-dir>}" && pwd)
out=$(mkdir -p "${2:?usage: rust_test_tools.sh <engine-checkout> <out-dir>}" && cd "$2" && pwd)
tree=$(cd "$(dirname "$0")/../.." && pwd)
export CARGO_TARGET_DIR="$out/target" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
cargo=$(command -v cargo || echo "$HOME/.cargo/bin/cargo")
rel="$out/target/release"
env_file="$out/g0-rust-env.sh"
log="$out/rust-test-tools.log"
: > "$log"
ok=() bad=()
build() {  # build <label> <dir> <cargo args...>
    local label=$1 dir=$2; shift 2
    if (cd "$dir" && "$cargo" build --release --locked "$@") >> "$log" 2>&1; then ok+=("$label")
    else bad+=("$label"); echo "rust_test_tools: $label did not build (see $log); its tests keep skipping by name" >&2; fi
}
build "rw-mpas (rw_mpas_geometry, rw_mpas_mesh, rw_mpas_words)" "$eng/tools/rustwx" \
    -p rw-mpas --bin rw_mpas_geometry --bin rw_mpas_mesh --bin rw_mpas_words
build "rw-mpas stream (rw_mpas_stream, system-netcdf)" "$eng/tools/rustwx" \
    -p rw-mpas --features system-netcdf --bin rw_mpas_stream
# The paired reader uses its own engine names, even when the hex binaries
# are available. Keep those lookups independent of any user bridge cache.
build "rw-mpas host preparation" "$eng/tools/rustwx" -p rw-mpas --bin rw_mpas_hostprep
build "rw-fetch (rw_fetch)" "$eng/tools/rustwx" -p rw-fetch --bin rw_fetch
build "netcdf-writer (libnetcdf_writer.so)" "$eng/tools/rustwx" -p netcdf-writer --lib
build "rw-netcdf (rw_netcdf)" "$eng/tools/rustwx" -p rw-netcdf --bin rw_netcdf
build "grib1_bridge (libgpuwm_preprocess_cpu.so)" "$eng/tools/grib1_bridge"
build "netcdf-copy (gpuwm-hex-netcdf-copy)" "$tree" --manifest-path rust/netcdf-copy/Cargo.toml
build "host-prep" "$tree" --manifest-path rust/host-prep/Cargo.toml
build "history-deflate" "$tree" --manifest-path rust/history-deflate/Cargo.toml
# The S2S reducer lives in this tree's own small workspace (tools/build_s2s_diagnostics.sh builds it the same way).
build "rw-s2s (rw_s2s)" "$tree" --manifest-path tools/rustwx/Cargo.toml -p rw-s2s

{
    echo "# written by tools/battery/rust_test_tools.sh $(date -u +%FT%TZ)"
    echo "# engine source: $eng ($(git -C "$eng" rev-parse HEAD 2>/dev/null || cat "$eng/.engine-commit" 2>/dev/null || echo unknown))"
    echo "# toolchain: $("$cargo" --version 2>/dev/null)"
    for b in "${bad[@]}"; do echo "# NOT BUILT: $b"; done
    # rung 2 of woof.hex.engines for the hex spelling and woof's spelling: the hex-vertical-v1 fixture asks the
    # installed engine's ladder with the hex names removed, so woof's name is what it reads.
    [ -x "$rel/rw_mpas_geometry" ] && echo "export WOOF_HEX_RW_MPAS_GEOMETRY=$rel/rw_mpas_geometry WOOF_RW_MPAS_GEOMETRY=$rel/rw_mpas_geometry"
    [ -x "$rel/rw_mpas_mesh" ] && echo "export WOOF_HEX_RW_MPAS_MESH=$rel/rw_mpas_mesh WOOF_RW_MPAS_MESH=$rel/rw_mpas_mesh"
    [ -x "$rel/gpuwm-hex-netcdf-copy" ] && echo "export WOOF_HEX_NETCDF_COPY=$rel/gpuwm-hex-netcdf-copy"
    [ -x "$rel/rw_mpas_stream" ] && echo "export WOOF_HEX_RW_MPAS_STREAM=$rel/rw_mpas_stream WOOF_RW_MPAS_STREAM=$rel/rw_mpas_stream"
    # host-prep and history-deflate build into <out-dir>/target, not rust/*/target where a checkout looks: name them.
    [ -x "$rel/hex_contract_hostprep" ] && echo "export WOOF_HEX_CONTRACT_HOSTPREP=$rel/hex_contract_hostprep"
    [ -f "$rel/libhex_history_deflate.so" ] && echo "export WOOF_HEX_HISTORY_DEFLATE_LIB=$rel/libhex_history_deflate.so"
    [ -x "$rel/rw_s2s" ] && echo "export RW_S2S_TEST_BINARY=$rel/rw_s2s WOOF_HEX_RW_S2S=$rel/rw_s2s"
    [ -x "$rel/met_intermediate" ] && echo "export WOOF_HEX_MET_INTERMEDIATE=$rel/met_intermediate WOOF_MET_INTERMEDIATE=$rel/met_intermediate"
    [ -x "$rel/rw_fetch" ] && echo "export GPUWM_RW_FETCH=$rel/rw_fetch"
    [ -x "$rel/rw_mpas_hostprep" ] && echo "export WOOF_HEX_RW_MPAS_HOSTPREP=$rel/rw_mpas_hostprep WOOF_RW_MPAS_HOSTPREP=$rel/rw_mpas_hostprep"
    [ -f "$rel/libnetcdf_writer.so" ] && echo "export WOOF_NCWRITE_BRIDGE=$rel/libnetcdf_writer.so"
    [ -x "$rel/rw_netcdf" ] && echo "export WOOF_RW_NETCDF=$rel/rw_netcdf"
    [ -x "$rel/rw_netcdf" ] && echo "export HEX_STOCHASTIC_NETCDF_TESTS=1 HEX_STOCHASTIC_NETCDF_READER=$rel/rw_netcdf"
    [ -f "$rel/libgpuwm_preprocess_cpu.so" ] && echo "export HEX_STOCHASTIC_RUST_TESTS=1 WOOF_CPU_PREPROCESS_BRIDGE=$rel/libgpuwm_preprocess_cpu.so"
    true
} > "$env_file"
echo "rust_test_tools: built ${#ok[@]}, not built ${#bad[@]}; environment in $env_file"
[ ${#bad[@]} -eq 0 ]

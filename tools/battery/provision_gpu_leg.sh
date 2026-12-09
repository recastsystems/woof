# Source from the gate tree's root, with the gate venv's python first on PATH:
#   . tools/battery/provision_gpu_leg.sh TEST_DATA
# Stages every physics table the GPU shard (tools/battery/gpu_shard_files.txt) reads and exports the test inputs it
# reads, so the leg passes in a fresh HOME exactly as in a gate home that holds them from earlier runs.
#
# What breaks without it: the suite's network guard (tests/conftest.py) refuses every download, and the plain
# `woof fetch-tables` stages only the classic Thompson set. On a fresh HOME the
# TEMPO files (test_tempo_closed_limiter_gpu, test_tempo_gfs_default, test_tempo_semi_lagrangian), the tempo, mp38,
# mp55 and cam3 rows of test_mpas_column_physics_gpu and the real-domain row of test_ad_regional_gpu failed on it.
#
# TEST_DATA is the release gate's test-input folder. Returns non-zero, naming the leg, when a table cannot be staged.
_gpu_leg_data=${1:?"provision_gpu_leg.sh needs the test-data folder"}
_gpu_leg_stage() {
  echo "provision: woof fetch-tables $*"
  python -m woof.cli fetch-tables "$@" || { echo "provision: REFUSED: woof fetch-tables $*"; return 1; }
}
_gpu_leg_stage || return 1
_gpu_leg_stage --schemes tempo thompson38 || return 1
_gpu_leg_stage --ishmael || return 1
_gpu_leg_stage --cam3-only || return 1
_gpu_leg_stage --wif --thompson-fork || return 1
export WOOF_TEST_WRF_REAL_DIRECTORY=$_gpu_leg_data/wrf-real
export WOOF_TEST_RUNTIME_CASE_CONFIG=$_gpu_leg_data/runtime-case/runtime-real-smoke.toml
export WOOF_STOCH_WRF_ORACLE=$_gpu_leg_data/stochastic-oracle
# tests/test_ad_regional_gpu.py: the storm48 and storm48calm WRF-input folders (made by
# tools/ad/regional/make_real_case.py; SHA256SUMS beside them).
if [ -d "$_gpu_leg_data/ad-regional-real/storm48" ] && [ -d "$_gpu_leg_data/ad-regional-real/storm48calm" ]; then
  export WOOF_AD_REAL_CASES=$_gpu_leg_data/ad-regional-real
else
  echo "provision: REFUSED: $_gpu_leg_data/ad-regional-real lacks storm48 or storm48calm (test_ad_regional_gpu reads them)"
  return 1
fi
if [ "${WOOF_SKIP_NATIVE_ABI_PREFLIGHT:-0}" != "1" ]; then
  python -m tools.battery.native_abi_preflight --tree "$PWD" --check-env --require-nonempty || {
    echo "provision: REFUSED: staged native ELF artifacts failed ABI preflight on this image"
    return 1
  }
else
  echo "provision: native ABI preflight SKIPPED by WOOF_SKIP_NATIVE_ABI_PREFLIGHT=1; the natives this leg loads are unchecked"
fi
echo "provision: GPU leg tables staged and test inputs exported from $_gpu_leg_data"
unset -f _gpu_leg_stage
unset _gpu_leg_data

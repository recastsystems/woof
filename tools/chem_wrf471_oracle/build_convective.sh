#!/usr/bin/env bash
# Build and run the WRF v4.7.1 convective tracer transport oracle.
#
#   bash tools/chem_wrf471_oracle/build_convective.sh WRF_SOURCE_ROOT BUILD_DIR
#
# grelldrvct and its routines (chem/module_ctrans_grell.F) and the
# Grell-Devenyi column routines they call (phys/module_cu_gd.F) are copied
# byte for byte out of the pinned files (SHA-256 below) and compiled at -O0
# with WRF's -r4 defines, no fast math. The only text that is not WRF's is
# convective_prelude.inc (species indices), convective_stub.F90 (modules the
# Registry generates) and the driver. Fixtures land in BUILD_DIR/fixtures.
set -euo pipefail
source_root=$(realpath "$1"); build=$(realpath -m "$2")
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
sha256sum -c - <<SUMS
31041f787843dd87467f3220b8170808ddf8c9a872470e6a1bf2cb0777af0323  ${source_root}/chem/module_ctrans_grell.F
14948e3b6e82ba2d1529c2b31ff89c2e40e1596018d01898123bc2baa8eb81df  ${source_root}/phys/module_cu_gd.F
SUMS
mkdir -p "${build}/fixtures"; cd "${build}"
routines() {    # FILE NAME...: each routine from its header line to its END line
    local path="$1" name; shift
    for name in "$@"; do
        awk -v want="$(echo "${name}" | tr 'A-Z' 'a-z')" '
            { l = tolower($0); gsub(/\r/, "", l); gsub(/^[ \t]+/, "", l)
              if (!inside && l ~ /^(real[ \t]+)?(subroutine|function)[ \t]+/) {
                  t = l; sub(/^(real[ \t]+)?(subroutine|function)[ \t]+/, "", t); sub(/[ \t(].*$/, "", t)
                  if (t == want) inside = 1 }
              if (inside) { print $0
                  if (l ~ /^end[ \t]*(subroutine|function)/) { found = 1; exit } } }
            END { if (!found) exit 7 }' "${path}"
    done
}
{
    echo "module convective_gd"; echo "contains"
    routines "${source_root}/phys/module_cu_gd.F" cup_env cup_env_clev cup_MAXIMI cup_minimi \
        cup_kbcon cup_up_he cup_ktop cup_up_nms cup_dd_nms cup_dd_he cup_dd_moisture \
        cup_up_moisture cup_dd_edt
    echo "end module"
} > convective_gd.F90
{
    echo "module convective_wrf"; cat "${here}/convective_prelude.inc"; echo "contains"
    routines "${source_root}/chem/module_ctrans_grell.F" GRELLDRVCT CUP_ct cup_dellabot_tr \
        cup_dellas_tr cup_env_clev_tr cup_up_tracer aq_frac moz_aq_frac cup_dd_tracer neg_check_ct
    echo "end module"
} > convective_wrf.F90
flags="-O0 -cpp -DEM_CORE=1 -DRWORDSIZE=4 -DIWORDSIZE=4 -DDWORDSIZE=8 -DLWORDSIZE=4 -DWRF_CHEM=1"
flags="${flags} -ffree-form -ffree-line-length-none -fallow-argument-mismatch"
cp "${source_root}/share/module_model_constants.F" module_model_constants.F90
gfortran ${flags} -o convective_run "${here}/stub_wrf.F90" "${here}/convective_stub.F90" \
    module_model_constants.F90 convective_gd.F90 convective_wrf.F90 \
    "${here}/oracle_io.F90" "${here}/convective_run.F90"
./convective_run fixtures > stdout.txt
gfortran --version | head -1 > compiler.txt
echo "convective transport oracle built in ${build}; fixtures in ${build}/fixtures"

#!/bin/bash
# Build the Noah-MP cold-start reference with the UFS 64-bit GNU flags.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=${CCPP:?set CCPP to a ccpp-physics 8b1a00854f checkout}
F=$P/physics/Interstitials/UFS_SCM_NEPTUNE/GFS_phys_time_vary.fv3.F90
cd "$HERE"
sed -n '383,643p' "$F" > noahmp_init_block.inc
sed -n '674,693p' "$F" > find_eq_smc.inc
head -1 noahmp_init_block.inc | grep -q 'noahmp_init: if (lsm == lsm_noahmp)' || { echo "block start moved"; exit 1; }
tail -1 noahmp_init_block.inc | grep -q 'endif noahmp_init' || { echo "block end moved"; exit 1; }
KINDS=$(find "$P" -name 'ccpp_kinds.F90' | head -1)
if [ -z "$KINDS" ]; then
cat > ccpp_kinds.F90 <<'EOF'
module ccpp_kinds
  use iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: kind_phys = real64, kind_dbl_prec = real64, kind_sngl_prec = real32
end module ccpp_kinds
EOF
KINDS=ccpp_kinds.F90
fi
FL="-O2 -fdefault-real-8 -fdefault-double-8 -cpp -ffp-contract=off -ffree-line-length-none"
gfortran $FL -c "$KINDS" -o ccpp_kinds.o
gfortran $FL -c "$P/physics/SFC_Models/Land/Noahmp/noahmp_tables.f90" -o noahmp_tables.o
gfortran $FL -I. -c coldstart_ref.F90 -o coldstart_ref.o
gfortran -o coldstart_ref ccpp_kinds.o noahmp_tables.o coldstart_ref.o
echo built "$HERE/coldstart_ref"

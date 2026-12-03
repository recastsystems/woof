#!/bin/bash
# Build the sfc_sice / sfc_ocean reference from the pinned ccpp-physics 8b1a00854f (harness tree),
# with the flags UFS compiles every CCPP scheme with (64-bit: -fdefault-real-8 -fdefault-double-8, -O2),
# plus -ffp-contract=off so no FMA is formed.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=${CCPP_PHYSICS:?set CCPP_PHYSICS to a ccpp-physics 8b1a00854f checkout}/physics
B=$HERE/build; rm -rf $B; mkdir -p $B; cd $B
cat > ccpp_kinds.F90 <<'K'
module ccpp_kinds
  use iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: kind_sngl_prec = real32, kind_dbl_prec = real64
  integer, parameter :: kind_phys = real64, kind_dyn = real64, kind_grid = real64
end module ccpp_kinds
K
FL="-O2 -fdefault-real-8 -fdefault-double-8 -cpp -ffp-contract=off -fno-range-check"
gfortran $FL -ffree-line-length-none -c ccpp_kinds.F90
gfortran $FL -ffree-line-length-none -c $P/hooks/physcons.F90
gfortran $FL -ffree-line-length-none -c $P/tools/funcphys.f90
gfortran $FL -c $P/SFC_Models/Ocean/UFS/sfc_ocean.F
gfortran $FL -c $P/SFC_Models/SeaIce/CICE/sfc_sice.f
gfortran $FL -ffree-line-length-none -I. -c $HERE/ref_sio.F90
gfortran -o $HERE/ref_sio *.o
( cd $P && git -C $P/.. rev-parse HEAD 2>/dev/null || true ) > $HERE/ccpp-physics.commit
sha256sum $P/SFC_Models/Ocean/UFS/sfc_ocean.F $P/SFC_Models/SeaIce/CICE/sfc_sice.f $P/tools/funcphys.f90 $P/hooks/physcons.F90 > $HERE/sources.sha256
echo built $HERE/ref_sio

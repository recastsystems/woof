#!/bin/bash
# Build the GFS v17 surface reference driver from the pinned ccpp-physics (harness tree R/src).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=${WOOF_CCPP_PHYSICS:?set WOOF_CCPP_PHYSICS to ccpp-physics 8b1a00854f/physics}
B=$HERE/build; mkdir -p $B; cd $B
cat > ccpp_kinds.F90 <<'K'
module ccpp_kinds
  use iso_fortran_env, only: real32, real64
  implicit none
  integer, parameter :: kind_sngl_prec = real32, kind_dbl_prec = real64
  integer, parameter :: kind_phys = real64, kind_dyn = real64, kind_grid = real64
end module ccpp_kinds
K
python3 $HERE/gen_fields.py $HERE/../../woof/core/kernels/gfs_surface.cu fields.inc
# The UFS 64-bit physics build: every scheme with default real = 8 bytes (ufsatm ccpp/CMakeLists.txt).
UFS="-fdefault-real-8 -fdefault-double-8 -ffp-contract=off"
FF="gfortran -O2 -fno-range-check -ffree-line-length-none $UFS"
FX="gfortran -O2 -fno-range-check $UFS"
$FF -c ccpp_kinds.F90
$FF -c $P/hooks/physcons.F90
$FF -c $P/tools/funcphys.f90
# cdfnor is reached only with lndp_type 1 'vgf' (stochastic land perturbation), off in GFS v17;
# the module's own file does not compile alone under gfortran 15 (REAL(4) actual to REAL(8)).
cat > surface_perturbation.F90 <<'K'
module surface_perturbation
  implicit none
contains
  subroutine cdfnor(z, cdfz)
    use ccpp_kinds, only: kind_phys
    real(kind_phys), intent(in) :: z
    real(kind_phys), intent(out) :: cdfz
    cdfz = 0.5_kind_phys * erfc(-z / sqrt(2.0_kind_phys))
  end subroutine cdfnor
end module surface_perturbation
K
$FF -c surface_perturbation.F90
$FF -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_surface_generic_pre.F90
$FF -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_surface_generic_post.F90
$FF -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_surface_composites_pre.F90
$FF -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_surface_composites_inter.F90
$FX -c $P/SFC_Layer/UFS/sfc_diff.f
$FF -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_surface_composites_post.F90
$FF -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_surface_loop_control_part1.F90
$FF -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_surface_loop_control_part2.F90
$FX -c $P/SFC_Models/Ocean/UFS/sfc_ocean.F
$FX -c $P/SFC_Models/SeaIce/CICE/sfc_sice.f
$FX -c $P/SFC_Layer/UFS/sfc_diag.f
$FF -c $P/SFC_Layer/UFS/sfc_diag_post.F90
$FF -I. -c $HERE/gs_ref_driver.F90
$FF -o $HERE/gs_ref_driver *.o
echo built $HERE/gs_ref_driver

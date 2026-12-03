#!/bin/bash
# NOAA's own single-precision SAMF build (ufs-weather-model -DSAMFCNV_32BIT=ON): the SAMF files take
# -fno-default-real-8 -fdefault-double-8 -DSAMFCNV_USE_SP on top of the 64-bit physics flags (ufsatm ccpp/CMakeLists.txt:446-478).
set -e
H=$(cd $(dirname $0); pwd)
P=${CCPP_PHYSICS:?set CCPP_PHYSICS to ccpp-physics 8b1a00854f physics/}
B=${BUILD_DIR:-$PWD/samf-ref-build32}; mkdir -p $B; cd $B
FL="-O2 -fdefault-real-8 -fdefault-double-8 -cpp -ffree-line-length-none -fno-range-check"
SP="-O2 -fno-default-real-8 -fdefault-double-8 -DSAMFCNV_USE_SP -cpp -ffree-line-length-none -fno-range-check"
gfortran $FL -c $H/ccpp_kinds.F90
gfortran $FL -c $P/hooks/physcons.F90
gfortran $FL -c $P/tools/funcphys.f90
gfortran $SP -c $P/CONV/SAMF/mo_conv_kind.F90
gfortran $SP -c $P/CONV/progsigma_calc.f90
gfortran $SP -c $P/CONV/progomega_calc.f90
gfortran $FL -c $P/CONV/SAMF/samfaerosols.F
gfortran $SP -c $P/CONV/SAMF/samfdeepcnv.f
gfortran $SP -c $P/CONV/SAMF/samfshalcnv.f
gfortran $FL -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_DCNV_generic_post.F90
gfortran $FL -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_SCNV_generic_post.F90
gfortran $FL -c $H/samf_ref.F90
gfortran $FL -o $B/samf_ref *.o
echo built $B/samf_ref

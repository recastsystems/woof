#!/bin/bash
# Build the SAMF reference exactly as UFS builds CCPP schemes with gfortran (64-bit physics, release):
# -O2 -fdefault-real-8 -fdefault-double-8 -cpp (ufsatm 88bf5f91 ccpp/CMakeLists.txt:352; ufs-weather-model cmake/GNU.cmake)
set -e
H=$(cd $(dirname $0); pwd)
P=${CCPP_PHYSICS:?set CCPP_PHYSICS to ccpp-physics 8b1a00854f physics/}
B=${BUILD_DIR:-$PWD/samf-ref-build}
mkdir -p $B; cd $B
FL="-O2 -fdefault-real-8 -fdefault-double-8 -cpp -ffree-line-length-none -fno-range-check ${EXTRA_FLAGS}"
gfortran $FL -c $H/ccpp_kinds.F90
gfortran $FL -c $P/hooks/physcons.F90
gfortran $FL -c $P/tools/funcphys.f90
gfortran $FL -c $P/CONV/SAMF/mo_conv_kind.F90
gfortran $FL -c $P/CONV/progsigma_calc.f90
gfortran $FL -c $P/CONV/progomega_calc.f90
gfortran $FL -c $P/CONV/SAMF/samfaerosols.F
gfortran $FL -c $P/CONV/SAMF/samfdeepcnv.f
gfortran $FL -c $P/CONV/SAMF/samfshalcnv.f
gfortran $FL -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_DCNV_generic_post.F90
gfortran $FL -c $P/Interstitials/UFS_SCM_NEPTUNE/GFS_SCNV_generic_post.F90
gfortran $FL -c $H/samf_ref.F90
gfortran $FL -o $B/samf_ref *.o
echo built $B/samf_ref

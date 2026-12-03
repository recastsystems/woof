#!/bin/sh
# Build the samfshalcnv CPU reference with the UFS 64-bit GNU flags
# (-O2 -fdefault-real-8 -fdefault-double-8; -ffp-contract=off so no FMA).
#
# SINGLE=1 builds NOAA's single-precision SAMF build (ufs-weather-model
# -DSAMFCNV_32BIT=ON) into build32/ and ref_samfshal32: the SAMF files take
# -fno-default-real-8 -fdefault-double-8 -DSAMFCNV_USE_SP on top of the
# 64-bit physics flags (ufsatm ccpp/CMakeLists.txt; the same recipe as
# tools/samf_ccpp_reference/build32.sh).
#
# SAMFCNV_32BIT is that CMake option's name, not a preprocessor symbol:
# mo_conv_kind.F90 reads SAMFCNV_USE_SP, so -DSAMFCNV_32BIT alone compiles
# the binary64 build a second time.  It is refused here, and the driver
# writes the width of conv_wp at the end of its output so a reader can tell.
set -e
C=${CCPP:?set CCPP to ccpp-physics 8b1a00854f/physics}
case "$EXTRA" in
  *SAMFCNV_32BIT*)
    echo "EXTRA=-DSAMFCNV_32BIT is the binary64 build again (mo_conv_kind.F90 reads SAMFCNV_USE_SP); use SINGLE=1" >&2
    exit 2;;
esac
FL="-O2 -fdefault-real-8 -fdefault-double-8 -cpp -ffp-contract=off $EXTRA"
if [ "${SINGLE:-0}" = 1 ]; then
  SF="-O2 -fno-default-real-8 -fdefault-double-8 -DSAMFCNV_USE_SP -cpp -ffp-contract=off $EXTRA"
  B=build32; X=ref_samfshal32; BITS=32
else
  SF="$FL"; B=build; X=ref_samfshal; BITS=64
fi
mkdir -p $B && cd $B
gfortran $FL -c ../ccpp_kinds.F90
gfortran $FL -c $C/hooks/physcons.F90
gfortran $FL -c $C/tools/funcphys.f90
gfortran $SF -c $C/CONV/SAMF/mo_conv_kind.F90
gfortran $SF -c $C/CONV/progsigma_calc.f90
gfortran $SF -c $C/CONV/progomega_calc.f90
gfortran $FL -c $C/CONV/SAMF/samfaerosols.F
gfortran $SF -c $C/CONV/SAMF/samfshalcnv.f
gfortran $FL -ffree-line-length-none -c ../ref_samfshal.f90
gfortran -o ../$X *.o
echo built $(cd .. && pwd)/$X "(conv_wp binary$BITS)"

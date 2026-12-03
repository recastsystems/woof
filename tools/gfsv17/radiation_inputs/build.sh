#!/bin/bash
# Builds the radiation-input reference (ccpp-physics 8b1a0085, UFS 64-bit GNU flags) on the CPU.
# Reuses the radiation reference's compiled RRTMGP/radiation objects (copied, read-only), adds aerinterp,
# surface_perturbation, radiation_surface, GFS_radiation_surface and this reference's driver.
set -e
G=${GFSV17_WORK:?set GFSV17_WORK to the reference work folder}
S=$G/ref/src/ccpp-physics/physics
B=$G/radiation_inputs/ref/build
mkdir -p $B && cd $B
if [ ! -f .copied ]; then cp $G/radiation/ref/build/*.o $G/radiation/ref/build/*.mod . ; rm -f gfs_rad_driver.o; touch .copied; fi
FC="gfortran -O2 -ffp-contract=off -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none -fno-range-check -I. $(nf-config --fflags)"
for f in $S/MP/Morrison_Gettelman/aerinterp.F90 $S/SFC_Models/Land/Noah/surface_perturbation.F90 \
         $S/Radiation/radiation_surface.F90 $S/Interstitials/UFS_SCM_NEPTUNE/GFS_radiation_surface.F90 ../radin_driver.F90; do
  $FC -c $f -o $(basename ${f%.*}).o
done
$FC -o radin_driver *.o $(nf-config --flibs)
echo BUILD-OK

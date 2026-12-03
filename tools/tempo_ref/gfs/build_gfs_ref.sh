#!/bin/bash
# Build the GFS v17 TEMPO referee: ccpp-physics mp_tempo.F90 + TEMPO submodule, unchanged, CPU, -O0.
#   build_gfs_ref.sh WORK_DIR CCPP_PHYSICS_CHECKOUT   (ufs-community/ccpp-physics at 8b1a00854f, with
#   its physics/MP/TEMPO/tempo_v3 submodule initialised).  Writes WORK_DIR/build/gfs_tempo_driver.
#   Then: gfs_tempo_driver blob OUT.bin (in a directory holding the four TEMPO tables), and
#   make_gfs_columns.py -> gfs_tempo_driver run -> run_gfs_compare.py (strict: GPUWM_WRF_EXACT=1).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=${1:?usage: build_gfs_ref.sh WORK_DIR CCPP_PHYSICS_CHECKOUT}
CP=${2:?usage: build_gfs_ref.sh WORK_DIR CCPP_PHYSICS_CHECKOUT}
T=$CP/physics/MP/TEMPO/tempo_v3
test "$(git -C $CP rev-parse HEAD)" = 8b1a00854f8355ce8860c5081c7e1e3bd5370834
test "$(git -C $T rev-parse HEAD)" = a62e2d66d9309f818af390eacdb0899db36180b1
test -z "$(git -C $CP status --porcelain --untracked-files=no)"
test -z "$(git -C $T status --porcelain --untracked-files=no)"
B=$W/build; rm -rf $B; mkdir -p $B; cd $B
cat > ccpp_kinds.F90 <<'K'
module ccpp_kinds
  implicit none
  integer, parameter :: kind_sngl_prec = 4, kind_dbl_prec = 8, kind_phys = 8
end module ccpp_kinds
K
cat > mpi_f08.F90 <<'K'
module mpi_f08
  implicit none
end module mpi_f08
K
# blob records: the engine referee's list (tools/tempo_ref/tempo_ref_driver.F90), v3.2.5 'r' = rdry as build_reference_v325.sh
awk '/call tempo_init/{f=1;next} /close\(u\)/{if(f){exit}} f && /call wr/' $HERE/../tempo_ref_driver.F90 \
  | grep -v "open(newunit" | sed "s/call wr(u, 'r', \[r\])/call wr(u, 'r', [rdry])/" > blob_records.inc
grep -q "call wr(u, 'r', \[rdry\])" blob_records.inc
FC="gfortran -c -g -O0 -fbacktrace -fcheck=all -ffree-line-length-0 -fdefault-real-8 -fdefault-double-8 -cpp -Dtempo_ccpp -J $B -I $B"
$FC ccpp_kinds.F90 -o ccpp_kinds.o
$FC mpi_f08.F90 -o mpi_f08.o
for f in module_mp_tempo_cfgs module_mp_tempo_params module_mp_tempo_ml module_mp_tempo_utils \
         module_mp_tempo_aerosols module_mp_tempo_diags module_mp_tempo_tables module_mp_tempo_main module_mp_tempo_driver; do
  $FC $T/src/$f.F90 -o $f.o
done
$FC $CP/physics/MP/module_get_aerosols_for_mp.F90 -o module_get_aerosols_for_mp.o
$FC $CP/physics/MP/TEMPO/mp_tempo.F90 -o mp_tempo.o
$FC $HERE/gfs_tempo_driver.F90 -o gfs_tempo_driver.o
gfortran -o gfs_tempo_driver *.o
gfortran --version | sed -n 1p > COMPILER.txt
echo built $B/gfs_tempo_driver

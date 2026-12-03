#!/bin/bash
# chain_ref.sh N STEPS_TO_KEEP: run the Fortran reference N times, each step's output feeding the next; keep listed steps
cd "${NOAHMP_REF_RUN:?set NOAHMP_REF_RUN to the reference run folder}"
B=../build/ref_noahmpdrv
N=$1; KEEP=",$2,"
cp c55-2024052112.noahmpdrv.in.nc chain.in.nc
for s in $(seq 1 $N); do
  $B chain.in.nc chain.out.nc > /dev/null || { echo fail at $s; exit 1; }
  case $KEEP in *,$s,*) cp chain.out.nc ref.step$s.nc;; esac
  mv chain.out.nc chain.in.nc
done
rm -f chain.in.nc; echo chained $N

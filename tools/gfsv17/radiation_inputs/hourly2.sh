#!/bin/bash
# clear-sky surface SW (GFS v17 radiation inputs, MERRA-2 aerosols on/off) at the radiation calls 18Z..23Z of day 1,
# on every 4th cell of the 60 km mesh, six hours in parallel
cd $(dirname $0)
H=${GFSV17_FORECAST:?set GFSV17_FORECAST to a 60 km forecast folder}
I=${GFSV17_INIT:?set GFSV17_INIT to its init.nc}
for h in 18 19 20 21 22 23; do
  ( python3 ../prep_radin.py $H/cuda-history.2024-05-21_${h}.00.00.nc $I mesh$h.bin -4 $h > /dev/null && \
    nice ../build-novec/radin_driver_sw mesh$h.bin mesh${h}out.bin . sw > mesh$h.log 2>&1; rm -f mesh$h.bin; echo hour $h done $(date -u +%H:%M) ) &
done
wait

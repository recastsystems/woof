"""One process-wide lock for netCDF4 / HDF5 calls made from threads.

netCDF4-python releases the GIL inside its netCDF-C calls, and the netCDF-C and HDF5 libraries it links are not
thread-safe: two threads of one process inside them at once can corrupt HDF5's state and kill the process.  Every
netCDF4 (or h5py) open, read and write that can run beside another thread's holds ``NETCDF`` for the call or the
short block that touches the file (``with NETCDF, Dataset(path) as dataset:``), never across compute, so the work
the threads overlap stays overlapped.  It is re-entrant: a reader that holds it may call another that takes it.

THE BREAKAGE THIS PREVENTS (woof hex 0.4.4 candidate, CPU battery on Python 3.13, 2026-10-23): the products door
renders its views in a thread pool, and two views opened their frames with netCDF4 at once to write the graticule
overlays; the battery died with a segmentation fault inside write_graticule_overlays.  The boundary series
(nest_boundary) hit the same library limit and holds the same lock.

THE BREAKAGE THIS PREVENTS (E4 6 h storm-following case, 17 and 18 Dec 2026): a resident moving forecast process
died rc -11 "in libhdf5" at the 0.5 h move, both times the second its preparation thread
(mpasphys/moving_resident_v842, ``moving-resident-prepare``) began reading the next member's files: the forecast
thread was closing its segment with netCDF4 outside the lock (its tracker frame on 17 Dec; on 18 Dec, with the
frame locked, the run's vertical-grid file, run_vertical).  The resident process's threads now hold it for every
netCDF4 call they make: the preparation's readers (the warm-land manifest in its pool decode, mesh, driver,
dynamics_v841, runtime_v842, moving_remap), the forecast's tracker frame (moving_v842), its vertical-grid file and
its door's own reads, and the moving family's readers and writers (tests/test_netcdf_lock_threads.py names each
module).

THE BREAKAGE THIS PREVENTS (a one-hour 120 km global run's maps, 19 Dec 2026, before release): two views priced their
catalog imports at once, each reading its converted frame's size (first_look.frame_points) without the lock.  Both
threads then ran without end inside netCDF4's open, in HDF5's free list (H5FL_blk_malloc): no map was drawn and the
products never ended.  The products' own modules are on the test's list now.

Since 0.7.13 the forecast process's own modules hold it too: a frame whose writer process is gone is written in
process (history_writer on the forecast thread, gfs_history on its pump thread), beside whatever the other threads
read, and an ensemble roster's members share this lock instead of one of their own.
"""

from __future__ import annotations

import threading

NETCDF = threading.RLock()

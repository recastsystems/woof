# GFS v17 radiation group: Fortran reference

Rebuilds the CPU reference that `woof/core/gfs_radiation.py` is tested against.

1. Sources (public; ccpp-physics Apache-2.0, rte-rrtmgp BSD-3-Clause):
   `git clone https://github.com/ufs-community/ccpp-physics && git -C ccpp-physics checkout 8b1a008`
   then `git -C ccpp-physics submodule update --init physics/Radiation/RRTMGP/rte-rrtmgp` (v1.9.3, c4098f55).
2. `patch_cloud_mp.py` copies `GFS_rrtmgp_cloud_mp.F90` to `../patched/` and routes TEMPO
   (imp_physics 88) through the Thompson branch with TEMPO's radii (stock code has no 88 branch).
3. `build.sh` compiles the radiation group with UFS's physics flags for GNU
   (`-fdefault-real-8 -fdefault-double-8`, `-O2 -ffp-contract=off`), the serial `mpi_f08` and
   `ccpp_kinds` stand-ins, and `jdn_calendar.f90` (Julian day <-> date, written from Fliegel and
   Van Flandern 1968, for the two calendar calls in radiation_astronomy.F90).
4. Fix files: NOAA's GFS fix bucket (see `recast-woof-data/.../rrtmgp/gfs_v17/PROVENANCE.md`), linked
   into the run folder under the names GFS reads (`solarconstant_noaa_an.txt`,
   `co2historicaldata_YYYY.txt`, `co2historicaldata_glob.txt`, `co2monthlycyc.txt`,
   `optics_{BC,DU,OC,SS,SU}.dat`).
5. `prep_columns.py HISTORY INIT CLIM cols.bin 2048` picks real columns of a 60 km history;
   `gfs_rad_driver cols.bin ref.bin FIXDIR` runs the group; `colcheck.py cols.bin ref.bin DATA`
   compares the GPU path; `make_oracle.py` cuts the unit-test oracle.

Driver order: GFS_rrtmgp_pre_init, rrtmgp_lw/sw_main_init, GFS_rrtmgp_setup_init and
_timestep_init, GFS_rad_time_vary (MPAS, seeds over the whole mesh), GFS_rrtmgp_pre,
GFS_rrtmgp_cloud_mp, GFS_rrtmgp_cloud_overlap, rrtmgp_sw_main, rrtmgp_lw_main, the RRTMGP branch of
GFS_radiation_post (compute_heating_rate), and dcyc2t3 three steps later. funcphys' gfuncphys is
called first, as GFS's physics init does (GFS_rrtmgp_pre reads fpvs).

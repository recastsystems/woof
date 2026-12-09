# strict_seeds_20240521

`thompson_columns_i190_j209.npz` (sha256 7bac48415e4097ddccc94ae50dc24af48eb78f00a926e5c88dad04f35cd45c2b):
three classic Thompson (mp_physics = 8) columns of the 21 May 2024 12 UTC, 500 x 400 x 49, 3 km, 15 s case, global
column i = 190, j = 209 (Fortran, 1-based), at itimestep 10, 11 and 12, with every word WRF 4.6.1 wrote for them.

## Where the words come from

- WRF 4.6.1, unmodified NCAR source, configure option 34 (dmpar), gfortran 13.3.0, glibc 2.39, OpenMPI 4.1.6,
  FCOPTIM `-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize`, on an x86-64 CPU with FMA and AVX2 (glibc's
  libm then runs its FMA builds of expf, logf and powf).
- A diagnosis copy of that tree, changed only by `tools/strict_seed_columns/dump_patch.py`: WRITE statements after
  mp_gt_driver's call to mp_thompson that dump the column's driver inputs (th, pii, p, w, dz8w and the eight
  species, still in the 3D arrays) and mp_thompson's outputs (the eight species, t1d, and pptrain, pptsnow,
  pptgraul, pptice) as raw big-endian float32.  No value is changed; the run it was taken from was compared with
  the pristine build's.
- `col_geop` (the 50 geopotential faces) is the strict run's phb + php for the same column and step
  (`tools/strict_seed_columns/capture_arwen_column.py`): the dump holds dz, not the faces.
  `tools/strict_seed_columns/make_fixture.py` checks that these faces give WRF's dz8w word for word at all three
  steps before writing the file.

## Keys

`col_th, col_p, col_w (50 faces), col_geop (50), col_qv ... col_nr`: inputs, (3, 49).  `wrf_qv ... wrf_nr`,
`wrf_t1d`: WRF's outputs, (3, 49).  `wrf_ppt`: (3, 4), pptrain, pptsnow, pptgraul, pptice.  `dt` = 15,
`itimestep` = [10, 11, 12].

## What it gates

`tests/test_strict_wrf461_seeds_20240521.py::test_classic_thompson_replays_wrfs_column_at_the_seed`: under
GPUWM_WRF_EXACT=1 the classic unit must write every one of these words.  With the separately rounded powf
(gfk_pow) it writes QSNOW at step 11, k = 24, 1 ULP apart (0x39a0dce0 against WRF's 0x39a0dcdf).

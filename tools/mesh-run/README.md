# mesh-run: every mesh through the ordinary doors, on a real card

Orchestration only (shell and a few lines of Python); the measuring is `rw_mpas_meshq` and `rw_mpas_ringq`.
`MESH_RUN_ROOT` names the folder runs, logs and tmp go in, and `HEXVENV` a venv with woof hex installed;
`twin_rows.py` takes `HEX_SRC` for a woof hex source tree when woof hex is not installed.

- `door.sh NAME BACKGROUND_KM FINE_M RADIUS_KM CARD GEOG [door words]`: one zoom globe through
  `woof hex mesh-plan --global-mesh --point ... --generate [--run ...]` with hrrrv5 + the storm scheme, as the
  site calls it.
- `specdoor.sh NAME SPEC.json CARD GEOG [door words]`: the same door fed a generator spec (`--spec`), which is how
  a row mesh (`woof.hex.mesh_ask`) runs with no hand work. `MESH_EXE=...` gives another generator build through the
  door's own `--mesh-exe`.
- `twin_rows.py`: scaled twins of row meshes for a 16 GB card (same fine spacing and rings, smaller zone, coarser
  far globe).
- `ring_table.py SKIP NAME...`: prints `rw_mpas_ringq` JSONs as one table.

Measured 18 Nov 2026:

- a zoom globe on hrrrv5 steps at NOAA's deck step (20 s near 3 km) whatever the door's ADMIT line prints (18 s);
- the hrrrv5 start needs `lai_modis_30s`, `modis_landuse_20class_15s`, `bnu_soiltype_top` and `bnu_soiltype_bot` in
  the geography root;
- the door refuses an `--out-dir` that holds a receipt: each try is a fresh folder.

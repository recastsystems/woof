# GFS v17 photochemistry forcing files (fetched tier, not packaged in wheels)

The two NRL photochemistry forcing files are fetched on demand from NOAA's public GFS fix
bucket (`https://noaa-nws-global-pds.s3.amazonaws.com/fix/am/20220805/`) into
`~/.cache/gpuwm/gfs_v17/` (override with `GPUWM_GFS_PHOTOCHEM_DIR` or
`GPUWM_GFS_RADIATION_DATA`; `GPUWM_OFFLINE=1` disables network fetches).

Authoritative manifest: `gpuwm/data/gfs_v17/radiation_fix_manifest.v1.json`.

| File | Bytes | SHA-256 |
|---|---:|---|
| `ozprdlos_2015_new_sbuvO3_tclm15_nuchem.f77` | 1114844 | `41315c2c3ae49311a6e2ca36b0e08ace6242e1d15cf3ae08f2f90644094a5cc5` |
| `global_h2o_pltc.f77` | 778256 | `2d710cc6a58e077bcd4f0b8440dbe23397636d677aa442b311b6fec67a3e6f61` |

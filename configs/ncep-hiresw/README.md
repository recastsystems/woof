# NCEP HiresW ARW rows (hiresw.v8, retired 2026-11-03 except Guam)

One `woof go` row per HiresW ARW member, translated from NCEP's own namelists (`namelists/`, from the
hiresw main_wcoss2 tree) by `woof import-namelist`: grid, 51 levels and p_top 50 hPa (41 for mem2),
dt, WSM6 / YSU (MYJ for mem2) / MM5 (Eta) surface layer / Noah / RRTM LW + Dudhia SW, no cumulus,
diff_opt 1 km_opt 4, positive-definite advection, spec_bdy_width 5, hourly history, auxhist3 hourly.

| row | domain | grid (mass) | dt | start / boundaries |
|---|---|---|---|---|
| hiresw_conus_arw | CONUS 3.2 km Lambert 40N 98W | 2028 x 1247 x 50 | 18 162/191 s | RAP analysis start (`initial_source = "rap"`), 6-h-old GFS 0.25 boundaries (`gfs-pressure`, the mapped route that reads initial_source) |
| hiresw_ak_arw | Alaska 3 km Lambert 61N 153W | 1385 x 1133 x 50 | 15 15/119 s | 6-h-old GFS 0.25 |
| hiresw_hi_arw | Hawaii 3 km | 399 x 319 x 50 | 18 3/4 s | 6-h-old GFS 0.25 |
| hiresw_pr_arw | Puerto Rico 3 km | 577 x 382 x 50 | 18 3/4 s | RAP analysis start, GFS boundaries (`gfs-pressure`) |
| *mem2 rows | same grids, 41 levels, MYJ / Eta | | | no [fetch]: NCEP drove them from NAM; they need the WOOF-NAM source row (not built) |

The dates in each row are an example cycle; `woof hiresw run --domain hi --cycle YYYYMMDDHH --out DIR` sets them, runs
the row and writes its product files.
`*_proof12h.toml` are the 12 h proof variants that were run (2026-11-06 00Z CONUS, 06Z Alaska).

Products (experimental, opt-in; docs/ncep-suite.md): `woof hiresw post --run RUN --domain hi
--cycle YYYYMMDDHH --out DIR` writes NOAA's hiresw.tCCz.arw_5km.fFF.{conus,ak,hi,pr}.grib2 shapes with `rw_rrfs_upp`
(woof/data/ncep_suite/hiresw_extras_profile.json) and `rw_ncep_products` (woof/data/ncep_suite/hiresw_arw.json).
Not claimed bitwise to WRF: same configuration on WOOF-ArWen; our static fields are not NCEP's '2m' geog.

# NCEP retired-suite products (experimental, opt-in)

NCEP retired HiresW (except Guam), HREF and SREF on 2026-11-03. woof can make files in the same shapes from its own
runs. Everything on this page is opt-in and labelled experimental: no default run reaches it, and a plain `woof go`
writes the same files with or without it. The files are ours, not NOAA's: every message carries centre 7 with
generating process 254.

These files were out of gpuwm 3.0.11 to 3.0.13 and are back in 3.0.14.

The three Rust programs below are not in the platform wheel. The first command that needs one downloads it from this
release's bridge bundle and checks its size and SHA-256 (`woof fetch-bridges` stages all of them at once). In a source
checkout, `cargo build --release -p rw-grib2export -p rw-ncep-products -p rw-href` under `tools/rustwx` builds them.
Each can also be named by its variable: `WOOF_RW_RRFS_UPP`, `WOOF_RW_NCEP_PRODUCTS`, `WOOF_RW_HREF`.

## HiresW ARW

The rows in `configs/ncep-hiresw/` are NCEP's hiresw.v8 ARW members (CONUS 3.2 km, Alaska, Hawaii and Puerto Rico 3 km)
translated from NCEP's own namelists: WSM6, YSU, MM5 surface layer, Noah, RRTM longwave and Dudhia shortwave, no
cumulus, 50 levels to 50 hPa.

```
woof hiresw run --domain hi --cycle 2026120812 --hours 48 --out hiresw
```

This writes the row with your cycle to `hiresw/`, runs it (fetch, preparation, forecast and GRIB2, as `woof go` does)
and puts the product files in `hiresw/hiresw.20261208/`. `--domain` is `conus`, `ak`, `hi` or `pr`; `--dry-run` prints
the plan and fetches nothing. For a run that is already there, `woof hiresw post --run RUN --domain hi --cycle
YYYYMMDDHH --out DIR` writes the product files alone.

The product step writes `hiresw.tCCz.arw_5km.fFF.<domain>.grib2` and `.idx` for f00-f48 on NOAA's grids, in NOAA's record order.
`rw_rrfs_upp` writes five records the run's own GRIB2 does not carry (LFTX, PLI, 4LFTX, HINDEX, ABSV 500 hPa);
`rw_ncep_products` writes the product file from the table `woof/data/ncep_suite/hiresw_arw.json`. Records the run
cannot make are left out and named with their reason in `<product>.receipts.jsonl` (in the 2026-11-06 runs, 10 per
hour: MSLET, MNUPHL 2-5 and 0-3 km, MXUPHL 0-3 km, MAXRH/MINRH, instantaneous UPHL, REFD 263 K max, LTNG, MDIV).
Precipitation type is the explicit HRRR-style method, not NCEP's four-algorithm type, and each record says so.

Not built: the 2p5km smartinit set, Alaska arw_3km, BUFR soundings, the mem2 rows' boundaries (they need a WOOF-NAM
source row) and the FV3 members.

## HREF-style CONUS ensemble products

```
woof href --cycle 2026120812 --hours 1-12 --out href
```

With nothing else named, the members are the newest HRRR and RRFS v1 runs and an older one of each (6 h for HRRR, 12 h
for RRFS), read from NOAA's public files, only the records the products need. NOMADS keeps RRFS v1 for a few days only;
an older cycle still has its HRRR members, and a member with no files is named and left out. The files are in
`href/href.20261208/ensprod/`. Your own members join with `--local-root`: `--members hrrr,hrrr_lag6,arw --local-root
hiresw` adds the CONUS run that `woof hiresw run --domain conus --out hiresw` wrote.

`rw_href` writes the HREF v3 CONUS set `href.tCCz.conus.{mean,pmmn,sprd,prob,lpmm,avrg,eas}.fFF.grib2` from a 529-row
table, with the regrid, means, spread, probabilities, neighbourhood probabilities and EAS on the card and the
probability-matched means across all cores. Members are data rows (`woof/data/ncep_suite/href_sources.json`): HRRR, RRFS,
WOOF-NAM nests and HiresW ARW runs.

## SREF grid 212

```
woof sref table
woof sref run --cycle 2026120903 --hours 24 --members ctl,n1,p1 --out sref
```

`table` prints the 26 members and which engine runs each. `run` writes the ARW members' configuration, runs them as one
ensemble (`woof go`), writes each member's GRIB2 and then the ensemble files under
`sref/sref.20261209/03/ensprod/`; without `--members` it runs all 13 ARW members, and `--dry-run` prints the plan. `woof
sref products --run RUN --cycle 2026120903 --out sref` writes the files of a run that is already there. The NMMB half
runs in WOOF-NAM: `woof sref nmb-roster --out sref_v7_nmb.json`, then `woof-nam ensemble --roster sref_v7_nmb.json
--runnable-only`.

The 26-member v7.1 roster is data (`woof/data/ncep_suite/sref_v7_members.v1.json`); 16 members run today (the other
10 NMMB members need schemes not yet ported). Only the grid 212 mean, spread and probability files are made.

## Where these came from

The wave-2 runs of 2026-11-06 (CONUS and Alaska 48 h on two cards, Hawaii and Puerto Rico 48 h on one; HREF 11-06 12Z
f01-f48 against MRMS; SREF 8 members, 87 h). Methods: the HREF products follow the HREF v3 ensemble-product code
written at NCEP (US government work, no licence attached). The HiresW extras and NAM records in `rw_rrfs_upp` are
written from the published papers named in its source.

The 3.0.14 runs of 2026-12-08 12Z, from this release's code. HREF CONUS f01-f12 from four real members (HRRR, the
06Z HRRR, RRFS v1 and the 00Z RRFS v1): `rw_href` wrote all seven file types for every hour (84 files) in 47 s on one
card, 3.2 to 4.2 s an hour. HiresW Hawaii from `configs/ncep-hiresw/hiresw_hi_arw.toml` with `start_time` and the
cycle set and the run cut to 6 h: `woof go ... --grib2` took 3 min 56 s from launch to done, and `post` wrote
`hiresw.t12z.arw_5km.f00` to `f06` on the 223 x 170 Hawaii grid, 263 to 280 of the table's records an hour, with
the rest named in the receipts. SREF: `arw-config` for 2026-12-09 03Z writes the 13-member ARW configuration; no
SREF ensemble was run for 3.0.14.

HREF's localized probability-matched mean (the `lpmm` file) is written fresh from the published papers, not from
HREF's code, and is not bitwise equal to NOAA's file. `rw-href/src/lpmm.rs` follows Ebert (2001, Mon. Wea. Rev. 129,
2461-2480) for the probability-matched mean, Clark (2017, Wea. Forecasting 32, 1569-1583) for its localized form, and
Snook et al. (2019, Wea. Forecasting 34, 781-804) for the patch-wise version: 6 x 6-point patches, each matched over the
patch plus 30 points on every side, 0 where the ensemble mean is under 0.01 mm, then a 3 x 3 Gaussian smoothing with
sigma one grid point. HREF's own `lpm.f` was written at CAPS (University of Oklahoma) and carries no licence, so it was
not read or ported.

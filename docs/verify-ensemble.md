# woof verify-ensemble (experimental)

Scores any ensemble, and the baselines beside it, against observations by lead hour. EXPERIMENTAL and opt-in: it runs
only when called, and no forecast reads it.

```
woof verify-ensemble --members LIST.json --baselines BASE.json --obs OBS.json --out DIR [--keep-fields]
```

Writes `DIR/scores.json` (schema `gpuwm.verify-ensemble.v1`), `points.csv`, `rank.csv`, `events.csv`,
`reliability.csv`, `fss.csv`, `stations.csv` (every station and what the surface rule did with it) and `charts/`.
The numbers come from the shipped Rust verification engine, `rw_verify --ensemble-score` (rw-wrfbatch's
`ens_score.rs`, found as `woof doctor` finds `rw_verify`; an older build without the scorer is refused by name).
GRIB2 is decoded by the engine's own `grib2_dump` bridge. Python reads files, fetches observations and draws the
charts.

## LIST.json: the members

```json
{"name": "roster 2026-10-20T00", "init": "2026-10-20T00", "hours": 48,
 "lattice": {"member": "m1"},
 "scoreMembers": true,
 "members": [
   {"id": "m1", "engine": "hex", "kind": "pool", "path": ".../members/m1/pool", "label": "HRRR start"},
   {"id": "m2", "engine": "regional", "kind": "wrfout", "path": ".../members/m2/wrfout", "label": "RRFS start"},
   {"id": "m8", "engine": "hex", "kind": "pool", "path": "<cycle C-6>/members/m1/pool", "label": "control 6 h older"}],
 "expand": [{"kind": "ensemble-run", "path": "<woof go --members N --keep-member-files run folder>", "engine": "regional"}]}
```

- Kinds: `wrfout` (a folder of `wrfout_d01_*`), `pool` (one NetCDF per valid time on the roster lattice: XLAT/XLONG
  and fields under the collector's names `temperature2`, `dewpoint2`, `wind10`, `u10`, `v10`, `gust`, `refl`,
  `rain_total` or `qpf_1h`, `ltg3`, `psfc`, `t850`/`u850`/`v850`..., or the wrfout names), `npz-extract`
  (one .npz of arrays `lat`, `lon`, `land`, `hgt`, `times`, `t2`, `td2`, `ws10`, `refc`, `rain`).
- `expand` also takes a `woof go --roster` run: `{"kind": "roster-run", "path": RUN, "roster": ROSTER.json,
  "previous": RUN_C-6}`
  reads each row's `members/<row id>/pool` (else `wrfout`); a reuse row (`engine: reuse`, `from.row`) reads that row
  of the earlier run, with the engine of the row it repeats. A row with nothing to read (its member did not run, or a
  reuse row with no earlier run) is scored without and named in `scores.json` `members_missing`.
- Pool folders: the hex door's frames (XLAT/XLONG in each frame, NaN outside the 3 km core) and woof's
  `gpuwm.member-pool.v1` (frames listed in `pool.json`, the lattice in `coordinates.nc`) are both read.
- A roster with hex members is scored inside their core only (a group is scored where all its members have a value),
  while a baseline is scored over the whole lattice. To compare the roster with HRRR, RRFS and REFS on the same
  station-hours and cells, set `"commonSample": true` in OBS.json.
- Members are aligned by valid time: a member from an earlier cycle (a lagged member) is scored on the hours it
  shares with the window, read from its own files; nothing is shifted by hand.
- The lattice is the named member's grid (default: the first), or a rectangle of its own:
  `"lattice": {"domain": {"lat": 36.0, "lon": -97.5, "widthKm": 1500, "heightKm": 1100, "dxKm": 3}}` (land from
  HRRR's analysis), which also scores baselines with no member at all. Members on another grid are put on it by the nearest
  cell within one lattice spacing (Rust regrid).
- Groups scored: the whole ensemble; each engine's members when there is more than one engine (`name [hex]`,
  `name [regional]`); each member alone when `scoreMembers` (default for 10 members or fewer); each baseline.

## BASE.json: the baselines

```json
{"baselines": [{"id": "HRRR", "kind": "hrrr", "cycle": "2026-10-20T00"},
               {"id": "RRFS", "kind": "rrfs", "cycle": "2026-10-20T00"},
               {"id": "REFS", "kind": "refs-recipe", "cycle": "2026-10-20T00"},
               {"id": "HREF-HRRR", "kind": "href-hrrr", "cycle": "2026-10-20T00"}]}
```

- `hrrr`: HRRR wrfsfc (noaa-hrrr-bdp-pds); deterministic, and in event scores a one-member ensemble (0/1
  neighbourhood probabilities).
- `rrfs`: RRFS 3 km CONUS 2dfld (noaa-rrfs-ops-pds, full state from 2026-08-12).
- `refs-recipe`: REFS from its public members by the SCN 26-48 recipe, 14 members: RRFS deterministic now and 6 h
  old, RRFS ensemble m001-m005 now and 6 h old (`rrfsens.*`, from 2026-09-09 12Z), HRRR now and 6 h old.
- `href-hrrr`: what is still archived of HREF v3: HRRR now and 6 h old. HiResW ARW and FV3 have no public archive
  (no AWS bucket); the NAM nest is on `noaa-nam-pds` until its retirement but its grid has no row here yet.
- Read by `.idx` byte ranges; upper levels (850, 500, 250, 200 hPa) only at 00Z and 12Z when a sounding site is on
  the lattice. Grid-relative winds are turned to earth-relative before u and v are scored.

## OBS.json: the observations

```json
{"asos": {"csv": ["asos-may.csv"]},                         // or {"fetch": {"networks": ["OK_ASOS", "KS_ASOS"]}}
 "raob": {"csv": ["raob-may-KOUN.csv"]},                     // or {"fetch": {"stations": ["KOUN", "KDDC"]}}
 "ndbc": {"files": ["42019-2026.txt.gz"], "table": "station_table.txt"},
 "mrms": {"fetch": true}, "glm": {"fetch": true},
 "surfaceRule": "nearest-land", "matchMinutes": 15, "edgeCells": 10, "stationMaxKm": 3.0,
 "commonSample": false, "obsError": {"t2": 1.0},
 "events": [...], "pointEvents": [...]}
```

- ASOS: IEM CSV (`station,valid,lon,lat,elevation,tmpf,dwpf,...,sknt,gust`), the report closest to each valid hour
  within `matchMinutes`. Gust is the reported gust, or the wind speed when the report has no gust group.
- Soundings: IEM RAOB CSV, mandatory levels 850, 500, 250 and 200 hPa: T, u, v and speed. Member columns are read at
  the site's cell and interpolated in log p (Rust). A site's place comes from IEM's RAOB network table, or from
  `"raob": {"sites": {"ID": [lat, lon]}}`; a sounding from a site in neither is refused by name.
- Buoys: NDBC stdmet. The wind is brought from the height of the buoy's anemometer (3 to 5 m) to 10 m with the neutral
  wind law and scored against the model's 10 m wind; pressure against surface pressure on the water cell. The heights are
  those of NDBC's station pages (read 24 Dec 2026, `ndbc_anemometers.py` in the package); a refitted buoy may
  have stood higher or lower on an older date. `"ndbc": {"heights": {"41009": 3.8}}`, or the path of such a file, adds
  to them. A buoy with no known height is named in the log and in `scores.json`
  `observations.buoys_without_anemometer_height`, and its wind is left out.
- MRMS: MergedReflectivityQCComposite nearest each hour (within 5 min) and MultiSensor QPE 01H Pass2, fetched for the
  window only; cells with no coverage are left out.
- GLM: GOES L2 LCFA flash centroids in the hour ending at each valid time, binned to the lattice (Rust). The satellite is
  the eastern one of each hour: GOES-16 up to 7 April 2025 00Z, GOES-19 after it; `"satellite": "goes18"` names another.
  A full hour has 180 files; an hour with fewer than 170 is missing, is not scored, and is named in the log and under
  `observations.gridded.glm_flashes.hours_missing`.
- Station height: 2 m temperature and dew point are moved from each member's and baseline's own ground to the station's,
  as `woof verify` does: temperature by 0.0065 K a metre and left out beyond 500 m, dew point by 0.0012 K a metre and
  never above the temperature. The ground is `HGT` (wrfout, pool frames or the pool's `coordinates.nc`), `hgt` in an
  extract, and the baseline's own surface height. A member or station with no height is scored as published;
  `scores.json` `observations.station_height` names them. `"stationHeight": false` scores all as published.
- Surface rule `nearest-land`: a land station whose nearest cell is water is moved to the nearest land cell within
  1.5 spacings, else dropped (a buoy on a land cell the same way to water); `nearest` keeps the nearest cell.
- `commonSample`: every group scored on the same station-hours and cells (all members of all groups present). A member
  that carries no value of a variable at all takes no part in that variable's sample; it and the groups that hold it are
  named under `points_skipped`, as `events_skipped` does for events.
- Observation errors (standard deviations) default to t2 0.8 K, td2 0.8 K, ws10 1.0 m/s, gust 2.0 m/s, buoy wind
  1.0 m/s, buoy pressure 100 Pa, sounding T 0.8 K, u and v 2.0 m/s. Override per variable with `obsError`.

- MRMS reflectivity: -999 (no coverage) is left out; -99 (covered, no echo) is a real no-event, kept as -30 dBZ.
  QPE below 0 (-3, no coverage) is left out.
- Fetched baselines and gridded observations are kept on the lattice in `DIR/baseline-cache/`, one file per valid
  hour (baselines by source, cycle, member, valid hour and lattice; MRMS and GLM by product, valid hour and lattice),
  so a rerun over other hours or from another start reads the hours it already has and fetches only the rest. An
  hour with nothing posted is not kept: the next run asks for it again.

## The scores

- Points (by lead and over all leads): bias, RMSE and MAE of the ensemble mean; spread (RMS of the member standard
  deviation, ddof 1); `spread_obs` with the observation error in quadrature; `spread_error_ratio` =
  spread_obs / RMSE; `spread_error_ratio_corrected` = sqrt((N+1)/N spread^2 + obs_error^2) / RMSE (1 for a reliable
  ensemble); CRPS (empirical) and fair CRPS; rank histograms (members perturbed by the observation error, ties
  random, seeded), `rank_outer_over_flat` = the larger outer bin over 1/(N+1).
- `t2_debiased`, `td2_debiased`: each engine's mean error over the whole sample removed from its own members.
- Point events (default gust >= 18, 23.1 and 26 m/s, that is 35, 45 and 50 kt; 10 m wind >= 10 m/s): Brier, Brier
  skill against the sample's own
  frequency, reliability (11 bins), ROC area (101 levels).
- Gridded events (default reflectivity >= 35 dBZ and 1 h rain >= 1 mm against MRMS, NMEP 27 km; lightning threat
  LTG3 >= 0.5, 1 and 2 flashes km-2 per 5 min and flash rate >= 1, 10 and 50 per hour against at least one GLM flash in
  the hour, NMEP 18.52 and 9.26 km, the 10 and 5 nautical mile aviation vicinity radii): the share of members with
  the event anywhere in a (2r+1)^2 square against the observed event in
  the same square (NMEP), Brier, BSS, reliability, ROC; FSS of the neighbourhood ensemble probability (eFSS), the mean
  member FSS, and members against each other (dispersion). An event is left out of any group with a member that
  carries no field for it (a member with no lightning threat plane takes lightning out of the whole pooled group);
  `scores.json` `events_skipped` names the event and the members lacking it.

## Tests

`tests/test_verify_ensemble.py`: a reliable synthetic ensemble gives a flat rank histogram and spread equal to error;
observation error in quadrature restores both when the observations carry it; a constant ensemble has zero spread and
only outer ranks; one member's CRPS is its MAE; perfect and unrelated event forecasts; the coastal surface rule; the
whole front door with a lagged member aligned by valid time and the per-engine bias removal; pool frames on another
grid; roster-run rows with the reused member; a `gpuwm.member-pool.v1` folder read through its index; a roster row
with nothing to read named in `members_missing`.

# Starting a region from a REFS member (experimental)

NOAA's RRFS ensemble (REFS) publishes five perturbed members, `m001` to `m005`, four times a day at 00, 06, 12 and 18 UTC,
hourly to 60 h, on RRFS v1's 3 km CONUS map. The source row `rrfs-ens` (aliases `refs`, `refs-member`, `rrfsens`)
starts a hex region from any one of them, at any cycle still in the public archive (from 2026-09-09 12Z), at any lead,
with the same member's later hours as its lateral boundaries.

```
woof hex regional --point 41.5,-75.0 --radius-km 220 --fine-dx-m 3000 --background-km 96 \
    --source rrfs-ens --member m003 --cycle 2026-12-07T00 --hours 6 --work-dir run \
    --forecast-arg=--physics-suite=hrrrv5
```

- `--member m003` (also `3` or `003`): NOAA's member tag. There is no control member.
- `--lead-hours 6 --cycle 2026-12-06T18`: a time-lagged start, member 3 of the 18Z run at its 6 h forecast, valid 00Z.
  The member's hours 6 onward are fetched (not 0 onward) and drive the boundaries.
- `--boundary-source rrfs-ens` (the default: the member's own hourly leads), `rrfs` (the deterministic RRFS of the same
  cycle), `gfs`, or a member of a global ensemble: `gefs` (3-hourly edges), `ifs-ens` (3-hourly), `aifs-ens` (6-hourly).
- `--boundary-member TOKEN` (experimental): the boundary row's member when it differs from the start's, in that row's own
  words (`3`, `gep03`, `m001`). `--boundary-source gefs --boundary-member 3` gives member 3 GEFS gep03's edges; with no
  `--boundary-source`, `--boundary-member m001` gives it REFS m001's edges. Unset, the edges read the start's member
  number (REFS m003 with `--boundary-source gefs` reads gep03). A global ensemble's edges give the edges spread of their
  own and reach past REFS's f060 (GEFS posts to 384 h, IFS and AIFS ENS to 360 h); they are coarser (0.5 and 0.25 degree)
  and posted less often than the member's own hourly 3 km leads. Under `--members`, one token gives every member those
  edges, and a spec with one member per start member (in `--members` order) pairs them; a lagged copy takes its
  member's edges. Only the members whose edges come from that row are counted: a deterministic extra that keeps its
  own edges (`rrfs` under `--boundary-source gefs`) takes none, so `--members all,rrfs,hrrr --boundary-source gefs`
  pairs with `1-6` (five REFS members and hrrr). AIFS ENS members are written `pf1`..`pf50` (or `1`..`50`), its
  control `cf`.
- `--start-condensate companion`: the deterministic RRFS of the same cycle and lead lends its cloud and precipitation to the
  member's start (and to its own boundary hours). Default `source`: as published.
- Host memory: a member compose holds 10.7-11.6 GB on a 220 km region (7 hours); with `--start-condensate companion`
  21.7 GB. The engine prices one time before decoding and refuses by name when the machine lacks it.
- `--source-cache DIR`: members of one cycle share the deterministic companion's files (fetched once per cycle and lead).
- Both hex physics routes: the RRFS suites (`hrrrv5`, `rrfs_*`: nine RUC soil nodes, the RRFS producer) and the MPAS-A and
  WOOF-ArWen suites (four soil layers).

Every option is off by default; a run without them is the run it was. The products manifest and the soundings name the
start `Init REFS m003 7 Dec 2026 00Z` (`Init REFS m003 6 Dec 2026 18Z +6h` for a lagged start); the map headers show the
valid start time. NOAA is the source of the data, not the author of the run.

## What a REFS member is, and is not

These limits are properties of the published files (read from the files and their GRIB2 inventories), not of hex:

- **A member differs only below 250 hPa and at the surface.** The member files carry 14 pressure levels from 250 to
  1000 hPa (250, 300, 400, 500, 600, 700, 750, 800, 850, 900, 925, 950, 975, 1000; the deterministic file has 31 in that
  range) and a few surface fields (2 m temperature and dewpoint, 10 m wind, surface pressure). Everything above 250 hPa,
  and the soil, snow, skin temperature and sea ice, comes from the deterministic RRFS of the same cycle and lead (the
  companion), so all five members are identical there.
- **A member starts dry.** No member file carries cloud water, ice, rain, snow or graupel. The start has none, and the
  first hours spin up: at f001 a member shows scattered cells where the deterministic start has a solid shield, and it has
  rebuilt a shield of its own by about f003 to f006. A time-lagged member is just as dry (no lead of a member file carries
  condensate), and so are the member's own boundaries. `--start-condensate companion` lends the deterministic run's
  clouds, which sit on the member's winds and temperatures, not the member's own.
- No member native-level, initial-condition, boundary or restart files are published; no 13 km North America member grid.
- The CONUS map only. Alaska, Hawaii and Puerto Rico are the rows `rrfs-ens-ak`, `rrfs-ens-hi` and `rrfs-ens-pr`.
- The member compose needs gpuwm 3.0.13 or later; an older engine is refused by name before any download.

## Status (experimental)

Experimental and off by default. With no REFS option given, a plain RRFS region writes the same model output as a
run without the option, on both physics routes: q3.96.30120, 2026-12-07 00Z, plan through a 1 h forecast, 0 of 1,227
(hrrrv5) and 0 of 566 (arwen_mpas_column) NetCDF variables differ, bit for bit, and the map store frames are
byte-equal (only logs, timestamps and source-path hashes differ). With the start options given but left at their
defaults (`--start-condensate source --source-cache DIR`) the run was checked on hrrrv5 only, 6 h, maps included.

What holds, measured on REFS 2026-12-07 00Z over a 3 km region of 30,120 cells (41.5N 75.0W, 220 km):

- A member's start and boundaries are its own published fields at the asked cycle and lead (checked against an
  independent ecCodes decode of the member's own GRIB2: T850 0.24-0.31 K rms, against 0.67-0.95 K for another member).
- The 2 m humidity is the member's own: `RH` at 2 m is derived from the member's 2 m dewpoint and temperature
  (ungrib's formula). Engines before gpuwm 3.0.13 wrote none, and every member started with q2 = rh2 = 0.
- Both physics routes, one member or many (`regional --members`, docs/regional-ensemble.md), lagged members, the
  companion condensate, other ensembles' edges, the recentre on an analysis (docs/recentre.md), and the ensemble maps.

What does not hold yet, by name:

- **WOOF-ArWen route (`arwen_mpas_column`), western inflow rim.** From a member start a 35-40 dBZ straight-edged strip hugs
  the west and south-west rim at f001-f002 and the 6 h rain piles up along that rim. A plain RRFS start shows a weaker
  strip on that route too; the MPAS route (`hrrrv5`) does not show it. Read the WOOF-ArWen route's maps away from the
  western rim.
- **Resident WOOF-route members** (more than one member per card) stop at their first step about half the time (a
  pad-column validation failure, a shared-state race between members of one card). The door then runs those members
  alone, so the run completes and the members are bit-identical to solo runs; it costs the failed group's time.
  `--members-per-card auto` runs WOOF-route regional members one to a card and so avoids it, as does
  `--members-per-card 1`; an explicit `--members-per-card N` packs N and meets the race.
- **Alaska, Hawaii and Puerto Rico start dry**: `--start-condensate companion` is refused there by name, and those maps
  have no deterministic RRFS row, so only `rrfs-ens-*` and `gfs` edges can be used.
- The member compose is detected by its marker (`woof.source_intermediate.MEMBER_COMPOSE`), and an engine without it
  is refused by name.

## Terms

NOAA RRFS and REFS data (`s3://noaa-rrfs-ops-pds`, NOMADS `com/rrfs/v1.0`) are US government data released through NOAA's
Open Data Dissemination programme under CC0-1.0 ("there are no restrictions on the use of the data"). NOAA asks that
it be credited as the source, that no endorsement or affiliation be stated or implied, and that modified data not be
presented as original NOAA data.

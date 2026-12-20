# Known issues

Each item says where it was measured. Items marked with an earlier version were measured on that version and were not
measured again since. The fixes of each version are listed in CHANGELOG.md.

## Needs gpuwm 3.0.15 or 3.0.16

Recast WOOF 1.2.10 carries gpuwm 3.0.18, so none of these three applies to it.

- **P3 with a convection scheme needs gpuwm 3.0.16.** With an older gpuwm, P3 (`config_microp_scheme=mp_p3`) with
  convection on would fill the map with false 25 to 30 dBZ echo, because convection gives P3 ice with no particle
  number. Such a run is refused by name before any download. Install gpuwm 3.0.16, or run P3 without convection; on a
  region that is `--forecast-arg=--physics-suite=arwen_mpas_column --forecast-arg=--physics=config_microp_scheme=mp_p3
  --forecast-arg=--convection=off`. P3 belongs to hex's ArWen physics, so a region must name that suite: its default
  suite runs MPAS physics, which has no P3, and P3 asked for there is refused before any download too. hex turns
  convection on at every spacing of 3 km and coarser. P3 with convection off is not affected.
- **Ensemble percentile maps need gpuwm 3.0.16 and at least five members.** Without either the other ensemble maps are
  drawn, and the receipt says why the percentile maps are missing.
- **ICON starts on the RRFS v2 suite or hrrrv5 need gpuwm 3.0.15** (RUC land). With 3.0.14 they are refused before any
  preparation, in one line.

## Forecasts

- **gfs_v17 runs hot over dry-season afternoon land.** With gpuwm 3.0.14 and 3.0.15 (0.7.6; 60 km, GFS 8 Dec 2026 12Z)
  the 2 m temperature reached 42.5 C in north-east Brazil at 16Z, against 38.1 C in NOAA's GFS from the same analysis,
  and the skin 84 C. gpuwm 3.0.16 corrects part of it, the canopy resistance: at 19 stations of north-east Brazil the 2 m
  error falls from +3.2 to +2.4 K (NOAA GFS +0.1 K), and the skin passes 65 C on 16 daytime land cells where 77 did (the
  hottest 78.5 C, 86.4 C before). Inland it is still warm: at 13.5 S 43.2 W 44.0 C, 42.5 C before. One case;
  docs/gfs-v17.md.
- **Top soil under snow warms 5 to 10 K in the first hour**, from every start source (0.7.5; 60 km, GFS 2 Dec 2026 18Z:
  4,364 land cells, nearly all under snow).
- **`icon` starts: the deepest soil layer (1 to 2 m) wets in the first hours** (0.7.5; land mean 0.340 to 0.385 over 6 h,
  4 Dec 2026 00Z). The upper three layers move less than 0.001. On `gfs_v17`, `WOOF_HEX_GFS_V17_WATER_TABLE_BALANCE=1`
  (experimental, 0.7.10) starts the water table in balance with that layer (CHANGELOG 0.7.10).
- **`gefs` starts have no cloud ice, rain, snow or graupel at the start**: GEFS publishes only cloud water (0.7.5).
- **`era5` starts carry ERA5's own snow**, which over the Tibetan Plateau puts snow on 89 % of land above 3,000 m where
  GFS has 33 %: at 6 h the 2 m temperature there is up to about 12 K colder than a `gfs` start (0.7.5; 120 km,
  27 Nov 2026 00Z).
- **`cfs` starts**: on 559,823 source points with snow water and no snow depth, the depth is set at a density of
  100 kg m-3 (0.7.5; 2 Dec 2026 18Z).
- **`tempo_edmf` cold starts**: in the first 10 minutes the 2 m humidity dips slightly below zero and reflectivity
  reaches 59 to 67 dBZ in places; both have settled by 1 h (0.7.6; 60 km, GFS 8 Dec 2026 00Z).
- **`--physics-row mpas`: `q2` and `qsfc` can be negative over high snow and sea ice**, as in native MPAS-A v8.4.2
  (0.7.6; 120 km globe, hours 1 and 2).
- **127 levels across several machines can stop** when one column's snow ratio leaves 0 to 1: a 15 km run on two
  machines stopped at hour 3.1 (seen once). Runs on one card were not affected.

## Memory and cards

- **The coupled ocean's card memory is not in the door's estimate** (0.7.6): a 120 km `gfs_v17` run coupled to the
  1 degree ocean held 13,674 MiB against 11,573 MiB predicted plus a 1,539 MiB margin. A card with little room past the
  estimate can run out of memory on a coupled run.
- **No whole `gfs_v17` gradient has been run on a card of compute capability 8.6 or 8.9** (Ampere and Ada, the 24 and
  48 GB classes among them). Up to 0.7.12 the derivative commands stopped there at their first TEMPO record, with
  cudaErrorIllegalAddress or "tape overflow". 0.7.13 corrects that build: all 40,962 columns of a 120 km step were
  reversed on a 24 GB card of capability 8.9. Capability 8.6 was not measured again. Compute capability 12.0 runs the
  commands whole. The forecast itself is not affected.
- **The first `gfs_v17` run on a machine compiles kernels the packs do not carry**, on one host thread, about 4.7 minutes
  on an 8-card 60 km run (0.7.6). Later runs read the cache.

## Derivatives (experimental)

- **A `gfs_v17` gradient over more than 1 h gives the temperature alone and leaves part of the physics out** (0.7.13).
  Its reverse is damped: it does not carry what a change of cloud, ice or snow particle size does to the radiation, nor
  the steepest part of the response of the microphysics, the convection and the boundary layer. On one case (120 km, 15
  steps of 720 s) the forward gave a 1 K edit, up and down, 90 % of what that gradient predicts; whether it is the exact
  derivative could not be judged. With the exact reverse the same window gave under 1 %. `WOOF_AD_STABILIZE=0` takes the
  exact reverse at any length. The other fields are kept in `sensitivity.UNCHECKED.nc`.
- **A `gfs_v17` gradient window that was not run is refused before any card is used** (0.7.13): a longer one, one at
  60 km, and some quantities and card sizes ([the table](hillclimb-investigate.md#where-the-gradient-is-taken)).
  `WOOF_AD_STABILIZE=1` runs one all the same, and its check then decides.
- **The `gfs_v17` adjoint test** passes every pair at 240 km over one step; at two steps and at 120 km some pairs read
  over the bar (0.7.4).

## Maps

- **Whole-globe sea-surface temperature and sea-ice maps show a thin line in the land colour near 80 N** (0.7.6). The
  renderer's land mask draws it; the field on either side is the model's.
- **On a coupled-ocean run ten lake and Arctic cells keep the skin temperature in the coupled `sst`** (0.7.6): two small
  spots near 0 F on the 120 km SST map.

# Hex coupled to the dynamic ocean (`--ocean-mode coupled`, experimental)

`woof hex forecast ... --ocean-mode coupled` couples hex, on its MPAS mesh, to gpuwm-global's dynamic ocean:
the 1440 x 1080 x 75 Murray tripolar ocean at its GFSv17-class 900 s step (KPP, frazil, a split-explicit free
surface), or the 1 degree ocean. Off by default: without the flag nothing of this mode is imported and a forecast is
byte for byte what it was.

```sh
# gpuwm-global 0.5.x and its dynamic ocean; gpuwm-global's own [ocean] extra brings the ocean package
# (the gpuwm_ocean module and the gpuwm-ocean command), which build-init --start rtofs imports
# recast-woof cannot share an environment with it: make one of its own, where the command is gpuwm-hex, not woof hex
pip install "gpuwm-hex[ocean]" "gpuwm-global[ocean]>=0.5.2,<0.6"

# public data for the atmosphere's day: ETOPO 2022 bed elevation, WOA23 temperature and salinity, and NOAA's
# RTOFS nowcast (about 6 GB, converted and removed), into ~/.cache/gpuwm-ocean/data/fixed and .../dated/YYYYMMDD
gpuwm-ocean fetch --date 2026-11-20 --ocean-only --analysis rtofs
D=~/.cache/gpuwm-ocean/data

# WOA23's salinity of all twelve months (about 53 MB each): a tripolar start reads them, and the fetch above brings
# only the day's month (gpuwm-global 0.5.2, recast-woof-ocean 0.1.2: build-init stops at the first one missing)
U=https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/salinity/netcdf/decav91C0/1.00
for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    f=woa23_decav91C0_s${m}_01.nc; [ -s $D/fixed/$f ] || curl -fsSL --retry 3 -o $D/fixed/$f $U/$f
done

# the ocean's grid and its start (--etopo-surface ETOPO_2022_v1_60s_N90W180_surface.nc, from NOAA's ETOPO 2022
# page, is optional; --start godas, the default, reads --godas-dir instead of --rtofs-dir)
gpuwm-global ocean build-grid --kind tripolar_025 --etopo-bed $D/fixed/ETOPO_2022_v1_60s_N90W180_bed.nc --out grid.npz
gpuwm-global ocean build-init --grid grid.npz --valid 2026112000 --start rtofs --rtofs-dir $D/dated/20261120 \
    --woa-dir $D/fixed --out init.npz

gpuwm-hex forecast ... --physics-suite tempo_edmf --dt 150 \
    --ocean-mode coupled --coupled-ocean-grid grid.npz --coupled-ocean-init init.npz \
    [--coupled-ocean-device 1] [--out RUN]
# through the global door: --ocean-mode coupled --coupled-ocean-grid grid.npz ...
```

In Python:

```python
from hexcore.ocean_coupled import forecast
forecast(["--mesh", ..., "--init", ..., "--physics-suite", "tempo_edmf", "--out", "RUN"],
         ocean_grid="grid.npz", ocean_init="init.npz", ocean_device=1)
```

## What crosses

Every physics step hex adds up, on the card in float64, the fluxes its own surface step took over each owned cell's
open water; every 900 s (the coupling window, the ocean's step; the physics step must divide it) their means go to
the ocean, and the ocean's top level comes back as the SST and skin of the owned cells. The atmosphere runs each
window on the SST from the end of the last one.

| To the ocean (window means, per unit cell area, open water only) | From hex |
|---|---|
| net shortwave | `swdown (1 - albedo)`; leads under ice: albedo 0.08 |
| net non-solar heat | `emiss (glw - sigma tsk^4) - hfx - lh`; leads: the water tile's own fluxes at the SST |
| wind stress | `rho u*^2` along the 10 m wind, rotated onto the tripolar grid |
| fresh water | the step's precipitation minus evaporation, and land runoff, over the ground and through the soil, routed to the nearest owned coastal sea |
| ice cover | hex's sea-ice fraction (held ice); with mEVP the ocean's ice goes the other way |

The exchange is gpuwm-global's `arwen_global.ocean_dyn.exchange` (hex is its `mpas_voronoi` row): conservative
weights made by our own code (each wet ocean cell cut into 6 x 6 sub-cells of exact spherical area, each given to the
hex cell holding its centre, cached beside the grid), one matrix and its transpose on the card. **One coastline:**
sea is the ocean's wet mask; a hex cell exchanges when it belongs to hex's connected open sea (the largest connected
body of water on hex's own mesh, so an inland lake never does, whatever the ocean grid holds) and overlaps ocean water,
and the ocean writes it by its ocean fraction (one minus GFS land and lake fractions); land fluxes never enter the
ocean and the ocean is written to those cells only. The start line counts the hex sea cells coupled, the sea cells the
ocean grid lacks (kept uncoupled), the inland water excluded and the land untouched. A wet ocean cell that hex calls all
land takes its nearest exchanging cell's fluxes; the count is in the receipt.

**Books, every window, printed and asserted:** the heat (J) and water (kg) the exchanging hex cells handed over
against what the ocean took, relative to the window's gross flux (the sum of the flux magnitudes, which cannot cross
zero in a day the way the net does), below 1e-12 or the run stops; beside them the ocean's own surface
heat for the window, its frazil, the over-ice heat and water hex's ice kept, and the SST range. A top level outside
-5..45 C stops the run before the atmosphere sees it.

**The coastline spread.** A hex cell that is all sea to hex but partly over land in the ocean's mask takes its
fluxes over its whole area, while the exchange's weights carry only its overlap with ocean water, so where the two
coastlines differ the overlap alone hands the ocean more or less than hex lost. Heat and fresh water are therefore
remapped with the global difference spread evenly over the wet ocean per unit area (ArWen Global's remap rule), and
the books are kept on hex's own cell areas: the ocean takes all that hex handed over. The size of the spread is
printed every window (`coastline_heat_rel`, `coastline_water_rel`). Stress and ice cover are not spread. Measured on
60 km hex and the 1 degree tripolar grid (2026-11-20, first 6 h): hex's exchanging cells cover 1.0044 times the
overlap area, and without the spread hex lost 7.0e18 J more than the ocean received (22 % of the net 3.2e19 J; the
coasts carry the strongest fluxes, the net is a small residual), about 0.9 W m-2 over the wet ocean.

A mesh that does not cover the ocean is refused by name (more than 5 % of the ocean's wet area under no open-sea hex
cell, as on a regional mesh): every ocean cell outside it would take an edge cell's fluxes. `--coupled-ocean-books F` (or `--out`: `RUN/coupled-ocean/
books.jsonl`) keeps them; with `--out` the run also writes the window forcing on the ocean grid every 6 h and the
ocean's state (theta, top-level currents, sea level, KPP depth) daily under `RUN/coupled-ocean/`.

**Ocean maps.** `woof hex products --forecast RUN ...` (and the global door's own products stage) draws the
coupled ocean from those daily state files with the package renderer, beside the atmosphere's maps, under
`<case>/global/ocean/<product>/<day>/`: `sst`, `sst_change` (from the run's first state), `current_speed` (top level),
`sea_level` and, with `--coupled-ocean-sea-ice mevp`, `ice_concentration` and `ice_thickness`. Each day is placed on a
regular 0.5 degree plane (0.25 degree for the 0.25 degree ocean) from the nearest wet ocean cell, land left empty; the
coupler writes the grid's cell centres once as `RUN/coupled-ocean/geometry.npz`. For a run made before 0.7.6 wrote
that file: `python -c "from woof.hex.coupled_ocean_products import write_geometry; write_geometry('RUN/coupled-ocean',
'grid.npz')"`. Under mEVP on the gfs_v17 route the gfs-sfcf `icec` and `icetk` are the coupled ice the physics ran on.

## Scope (experimental)

- **Sea ice:** by default hex's own, held on the analysis's ice cover; the ocean takes the leads' fluxes under ice and
  the over-ice terms are booked, not passed. At the start (gfs_v17) a cell takes the ocean's SST only where the
  init's ice fraction, the GFS ice fraction and slmsk all say open water; an ice cell keeps its skin in the 0 h
  frame. `--coupled-ocean-sea-ice mevp` runs the ocean's 5-category mEVP sea ice
  on the tripolar grid instead and hands its concentration, thickness and surface temperature to the atmosphere.
- **Restoring**, the sponge and the SSS piston are off in the coupled ocean.
- **Fresh water** enters the ocean as a virtual salt flux with its global mean removed (the ocean's volume and salt
  content do not change); the water books close at the interface. Snow falling on open water is handed over as water
  without the heat that would melt it.
- **Frazil:** where leads under hex's held ice freeze, the ocean keeps its top level at freezing and books the heat
  (on day 1 of the 60 km run below, 1.8e19 J against 2.3e20 J of net cooling handed over); the ice it implies is not
  passed to hex's ice.
- **Card memory:** the check before the run counts the ocean on its card, from its grid: about 2.1 GB for the 1 degree
  ocean of 75 levels and 33 GB for the 1/4 degree one, margin included (from the 120 km runs of 0.7.6). A card named
  with `--coupled-ocean-device` is checked too.
- **Cards:** the atmosphere on one card or split over several cards of one machine (the surface fluxes gather to the
  ocean's rank and the ocean's surface goes back to each); the ocean on the atmosphere's card or on card K
  (`--coupled-ocean-device K`).
- **Routes:** `gfs_v17` (the global default), the ArWen physics route (`tempo_edmf`, or another suite with Noah-MP and
  the revised MM5 surface layer) and the MPAS physics route (`mesoscale_reference`, `convection_permitting`).
- **The step:** the physics step must divide the coupling window (900 s, or `--coupled-ocean-seconds`). A run that
  names no step takes the largest step at or below its own default (after every other cap) that divides the window
  and the radiation interval, and says so in its first timestep line: 450 s at 120 km (the row's 720 s does not
  divide 900 s), 300 s at 60 km (360 s), and the 30, 15 and 10 km rows' own steps (180, 90, 60 s). A `--dt` (or a
  namelist `config_dt`) that does not divide the window is refused before anything is built, naming the steps
  nearest it that do (`--dt 450` at 120 km).
- **The ocean's version:** the coupler calls woof global 0.5.2's exchange (sea ice, vector rotation, runoff, gross
  books); with an older one the door refuses before the start and names the release.
- **Restart:** hex's window sums ride the surface service's words; the ocean state rides the restart payload. A step
  rolled back after it ran a coupling stops the run by name (the ocean is not in the per-step snapshot).
- The start: the ocean and the atmosphere's open sea start from the ocean start's own SST (RTOFS or GODAS). gpuwm-global
  0.5.2's start file carries no currents, so by default the ocean starts from rest and its currents spin up over the
  first day. `--coupled-ocean-start-currents geostrophic` (experimental) starts it instead with the surface geostrophic
  current of the start's own sea level, on the ocean's C-grid faces, decaying with depth (500 m e-folding), zero within
  5 degrees of the equator and ramped in over the next 5, capped at 2.5 m/s; the run log prints its surface maximum and
  mean. A start file that carries its own currents keeps them. Measured at 120 km with the 1 degree ocean (RTOFS start of
  7 Dec 2026, 24 h): day-1 open-water SST against OISST between 60S and 60N, bias -0.146 K and RMSE 0.517 K with the
  option, -0.142 K and 0.513 K from rest; the currents from rest reach the same mean speed within the day.
  `--coupled-ocean-sst-match` instead matches the ocean's mixed layer to the atmosphere's analysis SST (measured on 30
  Nov: the GFS SST was 0.6 K colder than OISST and the match cost 0.29 K at day 0, 0.17 K at day 5). No skill is claimed.
- **Seas the ocean grids do not hold** keep hex's analysed SST (they are never exchanged): the Black Sea, the Caspian,
  the Great Lakes and other inland water on both tripolar grids, and the Baltic on the 1 degree grid.
- **The ocean's calm columns:** under weak wind and strong sunshine the dynamic ocean's KPP layer stays within a few
  metres of its 2 m top level, so the southern subtropical highs warm by 1 to 2 K in five days in a coupled run
  (measured on 60 km hex with the 1 degree tripolar ocean, 2026-11-20). The ocean-only door answers that with SST
  restoring, which a coupled run does not use.

## Measured (6 Dec 2026)

- **120 km gfs_v17 (x1.40962, 55 levels, dt 450 s, `GPUWM_FWD_SPEED=1`) + the 1 degree tripolar 75-level ocean, 5
  days, one 16 GB card:** 480 couplings in 344 s held, card peak 13,076 MiB, the ocean 16.7 s of it. Heat and water
  handed over against taken: 1.1e-17 and 0 of the gross flux over the run, worst window 3.0e-16 and 1.3e-16. The ocean's
  heat content recomputed from its daily state files (float32, z* volumes) changed by the books' total ocean heat
  sources to 3.8e-8 over the 5 days (1.9e21 J of cooling) and to 2.4e-6 or better on each day.
- **Ownership at 120 km (1 h, coupled minus uncoupled skin temperature):** 29,291 of 29,347 hex sea cells coupled, 56
  kept uncoupled, 157 inland water cells and 11,458 land cells untouched; land and inland water exactly unchanged at
  the start, at most 0.0005 K on inland water and 0.53 K on one land cell at 1 h.
- **Restart:** the same run resumed from its 48 h checkpoint wrote a 54 h history file byte for byte the
  uninterrupted run's, the same gfs-sfcf values, ocean forcing file and books for all 24 windows.
- **mEVP sea ice (`--coupled-ocean-sea-ice mevp`, default numerics), 5 days:** 480 couplings, books to 0 and 1e-17 of
  the gross flux, the ocean's heat content against its heat sources (sea-ice heat included) to 1.8e-9, no non-finite
  value. One cell with almost no ice cover (Amundsen Sea) kept a sliver of ice whose thickness, volume over area, rose
  to 47 m; everywhere else the thickest ice was under 10 m. Such cells are not yet cleaned up.
- **The MPAS physics route (`mesoscale_reference`, dt 300 s), 24 h:** 96 couplings, heat and water books 0 of the
  gross flux.
- **Off by default:** with the mode off, 120 km 6 h runs equal woof hex 0.7.5's: gfs_v17 at default, strict and
  `GPUWM_FWD_SPEED=1` numerics, history and checkpoint byte for byte and the gfs-sfcf stream value for value; the MPAS
  physics route at default and strict numerics, every value of history, diagnostics and checkpoint (the bytes differ
  only in the random `file_id` each MPAS file carries and the run folder's name).

## Measured (30 Nov 2026)

- **60 km hex (x1.163842, 55 levels, `tempo_edmf`, dt 150 s) + the 1 degree tripolar 75-level ocean on one 32 GB
  card:** 5 days in 42 min 48 s wall, card peak 24,172 MiB, 480 windows; heat and water handed over against taken at
  most 3.9e-14 and 1.2e-14 relative. The same atmosphere with fixed SST: 37 min 16 s, 23,181 MiB.
- **Repeatable and restartable:** a rerun is byte for byte the first (history, ocean files, books); a run resumed from a
  checkpoint is byte for byte the straight run from there (120 km, 1 degree tripolar ocean).
- **Off by default:** with the mode off, a forecast is byte for byte the 0.7.0 candidate's (120 km, 6 h, 434 variables).
- **The 1/4 degree tripolar ocean** needs more than 28 GiB of its own on a card (measured on a 32 GB card: out of
  memory under a 28 GiB pool limit), so it does not fit beside 60 km hex (24.2 GiB) on a 32 GB card; give it its own
  card with `--coupled-ocean-device` (not yet run on two cards).
- **Checked independently (30 Nov):** every exchanged flux recomputed by hand from hex's own fields on all 116,100
  exchanging cells at three steps agrees with the coupler to float32 rounding (signs: heat and water positive into the
  ocean, stress along the 10 m wind); over one day the ocean's own heat content changed by the heat handed over plus
  its frazil to 1.3e-9 of a window's heat; the remap conserves at rounding and stays within its input's range on four
  more mesh and grid pairs (120 km and 30 km hex, 1 degree regular and both tripolar grids).

# 3.0.15: the measurements behind the release note

The 3.0.15 section of `CHANGELOG.md` says what shipped and its scope. This page holds the cases, counts and
comparisons behind the entries that carry a measurement, one section each, in the order of the note. Cards are named
by memory and compute capability. Byte-identical means every value of every compared variable is equal.

## Fast NSSL reflectivity

- **Change.** The default fast NSSL two-moment path applies the minimum graupel intercept that stock WRF applies
  before reflectivity. The strict and custom paths are unchanged.
- **Against stock CPU WRF 4.6.1, on identical columns:**
  - false weak echoes from very dilute graupel: 198 to 0 on a 960 m root domain, 62 to 0 on a July 3 km root domain;
  - the largest 1 km reflectivity error: from 5.85 and 6.26 dBZ to below 0.0001 dBZ.
- **Against 3.0.14.** Histories differ from the first minute. Over a 4 h 960 m forecast:
  - final domain-mean rain: 5.738 to 5.716 mm;
  - composite reflectivity area above 40 dBZ: -0.15 %;
  - composite reflectivity area above 50 dBZ: +0.46 %.
- **Scope.** Runs without NSSL microphysics are unchanged.

## Perimeter strip

- **What the parent writes.** A fixed-step `run --met-em` or `go --met-em` whose namelist declares a child writes a
  perimeter strip around it. The cadence is the longest whole-step cadence at or under 60 s that spans whole child
  steps; `--strip-child-dt` sets a child step other than the parent's step over the ratio. The strip is written as
  the run goes, one record per cadence, so a parent killed between checkpoints has records past its last one. It
  resumes from that checkpoint: every strip record up to it is checked (count, step sequence, checksum), the
  records past it are dropped and written again. A strip with a record up to the checkpoint missing or damaged is
  refused by name. A run with no child declared writes nothing.
- **Killed and resumed.** The March 960 m parent (345 x 325 x 49, fixed 4 s step, strips from +15 min, 1 h,
  checkpoints every 10 min) was killed 4 s after its 19:20 checkpoint (strip 135 steps past it), resumed, killed
  again mid-interval (strip at step 555, checkpoint at 450) and resumed to the end. Both strips and all five
  histories equal the uninterrupted run's byte for byte, and the 240 x 240 x 49 320 m child fed 30 min from the
  resumed strip equals the child fed from the uninterrupted strip in all seven histories.
- **What the child reads.** `woof downscale` finds the strip, says so in one line, and feeds the child from it
  linearly in time with no hold. `--parent-strip off` returns to frames. A child whose strip ends early refuses unless
  `--until-strip-end`.
- **Identity.** The strip-fed child equals the child fed from dense 1-minute frames byte for byte.
- **Against a CPU WRF nest**, on a March case and a July case:
  - edge peaks pass 36 of 36 (March) and 72 of 72 (July);
  - the interior area above 50 dBZ at +35 min is off by -15.5 % (March) and +59 % (July), the same as with dense
    frames;
  - two WRF runs of that nest differ from each other by 15.6 % on the same measure.
- **At working size.** A full 2 h offline child with every 3.0.15 fix: 31 Mar 2023, 21 to 23Z, 735 x 696 x 49 at
  320 m, NSSL two-moment microphysics, 5,400 steps, `--vram-gib 16`, the default 60 s strip, on one 48 GB card of
  compute capability 8.9. Stock 3.0.14 ran the same child on the same card.
  - Wall time 9,128.6 s against 9,003.1 s for 3.0.14 (+1.4 %); whole-card peak 12,959 MiB against 31,283 MiB. This is
    one end-to-end comparison that also spans the version change and a different checkpoint count, so it does not
    isolate the strip's own cost.
  - The strip: 121 records, 2.16 GB, 4.85 % of the matching 1-minute full-frame output. All 1.02 billion strip values
    equal the 1-minute histories bit for bit.
  - First 30 min at the edge, against the parent: west peaks within a factor of 2 at 35 of 36 checks (3.0.14: 3 of
    36), south at 36 of 36 (3.0.14: 5 of 36). The west band's area above 40 dBZ is +6.0 % of the parent's (3.0.14:
    -61 %), the south band's +2.0 % (3.0.14: -97 %). The one miss is a weak west hail peak at +30 min.
  - Eight 15-minute checkpoints were written.
  - Scope: no WRF reference exists at this size; the comparison is against the parent.

## RRFS condensates

- **Change.** The RRFS pressure file holds cloud water, cloud ice, rain, snow and graupel on 45 levels. The 3.0.14
  start fetched and mapped none of them. A default RRFS start now reads all five, including under another source's
  boundaries. RRFS boundary rows are unchanged.
- **Cells above 1e-6 kg/kg at a 256 x 256 start**, 3.0.14 to 3.0.15:

  | Field | 3.0.14 | 3.0.15 |
  |---|---:|---:|
  | cloud water | 7 | 2,751 |
  | rain | 369 | 713 |
  | snow | 1,766 | 2,663 |
  | graupel | 0 | 68 |

- **Against MRMS**, on that one case, CSI and FSS at F00 and F01 are unchanged.
- **Scope.** Existing local subsets need a fresh fetch.

## Experimental maps

- **Switch.** `--products experimental` draws only the maps 3.0.15 added; `--products all,experimental` draws them
  beside everything `all` draws; each is also drawn when named. Without the keyword, `all` and the default draw the
  maps 3.0.14 drew.
- **Deterministic maps behind it:** 10:1, Kuchera, explicit and NBM 24 h snowfall, the NBM snowfall window, and the
  snow liquid, ice pellet, freezing rain and rain accumulations.
- **Ensemble maps behind it:** the winter precipitation types (chance and liquid of each type, snowfall totals, snow
  depth and its change). From hour 24, each member gets a 24 h snowfall every six hours for each method that has both
  totals at the ends of the window. The ensemble freezing rain total and ice accretion stay in the default set.
- **Event recipes.** Pictures of experimental maps are priced only under the keyword, so the 84 event recipes keep
  3.0.14's history intervals (84 of 84 equal, priced by the recipes' own tool).
- **Scope.** A storm-scale roster's child processes do not carry the switch; their pooled maps are the default set.

## Edge-hold Morrison numbers

- **Change.** With the experimental `--edge-hold` on `woof run --wrfinput`, Morrison snow and graupel masses
  imported at the edge get matching number fields at both boundary times.
- **Before.** 7,403 edge samples had mass with zero number.
- **Scope.** Runs without the flag are byte-identical to 3.0.14 (13 of 13 compared).

## Offline child memory

- **Change.** The offline child's memory price counts only the kernels it launches.
- **Measured.** A 240 x 240 child at a 4,600 MiB budget plans 4,575 MiB against a 4,495 MiB peak, and runs resident
  where it was refused.
- **Scope.** Measured for the default NSSL, Shin-Hong, Noah and RTE+RRTMGP child up to 64 levels on cards of compute
  capability 8.9. Other cards and physics keep the old estimate.

## Relaxation longwave in tiles

- **Defect.** A run that sets `ra_lw_physics = 31` (the idealized relaxation forcing) and streams in tiles applied
  Rayleigh friction to the v faces on the domain's own edges. A resident run leaves them alone. Each tile built the
  v-boundary mask for its own window instead of taking the domain's. Present since 3.0.0.
- **Measured** after 1 h (360 steps of 10 s) on a 48 x 40 x 12, 3 km periodic domain in 4 tiles, tiled against
  resident, maximum and mean absolute difference before the fix:

  | Field | Maximum | Mean |
  |---|---:|---:|
  | u | 8.1e-3 m/s | 4.3e-4 m/s |
  | v | 1.2e-2 m/s | 4.8e-4 m/s |
  | w | 3.5e-3 m/s | 4.5e-4 m/s |
  | MU | 0.18 Pa | 0.044 Pa |
  | theta | 2.7e-3 K | 2.8e-4 K |

  Winds in that state peak at about 1.7 m/s. After the fix the two runs are byte-identical in all five fields.
- **Test.** `tests/test_relaxation_runtime_gpu.py` compares tiled and resident runs.
- **Scope.** Only runs with `ra_lw_physics = 31` and `[tiles]` mode `on` or `auto` (off by default) were affected.

## Downscale Noah mosaic

- **Change.** `woof downscale` runs Noah mosaic when it inherits a mosaic parent's physics (it exited with status 2).
  The land fractions are the child's own: a child-grid `wrfinput` or `geo_em` given with `--child-surface-from`, or,
  with parent terrain, a parent history with `LANDUSEF` or a mosaic parent checkpoint.
- **Refusals and records.** An explicit `sf_surface_mosaic = 0` stays off. A surface file with no land-use fractions
  is refused by name. `report.json` records `child_noah_mosaic`.
- **Measured.** The tiles match WRF's on all 38 arrays. Resident and tiled children are byte-identical.
- **Scope.** It does not change the child's 1 km AGL reflectivity power deficit.

## Moving nests

- **Defect.** A moving nest in a run that sets `prec_acc_dt` stopped at its first move. The run's clocks
  (`prec_acc_epoch`, `bucket_epoch`, `tendency_epoch` and the lightning clocks) were moved as 2-D fields.
- **Measured.** With the clocks carried whole, a 3 km to 1 km moving forecast makes 4 moves over 2 h.
- **Scope.** Stationary nests are unchanged.

## Split nest maxima

- **Defect.** A nest split across cards with `[devices]` wrote its 0-1, 0-2 and 0-3 km updraft helicity maxima and
  the HAILCAST and PSD hail windows as zeros: the history-interval reset cleared the frame before it was written.
- **Measured.** A 3 to 1 km tree with its nest on two slabs writes every history variable byte for byte as on one card.

## Shared card memory

- **Change.** With `--allow-shared-gpu`, a prepared forecast whose resident admission is refused because another
  program briefly holds card memory asks again over about a minute (five tries, each logged) before streaming.
- **Why.** A 256 x 256 x 50 member had streamed its whole forecast, eight times slower, for a few seconds' shortfall.
- **Scope.** Memory held all run gives one WARNING line and `resident_fallback` in the run receipt.
  `--no-memory-gate` skips the gate.

## KF-CuP strict

- **Defect.** KF-CuP (`cu_physics = 10`) under `GPUWM_NUMERICS=strict` ran the fast image's CUDA
  `expf`/`logf`/`powf`. Its tendencies differed from WRF 4.6.1 in up to 1,740 values of a field over the five captured
  configurations.
- **Change.** Strict now compiles WRF's arithmetic, as under `GPUWM_WRF_EXACT=1`: rounded operators, no contraction
  and the software float libm.
- **Test.** `tests/test_kfcup_runtime.py`.
- **Scope.** The default fast image is unchanged.

## Packed nested feedback

- **Defect.** Since 3.0.0 the two-way nest feedback of a single forecast returns the child's map factors, Coriolis
  and rotation, terrain, land, soil and rain state, physics carriers, slab, Noah-MP and SSiB rows and, in strict
  numerics, the base state to the parent. Packed nested ensemble members returned only the prognostic fields.
- **Measured** on a two-member mapped test domain with a ratio-2 two-way child, after the first feedback:
  - only the parent's `msft`, `msfu`, `msfv` and `msfv_inv` differ from the single forecast, from the nest corner
    inward, in 142 to 156 cells per field (for example, `msft` 1.1627 packed against 1.0622 single);
  - every other parent and child value matches;
  - the next boundary coupling then couples u, v and w with the stale map factors.
- **Change.** Members now take the whole feedback a single forecast takes, on their own resident states.
- **Tests.** `tests/test_ensemble_batch_nesting_gpu.py` and `tests/test_ensemble_prepared_nested_batch_gpu.py`
  compare packed members with single forecasts.
- **Scope.** The packed route is reached only by `woof ensemble` or `go --members N` on a prepared domain tree with
  the six-layer RUC and MYNN suite, a two-way child (`feedback = 1`), and two or more members running at once on a
  card. Every other combination keeps each member's own nest coupler and is unchanged. No real case available to the
  project reaches the packed route, so real-case magnitudes are not measured.

## Downscale edge

- **Change.** Without a perimeter strip, a `woof downscale` child finer than 1.5 km, or one whose parent frames are
  less than an hour apart, takes the parent's edge as served (linear in time, no hold). It used to hold the
  condensate off a 25 km ring. Coarser children on hourly frames keep the hold. One line and report.json state what
  the edge serves, with a warning under 5 %. A continued or restarted child keeps every boundary interval.
- **Measured** on a 320 m child of a 31 Mar 2023 case against a CPU WRF nest, with 15-minute parent frames:
  - the inflow-band area above 40 dBZ went from about 16 % of WRF to 102 %;
  - the interior area above 50 dBZ is still 59 % low (21 % low with 5-minute frames).
- **Measured** on a real 3 km parent with 15-minute frames: the edge peaks of 1.5 km and 3 km children are within a
  factor of 2 at 18 of 18 checks.

## Declared card size

- **Defect.** `woof downscale --vram-gib N` (or `--card`) priced the child's review on the declared card, but the
  run planned its `[tiles]` and admitted the child against the whole card in front of it.
- **Change.** Planning, admission and execution use the review's figure (what a card of that size presents), bounded
  by the real card. A child that cannot fit is refused with that figure and the flag that sets it. The offline
  child's whole-domain start state is priced and released before the tile buffers are built.
- **Measured.** A 735 x 696 x 49 320 m child declared at 16 GiB on a 48 GB card peaked at 12,847 MiB over 60 s of
  model time, against 31,099 MiB before, with the same tile plan and a byte-identical history. An 8 GiB request is
  refused (it needs 13.29 GiB).
- **Scope.** Without either flag, or with `--auto-vram`, nothing changes.

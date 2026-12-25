# Known issues

Each item says where it was measured. Items marked with an earlier version were measured on that version and were not
measured again since. The fixes of each version are listed in CHANGELOG.md.

## Forecasts

- **gfs_v17 runs hot over dry-season afternoon land with gpuwm 3.0.19 and earlier.** gpuwm 3.1.0 corrects it: both
  savannas evaporate as in GFS, and calm air over hot ground carries its heat away. 60 km, GFS 8 Dec 2026 12Z, three hours
  in: the hottest cell of tropical South America is 39.5 C where 3.0.19 has 47.6 C (GFS 41.3 C). A part is left: at 19
  stations of north-east Brazil the 2 m error is +2.0 K at 16Z (GFS +0.1 K) and +0.6 K at 18Z (GFS -0.9 K).
  docs/gfs-v17.md.
- **Moving water in parts costs time on storm days.** Where the wind up or down crosses more than a layer in one step, a
  region moves its water in two or three parts, so that nothing goes below zero. A 3 km region over Iowa (21 May 2024,
  HRRR, 86,380 cells, `hrrrv5`, 3 h at 20 s) took 85.8 and 84.4 s with it and 75.6 and 77.7 s without; more than 500 of
  its 540 steps took parts. A day without strong updraughts takes none. `WOOF_HEX_SCALAR_SUBSTEP=0` turns it off: the
  mean 2 m temperature of that run differs by 0.01 K and its mean rain is 2.21 mm in place of 2.23, and a storm core may
  again make a little ice from nothing.
- **A forecast that goes unstable can hold the card without end.** In a step whose numbers have run away, Thompson, TEMPO,
  NSSL and Kessler microphysics can loop without an end in fast numerics: no new step is printed, the card stays at full
  load, and the run neither stops nor goes back to its checkpoint. It was seen in gpuwm before 3.1.0, which has the same scheme
  text, at 3 km with a step of 45 s, two and a half times the rule's; no hex run has shown it. End the run (Ctrl-C, or end the
  process if it does not answer) and start it again with a smaller `--dt`.
- **`hrrrv5` makes too many of its storms strong.** Over eight storm days of 2025, one hour into the forecast: 207 cells
  over 45 dBZ, where radar has 97 and HRRR 120. The number of storms is nearer, 250 against 224.
- **Edges that come every six hours bring false storms into a region.** Iowa, 21 May 2024, `hrrrv5` at 3 km, share of the
  area over 35 dBZ at 15, 16, 17 and 18Z: 12.1, 8.4, 6.7 and 8.2 % with six-hourly edges, 6.3, 1.0, 1.8 and 3.7 % with
  hourly ones, 4.9, 0.9, 0.0 and 2.2 % on radar. One day. Use a source with hourly fields at the edge where there is one.
- **A restart on an analysis takes the analysis's ground.** The analysis files of recast-woof-rda 1.2.11 and older hold no
  ground colder than -33 C. In such cold use the recast-woof-rda released beside 0.8.0.
- **Ensemble percentile maps need at least five members.** With fewer the other ensemble maps are drawn, and the receipt
  says why the percentile maps are missing.
- **Calm, clear nights over snow are still too cold on the default suite**: near New York on 3 Feb 2026 (3 km, 60
  stations) by 1.5 C at hour 3, and by 2.7 C in 0.7.13. In the last three hours before sunrise nothing is gained
  ([physics suites](physics-suites.md)).
- **`hrrrv5` is too dry near the ground on a summer day.** Iowa, 28 July 2026 12Z, 3 km, about 62 stations, 15Z to 00Z:
  mean absolute error of the 2 m dew point 4.1 C from GFS and 3.8 C from the IFS, of the 2 m temperature 1.3 and 3.4 C.
  The default suite from the IFS has 1.7 and 2.5 C there over its 12 hours. One day; no other region has been scored with
  this release's starts.
- **`icon` starts: the deepest soil layer (1 to 2 m) wets in the first hours** (0.7.5; land mean 0.340 to 0.385 over 6 h,
  4 Dec 2026 00Z). The upper three layers move less than 0.001. On `gfs_v17` the water table starts in balance with that
  layer (0.8.0; docs/gfs-v17.md), so this is left in evergreen broadleaf forest and with strict numerics.
- **`gefs` starts have no cloud ice, rain, snow or graupel at the start**: GEFS publishes only cloud water (0.7.5).
- **`era5` starts before 25 February 2004, and in the southern hemisphere, carry ERA5's own thin snow on high ground**: the
  daily snow map that corrects it above 1,500 m begins on that day and covers the northern hemisphere (0.8.0).
- **`cfs` starts**: on 559,823 source points with snow water and no snow depth, the depth is set at a density of
  100 kg m-3 (0.7.5; 2 Dec 2026 18Z).
- **`tempo_edmf` cold starts**: in the first 10 minutes the 2 m humidity dips slightly below zero and reflectivity
  reaches 59 to 67 dBZ in places; both have settled by 1 h (0.7.6; 60 km, GFS 8 Dec 2026 00Z).
- **`--physics-row mpas --physics-mode exact`: `q2` and `qsfc` can be negative over high snow and sea ice**, as in native
  MPAS-A v8.4.2 (0.7.6; 120 km globe, hours 1 and 2). The default mode has kept them above zero since 0.8.0.
- **Thompson microphysics shows too much area above 50 dBZ in strong storms**, as in MPAS-A v8.4.2: its own reflectivity
  routine gives the same values on the same columns (largest 78.8 dBZ in both). The cause is graupel, most of it melting,
  which the routine treats as coated with water. Iowa, 21 May 2024, 3 km, `convection_permitting`, share of the area against
  the MRMS radar composite averaged to the same cells:

  | Over | 21Z MRMS | 21Z forecast | 22Z MRMS | 22Z forecast |
  |---|---|---|---|---|
  | 40 dBZ | 8.9 % | 7.6 % | 6.3 % | 4.6 % |
  | 50 dBZ | 2.6 % | 3.9 % | 1.8 % | 2.5 % |
  | 60 dBZ | 0.01 % | 1.7 % | 0.05 % | 1.2 % |
  | 65 dBZ | 0 | 1.0 % | 0 | 0.8 % |

  One storm; the scheme is left as MPAS has it.

- **The time step is not chosen from the wind.** It is fixed by the finest spacing: 6 s per km, and 20 s near 3 km with `hrrrv5`. Only the
  sound-wave limit of the mesh stops a start. For the wind the forecast assumes 125 m/s, in the worst direction across a cell; when the
  step holds only for less, it prints `advective Courant estimate ... holds for winds up to ... m/s; running` and goes on. For a stronger
  wind than that line names, give a smaller `--dt`. `--max-wind` changes the assumed wind and that line, not the step.

## Memory and cards

- **Four speed switches are off by default, and only partly tried.** They were run on `hrrrv5`
  regions alone: 3 km, 86,380 cells, one hour on two and on four cards, with the same forecast in all 618 fields, and 1.25 km,
  108,724 cells, on four 32 GB cards. Not on a globe or with another suite. The change list has what each gives.
  - `GPUWM_HEX_HAILCAST_ONE_STONE=1` runs one hail stone a thread in HAILCAST.
  - `GPUWM_HEX_FAST_B_OVERLAP=1` works inside each card's part while its rim is exchanged.
  - `WOOF_HEX_FAST_TR_OVERLAP=1` does so when a region's water is moved.
  - `WOOF_HEX_HALO_HOT_STAGING=1` sends the packets in pieces through a small ring of shared main memory.
- **Strict numerics**: a first run with `--numerics strict` compiles its boundary-layer kernel on the machine, as it is not
  among the prebuilt ones: MYNN-EDMF (`hrrrv5`) about 13 minutes and 40 GB of main memory, MYNN (`convection_permitting`) 7 to
  14 minutes and 9 GB. A default run needs neither.
- **`moving follow`** with its defaults (290,562 cells) needs a card of more than 32 GB. On a 32 GB card it put the rest into the
  computer's main memory, reached 90 GB of it and was ended by the system before its first hour. Take a smaller region there
  (`--fine-radius-km`).
- **A region that follows a storm** with WOOF-ArWen's physics (`--physics-suite arwen_mpas_column`) needs more card memory than the
  command asks for. One of 102,914 cells at 3 km was let on with 11.1 GB free and stopped, out of card memory, before its first
  map. On a whole 32 GB card such runs held 25 to 32 GB, and one of four segments stopped at a move. Give it a 32 GB card to
  itself, or take a smaller region or another suite. If it stops, the same command goes on from the last saved state, every 12
  hours unless `--seal-every-hours` says otherwise.
- **Prebuilt kernels for cards of compute capability 7.5, 8.0 and 8.6** are built and checked as files. No hex forecast has
  run from them yet on such a card.
- **A 15 km globe on four cards can restart the whole machine while its other cards are at work.** On one machine it did
  three times (binary32 state, 96 GB cards); the same runs completed with the other cards idle. The cause is not known:
  power, driver and a full card (96,905 of 97,887 MiB in use) are all possible. From 0.8.0 the forecast names the cards
  at work before it starts such a run. Finish other work on the machine first.
- **No whole `gfs_v17` gradient has been run on a card of compute capability 8.6 or 8.9** (Ampere and Ada, the 24 and
  48 GB classes among them). Up to 0.7.12 the derivative commands stopped there at their first TEMPO record, with
  cudaErrorIllegalAddress or "tape overflow". 0.7.13 corrects that build: all 40,962 columns of a 120 km step were
  reversed on a 24 GB card of capability 8.9. Capability 8.6 was not measured again. Compute capability 12.0 runs the
  commands whole. The forecast itself is not affected.
- **What a first run still compiles on the machine**: a run on two or more cards five small copy kernels, about a second
  together, and `arwen_thompson_column` and `rrfs_v2_dev` the table maker of Thompson microphysics, about two seconds (0.8.0).
  `moving follow` and schemes named one at a time with `--physics` were not all recorded: a kernel that is not among the
  prebuilt ones is compiled once, says so, and is kept for later runs.
- **These options run on one card only.** A run with any of them over two or more cards is refused before its first
  step, with the reason; name one card (`--devices 0`), or leave the option out to run on several.

  | Option | Why it takes one card |
  |---|---|
  | `--nest-triggers` (storm-triggered nests), MPAS suite route | a trigger look reads the whole trigger area, and each card holds only its part of the mesh |
  | IAU on a region (`--iau-window-seconds`, `--iau-increment`, or a namelist `&iau`), MPAS suite route | the gradual start's increment rides the one-card regional dynamics; a card's share of a region does not carry it yet |
  | `--chemistry-config` | the split over several cards does not carry its emissions and ledgers |
  | `--wind-farms` | the cells of a run over several cards have no turbine owner yet, so a turbine on a seam would be forced twice; the plans refuse it before the mesh is built |
  | `--balance-series` | the series is sampled on one card |
  | stochastic physics with active local time stepping | the SKEB budget is a sum over the whole member that one card cannot pass to the others |
  | `--host-memory on` | it lends one card the machine's memory; a run too large for one card is split over several instead |

  The coupled ocean (`--ocean-mode coupled`) runs on several cards of one machine ([coupled ocean](coupled-ocean.md)).
  So does `--smoke`; over several machines (`--hosts`) it is refused ([smoke](smoke.md)).
  The derivative commands have their own list ([differentiable/LIMITS.md](differentiable/LIMITS.md)).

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

## Windows

- **A long user folder can stop a first run on Windows.** Windows refuses a path of 260 characters or more, and the
  cached physics tables lie deep below the user folder: on a Windows wheel built just before 0.8.0 a 240 km run from an
  18-character user folder (as long as `C:\Users\` and a 9-letter name) ran, and one from a 35-character folder
  stopped as the forecast fetched its tables ("The system cannot find the path specified"). Python's Windows notes
  describe turning on long paths (`LongPathsEnabled`), which lifts the limit.

## Maps

- **On a coupled-ocean run ten lake and Arctic cells keep the skin temperature in the coupled `sst`** (0.7.6): two small
  spots near 0 F on the 120 km SST map.

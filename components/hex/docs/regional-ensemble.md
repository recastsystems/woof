# A regional ensemble in one command (`regional --members`, experimental)

`woof hex regional` runs one region from one start. With `--members SPEC` it runs an ensemble of that region: one
mesh, then every member's start, boundaries, forecast and maps, then the ensemble's maps. Off by default; a run
without `--members` is unchanged, word for word.

```
woof hex regional --source rrfs-ens --members all,rrfs,hrrr --lagged 0,6 --cycle 2026-12-07T00 \
    --point 41.5,-75.0 --radius-km 220 --fine-dx-m 3000 --background-km 96 --hours 6 \
    --physics-suite hrrrv5 --work-dir RUN
```

That is NOAA's CONUS REFS set as 14 hex members: the five REFS members of the cycle and of the cycle 6 hours before
(its +6 h lead, valid at the same time), and the deterministic RRFS and HRRR of both cycles. `--source` is the start
row whose members `SPEC` names (`all`, `1,3`, `m002`, ranges); a deterministic row named in `SPEC` (`rrfs`, `hrrr`,
`gfs`) is one more member started from that row. A deterministic `--source` (`hrrr`, `rrfs`, `gfs`, `ifs`) takes numbers
too: `--source hrrr --members 1-8` is eight members `mem001` to `mem008` from the one HRRR start, prepared once and read
by all of them (`start_from` in `ensemble.json`), each with its own SPPT and SKEB stream; `hrrr` in the list adds one
more. More spread comes from a global ensemble's edges: with a `hrrr`, `gfs` or `ifs` start, `--boundary-source gefs
--boundary-member 1-8` gives each member another GEFS member's edges (each then prepares its own). `--lagged 0,6` repeats
every member from earlier cycles; a cycle the row does not publish is refused for that member alone. The physics route
is the forecast's own
(`--physics-suite hrrrv5` or `arwen_mpas_column`).

A member roster (every member on its own row, hex and woof regional members in one table) is
[a roster on a region](regional-roster.md).

A blend names its members the same way. `--source hrrr-gefs --members 1-8` is HRRR inside GEFS members 1 to 8, and `--source
hrrr-gfs --members 1-8` is eight members generated from the one blended start. At an hour the outside source does not run,
`--boundary-cycle` names its earlier run, for the start outside HRRR and for the edges of every member:
`--cycle 2026-12-22T21 --boundary-cycle 2026-12-22T18`.

## What it writes

- `RUN/mesh/`: the region, built once.
- `RUN/members/<key>/`: each member is a full regional-door run folder (key `m003`, `m003-l06`, `rrfs`, `hrrr-l06`):
  its plan, receipt, start, boundaries and maps (`products/`). Each member's maps name its own start
  (`Region 3 km · Init REFS m003 6 Dec 2026 18Z +6h`, `Init HRRR 6 Dec 2026 18Z +6h`). Its `mesh/` links the shared mesh and keeps the
  member's own boundaries.
- `RUN/ensemble/gNN/<key>/`: the forecasts, a group of members per card at once (`forecast --members` rosters).
- `RUN/ensemble-products/`: the ensemble's maps (`products --ensemble RUN`), and in `soundings/` the soundings of the
  members' mean and of all the members with their 10th to 90th percentile envelope, every whole hour, at the places the
  members' own soundings are drawn (`products --ensemble RUN --points 'Name@LAT,LON;...'` names others, `--no-points`
  draws none). The maps are the ones woof draws of its own ensembles: the model's own composite echo, storm rotation in
  four layers, strongest wind and gust of the hour, CAPE and its cap, storm-relative helicity, sea-level pressure, hail
  where the physics makes it, rain over 1 to 48 hours, visibility and precipitation type. Chances within 40 km of a
  point are counted in a circle of 40 km on the ground, whatever the spacing of the region. A view with fewer than two
  points in 40 km, such as a whole globe at 0.25 degree, has no such maps, and `ensemble-products.json` says so. An hour
  in which a member has snow, sleet, freezing rain, snow cover or air near freezing also has snowfall at ten to one and
  by the Kuchera ratio, snow depth, sleet, ice, and the chance of each type, with no option to give.
- `RUN/ensemble.json` (`gpuwm-hex.regional-ensemble/v1`): every member's row, cycle, lead, lag, boundaries,
  stochastic identity, group, folders, stage seconds and outcome, and `missing` with each lost member's stage and
  the door's or engine's own sentence. `RUN/regional-ensemble-receipt.json` records every invocation.

## Options

- `--members SPEC`, `--lagged H[,H...]`: the ensemble.
- `--init-jobs N|auto`: members prepared at once (auto: one per four cores, bounded by 16 GiB of host memory each;
  32 GiB each when REFS members take the deterministic run's cloud and precipitation, the default, where the engine
  prices one valid time at 27.0 GB; a REFS member's preparation peaks 11.2 GB with `--start-condensate source`).
- `--members-per-card N|auto`: members per forecast group. Auto is the smaller of the scheduling table and what the
  card's memory holds at the measured per-member price, on both physics routes.
- `--member-physics SUITE[,SUITE...]`: the members' physics suites, dealt in turn over the members
  (`--member-physics hrrrv5,convection_permitting`: every other member); `MEMBER=SUITE` gives one member its own and the
  plain suites go to the rest. All members share the mesh. A suite with a start of its own (`hrrrv5`: RUC's nine soil
  levels on 59 model levels) gets one from the same source files, and suites that read the same start share it.
  Members of one suite share a card, the suites queue one group after another over all the cards, and `ensemble.json`
  names each member's `physics_suite`. Members with different physics on one start are different forecasts, so they run
  with `--no-sppt --no-skeb` too.
- `--source-cache DIR`: one fetch cache for all members (the REFS deterministic companion is fetched once per cycle).
- `--boundary-source`, `--boundary-member`, `--start-condensate`, `--recenter-on`: as for one member, applied to each.
  `--boundary-member` pairs over the members whose edges come from the boundary row only (docs/refs-members.md).
- Stochastic physics: as on the global ensemble door, SPPT and SKEB are **on** for every member of a regional ensemble
  unless `--no-sppt --no-skeb` (or `--stochastic`) says otherwise; each member draws its own stream. REFS members are
  already NOAA's perturbed members, so `--no-sppt --no-skeb` gives the raw REFS set.
- `--stage S` / `--skip S`: plan, mesh, intermediate, init, lbc, recentre, forecast, products, ensemble-products.
  On a shared node: the preparation stages on the CPU, then `--stage forecast` inside the card queue, then
  `--stage products`.

A member that fails is recorded in `missing` with the stage that lost it and the error that stopped it (the door's or
the engine's own line, from the member's stage logs or its forecast traceback), and the others run on. Their ensemble maps
say "7 of 8 members" (with gpuwm 3.1 or later). The door exits 2 only when every member is missing.

A run can be made stage by stage, and a stage run again is how the members it lost recover:

- the preparation stages prepare again only the members lost there (from their downloads; half-written
  intermediates are removed) and members with no start yet; a member whose start and boundaries are in its folder
  is not prepared again;
- the forecast stage tries again the members lost at the forecast or the maps, and runs every member with a start
  whose forecast is not made yet; each attempt's groups have their own names (`g01`, `t2-g01`, ...), and earlier ones
  are kept (see "A member that stops" below);
- the ensemble maps are drawn again when a member forecast is newer than them; the old maps move to
  `RUN/ensemble-products.before-<UTC>`.

A member lost at one stage stays in `missing` through later stages of the same run. The whole command given again, or its
preparation stages, prepares the lost members again and tries them again, also when every member was lost.

## One folder, one order

`--work-dir` belongs to one order: one place, one mesh, one source and cycle, one set of members and edges.

- The same command again goes on where it stopped and makes only what is not there yet.
- More members in the same folder: the new ones are prepared, the others stay as they are.
- A longer `--hours`: the edges are fetched to the new end and the forecasts are made to the new length.
- Another place, mesh, source, cycle, lead or edge source: the command stops before it changes anything, says what the
  folder holds and what was asked for, and asks for another `--work-dir`. Up to 0.7.13 it went on with the start, the
  edges and the mesh of the first order, and the record named the second one. A folder mixed that way is known by its mesh
  and its start files and is stopped too; use a new folder when only its edges belong to another order.

The same rule holds for a single region (`woof hex regional`), for a region cut from a kept run, and for a country row on
its own mesh.

## A member that stops goes on from its last checkpoint

The same on `global --members`, `regional --members` and the zoom ensemble. In a run longer than 12 hours every member
writes a checkpoint each quarter of its run, in whole 12 hour steps: at 12, 24 and 36 h of a 48 h run, at 36, 72 and
108 h of five days. When its forecast stops, its retry starts from the newest one. When the whole command stops (the
machine restarts, the job's time runs out), the same command run again keeps the members whose forecast is finished,
starts the others from their newest checkpoint, and runs the rest. The frames made before the checkpoint are linked into
the new folder, so a member's folder and maps hold its whole run. A resumed member has no maps while it runs; its full
maps follow its forecast.

- `RUN/ensemble/<group>.attempt.json` records what each member ran: its start, length, physics words, random stream,
  the package version and the `GPUWM_*` settings. A member is kept or resumed only when all of these are the same;
  otherwise it runs from hour 0.
- A member holds one checkpoint on disk at a time, two while the next is written, and none once it has ended well. A
  checkpoint is about 36 kB a cell at 59 levels: 1.1 GB for a 30,000-cell region, 6 GB for the 60 km globe. When the
  disk has no room for two per member of a group the forecast says so and writes none.
- `--checkpoint-hours H[,H...]` sets the hours instead, and those files are kept;
  `GPUWM_HEX_MEMBER_CHECKPOINTS=0` writes none.
- A checkpoint the forecast refuses or cannot get past (a coupled ocean keeps no checkpoint state) is not used twice:
  that member runs once more from hour 0.

## Measured (REFS 2026-12-07 00Z, 30,120 cells, one 32 GB card)

- hrrrv5: 3 members per card, 24,416 MiB peak; 14 members in 5 groups, 1,667 s of card.
- arwen_mpas_column (55 levels): 1 member 10,016 MiB, 2 resident members 17,386 MiB (per-process samples); the
  measured row admits 3 per card. On the REFS case (14 members, 6 h, `--members-per-card 3`): groups of 3,3,3,3,2, resident peaks
  24,752-25,260 MiB, 1,245 s of card. Until 0.8.0 such a group, of two as of three, could stop in its first steps on
  a pad-column validation failure (2 of 2 groups of three and 2 of 4 pairs in those checks): the members shared arrays
  whose pad column each member's physics preparation rewrites and puts back. Each member now has its own copy of those
  arrays: three members on one card ran one hour of a 3,524-cell region in 5 of 5 groups, and with the arrays shared as
  before 1 of 3 groups stopped.
- Resident members of one roster keep the CUDA local-memory store for the whole run, and each keeps its own
  Grell-Freitas column workspace and counter; before, resident WOOF-route members failed (non-finite cumulus
  tendencies, or a kernel launched with more local memory than the store held, kernel Xid 13).
- If a group fails, the door retries its members one at a time.
- 7 Dec 2026, from an installed build, same case, 6 h: hrrrv5, 14 members in groups of 3,3,3,3,2 on a
  32 GB card, card lease 1,550 s at a 24,530 MiB peak (member processes 8,264-8,494 MiB); arwen_mpas_column, 14 members one
  per card on a 24 GB card (at most 13.6 GB of it lent to a member), 147-307 s per member, member processes 8,730-8,968 MiB;
  5 members with the companion condensate and 5 recentred on the RRFS 00Z start, one per card on the 24 GB card,
  276-463 s and 202-443 s per member, lease peaks 8,532 and 8,464 MiB. Preparation of a member 131-523 s, two at
  once. No member was lost.

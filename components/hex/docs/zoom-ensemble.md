# A zoom-globe ensemble in one command (`mesh-plan --global-mesh --members`, experimental)

`woof hex mesh-plan --global-mesh --generate --run` runs one zoom globe from one start. With `--members SPEC` it runs
an ensemble on that globe: one mesh and static, every member's start, every member's forecast and maps, then the
ensemble's maps on each view. Off by default; a run without `--members` is unchanged, word for word.

```
woof hex mesh-plan --global-mesh --generate --run --point 35.5,-97.5 --fine-dx-m 3000 --radius-km 150 \
    --background-km 96 --source gefs --members 0-4 --cycle 2026-12-09T00 --hours 3 --history-every-minutes 60 \
    --physics-suite hrrrv5 --card 32gb --out-dir RUN
```

That is five GEFS members (the control and members 1-4) downscaled on a 96-to-3 km zoom globe with a 300 km core
with a 150 km radius. On this globe `hrrrv5` runs scale-aware Grell-Freitas in the cells over 5 km and no convection
scheme in the finer ones, so the coarse cells make convective rain (`--physics config_convection_scheme=off` runs NOAA's
deck, with no scheme, everywhere). `--source` is the row whose members `SPEC` names, in the grammar of `regional --members`
(`all`, ranges, `gep03`, `m3`); a deterministic global row named in `SPEC` (`0-4,gfs`) is one more member.

- `--lagged 0,6` repeats every member from earlier cycles, valid at the same time (`gep03-l06` starts from the 18Z
  cycle's +6 h); a cycle the row does not publish is refused for that member alone.
- Through a blend, at every hour the inside source starts: name the outside run for hours it has none
  (`--source hrrr-gefs --cycle 2026-12-09T15 --boundary-cycle 2026-12-09T12`). `--lagged 0,3` takes for each older
  inside run the last outside run at or before it.
- Through a blend: `--source refs-gfs --members 1-5` gives each member the REFS member inside and GFS outside;
  `--source hrrr-gefs --members 0-30` gives HRRR inside and each GEFS member outside; `--source refs-gefs --members
  1-5 --outside-member 3` pairs every REFS member with GEFS member 3.
- A row without members (`--source gfs --members 1-5`) runs five stochastic (SPPT and SKEB) members on one start.
- `--cards N`: the members run over cards 0..N-1, one queue per card; `--cards-per-member M` splits one member over M
  same-host cards (default: 1, or the fewest cards the plan prices it on); `--members-per-card K` packs K members on a
  card where the priced memory holds them (default: as many as the priced memory holds, up to 2 on a 16 GB card, 3 on a
  32 GB card and 4 from 64 GB; a member of a shape with no measured row is charged its whole price alone).
- `--stochastic JSON`, `--sppt/--no-sppt`, `--skeb/--no-skeb`, `--stochastic-seed`: as for `global --members`; SPPT
  and SKEB are on by default for more than one member.

## What it does

1. Plans every member (row, member, cycle, lead, valid time) before any download or mesh; a member the row cannot
   start is listed as missing at `plan` and the others run.
2. Builds the mesh and static once, and fetches and decodes every member's start beside them (`--init-jobs` at a time).
3. Puts every start on the mesh. The first start builds what depends on the mesh alone (the RRFS fork static of an
   hrrrv5 run, the GSL drag statistics); every other start and every member's forecast reads those files.
4. Queues each member as its start becomes ready, so forecasts run while later members are still prepared, as on
   `global` and `regional` ensembles (`--no-prepare-ahead` there waits for the last member's start; it makes no
   difference here).
   The queue retries a failed forecast once on its own, from the member's last checkpoint in a run longer than 12
   hours, and the same command run again keeps the finished members (docs/regional-ensemble.md, "A member that stops").
5. Draws each member's views (refined core, context, globe, and every `--region`) as soon as its forecast ends.
6. Draws the ensemble maps once per view: mean, spread, minimum, maximum, exceedance probability, paintball, postage
   stamps and the probability-matched mean, with snowfall, sleet and precipitation type when a member has any
   (docs/regional-ensemble.md); and, from the refined core, the soundings of the mean and of all the members.

Members can run different physics: `--member-physics hrrrv5,convection_permitting,mesoscale_reference` deals the suites
to the members in turn, and `MEMBER=SUITE` gives one member its own. The globe is built once. A suite with a start of
its own (`hrrrv5`: RUC's soil levels on 59 model levels) gets one from the same source files, and MPAS-A's own suites
share a start. Each suite has its own forecast command, time step and runtime row; members of one suite share a card.
The plan prices the suite that needs the most memory.

## What it writes

- `RUN/mesh.grid.nc`, `RUN/mesh.static.nc`, `RUN/global-vr-receipt.json`: the globe, built once, and the run's receipt
  (its `ensemble` block names the record).
- `RUN/members/<key>/`: each member's start (`init/`, or `RUN/inits/<start>/` for a start several members share), logs
  and maps (`products/<case>/<view>/`).
- `RUN/ensemble/gNN/<key>/`: the forecasts.
- `RUN/ensemble-products/<view>/d01/ensemble-manifest.json`: the ensemble maps of each view
  (`woof ensemble-products` scores them against MRMS).
  With `--ensemble-percentiles` (experimental, off by default) the maps also carry the 10th, 25th, 50th (median),
  75th and 90th percentiles across the members of precipitation, 10 m wind and gust. This needs at
  least five members. A uniform globe takes the same flag: `woof hex global --members SPEC --ensemble-percentiles`
  draws its ensemble maps into `RUN/ensemble-products` after the members (docs/global-door.md).
- `RUN/ensemble.json` (`gpuwm-hex.zoom-ensemble/v1`): every member's key, row, member, cycle, lead, lag, start,
  forecast, maps, stochastic identity, group, card, stage seconds and outcome; `missing` with each lost member's stage
  and reason (`plan`, `decode`, `init`, `forecast`, `products`); `starts`, `shared` (the mesh-only files the first start
  built) and `products.views` (each view's window and manifest). A member whose own maps failed keeps its forecast in
  the ensemble maps.

## Refused, with the remedy

An ensemble word (`--lagged`, `--members-per-card`, `--cards-per-member`, `--init-jobs`, `--stochastic`, `--sppt`,
`--skeb`, `--stochastic-seed`, `--prepare-ahead`, `--member-physics`) without `--members`; `--member-physics` beside
`--physics-suite`; `--members` with `--plan-only` (it prices one
member), without `--generate --run`, with `--member` (name it in the spec), with `--staged` (each member fetches its
own), or with `--samehost-devices` (use `--cards` and `--cards-per-member`). Members on one start with
one physics and both SPPT and SKEB turned off (they would repeat one forecast).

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
with a 150 km radius. `--source` is the row whose members `SPEC` names, in the grammar of `regional --members`
(`all`, ranges, `gep03`, `m3`); a deterministic global row named in `SPEC` (`0-4,gfs`) is one more member.

- `--lagged 0,6` repeats every member from earlier cycles, valid at the same time (`gep03-l06` starts from the 18Z
  cycle's +6 h); a cycle the row does not publish is refused for that member alone.
- Through a blend: `--source refs-gfs --members 1-5` gives each member the REFS member inside and GFS outside;
  `--source hrrr-gefs --members 0-30` gives HRRR inside and each GEFS member outside; `--source refs-gefs --members
  1-5 --outside-member 3` pairs every REFS member with GEFS member 3.
- A row without members (`--source gfs --members 1-5`) runs five stochastic (SPPT and SKEB) members on one start.
- `--cards N`: the members run over cards 0..N-1, one queue per card; `--cards-per-member M` splits one member over M
  same-host cards (default: 1, or the fewest cards the plan prices it on); `--members-per-card K` packs K members on a
  card where the priced memory holds them (default: the co-tenancy table, 1 for a zoom globe until a row is measured).
- `--stochastic JSON`, `--sppt/--no-sppt`, `--skeb/--no-skeb`, `--stochastic-seed`: as for `global --members`; SPPT
  and SKEB are on by default for more than one member.

## What it does

1. Plans every member (row, member, cycle, lead, valid time) before any download or mesh; a member the row cannot
   start is listed as missing at `plan` and the others run.
2. Builds the mesh and static once, and fetches and decodes every member's start beside them (`--init-jobs` at a time).
3. Puts every start on the mesh. The first start builds what depends on the mesh alone (the RRFS fork static of an
   hrrrv5 run, the GSL drag statistics); every other start and every member's forecast reads those files.
4. Queues each member as its start becomes ready. The zoom queue already overlaps preparation and forecasts.
   The optional `--prepare-ahead` switch selects this behaviour on `global` and `regional` ensembles.
   On a zoom ensemble it is accepted for compatibility and makes no difference to the queue.
   The queue retries a failed forecast once on its own.
5. Draws each member's views (refined core, context, globe, and every `--region`) as soon as its forecast ends.
6. Draws the ensemble maps once per view: mean, spread, minimum, maximum, exceedance probability, paintball, postage
   stamps and the probability-matched mean.

## What it writes

- `RUN/mesh.grid.nc`, `RUN/mesh.static.nc`, `RUN/global-vr-receipt.json`: the globe, built once, and the run's receipt
  (its `ensemble` block names the record).
- `RUN/members/<key>/`: each member's start (`init/`, or `RUN/inits/<start>/` for a start several members share), logs
  and maps (`products/<case>/<view>/`).
- `RUN/ensemble/gNN/<key>/`: the forecasts.
- `RUN/ensemble-products/<view>/d01/ensemble-manifest.json`: the ensemble maps of each view
  (`woof ensemble-products` scores them against MRMS).
  With `--ensemble-percentiles` (experimental, off by default) the maps also carry the 10th, 25th, 50th (median),
  75th and 90th percentiles across the members of precipitation, 10 m wind and gust. This needs gpuwm 3.0.16 and at
  least five members. A uniform globe takes the same flag: `woof hex global --members SPEC --ensemble-percentiles`
  draws its ensemble maps into `RUN/ensemble-products` after the members (docs/global-door.md).
- `RUN/ensemble.json` (`gpuwm-hex.zoom-ensemble/v1`): every member's key, row, member, cycle, lead, lag, start,
  forecast, maps, stochastic identity, group, card, stage seconds and outcome; `missing` with each lost member's stage
  and reason (`plan`, `decode`, `init`, `forecast`, `products`); `starts`, `shared` (the mesh-only files the first start
  built) and `products.views` (each view's window and manifest). A member whose own maps failed keeps its forecast in
  the ensemble maps.

## Refused, with the remedy

An ensemble word (`--lagged`, `--members-per-card`, `--cards-per-member`, `--init-jobs`, `--stochastic`, `--sppt`,
`--skeb`, `--stochastic-seed`, `--prepare-ahead`) without `--members`; `--members` with `--plan-only` (it prices one
member), without `--generate --run`, with `--member` (name it in the spec), with `--staged` (each member fetches its
own), or with `--forecast-arg=--samehost-devices` (use `--cards` and `--cards-per-member`). Members on one start with
both SPPT and SKEB turned off (they would repeat one forecast).

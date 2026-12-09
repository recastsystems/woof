# A regional ensemble in one command (`regional --members`, experimental)

`woof hex regional` runs one region from one start. With `--members SPEC` it runs an ensemble of that region: one
mesh, then every member's start, boundaries, forecast and maps, then the ensemble's maps. Off by default; a run
without `--members` is unchanged, word for word.

```
woof hex regional --source rrfs-ens --members all,rrfs,hrrr --lagged 0,6 --cycle 2026-12-07T00 \
    --point 41.5,-75.0 --radius-km 220 --fine-dx-m 3000 --background-km 96 --hours 6 \
    --forecast-arg=--physics-suite=hrrrv5 --work-dir RUN
```

That is NOAA's CONUS REFS set as 14 hex members: the five REFS members of the cycle and of the cycle 6 hours before
(its +6 h lead, valid at the same time), and the deterministic RRFS and HRRR of both cycles. `--source` is the start
row whose members `SPEC` names (`all`, `1,3`, `m002`, ranges); a deterministic row named in `SPEC` (`rrfs`, `hrrr`,
`gfs`) is one more member started from that row. `--lagged 0,6` repeats every member from earlier cycles; a cycle the
row does not publish is refused for that member alone. The physics route is the forecast's own
(`--forecast-arg=--physics-suite=hrrrv5` or `arwen_mpas_column`).

## What it writes

- `RUN/mesh/`: the region, built once.
- `RUN/members/<key>/`: each member is a full regional-door run folder (key `m003`, `m003-l06`, `rrfs`, `hrrr-l06`):
  its plan, receipt, start, boundaries and maps (`products/`). Each member's maps name its own start
  (`Region 3 km · Init REFS m003 6 Dec 2026 18Z +6h`, `Init HRRR 6 Dec 2026 18Z +6h`). Its `mesh/` links the shared mesh and keeps the
  member's own boundaries.
- `RUN/ensemble/gNN/<key>/`: the forecasts, a group of members per card at once (`forecast --members` rosters).
- `RUN/ensemble-products/`: the ensemble's maps (`products --ensemble RUN`).
- `RUN/ensemble.json` (`gpuwm-hex.regional-ensemble/v1`): every member's row, cycle, lead, lag, boundaries,
  stochastic identity, group, folders, stage seconds and outcome, and `missing` with each lost member's stage and
  the door's or engine's own sentence. `RUN/regional-ensemble-receipt.json` records every invocation.

## Options

- `--members SPEC`, `--lagged H[,H...]`: the ensemble.
- `--init-jobs N|auto`: members prepared at once (auto: one per four cores, bounded by 16 GiB of host memory each;
  a REFS member's preparation peaks 11.2 GB; 32 GiB each with `--start-condensate companion`, where the engine prices
  one valid time at 27.0 GB).
- `--members-per-card N|auto`: members per forecast group. Auto is the smaller of the scheduling table and what the
  card's memory holds at the measured per-member price, except on the WOOF-ArWen route (`arwen_mpas_column`), where auto
  runs regional members one to a card; an explicit `--members-per-card N` packs N there and meets the resident race
  below.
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
the engine's own line, from the member's stage logs or its forecast traceback), and the others run on. The door exits 2
only when every member is missing.

A run can be made stage by stage, and a stage run again is how the members it lost recover:

- the preparation stages prepare again only the members lost there (from their downloads; half-written
  intermediates are removed) and members with no start yet; a member whose start and boundaries are in its folder
  is not prepared again;
- the forecast stage tries again the members lost at the forecast or the maps, and runs every member with a start;
  each attempt's groups have their own names (`g01`, `t2-g01`, ...), and earlier ones are kept;
- the ensemble maps are drawn again when a member forecast is newer than them; the old maps move to
  `RUN/ensemble-products.before-<UTC>`.

A member lost at one stage stays in `missing` through later stages and later invocations of the same run.

## Measured (REFS 2026-12-07 00Z, 30,120 cells, RTX 5090 32 GB)

- hrrrv5: 3 members per card, 24,416 MiB peak; 14 members in 5 groups, 1,667 s of card.
- arwen_mpas_column (55 levels): 1 member 10,016 MiB, 2 resident members 17,386 MiB (per-process samples); the
  measured row admits 3 per card. On the REFS case (14 members, 6 h, `--members-per-card 3`): groups of 3,3,3,3,2, resident peaks
  24,752-25,260 MiB, 1,245 s of card. Resident WOOF-route groups, of two as of three, stop in their first steps
  about half the time on a pad-column validation failure (open: a shared-state race between resident members; in
  the checks 2 of 2 groups of three and 2 of 4 pairs failed). Their members then run alone and finish bit-identical
  to solo runs; `--members-per-card auto` (one to a card on this route) and `--members-per-card 1` avoid the cost.
- Resident members of one roster keep the CUDA local-memory store for the whole run, and each keeps its own
  Grell-Freitas column workspace and counter; before, resident WOOF-route members failed (non-finite cumulus
  tendencies, or a kernel launched with more local memory than the store held, kernel Xid 13).
- If a group fails, the door retries its members one at a time.
- 7 Dec 2026, from an installed build, same case, 6 h: hrrrv5, 14 members in groups of 3,3,3,3,2 on an
  RTX 5090, card lease 1,550 s at a 24,530 MiB peak (member processes 8,264-8,494 MiB); arwen_mpas_column, 14 members one
  per card on an RTX 4090 (24 GB, node leases capped at 13.6 GB), 147-307 s per member, member processes 8,730-8,968 MiB;
  5 members with the companion condensate and 5 recentred on the RRFS 00Z start, one per card on the RTX 4090,
  276-463 s and 202-443 s per member, lease peaks 8,532 and 8,464 MiB. Preparation of a member 131-523 s, two at
  once. No member was lost.

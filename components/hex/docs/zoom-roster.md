# A member roster on the zoom globe (experimental, opt-in)

    woof hex mesh-plan --global-mesh --generate --run --roster ROSTER.json --card KEY --cards N --out-dir RUN

`--roster` reads a `gpuwm.roster.v1` member table (one row per member for a place and cycle) and runs every row whose `engine` is `hex` as a member
of ONE zoom-globe ensemble: one mesh and static, every start prepared beside them, one card queue, one record
(`RUN/ensemble.json`, schema `gpuwm-hex.zoom-ensemble/v1`). Rows of other engines are left to them. Without
`--roster` the door is unchanged.

A roster whose `hex.mesh` is `"region"` runs on a limited-area region instead: [a roster on a region](regional-roster.md).

The roster names the place (`place`), the zoom core (`hex.coreRadiusKm`, `hex.fineDxM`, `hex.backgroundKm`), the suite
(`hex.physics`) and the cycle; `--point`, `--source`, `--cycle`, `--boundary-cycle`, `--members`, `--member`,
`--outside-member`, `--lagged`, a nonzero `--lead-hours`, `--from-last-hour`, `--stochastic`, `--sppt` and `--skeb` conflict with it.
Use `--prepare-only` to build starts without scheduling forecasts.

## Row kinds (data, one path)

| key | what the zoom door does |
|---|---|
| `start: "centre"` | the roster's `centre.hex` (`{source, cycle, boundaryCycle}`; today `hrrr-gfs`) |
| `start: {source, cycle, boundaryCycle or outsideCycle, member, outsideMember, leadHours}` | a named row of the init-sources table, any blend (`hrrr-gfs`, `hrrr-ifs`, `rrfs-gfs`, `refs-gfs` with `member`, ...) |
| `cycleLagHours` | the start (and its outside run) that many hours older; the member runs from it and writes history from the roster's cycle |
| `perturbation: {kind: "anomaly", donor, member: N or "eofK", sign, scale, at: ["start"]}` | start = centre + sign x scale x (init(donor member) - init(donor mean)) on the zoom mesh |
| `perturbation: {kind: "lower-boundary", soilMoistureScale, sstOffsetK}` | land soil moisture scaled (held at the soil class's porosity), open-water surface temperatures offset |
| `stochastic: {sppt, skeb, seed}` or `null` | the member's own stochastic identity; null runs none |
| `hours` | the member's own length from its start (54 for a member kept for the next cycle) |
| `physics` | the member's own suite; absent, `hex.physics`. A suite with a start of its own (`hrrrv5`) gets one, and a perturbed row's donors are put on the levels of the row's own suite |

Use `gefs` (members 1-30) or `ecmwf-ens` (the `ifs-ens` row, 1-50) for global anomalies.
REFS cannot supply a global donor because it covers a limited area. It can supply the inside of a blend.
A row names a member number, or `eofK` for a pattern (`woof.ensemble.roster.select_members`).
The donor mean is a
pseudo-member: every perturbed member's start decoded (`init-source --stop-after decode`), their WPS files averaged
record for record on the donor's own grid, and that file initialised on the zoom mesh like any member. `eofK` is chosen
by woof's shared selector (`roster_selection`: leading SVD patterns of standardised z500, u850, v850 and mean sea-level
pressure spread over the roster's regional box at product hours 12-48; pattern K's member), whose donor store is
`RUN/donors/<donor>-store` (reused when present). Only GEFS builds this store automatically. For other global donors, supply the store before selecting a pattern.

## The perturbed start

Potential temperature and edge-normal wind (and their reconstructed, 2 m and 10 m diagnostics) take the anomaly as a
difference, vapour (and 2 m vapour) as a ratio; every column the anomaly moves is rebuilt by the init's own discrete hydrostatic relation (the stencil of
`woof.hex.init_balance`) from its new potential temperature and water, anchored at the centre's top pressure plus the
donors' top-pressure anomaly, which gives its dry density, pressure and surface pressure: the centre's own values plus the
rebuilt member less the rebuilt centre, so a centre that is a little out of balance (a blend) keeps its own state and the
two members of a pair stay on either side of it. Condensate, soil, surface,
sea, snow, ice, land and the base state stay the centre's bytes. The checks in each member's receipt
(`RUN/members/<id>/roster-member.json`, `perturbation_receipt`):

| check | rule |
|---|---|
| anomaly bounds | temperature 5 K, vapour 5 g/kg, wind 15 m/s, top and surface pressure 2,000 Pa: capped; refused past 0.5 % of a field's points |
| vapour | moved by ratio (its logarithm takes the anomaly), so never below zero; held at saturation (liquid above 0 C, ice below) where the centre was not past it; clipped cells and vapour removed reported per level, not refused |
| hydrostatic | the start's largest column residual of the init's relation at most 1.01 x the centre's, or 0.01 Pa/m where the centre's is smaller (a start at rest has 0.0005 Pa/m, the rounding of its file; 0.01 is a thousandth of the air's weight) |
| untouched | condensate, soil, surface, sea, snow, ice, land, base state byte-equal to the centre |
| pair | the two members of a pair added the same float64 anomaly with opposite signs (digests; for vapour in ln q); the mean after clipping is reported |
| zero in, zero out | scale 0 gives the centre start variable by variable |

A pair travels together: one member refused or lost takes the other with it (one alone moves the mean off the centre).
The first-hour change of surface pressure of each perturbed member against the control is written to
`ensemble.json` `stages.first_hour_noise`.

## The pool

Each member's hours from the roster's cycle go to `RUN/members/<id>/pool/` while the member runs, as woof's own member
pool (`gpuwm.member-pool.v1`), so `woof ensemble-products --members` draws hex and regional members together; its column
store goes to `RUN/members/<id>/columns/`. `--lattice EXPERIMENT.toml` names the grid and `--no-products` draws no map
here. All of it is as on a region: [what it writes while it runs](regional-roster.md#what-it-writes-while-it-runs).
Until 0.8.0 the pool was a hex format that woof could not read, written after a member's last hour.
A member's last product hour is reported in its record (`hour_48_written`) the moment its frame is written.

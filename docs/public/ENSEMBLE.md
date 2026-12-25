# Regional research ensembles

`woof ensemble` creates a regional, convection-permitting ensemble from a source analysis or forecast cycle. The WoFS recipe defaults to 36 members, 3 km spacing, about 300 × 300 cells, a three-hour forecast and 15-minute histories:

```sh
woof ensemble --recipe wofs --source era5 --init 2021-12-10T18 \
  --center 36.6,-88.3 --members 36 --hours 3
```

`--source` accepts `era5`, `hrrr`, `gfs` and `gefs`. Supply a UTC cycle supported by the source's archive. Availability and account quotas still apply. ERA5 automatically uses the keyless ARCO reanalysis when no CDS credentials exist. With CDS credentials it uses the ten encoded EDA members; `--era5-provider arco` explicitly selects reanalysis instead. Forecast-source preparation uses the existing source-specific download and preparation chains.

`woof go --source hrrr --center 36.6,-88.3` is one forecast, not an ensemble: a 3 km domain from the latest cycle (`--init` or `--cycle` names another), three hours long unless `--hours` says more. `--members N`, a member count in `--source hrrr:6`, two or more sources, or `--recipe wofs` ask `woof go` for the ensemble.

An existing domain config also works:

```sh
woof ensemble regional.toml --recipe wofs --members 36
woof go regional.toml --recipe wofs --members 36
```

**A plain member count.** `woof go CONFIG --members N` and `woof ensemble CONFIG --members N` with no `--recipe`
build the members as the storm-scale set is built, where that set can be made: one domain at 4 km or finer inside HRRR's
grid, a start at 00, 06, 12 or 18 UTC, 1 to 84 h, 2 to 64 members and a HRRR, GFS or RRFS source. Its members are HRRR
and RRFS starts of the hour, starts and edges moved toward and away from GEFS patterns, stochastic physics, ECMWF
edges, an HRRR start 6 h older, and second physics suites (`woof/data/roster-storm-scale-16.json` lists the first
sixteen). A row whose model has no run posted for that date is passed over for the next, so a case from before RRFS has
HRRR starts there. The command prints every member. Everywhere else, with a ladder option such as
`--wind-amplitude` given, or with `--recipe wofs`, the members are the source's own ladder below.

The generated config and its `.ladder.json` explain the complete roster before acquisition; a real run writes them beside CONFIG as `CONFIG-STEM.wofs-ID.toml` and `CONFIG-STEM.wofs-ID.ladder.json`, a new `ID` each run, and its receipt names that config. `--dry-run` prints the executable plan without downloading forcing or integrating a member, and leaves nothing beside CONFIG: it names on stderr the two files a real run would write and removes its own. A run refused before it claims its run folder leaves nothing there either. Existing explicitly selected ensemble recipes remain available.

A config may request a fractional-hour duration, such as `run_seconds = 600`. The WoFS recipe preserves that end time and acquires source knots enclosing it for native temporal interpolation. Restart snapshots retain full byte-hash verification; independent files are checked concurrently within the host's CPU allocation.

A `[tiles]` table in the configuration, or `woof go CONFIG --tiles on` (or `auto`), streams every member of a time-lagged, multi-model or roster ensemble the way it streams a single run: each member's forecast is planned with the same tiles and refused where the single run would be.

Forecast-source members prepare concurrently across the host's available CPUs; exact source/physics bindings share one preparation. On each card, WoFS runs as many independent member streams together as live memory admission allows, with a separate queue for each card. An explicit `max_ordinary_members_per_device` still selects a smaller concurrency limit. Checkpointed runs use the same placement, holding diagnostic submissions while each durable restart snapshot seals. Snapshots hard-link member checkpoint sets (write-once, so a seal adds no checkpoint bytes), copy other new files without changing live output metadata, then reuse unchanged sealed copies between generations.

## Member ladder

1. Use the source's own members at the requested cycle: all 31 GEFS members (control plus 30 perturbations), ten ERA5 EDA members with CDS, or the single deterministic analysis/forecast. GFS remains GFS.
2. Use earlier covering cycles, nearest first, up to `--max-lag-hours` (12 by default). HRRR, GFS and GEFS forecasts retain the requested valid-time window, with boundary knots bracketing it. ERA5 analyses have no forecast-cycle lag rung.
3. Fill to the requested count with seeded checkpoint branches of those source states. The initialized parent is saved and restored at model time zero, before perturbation. Parents are shared within a launch only when both the source trajectory and complete physics configuration agree; physics arms keep separate parents. Each fill member receives constant U and V offsets independently drawn in ±`--wind-amplitude` m/s (default 0.5), a surface draw, and a physics arm. These are illustrative research perturbations, with **uncalibrated spread**. No calibration refusal hides the available controls. A ladder with fill members also runs SPPT and SKEBS stochastic physics in every member, each with its own seed; `--no-sppt` and `--no-skeb` turn them off.

Surface fill scales soil moisture by a seeded value in [0.9, 1.1] and offsets sea-surface temperature by a seeded value in [−0.5, 0.5] K. The existing surface-state initializer applies the selected fixed values on the GPU. The control/source/lag members retain their original physics unless `--physics-arms all` is selected. Fill members rotate through these ordinary selectors:

| Arm | Microphysics | PBL | Surface layer |
|---|---:|---:|---:|
| base | config | config | config |
| thompson-ysu | 8 | 1 | 91 |
| thompson-mynn | 8 | 5 | 5 |
| thompson-myj | 8 | 2 | 2 |
| nssl2m-ysu | 18 | 1 | 91 |
| nssl2m-mynn | 18 | 5 | 5 |
| morrison-myj | 10 | 2 | 2 |
| wsm6-ysu | 6 | 1 | 91 |

When the base is a Thompson-family suite (aerosol-aware Thompson `mp_physics` 28, the plain 3 km default since 3.0.8, or Thompson 8 or 38), the fill members take this order instead, so that a 10-member ladder carries Thompson, NSSL and Morrison microphysics rather than Thompson and NSSL only:

| Arm | Microphysics | PBL | Surface layer |
|---|---:|---:|---:|
| base | config | config | config |
| nssl2m-mynn | 18 | 5 | 5 |
| thompson-ysu | 8 | 1 | 91 |
| morrison-ysu | 10 | 1 | 91 |
| nssl2m-ysu | 18 | 1 | 91 |
| thompson-myj | 8 | 2 | 2 |
| morrison-myj | 10 | 2 | 2 |
| wsm6-ysu | 6 | 1 | 91 |
| thompson-mynn | 8 | 5 | 5 |

Every other base, Morrison included, keeps the first table unchanged. An arm set named by a source's adapter or model row is used as named.

Use `--physics-arms fill|all|off`, `--no-surface-fill`, `--wind-amplitude 0`, `--max-lag-hours 0` and `--ensemble-seed N` to choose the mechanisms. The random numbers follow the seed, the start time and the member: two forecast cycles draw different members, the same cycle twice the same ones. A fill with every mechanism disabled would duplicate trajectories and is rejected with that concrete explanation. An authored `member-roster` config selects other supported physics and surface combinations.

## Provenance label contract

There is one label format: **canonical compact JSON** with schema `gpuwm-member-provenance.v1`. Serialize object keys in ascending order, without separator spaces, without NaN/Infinity, and without the object's own top-level `label` key. A nested `parent` may retain its original label and structured ancestry. The complete string is the `GPUWM_ENSEMBLE_PROVENANCE` global attribute in each member's wrfout. The identical string is `provenance[i].label` in the ensemble request/receipt; structured fields alongside it are the same object. Aggregate NetCDF metadata retains the ordered member labels too.

Required fields are `schema`, zero-based `member`, `rung` (`source-member`, `time-lagged`, or `perturbation`), `source`, UTC `cycle` (`YYYY-MM-DDTHH`), `lag_hours`, `seed`, and `physics_arm`. Optional fields are `source_member` (the publisher's encoded selector), `physics` (ordinary run selectors), `surface` (fixed soil-moisture scale and SST offset), and `perturbation`. Missing optional fields mean that mechanism was not applied.

For uniform winds, `perturbation` contains `kind: "uniform-wind"`, `amplitude_m_s`, `applied` (the branch/application point), and `spread` (the calibration statement). This door adds `branch: {"kind":"initialized-checkpoint","model_elapsed_seconds":0}` for fill members. The member receipt's `checkpoint_branches` records the actual parent file, SHA-256, restore time and reuse status. A later checkpoint branch preserves source/cycle/member/lag ancestry and records its actual application point; it must not relabel a time-zero branch as a later forecast checkpoint. The seed and amplitude identify the deterministic wind draw; initialization receipts also record the kernel hash, axis keys and application status.

## Programmatic perturbation entry points

`LadderMember` and `RUNG_FILL` in `woof.ensemble.wofs_recipe` construct checkpoint-child provenance. Add the parent ancestry and actual branch/application description, then recompute `row["label"] = provenance_label(row)` after all changes. Labels describe execution; constructing one does not apply a perturbation.

The existing execution APIs are separate mechanisms:

| Mechanism | Entry point | Controls |
|---|---|---|
| Uniform U/V offsets | `woof.ensemble.batch_perturbation.initialize_member_winds` | `state`, `cfg`, `member_indices`, `seeds`, `phase="after_physics_before_step"`, `amplitude` in m/s |
| Soil moisture and SST | `woof.ensemble.surface_recipe.apply_surface_recipe` | `state`, `value={"kind":"surface-state", ...}`, `member_id`, `seed`, optional `domain_id` |
| SPPT, SKEBS, SPP | `woof.ensemble.stochastic_model.StochasticModelProvider.from_mapping` | `sppt`, `skebs`, `spp`, optional `spp_configs` and `wrf_seed_labels` |

For example, `StochasticModelProvider.from_mapping({"sppt": True, "skebs": True, "spp": {"pbl": 1}})` selects reference SPPT/SKEBS parameters and an SPP PBL consumer. Explicit parameter dictionaries override reference values. SPP must match a supported selected physics scheme. `woof.ensemble.stochastic_authority.configure_member_inputs(provider, inputs)` applies its declared SPP switches before driver construction and returns the selected inputs and authority receipt. `provider.bind_model(model=model, member_id=member_id, seed=seed)` attaches the full-domain runtime owners. The ordinary ensemble session uses these APIs when `EnsembleRequest.stochastic` is supplied.

These are not interchangeable one-shot callbacks: SPPT/SKEBS/SPP run at the model's stochastic timestep seams. Normal surface initialization skips advanced states, and normal stochastic resume validates the original member, seed, configuration and spectra. A warm-checkpoint launcher must explicitly own branch-time surface application and any new stochastic owner; relabelling a checkpoint does not re-key its saved stochastic state. This WoFS door's measured fill remains at model time zero.

## Member rosters (experimental, opt-in)

`woof go CONFIG --roster ROSTER.json` runs the regional rows of a `gpuwm.roster.v1` roster as this ensemble's members,
on CONFIG's one domain.

```sh
woof domain --point 35.5,-97.5 --root-dx 3 --grid 518x380 --hours 3 --cycle 2026-11-18T06 --source gfs-pressure \
  --out domain.toml
woof go domain.toml --roster storm-scale-8 --dry-run
woof go domain.toml --roster storm-scale-8
```

`storm-scale-8` and `storm-scale-16` are the two tables shipped in `woof/data/roster-<name>.json`; `storm-scale-N` for
any N up to 64 takes the first N rows of the larger one and then more of the same kinds. A shipped table is
stamped with CONFIG's start, area and length and written beside CONFIG (`CONFIG-STEM.storm-scale-8-YYYYMMDDHH.json`);
a roster file is used as written. Each row names:

- its start: `centre` (the roster's centre start, for the shipped tables an HRRR analysis blended into GFS outside
  HRRR's grid), an `initialSource` row (`rrfs-gfs`, `hrrr-gfs`) or another model's start (`ifs`), at the cycle `C` or
  6 or 12 h earlier (`C-6`, `C-12`); a row that starts earlier runs on to the same end. EXPERIMENTAL: `"cycle": "C-6",
  "leadHours": 6` starts with the other rows instead, from that older run's 6 h forecast (HRRR, RRFS and REFS
  members, at any lead the named run publishes: HRRR's 00, 06, 12 and 18Z runs reach 48 h, its others 18 h), and the
  start may be any hour the inside model runs;
- its physics arm (`hrrr`, `thompson-ysu`, `thompson-myj`, `nssl2m-mynn`, `morrison-ysu`, ...), its lower boundary
  (wetter soil, warmer sea) or stochastic physics;
- or a perturbation: a plus or minus pattern of the GEFS spread (`eof1` to `eof3`) added to the start and to every
  edge before real initialization, with humidity kept between zero and saturation.

A row that repeats another under a new id is refused, since it would count one member twice; rows that differ in their
stochastic seed or physics are different members. CONFIG's grid must be the roster's regional domain, because the donor's
patterns are chosen over it.

`--roster-rows m1,m2` runs only those rows; `--roster-donor donor.json` uses a prepared GEFS donor store instead of
fetching one beside CONFIG. Rows at several starts, or with and without stochastic physics, run as one child run each,
side by side on their own cards; `--cards` and `--members-per-card` (default two a card) place them. Every member keeps
its fields in a pool folder (`members/<row>/pool/`), and one set of ensemble maps is drawn over every member:
`woof ensemble-products --members LIST.json --out DIR` pools members of earlier runs by valid time.
`--dry-run` prints each run's plan, its rows and cards, and downloads nothing: the GEFS patterns are named as fetched by
the run.
This experimental form accepts a list of pool folders or records with a `pool` path. Add
`--lattice ROSTER.json` to set the start and length, `--remove-engine-bias BIAS.json` to subtract per-field offsets,
or `--source-label WORDS` to label the maps. With no `--hour`, the collector processes the full window.
Repeat `--hour` to select valid times. For example, to add an hour to existing output, run
`woof ensemble-products --members LIST.json --out DIR --hour 2026-11-18T09:00:00`.

Stamps and the paintball and spaghetti keys name each member by its `id` and `label` in LIST.json, or by its record's
when the list names neither, so they read against the list whichever members a set holds:

```json
[{"pool": "run/members/m1", "id": "m1", "label": "HRRR start"}, {"pool": "run/members/m4", "id": "m4", "label": "RRFS start"}]
```

The pooled set draws what every ensemble draws (below), the neighbourhood chances and heavy rain included. Totals
count from the product start for every member: one that began earlier (`lagHours` in the list, or rain already in its
own frame at that hour) has what fell before taken off. A member that began later is refused by name, and so is one folder
listed twice. A member with `"finished": false` in the list, or whose own record says its forecast failed, is drawn in the
hours it reached; the later hours are drawn from the others and say "9 of 10 members". Without a `pool` it is only counted.
`--neighbourhood 20,40` draws those distances instead of 40 km, and `--neighbourhood none` leaves the chances out.

Start-up: the forecast runner starts once member 0 is prepared, and each member waits only for its own preparation;
each source object is downloaded once per machine; member kernels are compiled beside the preparation. With
`--prepare-only --prepared-store DIR` each prepared member is published into DIR once per preparation binding, and an
order with the same `--prepared-store DIR` restores its members from it (experimental, opt-in).
`WOOF_SHARED_HORIZONTAL=1` lets the members of one start share each forcing time's horizontal step (experimental,
opt-in; the prepared arrays are byte for byte each member's own).

## Continuing a stopped ensemble

An ensemble whose members write checkpoints (`restart_interval_s` in the config) seals them, its maps in progress and
its member identities together in `ensemble-restart.json` in its run folder. After a stop, one command continues every
member that had not finished:

```sh
woof resume CONFIG --outdir RUN
```

RUN is the ensemble's run folder or the `CONFIG-go` folder that holds it; without `--outdir` the newest unfinished
ensemble under CONFIG's own output folders continues. The member count, recipe and cards need not be given again: the
sealed request is used, each member's inputs and configuration are checked against it, and a member that had finished is
not run again. Of several unfinished runs (a storm-scale roster runs as several) the newest continues and the others are
named with their commands. `woof go CONFIG --restart-roster RUN/run/ensemble-restart.json` names the file itself.

## Products

This door enables `nwp_diagnostics = 1` by default, keeps each member's surface fields and any-point column store (whole member histories only with `--keep-member-files`), and generates in-run mean/spread, exceedance probability, paintball, spaghetti and postage maps. Reflectivity and total precipitation also have a probability-matched mean (PMM), with equal mean ranks sharing their matched intensities; no point gets more than its strongest member there or less than its weakest. Echo below 0 dBZ counts as 0 dBZ in the mean, the spread and the PMM. Relative humidity is counted at or below its limits (15, 20 and 30 percent). Reductions and plots run through the parallel Rust product engine. UH uses the model's `UP_HELI_MAX` diagnostic with the ensemble product threshold 75 m² s⁻². Explicit config settings remain selectable. A rolling QPF window appears once the run has accumulated that duration; unavailable fields are listed in the receipt. A postage stamp of a member whose grid has more points than the stamp has pixels (a 3 km CONUS member in a 480 x 360 stamp) still shows an echo of a few points: a lone point that takes a colour keeps one pixel. A map or stamp on which every value is under the first class says so ("Under 10 dBZ everywhere on this map"); one without any value says "No values to plot".

Every ensemble also draws, without being asked:

- 10 m gust: each member's, made on the GPU by the formula of the single run's gust map: the strongest wind the member's
  own boundary-layer turbulence can bring down, as far as the turbulence at the ground lets it through. A member whose
  boundary-layer scheme carries no turbulence energy (YSU, ACM2, MRF, Shin-Hong) gets it from its surface friction and
  heating instead, as every member does at the start hour;
- the severe-storm fields at whole hours: surface-based, mixed-layer and most-unstable CAPE (500 to 3000 J/kg), 0 to 1 km
  and 0 to 3 km storm-relative helicity (Bunkers right mover), 0 to 6 km shear and the significant tornado parameter,
  computed on the GPU with the single run's own code; hail size (1 and 2 in) and the lightning threat where the run
  makes them (each hour's largest hail, whatever the output interval); sea-level pressure, smoothed over high and steep
  ground as on a single run's map, and 500 hPa height,
  whose spread shows where the members part. A field no member reaches is left out of the set and named in the receipt;
- snow, sleet, ice and freezing rain amounts, snow depth and the chance of each precipitation type, by the rule of the
  single run's maps: each hour takes the type at its end, so rain before a change to snow counts as snow for that hour;
  ice that fell in an hour that ends as rain or freezing rain is sleet; at 3 C or more all of it is rain, hail included.
  An hour with no winter weather and no air near freezing in any member leaves all of them out and says so in the
  receipt (`left_out` rows). Hail on the ground of a warm day is not winter weather, though a model counts some of it
  as snow: with no air near freezing, snow brings these maps from 1 inch;
- heavy rain: 2 in within an hour, 2 to 12 in since the start, and 24 h and 48 h rain (`qpf_24h`, `qpf_48h`) at 1 to
  8 in and 1 to 12 in, every 6 h once the run is that long. An amount no member reaches is not drawn;
- the chance of each reflectivity, rain and updraft-helicity event anywhere within 40 km (25 miles) of a point
  (`ens_nmep_<field>_..._r40km`): the share of members that have it at any grid point inside that circle. The rain
  amounts have them at whole hours.

A whole hour is counted from the run's start: a run from 21:30 has these maps at 22:30, 23:30 and so on.

If a member fails, the others go on. The hours it did not reach are drawn at the end from the members that finished,
the maps say "9 of 10 members", and the run ends as finished with a note that names the member both ways, as the folders under
`members/` count it (from 0) and as the maps call it: "member 3 (Member 4 on the maps)". The other members keep their
names and colours. `woof resume` runs that member again from its last checkpoint. The run stops only when fewer than half
of the members, or fewer than two, could still finish, or when the cause is one every member would meet, such as a late
source file.

A storm-scale set (a plain `--members N` on a 3 km domain inside HRRR's grid, or `--roster`) runs as several runs at once,
and the same holds for the set as a whole. Its last lines name the member that failed and why, and give the commands that
run it again and then draw every hour from all members; `members_not_completed` and `note` in `roster-run.json` say the
same. The same command given again starts afresh and keeps the earlier maps in `pooled-1`.

A storm-following nest (`--storm-nests`, `--nest-at`) is each member's own. Its ensemble maps are drawn only at the hours
when every member has it at the same place; the outer grid's maps are not affected.

These probabilities describe this roster's members; they are not an observation-calibrated probability forecast. Four-member validation maps therefore have probabilities in quarter-member increments.

### Percentile maps (experimental, opt-in)

`--products all,percentile` (or the `percentile` map kind given to the collector) adds the 10th, 25th, 50th, 75th and
90th percentiles across members of the 1, 3 and 6 h rain windows, the rain total, 10 m wind speed and gust: the low and
high cases beside the mean. Each level is a map `ens_pct10_<field>`, `ens_pct25_<field>`, ... titled "Ensemble 10th
percentile 1 h precipitation (in)"; the 50th is "Ensemble median ...". They take the field's own colours, exactly as
the mean does, and the header keeps the member count and valid time. The aggregate NetCDF carries them as
`<field>_percentile` (level, south_north, west_east) with the levels in `<field>_percentiles` (percent). Off by
default: without the keyword every ensemble map and NetCDF is as before. The single run draws nothing for the keyword.
A host turns the same switch on with `WOOF_ENSEMBLE_PERCENTILES=on` (`on`, `1` or `true`, any case, or a comma list of
the table levels; anything else is off), without touching the product list, as `WOOF_ENSEMBLE_MAPS=none` stands for
`--products none`; no ensemble map asked (`none`) draws no percentile either. `WOOF_ENSEMBLE_PERCENTILES=on` draws
all five levels; a comma list of them (for example `10,50,90`) draws those only. The pooled collector takes
`--percentile` and the same variable.

Definition, one arithmetic in the in-run Rust reducer and the CUDA kernel: at each cell and hour the p-th percentile
of the n members is numpy's default (`numpy.percentile`, method "linear", Hyndman and Fan type 7): with the members
sorted, x(0) <= ... <= x(n-1), h = (n - 1) p / 100, k = floor(h), and the percentile is x(k) + (h - k)(x(k+1) - x(k)).
With unequal member weights w it is Akinshin's weighted type 7 (arXiv 2304.07265): the members lie end to end in the order
of their values, each as long as its weight, W long in all, and the percentile is the mean of what lies in the window of
length L = sum(w^2) / W that begins at (W - L) p / 100. With equal weights L is one member, type 7 again. The order in
which the members are numbered changes nothing, and a member of small weight moves the result by a small amount only. One
member gives every level as that member. A cell where any member is not finite has no percentile (NaN), as the mean,
minimum and maximum are; `finite_count` says how many members were finite there. A percentile of 8 or 16 members is
read as a statement about those members, not a calibrated quantile of the weather.

An hour with fewer than 5 members makes no percentiles (with fewer, a 10th percentile is an interpolation between two
or three members); its mean, minimum and maximum stay. A percentile reduction or drawing that fails, and a members'
gust that fails, take nothing else with them: every other product of the hour is written as without the switch, and
the hour lists the percentiles (or the gust, for the rest of the run) unavailable with the reason. The percentile
variables come after every other variable of the aggregate NetCDF, so its other variables keep their order.

The maps need an `rw_ensbatch` built from this release (its `--ensemble-products-abi` line lists `percentile`); with
an older one the percentiles are left out and each hour lists them unavailable with the reason.

For saved analysis checkpoints and completion-driven placement across all cards, use the [checkpoint research ensemble door](MASS-ENSEMBLE.md).

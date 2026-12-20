# 5. Initialization: the arbitrary-source engine

The 2.5.0 initialization system is table-driven end to end. A source is a registry
row (cadence, horizon, coverage, transport, mapping authority), not a code path; the
domain wizard, the fetch door, and the preparation stage all read the row. The
design law behind it: adding a future model must be metadata and table work, and a
per-model adapter file fails the test (section 1.6).

## 5.1 The source registry: ids, coverage, horizons

The registry (`woof/source_adapters.py`) holds 102 rows. 75 are runnable; 73 of them launch through `woof go` (72 on the prepared route, `era5` on the
experiment chain; section 5.8), and 83 ids have a `woof fetch --source` door. The other
29 rows are registered and refused at the door with their own reason. Every
count here is a live read of the registry through the functions the doors use
(`woof.source_drivability.intent_drivability`, `woof.fetch_routes.all_fetchable_sources`),
held to the text by [tests/test_manual_registry_counts.py].

| id | aliases | boundary cadence | horizon | launch chain | fetch door | name |
|---|---|---|---|---|---|---|
| `hrrr` |  | 1 h | f048 | `prepared:hrrr` | yes | HRRR (native hybrid levels) |
| `hrrr-prs` | `hrrr-pressure`, `hrrr-wrfprs` | 1 h | f048 | `prepared:staged` | yes | HRRR (pressure levels) |
| `gem-gdps` | `gem`, `gdps`, `gem-global` | 3 h | f240 | `prepared:staged` | yes | GEM GDPS (Canadian global) |
| `gem-hrdps` | `hrdps`, `gem-hrdps-continental`, `hrdps-continental` | 1 h | f048 | `prepared:staged` | yes | GEM HRDPS (Canadian high-resolution, 2.5 km) |
| `gem-rdps` | `rdps`, `gem-regional` | 1 h | f084 | `prepared:staged` | yes | GEM RDPS (Canadian regional, 10 km) |
| `icon-global` | `icon`, `icon-13km`, `dwd-icon`, `dwd-icon-global` | 3 h | f180 | `prepared:staged` | yes | ICON global 13 km (DWD) |
| `icon-eu` | `dwd-icon-eu`, `icon-eu-regular` | 1 h | f120 | `prepared:staged` | yes | ICON-EU (DWD regional) |
| `icon-d2` | `icon-2km`, `dwd-icon-d2` | 1 h | f048 | `prepared:staged` | yes | ICON-D2 2.2 km (DWD, Germany) |
| `hrrr-ak` | `hrrrak`, `hrrr-alaska` | 1 h | f048 | `prepared:staged` | yes | HRRR Alaska (3 km polar stereographic) |
| `gfs` | `gfs-0p25`, `gfs-0.25` | 3 h | f384 | `prepared:go` | yes | GFS (global, 0.25 degree) |
| `gfs-pressure` |  | 3 h | f120 | `prepared:staged` | yes | GFS canonical pressure initialization |
| `hafs-a` | `hfsa` | 3 h | f126 | `prepared:staged` | yes | HAFS-A pressure-level parent or storm nest |
| `hafs-b` | `hfsb` | 3 h | f126 | `prepared:staged` | yes | HAFS-B pressure-level parent or storm nest |
| `gdas` | `gdas-0p25`, `gdas-0.25` | 1 h | f009 | `prepared:staged` | yes | GDAS analysis (0.25 degree) |
| `gefs-v11-flat` |  | 6 h | f384 | `prepared:staged` | yes | GEFS v11 flat archive member |
| `gefs-reforecast` |  | 3 h | f384 | `prepared:staged` | yes | GEFSv12 retrospective daily member |
| `gefs-reforecast-weekly` |  | 3 h | f840 | `prepared:staged` | yes | GEFSv12 retrospective weekly member |
| `gefs-v11` | `gefs-legacy` | 6 h | f384 | `prepared:staged` | yes | GEFS v11 legacy archive member |
| `gefs` | `gefs-ensemble` | 3 h | f384 | `prepared:staged` | yes | GEFS (global ensemble member) |
| `aigfs` | `ai-gfs` | 6 h | f384 | `prepared:staged` | yes | AIGFS (NOAA AI global forecast) |
| `aigefs` | `ai-gefs` | 6 h | f384 | `prepared:staged` | yes | AIGEFS (NOAA AI global ensemble member) |
| `ecmwf-open-data` | `ecmwf`, `ifs` | 3 h | f360 | `prepared:staged` | yes | ECMWF IFS (open data, 0.25 degree) |
| `ecmwf-open-data-0p1` | `ifs-0p1`, `ifs-hres`, `ecmwf-hres`, `ecmwf-0p1` | 3 h | f360 | `prepared:staged` | yes | ECMWF IFS HRES (open data, 0.1 degree) |
| `ecmwf-ens` | `ifs-ens`, `ecmwf-ensemble` | 3 h | f360 | `prepared:staged` | yes | ECMWF ENS (open data, member) |
| `aifs` | `aifs-v2`, `aifs-single` | 6 h | f360 | `prepared:staged` | yes | ECMWF AIFS single (open data) |
| `earth2` | `earth2studio` | 6 h | f8784 | `prepared:staged` | yes | NVIDIA Earth-2 model output (Earth2Studio NetCDF) |
| `rap-native` | `rap-awp130bgrb` | 1 h | f051 | `prepared:staged` | yes | RAP hybrid levels (13 km CONUS) |
| `hrrr-native` | `hrrr-mapped-native` | 1 h | f048 | `prepared:staged` | yes | HRRR native hybrid analysis (mapped) |
| `nam218` | `nam-218`, `nam218-analysis`, `namanl` | 6 h | analysis only | `prepared:staged` | yes | NAM 12 km analyses (AWIPS grid 218, CONUS) |
| `rap` | `rap-awip32` | 1 h | f051 | `prepared:staged` | yes | RAP (32 km North America) |
| `rap13` | `rap-wrfprs` | 1 h | f051 | `prepared:staged` | yes | RAP (13 km North America, rotated lat-lon) |
| `rap-native-na` | `rap-wrfnat` | 1 h | f051 | `prepared:staged` | yes | RAP hybrid levels (13 km North America, rotated lat-lon) |
| `nam` | `nam-12km`, `nam12`, `nam-awphys` | 3 h | f084 | `prepared:staged` | yes | NAM 12 km forecasts (AWIPS grid 218, CONUS) |
| `rrfs` | `rrfs-ops` | 1 h | f084 | `prepared:staged` | yes | RRFS (operational 3 km CONUS) |
| `rrfs-ens` | `rrfsens` | 1 h | f060 | `prepared:staged` | yes | RRFS ensemble (public member subset) |
| `rrfs-ens-ak` | `rrfsens-ak`, `refs-ak` | 1 h | f060 | `prepared:staged` | yes | RRFS ensemble, Alaska (public member subset) |
| `rrfs-ens-hi` | `rrfsens-hi`, `refs-hi` | 1 h | f060 | `prepared:staged` | yes | RRFS ensemble, Hawaii (public member subset) |
| `rrfs-ens-pr` | `rrfsens-pr`, `refs-pr` | 1 h | f060 | `prepared:staged` | yes | RRFS ensemble, Puerto Rico (public member subset) |
| `rrfs-public` | `rrfs-retro`, `rrfs-retrospective` | 1 h | f084 | `prepared:staged` | yes | RRFS v1 public retrospectives (3 km CONUS) |
| `era5` |  | 6 h | analysis only | `experiment (`[case_data]`)` | yes | ERA5 reanalysis (ECMWF) |
| `era5-l137` | `era5-model-level`, `era5-ml` | 1 h | analysis only | `prepared:staged` (local bytes only) | no | ERA5 reanalysis (native 137 model levels) |
| `20crv3` | `20cr`, `twentycrv3`, `20crv3-member` | 3 h | analysis only | `prepared:staged` (local bytes only) | no | 20CRv3 reanalysis (member, GRIB2) |
| `20crv3-cf` | `20crv3-netcdf`, `20cr-netcdf`, `20cr-cf` | 3 h | analysis only | `prepared:staged` | yes | 20CRv3 reanalysis (ensemble mean, NetCDF) |
| `earth2-fcn3` | `earth2-fourcastnet3` | 6 h | f8784 | `prepared:staged` | yes | FCN3 |
| `earth2-sfno` | `earth2-fourcastnet-sfno`, `earth2-fcn2` | 6 h | f8784 | `prepared:staged` | yes | SFNO |
| `earth2-pangu` | `earth2-pangu6` | 6 h | f8784 | `prepared:staged` | yes | Pangu6 |
| `earth2-aurora` |  | 6 h | f8784 | `prepared:staged` | yes | Aurora |
| `earth2-fengwu` |  | 6 h | f8784 | `prepared:staged` | yes | FengWu |
| `earth2-aifs` |  | 6 h | f8784 | `prepared:staged` | yes | AIFS |
| `earth2-fuxi` |  | 6 h | f8784 | `prepared:staged` | yes | FuXi |
| `earth2-stormcast` |  | 1 h | f8784 | `prepared:staged` | yes | StormCast |
| `earth2-atlas` | `earth2-atlascrps` | 6 h | f8784 | `prepared:staged` | yes | Atlas CRPS, selected member |
| `earth2-atlas-si` | `earth2-atlas-stochastic-interpolant` | 6 h | f8784 | `prepared:staged` | yes | Atlas stochastic interpolant |
| `earth2-aifs2` |  | 6 h | f8784 | `prepared:staged` | yes | AIFS2 |
| `earth2-aifs-ens` |  | 6 h | f8784 | `prepared:staged` | yes | AIFSENS |
| `earth2-aifs2-ens` |  | 6 h | f8784 | `prepared:staged` | yes | AIFS2ENS |
| `earth2-aurora15` |  | 1 h | f8784 | `prepared:staged` | yes | Aurora1p5 |
| `earth2-aurora15-6h` |  | 6 h | f8784 | `prepared:staged` | yes | Aurora1p5_6h |
| `earth2-aurora15-ensemble` |  | 1 h | f8784 | `prepared:staged` | yes | Aurora1p5Ensemble |
| `earth2-aurora15-ensemble-6h` |  | 6 h | f8784 | `prepared:staged` | yes | Aurora1p5Ensemble_6h |
| `earth2-gencast-mini` |  | 12 h | f8784 | `prepared:staged` | yes | GenCastMini |
| `earth2-weathernext2` |  | 6 h | f8784 | `prepared:staged` | yes | WeatherNext 2 (transformers) |
| `earth2-weathernext2-mini` |  | 6 h | f8784 | `prepared:staged` | yes | WeatherNext 2 Mini (transformers) |
| `earth2-weathernext2-model2` |  | 6 h | f8784 | `prepared:staged` | yes | WeatherNext 2 training run 2 (transformers) |
| `earth2-weathernext2-model3` |  | 6 h | f8784 | `prepared:staged` | yes | WeatherNext 2 training run 3 (transformers) |
| `earth2-weathernext2-model4` |  | 6 h | f8784 | `prepared:staged` | yes | WeatherNext 2 training run 4 (transformers) |
| `earth2-weathernext-cyclones` |  | 6 h | f8784 | `prepared:staged` | yes | WeatherNext2Cyclones |
| `earth2-weathernext-cyclones-mini` |  | 6 h | f8784 | `prepared:staged` | yes | WeatherNext2CyclonesMini |
| `earth2-ucast` |  | 12 h | f8784 | `prepared:staged` | yes | UCast |
| `earth2-graphcast-operational` | `earth2-graphcast` | 6 h | f8784 | `prepared:staged` | yes | GraphCastOperational |
| `earth2-graphcast-small` |  | 6 h | f8784 | `prepared:staged` | yes | GraphCastSmall |
| `earth2-stormcast-conus` |  | 1 h | f8784 | `prepared:staged` | yes | StormCastCONUS |
| `earth2-atlas-crps` |  | 6 h | f8784 | `prepared:staged` | yes | Atlas CRPS |

**Certification is not uniform, and the registry says so per row**: `hrrr`, `gfs`, `era5` are
`certified_stock_wrf`; every other runnable row is
`runnable_mapping_not_stock_wrf_certified` [woof/source_adapters.py, read live]. The
29 rows without a launch route (`aorc`, `era5-land`, `ngen-csv`, `nwm-retrospective-forcing`, `gefs-reforecast-land`, `ncep-r1-seaice`, `hgefs`, `narr`, `hiresw`, `href`, `sref`, `rtma`, `urma`, `nbm`, `rrfs-a`, `refs`, `rrfs-firewx`, `wrf`, `hex-global`, `mapped`, `earth2-fcn`, `earth2-corrdiff`, `earth2-dlwp`, `earth2-dlesym`, `earth2-ace2`, `earth2-interpmodafno`, `earth2-fuxi-s2s`, `earth2-derived-ws10m`, `earth2-windgust`) are refused by `woof domain`, `woof go` and `woof fetch` with the
registry status or reason named, not "invalid choice" [docs/public/SOURCES.md].
Every spelling a user can read is a spelling they can type, held in both
directions [tests/test_documented_source_spellings.py].

## 5.2 Fetch: which sources download, which refuse by name

`woof fetch --source` accepts 83 ids (`woof.fetch_routes.all_fetchable_sources`, read live; the table in 5.1 marks which). `era5` downloads keyless from the ARCO
store with `--era5-provider arco`. With the CDS provider, it emits the exact
two-part `cdsapi` request (pressure-level z/t/u/v/r at all 37 levels plus 16
single-level fields), or retrieves it with `--retrieve` and configured
credentials. Validate the CDS retrieval with `--validate`
[docs/public/SOURCES.md; docs/public/DATA.md]. 38 sources ride a packaged route
table (`woof/authorities/rw-wps-fetch-routes.v1.json`, one engine;
`woof.fetch_routes.table_route_sources`, read live); `gfs`, `gdas`,
`hrrr`, and `era5` keep hand-written transports predating the table.

Sources with no fetch door refuse by naming the concrete breakage: `20crv3`'s
every-member GRIB2 archive is not on an anonymously readable endpoint (only the
ensemble-mean NetCDF is, and a member state is not a mean); `20crv3-cf`'s per-year
per-variable NetCDF has no cycle and no lead for `--cycle`/`--hours` to describe;
`mapped` names no publisher. Each refusal points at the `--source-root` staging
door, and the wizard's next-steps block prints the acquisition note with the
window, hours, and spacing the config needs [docs/public/SOURCES.md; verified live
against the CLI 2026-08-18]. Behavior is pinned by tests: every runnable source
either resolves a route or refuses by name [tests/test_fetch_routes.py], one small
real object per route [tests/test_fetch_routes_live.py].

**Parallel fetch is the default** (`--fetch-workers`, default 6 in flight).
Politeness is engine policy: NOMADS capped at 2 in-flight over a node-wide 2.5 s
spacing governor, `Retry-After` honored. Concurrency changes no integrity
property: every file passes the same envelope walk, record bar, and SHA-256 as the
serial loop; one failed file refuses by name; an interrupted fetch records a
contiguous verified prefix; the manifest carries a `concurrency` receipt block
[docs/public/DATA.md; tests/test_fetch_pool.py]. Measured cold, identical byte
sets both ways: ICON-EU's 252 objects (233.7 MB) complete in 71.22 s under the
pool, and the GFS NOMADS subset (4 files, 1.14 MB) in 10.60 s, a wall the
politeness cap sets by design, not bandwidth. The serial arms live in the receipt
[docs/public/receipts/fetch-pool-cold-measured.json, measured 2026-08-17].

The receipt's own note: the sum of per-file service seconds rose under the pool
while wall fell, so the gain is overlap, not a warmed server cache. Those two
cases are the only measured serial-versus-pooled A/B pairs. Two further published
many-file walls, 35.8 s on ICON-EU's 127-object analysis state and 45.4 s on
GDPS's 177 objects, have no measured serial partner: their comparator is a
modelled serial arm, and the receipt schema's own field name for it is
`modeled_serial_seconds` [docs/public/DATA.md:409-411].

A table route's output directory is a front door, not a pile: `inputs.txt` (the
ordered input list), `prep-command.txt` (the bound half of the prep command,
runnable as written), `SHA256SUMS`, `fetch-manifest.json` [docs/public/DATA.md].
The other hand-written transports stop short of the full set: HRRR writes
`SHA256SUMS` and `fetch-manifest.json` and prints a bound prep fragment, without
`inputs.txt` or `prep-command.txt` [woof/fetch.py].
The GFS route, one of the four hand-written transports, joined the table routes
at that door in 2.5.0: `woof prep --source gfs` authors and digest-binds its
input manifest from the fetched directory, so the printed prep command runs as
printed, and the `--source-manifest` pair pins an existing manifest with half a
pair refusing [commit bdb8590c6]. Pasting a printed prep command a second time
re-authors nothing: identical bytes answer MATCHED with the same digest, and
differing bytes refuse naming both digests and the remedy [commit 95c838369].
Cross-source donors are fetched for you: AIGFS and AIGEFS publish no soil, land
mask, orography, skin temperature, surface pressure, or 2 m humidity, so the
packaged profiles bind those canonicals to the same-cycle GDAS analysis and the
fetch pulls the donor into `<out>/donor-gdas/` [docs/public/DATA.md].

Host choice can be a correctness question, carried as table data: AIGFS is
NOMADS-only on purpose, because the public S3 bucket publishes objects under
byte-identical key names that are a different product (experimental stream,
`subCentre` 2 against operational 0, 65 pressure messages against 78, 500 hPa
geopotential height differing by 8.7 gpm). Every packaged selector pins
`subcenter=0`, so the S3 copies refuse at decode, and `--transport aws` on that
source refuses and says this [docs/public/SOURCES.md].

## 5.3 The domain wizard plans from the registry row

`woof domain --source` takes any registered id or alias; nothing in
`woof/domain_wizard.py` names a model. A new registry row reaches the door with no
wizard code, proven rather than asserted: the test installs a synthetic registry
row and drives the real CLI, checking the emitted `namelist.wps` carries the
cadence the row declared and that a regional variant refuses outside the declared
window, with no code added anywhere [tests/test_wizard_sources.py].

The VRAM budget the fit runs against is declared or measured, never assumed:
`--card` and `--vram-gib` declare it, and with neither the wizard measures the
local card in a short-lived subprocess (no CuPy import; `GPUWM_NO_LOCAL_GPU=1`
has one definition and suppresses the probe before any card is touched) and
refuses naming both flags when there is nothing to measure. The silent 24 GiB
assumption is gone, an assumption not being a budget, and the wizard says when
the source rather than the card stopped the domain search, so a saturated fit
cannot look comfortable [woof/domain_wizard.py; CHANGELOG.md, engine 2.5.0;
receipt:RELEASE-CANDIDATE-2P5-2026-08-18.md]. The envelope every sizing gate
prices is the one measured formula of section 8.5.

Coverage is refused at plan time, in the same coordinates the preparation stage
would use on real bytes. A 3 km ladder centered on Kansas under `--source icon-eu`
exits 2 with nothing written, naming the point, the source index it maps to, the
covered window, and the three ways out (verified live 2026-08-18; the 2026-08-17
model battery paid a full ICON-EU acquisition and 73 s of preprocessing to learn
the same fact as a traceback [receipt:MODEL-BATTERY-6H-2026-08-17.md]). Where the
domain fits but the margined fetch box overruns, the box is clamped into coverage
with an advisory. The two doors deliver refusals differently and both are
pinned: the wizard's plan-time refusal exits 2 with nothing written, and the
preparation front door owns the staged-bytes classes (out-of-coverage grids,
too-short staged series): sentence plus remedy on stderr, exit 78, no traceback
[tests/test_source_coverage_refusal.py].

Other wizard refusals worth knowing: `--hours` past the row's horizon refuses with
the horizon named (GDAS stops at f009); a fitted domain reaching a pole refuses
naming the fitted size, but only where a smaller domain cannot help -- a drawn
`--polygon` that reaches the pole, and a `--point` so close to one that even the
minimum layout contains it.  A point carries no extent, so the fit chooses one
and bounds its own choice: at most `--point-extent-km` per axis (default
6,000 km), clear of the projection pole, and less than one trip around the
globe in longitude, all of which SHRINK the domain rather than refuse it
[docs/public/CLI-OPTIONS.md]. The last one matters on Mercator, which has no
pole to stop a tropical root from wrapping onto its own ground, and on
Lambert, whose root crosses it before it reaches the pole. An extent
below the smallest root the ladder hosts gets that smallest root, and the plan
summary says so rather than reporting a cap. None of this is a warning -- an
ordinary mid-latitude point on an ordinary card is sized by these bounds, so a
`warning:` would flag the normal case; the plan summary states which one bound
in one line beside the sizing line (`domain: point request: extent capped at
...`) and stderr stays clean. That domain is still continental, so its fetch
box is large and says so once: the advisory names `--point-extent-km` and
`--polygon`, the flags that ask a point for less or different ground, because
on these bounds a bigger or smaller card buys no different grid. The box widens with latitude as a conformal domain's corners
fan out (measured under the default 12 km ladder: 108 degrees of longitude at
30 N, 147 at 48.5, 179 at 58), and once it passes 180 the fetch takes the
source's full band with the forecast grid and latitude bounds unchanged -- a
separate warning, also at plan review. The
profiles whose actual radiation pairing has shortwave ON and longwave OFF
are refused for a window including local night unless explicitly acknowledged;
profile/route pairings that cannot be prepared refuse naming the missing
component, while a profile cadence landing on a fractional root step is snapped
to the nearest whole-step value and announced rather than refused (a
hand-written pair keeps the loader's refusal) [commit e8d818f43]; `--area` is only for the
four hand-written transports, since a table route takes whole published objects and
the crop happens at prep, where the namelist geometry is the crop
[docs/public/CLI-OPTIONS.md; docs/public/SOURCES.md].

## 5.4 The mapped route: run any dataset from a mapping you author

`woof prep --source mapped` takes an explicit declarative contract instead of a
built-in adapter: `--mapping` (strict `rw-wps.mapping.v1`, the
field/coordinate/target contract), `--composition` (the product-join contract),
`--descriptor` with `--author-mapping` and `--vtable` to compile a mapping from a
science contract, `--input`/`--input-list` in deterministic order, a SHA-256
manifest binding the files, provenance and supplement role bindings, and
`--mapped-engine {rust,python}` (default rust; python is a documented workaround)
[docs/public/CLI-OPTIONS.md]. `woof adapt` is the authoring front door
(`--skeleton` scaffold; `--descriptor` + `--vtable` + `--input` emits a runnable
adapter with provenance); `--vtable` is never defaulted, because quietly reaching
for a GFS Vtable would mis-map every other product [docs/public/CLI-OPTIONS.md].

The limit `woof adapt` stops at, quoted from its validation contract: "A
successful adaptation establishes that the emitted files implement your descriptor
exactly, and your GRIB files satisfy it. It does not establish that your descriptor
is a correct physical interpretation of those files." The contract carries a
per-item verdict table and names the highest-risk hand-check items: hPa vs Pa,
g/kg vs kg/kg, geopotential vs geopotential height, RH as fraction vs percent
[docs/adapt-validation-contract.md].

**The headline limit, as prominent as the headline: an authored mapping prepares
end to end but does not yet run through `woof sim`.** The forecast stage
certifies only the packaged mapping authorities, pinned by digest; a
caller-supplied mapping fails that pin, correctly, and the refusal was moved to
the door so the reader gets the limit rather than an internal hash mismatch
[docs/public/PIPELINE-STAGES.md; woof/prepared_single_domain_forecast.py:200-235;
tests/test_stage_seams.py::test_a_users_own_mapping_is_refused_at_the_door_naming_the_limit].
Closing this needs a second, narrower certificate for caller-supplied authorities;
until then, the arbitrary-source claim is "prepare arbitrary sources; run the
packaged ones."

## 5.5 Cross-model composition: borrowing fields between sources

All tables, no per-model code [docs/native-mapped-source-status.md]. The primary
mapping declares each borrowed field `"provider": "composition_bound"`, making the
gap a declaration (a mapping carrying one refuses to materialize alone, by name).
The composition's `field_sources` binds each gap to one contributing source: the
contributor's own sealed mapping pinned by SHA-256 inside the composition, the
field list, `grid_alignment` (only `exact_coordinate_subset` lands), and a time
alignment from a closed set (`valid_time_exact`, `cycle_invariant_broadcast`,
`source_cycle_analysis_broadcast`, the last being the hybrid clock: exactly one
donor analysis record whose valid time must be the primary's source cycle, carried
to every lead, every carried time named in the receipt). Refusals each name their
breakage: cross-grid contributions name the missing regrid capability;
member-bearing donors name member alignment; vertical borrows on a different
ladder name vertical interpolation; double provision names its two providers;
wrong-cycle donors, hash mismatches, and unbound gaps all refuse. Provenance
receipts gain a `contributing_sources` block, and single-source receipts are
byte-identical to before.

Measured on real staged bytes 2026-08-17: an AI-atmosphere primary (0.25 degree,
13 levels, no soil, no land mask, no orography in the product) composed with the
same cycle's physical 0.25 degree analysis materialized the complete 16-field
WRF-real canonical set with 4-layer soil in 9.4 s; the 1.0 degree file of the same
cycle refused naming the regrid capability, and the 06Z analysis under the 00Z
primary refused naming the source-cycle rule
[tests/test_cross_source_real_bytes.py; tests/test_cross_source_composition.py].

Shipped consumers of the grammar (the "AI models run with GDAS soil out of the
box" claim, concretely):

- `aigfs`: the hybrid profile ships each donor mapping as a pinned authority,
  forwarded automatically and re-verified by the prepared runner's certificate.
  Measured end to end on real 2026-08-17 00Z bytes: prep composed and initialized
  the 30 km demo domain in 11.9 s (decode+compose 7.5 s); `woof sim` ran the
  six-hour window to PASS in 14.8 s wall on an RTX 5090, with
  `prepared_content_sha256` identical across two independent preparations
  [gallery:aigfs-hybrid-sim-20260817/].
- `aigefs`: a 12-parameter member atmosphere with six `composition_bound`
  land-surface gaps bound to the packaged analysis-donor mapping. Measured on the
  real 2026-08-17 00Z cycle: control plus two perturbed members each prepared and
  ran six GPU forecast hours to PASS (34.5-45.2 s wall at 30 km, 50x50x49), with
  `rw_ensbatch` panels drawn from the three PASS runs
  [tests/test_aigefs_member_hybrid_real_bytes.py].

One donor-side fact the grammar forced into the open: a borrowed field must be
directly selected in the donor, and the checked-in GFS table derives 2 m specific
humidity from RH, so the profile's donor mapping is that table with one table-data
change (a different GRIB selector at 2 m), not an engine change
[docs/native-mapped-source-status.md].

## 5.6 Ensemble members as source data

An ensemble enters as one SHA-256-pinned `rw-wps.members.v1` document plus a
registry row: layout, declared member count, member classes (control/perturbed,
each with ordinals, id and token templates, and a verification block declaring the
GRIB ensemble identity octets), and a statistics section for means and spreads
that share the namespace but are never members [tests/test_member_grammar.py].
Members are fetched by filename but verified at decode on the GRIB ensemble
identity octets, failing closed on a mismatch; a mean or spread claimed as a
member refuses by name [tests/test_member_prep.py;
tests/test_member_identity_real_bytes.py]. `woof fetch --member ID` selects the
member on the ensemble routes (`gefs`, `aigefs`); `woof-member-prep` stages and
verifies (`--list-member-sets`, `--describe`, `--member-set/--member/--cycle`,
`--verify-only`) [woof/member_prep.py:530-575; note this front door is not yet in
the generated public CLI reference, a known documentation gap].

Measured: the GEFS control member prepared and ran 6 h to PASS in the model
battery (247 s wall for the 7-frame run) [receipt:MODEL-BATTERY-6H-2026-08-17.md];
three real GEFS members (control plus two perturbed) prepared through the generic
mapped route ran 3 h each on an RTX 5090 with `rw_ensbatch` panels; the 3-member
spread cross-checked against NCEP's own published spread file for the cycle (NCEP
global mean 0.34 K / max 3.3 K; this domain 0.37 K / 2.8 K). This is a
sanity check that three members differ by amounts of the same order as
NCEP's spread, not an ensemble-calibration or spread-skill test. Those
would require more members, cases and observations
[gallery:gefs-member-ensemble-20260817/]. Chapter 6 covers ensemble products.

## 5.7 The model battery: one domain, eleven initializations

Receipt: [receipt:MODEL-BATTERY-6H-2026-08-17.md];
renders [gallery:model-battery-6h/, 120 PNGs, sha256-verified 0 mismatched 0
missing]. Conditions: one shared 300x300 domain at 3 km, 49 levels, over the
central United States, one physics slice, 6 h forecast, serial on an RTX 5070 Ti;
only the initialization source differs. Each run was checked on its
output: frames, field sanity checks and `rw_wrfbatch` renders. PASS means
completion and those output checks, not accuracy against observations
or agreement with another model. The same meaning applies to "ran to PASS"
in sections 5.5 and 5.6; no forecast in this battery was scored against
observations. The
report does not name the physics slice beyond "one physics slice", so this manual
does not either.

| model | verdict | wall (7 frames) | detail |
|---|---|---|---|
| 20CRv3 (one reanalysis member) | PASS | 233 s | a 1932 analysis; the only pre-satellite-era run |
| AIFS | PASS | 246 s | T2 287-313 K; max composite refl 55 dBZ at h3 |
| ECMWF IFS open data | PASS | 257 s | max abs w 13.4 m/s |
| RAP | PASS | 273 s | every record JPEG2000; maxdbz 59.8; updrafts to 32 m/s |
| GEM (GDPS) | PASS | 366 s | 60 dBZ cores |
| GEFS (c00) | PASS | 247 s | pgrb2a/b pair; updrafts 14.5 m/s |
| AIGFS (+GDAS donor) | PASS | 249 s | CFL 0.39; updrafts 17.2 m/s |
| GDAS | PASS | 322 s | quietest arm: max abs w 3.3 m/s, maxdbz 25.7 |
| AIGEFS (mem000 + donor) | PASS | 282 s | CFL 0.56; updrafts 18.3 m/s |
| RRFS | PASS | 459 s (slowest, all in prep; 6.3 GiB input) | most convective arm: abs w 26.1 m/s, ~75 mm rain by h6 |
| ICON-EU | named refusal | 73 s, rc 1 | European-only grid cannot reach a central-US domain |

The refusal is a result, not a failure: the message names the offending corner,
the source index it mapped to, and the window the source covers, enough to tell
"source does not reach the target" from "crop too small"; deterministic on re-run;
not a decode failure (all 1,752 ICON-EU objects decoded before the geographic
check). A representative ICON-EU forecast needs a European domain, a run nobody
has made yet.

The host-memory scale bound this section used to carry is RETIRED. It read: a
3 km CONUS RRFS preparation carrying 7 valid times peaks near 107 GiB of host
RSS, passes on the 123 GiB nodes and would exhaust smaller boxes, with the
registered fix direction being streaming per-valid-time composition
[receipt:RELEASE-CANDIDATE-2P5-2026-08-18.md]. That fix has landed: the mapped
engine now inventories the messages first and then reads, decodes, assembles,
composes, materializes, writes and DROPS one valid time before asking for the
next, so the peak follows one valid time rather than the number of them. The
same RRFS preparation re-measured end to end peaks at 26.9 GiB at 7 valid
times, rising 0.04 GiB per forcing hour [work/plot_rss_curve.py]. Measured
again on ICON-EU public DWD bytes, decoded and composed through the same
engine, a 3 h window (4 valid times) peaks at 2.32 GiB and a 6 h window (7
valid times) at 2.32 GiB, against 7.21 and 12.68 GiB before the change: the
per-lead-hour slope falls from 1.82 GiB to 0.0003 GiB, and both windows write
byte-identical `frames.json` and `frames.f64`.

What still scales with the series, and is a smaller bound rather than none:
only GRIB2 is sliced per valid time -- every other declared format is decoded
whole and then carved, so a NetCDF or GRIB1 series still holds its whole decode
once; a composition's contributing donors and terrain supplements stay resident
for the whole compose, because the frames borrow from them one valid time at a
time; and `inspect` decodes the whole series by design.

One timestamp caveat: the battery's limitation list is dated: its "no
fetch door for six sources", "wizard accepts only gfs/hrrr/era5", and "`--source
gem` does not resolve" findings are all closed on the release line
[tests/test_wizard_sources.py; tests/test_fetch_routes.py], and its ICON-EU
traceback delivery defect is fixed (exit 78, no traceback)
[tests/test_source_coverage_refusal.py]; quote the battery for its runs and
verdicts, not its gap list. The front doors themselves have since been proven
directly: the battery re-fired bare-default at the assembly tip b63c9f9c3 on
2026-08-18 through the real fetch, prep, 6 h simulation, and render chain on
both GPU nodes, with no decoder-tool flags anywhere; test host 2 (RTX 5090) ran rap,
gem, gdas, aigefs, and rrfs to PASS, and test host 1 (RTX 5070 Ti) ran aifs,
ecmwf-ifs, gefs, and aigfs to PASS with icon-eu the designed named refusal, a
clean sentence naming the exact out-of-grid coordinates
[receipt:battery-refire-2p5-20260818/CAPTIONS.md, render sets sha256-verified
per node; FINAL.summary.json held on each node]. The 20CRv3 member arm is
separately proven on the engine route by the member dual-run; its numbers are
in section 6.6.

## 5.8 Reachability qualifier

The single-command chain (`woof go`, fetch through render) launches a source
through the chain its registry row declares, not through a list of model names
[woof/runplan.py `prepared_chain_for_source`; woof/source_drivability.py
`intent_drivability`]. Read from the registry, of its 102 source rows:

- **72 sources launch on the prepared route**: `gfs` on its own preparation
  chain (`prepared:go`), `hrrr` on its own (`prepared:hrrr`), and 70 on the mapped preparation chain (`prepared:staged`) from their packaged profiles.
  2 of the 72 (`20crv3`, `era5-l137`) take local bytes only: `data_dir` in the
  plan, `woof go --data-dir DIR`, or `[fetch].source_root`.
- **1 source (`era5`) launches on the experiment chain** (`[case_data]`
  inputs).
- **29 rows are refused at the door with the row's own reason** (no runnable
  implementation route yet, no declared boundary cadence, or a required
  composition or member selection), followed by `Next: woof sources`. The
  generic `mapped` adapter is one of them: an authored mapping prepares stage by
  stage but does not yet run (section 5.4).

`woof sources` prints the verdict per row. `ORCHESTRATED_SOURCES = ("gfs",)`
survives in `woof/go_cli.py` only as a compatibility export; dispatch does not
read it. The qualifier that remains on the arbitrary-inputs headline is
certification, not reachability: 3 rows carry `certified_stock_wrf` and every
other runnable row is `runnable_mapping_not_stock_wrf_certified` (section 5.1).
These counts are held to a live registry read by
[tests/test_manual_registry_counts.py].

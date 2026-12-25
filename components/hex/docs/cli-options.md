# Command options

Every option of every command, with what it does and its default. `woof hex COMMAND --help` says more on each;
`global`, `regional` and `forecast` print their everyday options there and every option with `--help-all`. The options
most runs need come first in each command, those for work on hex itself last.

`regional`, `global`, `run-plan`, `country`, `mesh-plan`, `moving run`, `cycle`, `ensemble` and `s2s` also take the
forecast's own options as written there (`--physics-suite hrrrv5`, `--dt 15`): see [`forecast`](#woof-hex-forecast).

A command also reads the word another command uses for the same thing: the folder it writes (`--work-dir`, `--out-dir`,
`--casedir`, `--out`, `--output`), the place (`--point LAT,LON`, `--at LAT,LON`, `--lat` with `--lon`, `--center-lat`
with `--center-lon`) and the grid spacing (`--fine-dx-m` in metres; `--fine-km`, `--dx-km` and `--resolution-km` in
kilometres). The word in the command's own table is the one its `--help` prints.

`regional --roster ROSTER.json` takes its starts, lengths and edges from a member list: see
[the members of one region from a roster](regional-roster.md).

| Command | What it does |
|---|---|
| [woof hex add-nest](#woof-hex-add-nest) | add a WOOF-ArWen nest to a running hex run, on the same card, from a frame it closed |
| [woof hex adjoint-test](#woof-hex-adjoint-test) | dot, finite-difference and Taylor checks of the tangent and the adjoint against the recorded thresholds (PASS/FAIL) |
| [woof hex ask](#woof-hex-ask) | Can be asked: what caused this (a low, rain); would another start have caught it (a low); a forecast (a low) |
| [woof hex bench](#woof-hex-bench) | seconds per forecast hour from a finished run's own files, by the paper's statistics |
| [woof hex chem-sources](#woof-hex-chem-sources) | decode table-declared chemistry inputs in Rust |
| [woof hex country](#woof-hex-country) | compose operational doors from a country row |
| [woof hex cull](#woof-hex-cull) | cut a limited-area grid, static and initial condition out of a global case |
| [woof hex cycle](#woof-hex-cycle) | follow weather across cycles: plan, cull, force, forecast, render |
| [woof hex doctor](#woof-hex-doctor) | report what this install can reach, and the command for each gap |
| [woof hex ensemble](#woof-hex-ensemble) | hourly global MPAS ensemble, 20 members at 60 km by default |
| [woof hex ensemble-prepare](#woof-hex-ensemble-prepare) | prepare source members and lagged cycles with a common valid time |
| [woof hex examples](#woof-hex-examples) | print where the runnable examples are, or copy them to a folder |
| [woof hex export](#woof-hex-export) | a forecast's history on a lat-lon (or Lambert) grid as NetCDF, without drawing |
| [woof hex fetch-assets](#woof-hex-fetch-assets) | stage verified on-demand assets from the release or an offline directory |
| [woof hex forecast](#woof-hex-forecast) | run the model on a registered mesh from an init (GPU) |
| [woof hex global](#woof-hex-global) | one command: global mesh, native static, init, forecast, products, export (and --score) |
| [woof hex global-cycle](#woof-hex-global-cycle) | run a global row every cycle into a parent store (latest, schedule, retention, status feed) |
| [woof hex globe](#woof-hex-globe) | a hex run to a globe in one command: keep its store if it has none, then draw its data tiles (cell for cell, with the mesh's cell file); --follow does both ... |
| [woof hex globe-check](#woof-hex-globe-check) | the publish gate of a globe tile folder: decode every plane as the page does and refuse blank fills and missing hours before upload; with the bucket's listing ... |
| [woof hex globe-store](#woof-hex-globe-store) | experimental: write a finished hex run's globe store (every field in a frame, every level and hour, rw-store's native-mesh layout, the store the globe page ... |
| [woof hex hillclimb](#woof-hex-hillclimb) | EXPERIMENTAL: a gfs_v17 60 km benchmark an AI agent climbs (options, recipes, runs, scores, gradients) |
| [woof hex init](#woof-hex-init) | build MPAS initial conditions with native-free vertical construction or explicit capsule compatibility |
| [woof hex init-source](#woof-hex-init-source) | build a hex init from any source row of the init-source table |
| [woof hex intermediate](#woof-hex-intermediate) | write regular lat-lon WPS intermediates from a projected regional source (HRRR) through the engine's own decoder and operator |
| [woof hex lbc](#woof-hex-lbc) | build lateral boundary files with rw_mpas_lbc from hourly WPS intermediates |
| [woof hex lbc-wait](#woof-hex-lbc-wait) | wait until every scheduled boundary file of a run's lbc folder is complete (ready receipts checked) |
| [woof hex levels](#woof-hex-levels) | write a hex run's native model levels for the globe: every 3-D field on every model level and hour, one cell-exact plane each, beside its tiles (off by default ... |
| [woof hex mesh-check](#woof-hex-mesh-check) | validate an MPAS mesh |
| [woof hex mesh-plan](#woof-hex-mesh-plan) | size a mesh before it is built, build it, and with --global-mesh run a forecast on it (`woof hex zoom` is that forecast in one short command) |
| [woof hex mesh-rotate](#woof-hex-mesh-rotate) | move a one-cap variable-resolution global mesh's fine cap to a new centre and build its static there |
| [woof hex moving](#woof-hex-moving) | a moving fine region that follows a storm (follow; or check, stage, prepare, run, fixed) |
| [woof hex moving-ensemble](#woof-hex-moving-ensemble) | moving-region members with physics diversity, track spread and intensity plumes |
| [woof hex noaa-mesh](#woof-hex-noaa-mesh) | NOAA's public 3 km CONUS mesh with a start and hourly boundaries from GFS |
| [woof hex oracle-gate](#woof-hex-oracle-gate) |  |
| [woof hex pair](#woof-hex-pair) | run one authored forecast twice -- with and without a point-source table -- and difference the two |
| [woof hex param-grad](#woof-hex-param-grad) | gradient of a forecast metric to the physics constants of the row's parameter table; prints the table |
| [woof hex physics](#woof-hex-physics) | list, resolve and import named physics suites (no GPU) |
| [woof hex physics-resources](#woof-hex-physics-resources) | fetch MPAS DATA resources, or explicitly build native referee tools from source |
| [woof hex products](#woof-hex-products) | forecast history -> the standard product set (maps, soundings, meteograms) through the Rust renderer, on any mesh |
| [woof hex recentre](#woof-hex-recentre) | experimental: recentre an ensemble's starts on a supplied analysis (GPU; rim taper on limited-area meshes) |
| [woof hex redraw](#woof-hex-redraw) | draw any product, hour and view of a kept run again from its store alone (no model files needed) |
| [woof hex regional](#woof-hex-regional) | one command: limited-area hex at a point from a regional source (mesh, intermediate, init, boundaries, forecast, products; the contract deck runs only with ... |
| [woof hex render](#woof-hex-render) | MPAS history -> product PNGs through the Rust path (rw_mpas_convert + rw_wrfbatch) |
| [woof hex resume](#woof-hex-resume) | go on with a forecast that stopped, or run a finished one longer |
| [woof hex run-plan](#woof-hex-run-plan) | print a global row's run plan as JSON (paths, commands, card estimate) and exit |
| [woof hex s2s](#woof-hex-s2s) | multi-week (7 days and longer) global ensembles with persistent checkpoint recovery |
| [woof hex score](#woof-hex-score) | score a retained hex forecast against observations through Rust |
| [woof hex sensitivity](#woof-hex-sensitivity) | adjoint of a scalar forecast metric to the initial state; writes the sensitivity fields and a map |
| [woof hex sounding](#woof-hex-sounding) | draw the full sounding window at any place, from a run's stored columns |
| [woof hex soundings](#woof-hex-soundings) | The full sounding window (skew-T, hodograph, parcels, indices) at any place and every stored hour of a finished or running forecast, from the columns the run ... |
| [woof hex sources](#woof-hex-sources) | list init sources and global rows (--json for machines) |
| [woof hex store](#woof-hex-store) | keep a run's store (every plane, every view of its mesh) from its history files, hour by hour |
| [woof hex surface-series](#woof-hex-surface-series) | produce timed SST and sea-ice forcing with the Rust case-8 remap |
| [woof hex surface-update](#woof-hex-surface-update) | build MPAS SST and sea-ice update records |
| [woof hex swath](#woof-hex-swath) | decide where the fine grid goes, from a coarse forecast (CPU) |
| [woof hex tangent](#woof-hex-tangent) | tangent-linear steps of a row from a perturbed initial state; writes the tangent state at the window end |
| [woof hex tc-verify](#woof-hex-tc-verify) | score TC forecasts against observed best tracks and generate storm pages |
| [woof hex tiles](#woof-hex-tiles) | draw a kept run's data tiles for the globe from its store alone, every product and hour, cell for cell on a hex mesh, each hour listed only once it is whole |
| [woof hex verify-dycore](#woof-hex-verify-dycore) | build or locate pinned native MPAS and check one dry step |
| [woof hex verify-mpas](#woof-hex-verify-mpas) | compare every native MPAS stream word and enforce the ratchet |
| [woof hex version](#woof-hex-version) | report the installed distribution and version |
| [woof hex zoom](#woof-hex-zoom) | one command: a forecast on a globe with one fine area (mesh, start, forecast, maps) |

## `woof hex`

woof hex: WOOF-HEX-A (hexagonal mesh; A for Atmosphere, as in MPAS-A), front doors for the GPU-native global variable-resolution model core (a port of MPAS-Atmosphere v8.4.2).

| Option | What it does | Default |
|---|---|---|
| `--backend` cuda\|amd | execution backend (default: CUDA; AMD is experimental) |  |
| `--version` | print the installed version and exit (the `version` door adds where it is installed) |  |

## `woof hex add-nest`

add a WOOF-ArWen nest to a running hex run, on the same card, from a frame it closed.

| Option | What it does | Default |
|---|---|---|
| `--cadence-hours` | the nest's boundary interval in hours (the same as --cadence-minutes x 60) |  |
| `--cadence-minutes` | the nest's boundary interval in minutes, a whole multiple of the parent's history spacing (default: that spacing, so a parent writing every 15 min forces its nest every 15 min) |  |
| `--card-ledger` | the card's reservation ledger (default: one per card in the temp folder) |  |
| `--card-queue` | a box card queue (a pool runner script): the nest's GPU stage takes a pool lease of its own size (default $WOOF_HEX_CARD_QUEUE) |  |
| `--device` | where the work runs |  |
| `--dx-km` | the nest's grid spacing, km | 3.0 |
| `--forecast-dir` | override: the parent forecast's folder (default: read from the live run) |  |
| `--geog` | WPS_GEOG root (default: woof's own ladder, $GPUWM_WPS_GEOG then ~/.local/share/woof/WPS_GEOG, as the regional door finds it) |  |
| `--hours` | default: to the parent's end |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init` | override: the parent's init file |  |
| `--lane-prefix` | pool lease name prefix with --card-queue | hexnest- |
| `--lat` | latitude, degrees north |  |
| `--lon` | longitude, degrees east |  |
| `--mesh` | override: the parent's grid file |  |
| `--name` | a name for it |  |
| `--nest-vram-mib` | pool lease size when the engine estimate is unavailable | 16000.0 |
| `--out` | folder for nests (default RUN/nests) |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--parent-hours` | override: the parent's forecast hours |  |
| `--physics-profile` | the nest's physics suite, a `woof domain --physics-profile` id (default: thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1 below 4 km, else the engine's default for hex-global) |  |
| `--queue-wait-seconds` | how long to wait for a free card, seconds | 14400.0 |
| `--render-products` | the nest's maps, `woof render --products`' spec (default: WOOF's met set; see NEST_PRODUCTS for why not `all`) |  |
| `--simulation-start` | override: YYYY-MM-DD_HH:MM:SS |  |
| `--size-km` | width of the nest, km | 400.0 |
| `--start` | now \| -Nh \| YYYY-MM-DD_HH:MM:SS | now |
| `--stop-after-cents` | stop the nest when its measured cost reaches this (the hold / the overrun factor) |  |
| `--usd-per-hour` | this box's own rate, for --stop-after-cents |  |
| `--wait-for-nest` | stay until the nest's forecast ends |  |
| `--wait-minutes` | how long to wait for the parent to close the start frame | 30.0 |
| `--watch` | add a nest for every [hex_nests] firing in RUN's forecast nest-triggers.jsonl |  |
| `--watch-timeout-minutes` | how long to wait for the parent run's next frame, minutes | 600.0 |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--card-reservation` | (for this command's own helpers) |  |
| `--firing-json` | (for this command's own helpers) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex adjoint-test`

dot, finite-difference and Taylor checks of the tangent and the adjoint against the recorded thresholds (PASS/FAIL).

| Common option | What it does | Default |
|---|---|---|
| `--out` | output directory (receipt.json and the door's files) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--ad-backend` plan\|livetape | the derivative back end: plan (default) replays the recorded forecast with its derivative images; livetape (experimental, off by default) checks the tangent-linear and adjoint of the tempo_edmf suite's SA-TKE-EDMF ... |  |
| `--ad-grad-prec` f64\|f32\|auto | EXPERIMENTAL, with --reverse compiled: the type the reverse accumulates its gradients in. f64 (the default, also when the word is absent and HEX_AD_GRAD_PREC is unset), f32, or auto: f32 when --reverse-precision f32 ... |  |
| `--ad-preset` damped\|6h | EXPERIMENTAL, off by default: the engine's named stabilisation preset for the window's twins. damped: held convective and boundary-layer mass flux and TEMPO precipitation, Noah-MP's frozen-soil phase change and the ... |  |
| `--amplitude` | peak in K (default 1) |  |
| `--assets` | asset root of the operator rows (default: the installed runner package's) |  |
| `--at` | bump centre LAT,LON in degrees (default 20.4,-26.2 on a globe; on a limited-area mesh that does not reach it, the cell nearest the mesh's centre) |  |
| `--boundary-layer` taped\|tape-free\|guarded\|floored\|training-live | the boundary-layer linear model for adjoint-test |  |
| `--box` | region S,N,W,E in degrees |  |
| `--branch-judge` | EXPERIMENTAL, off by default; adjoint-test and param-grad only: each comparison forward also records its discrete branch choices, and where the +h and -h forwards switch branches in some columns the check is also judged ... |  |
| `--card` | GPU index (default: the CUDA_VISIBLE_DEVICES a scheduler set, else 0) |  |
| `--cards` | GPU indices A,B,... for a row whose window runs on several cards (a mesh above the one-card size); the first card holds the dycore |  |
| `--case` | for a limited-area mesh: the regional door's work directory (woof hex regional .. |  |
| `--check-all` | sensitivity: check every field written along itself (one ladder of forward runs a field); param-grad: check every multiplier with a gradient alone |  |
| `--check-precision` f32\|f64 | precision of the comparison forwards used by the door's finite-difference check (default: f32, the forecast's binary32 state; f64: end-to-end binary64 comparison forward over the same coupled step so check rounding ... |  |
| `--chunk-cols` | columns the physics runs at a time (default: the most that fit the card's free memory, by the door's measured cost) |  |
| `--circle` | region LAT,LON,RADIUS_KM (default: a circle 1.25 bump radii around the bump) |  |
| `--cloud-derivative` gated\|number\|number-taped\|shipped | on a row whose gradient line names the option (the 3 km storm row): the cloud scheme's derivative with rain and droplet number following the forecast (number), its experimental double tangent with taped reverse ... |  |
| `--compiled-card-mib` MIB | with --compiled-model regional-moist: the card memory the model and its step tape may hold (default: 92% of the card's free memory when it starts); a step that needs more stops by name |  |
| `--compiled-dycore-kernels` stock\|hoisted | EXPERIMENTAL, off by default, with --reverse compiled: the reverses of the dynamical core's kernels. stock (the default): the gather reverses, unchanged. hoisted: level-hoisted binary32 reverses of ten of the step's ... |  |
| `--compiled-model` regional-moist | EXPERIMENTAL, off by default, with --reverse compiled in place of --dycore-only. regional-moist: a limited-area mesh (--grid, its regional --init) with the v841 dynamical core, the eight TEMPO scalars transported and ... |  |
| `--compiled-start` FILE | with --compiled-model regional-moist: the state at the window start, a history (or init) file of the same mesh (default: --init) |  |
| `--compiled-tempo` generated\|zero-tape | EXPERIMENTAL, with --compiled-model regional-moist: the reverse of the model's TEMPO v3.2.5 twin. generated (the default): the generated twin's reverse, as before. zero-tape: the same forward, bit for bit; a ... |  |
| `--compiled-tempo-smooth` Q | EXPERIMENTAL, with --compiled-model regional-moist: run a SMOOTHED TEMPO and take its derivative (not TEMPO's): qc, qr, qi, qs, qg enter TEMPO as q r^3/(1+r^3), r = q/Q, the rest passes it untouched (mass kept; Q ... |  |
| `--cumulus` cu_ntiedtke\|cu_grell_freitas | with --init: record the forecast with this cumulus scheme on (config_convection_scheme; default: the row's recorded deck where the row names one (record_physics: the 12 km row records none, as its example plan), else ... |  |
| `--directions` | comma list of the table's test directions, or all (default: the row's list): bump, descent, near-ground-moisture, smooth-draw |  |
| `--dot-bar` roundings\|strict | the whole-state dot's bar: roundings (default: within 4 single-precision roundings of the dot, and with 8 or more directions no one-signed drift) or strict (1e-07 relative, 0.84 of one rounding); WOOF_HEX_DOT_BAR sets ... |  |
| `--dot-directions` N | run the whole-state dot on N test directions (from --seed, default 1) in one window and judge them together: each within the bar, and with 8 or more no one-signed drift (the mean within 2 standard errors of zero) |  |
| `--dot-fields` | gfs_v17 window only, and its default: the whole-state transpose is judged on one squares pair for each end field alone (one adjoint run a field), so a fault in one field's path of one bar is read |  |
| `--dot-redraw` | experimental: measure whole-state rounding at direction sizes 1, 3 and 0.7 (two extra windows) as a diagnostic that can fail the check, never pass it; the verdict stays the fixed bar and also needs every named end ... |  |
| `--dt` | timestep in s (default: hex's rule, 6 s per km of nominalMinDc dividing the radiation step) |  |
| `--dycore-levels` N | with --reverse compiled: model levels of the dynamical core (default 45, 30 km top) |  |
| `--dycore-only` | with --reverse compiled: run the dry dynamical core step only (dynamics and scalar transport, no physics) started from --init on --grid |  |
| `--gfs-start` | the gfs_v17 start's surface and land file (\<physics-init>.gfs_v17.nc; default: beside --init, else made by the gfs_v17 start door into OUT/start) |  |
| `--gradient-mesh` | native: on the mesh itself; NAME (such as 6km): on the table's coarser companion mesh of the same region, carried back to this mesh (sensitivity only; the receipt and the files say so); auto (default): this mesh's own ... |  |
| `--gradient-plan` | the companion mesh's plan package (a recording of the same start) in place of the table's |  |
| `--grid` | mesh grid file (default: the row's) |  |
| `--hrrrv5-rules` shipped\|experimental | experimental: window rules for the forecast route's paired tendency add, the two-month ozone, MYNN's correct-mode conversions and the HAILCAST diagnostics, for the recording and the window, on the double-precision cloud ... |  |
| `--init` | record a plan package from this init first (needs the recorder); not supported in WOOF 1.2.12: use --row's example plans |  |
| `--inner-model` full\|reduced\|simple | the linear model the windows run: full (default) is the row's own recorded derivative; reduced is that derivative with pieces left out by name (--inner-model-keep); simple is the purpose-built linear model a variational ... |  |
| `--inner-model-keep` PIECES | with --inner-model reduced: the pieces kept, a comma list of radiation, drag, land, ice, microphysics, boundary-layer (default: boundary-layer; the dynamics and the surface layer are always kept; every piece not listed ... |  |
| `--inner-physics` simplified | EXPERIMENTAL, off by default, with --compiled-model regional-moist: simplified adds, after TEMPO each step, SIMPLIFIED linearised physics for an inner loop (a grey broadband radiation, a bulk surface layer with a ... |  |
| `--inner-physics-keep` PIECES | with --inner-physics simplified: the pieces that run, a comma list of radiation, boundary-layer, land (default: all three); a piece left out is absent from the model; land without radiation is refused (its gradient ... |  |
| `--keep-gradient` | keep the first window's gradient of every start field as OUT/gradient/\<field>.npy on the one-card mesh (a split run's ranks summed back first), so a run on several cards and a run on one card of the same plan compare ... |  |
| `--level` | 1-based model level of the bump centre (default 32) |  |
| `--level-width` | Gaussian width in levels (default 4) |  |
| `--levels` | 1-based model levels, 'a-b' or 'a,b' (default: every level) |  |
| `--livetape-capture` | livetape: a capture written by python -m woof.hex.ad.livetape.capture |  |
| `--livetape-fields` | livetape: comma-separated input fields (default all) |  |
| `--livetape-max-columns` | livetape: check the first N columns only |  |
| `--livetape-plan` | livetape: a tempo_edmf run's global-plan.json; its forecast is run in this process up to the first boundary-layer launch and the arguments are captured there |  |
| `--mesh` | mesh name (found in WOOF_HEX_AD_MESH_PATH or the hex mesh cache), grid file, or directory |  |
| `--metric` | metric of the table (default theta_m): pressure_p, qc, qr, qv, rho, theta, theta_m, w |  |
| `--need-host-mib` | host memory the window needs (default: the row's measured need; a row with none is not checked) |  |
| `--need-mib` | free card memory to wait for before the window (default: the row's need) |  |
| `--no-self-dot` | skip the whole-state dot window (the objective-direction dot, FD and Taylor checks only) |  |
| `--oro` | GSL-drag orography file (default: \<mesh>.ugwp_oro_data.nc beside the grid) |  |
| `--physics-mode` exact\|correct | the forecast the tangent and adjoint are of (default exact: every plan is recorded in exact mode and the derivative rows are of that arithmetic) |  |
| `--plan` | a recorded plan package directory |  |
| `--plant-error` KERNEL:SCALE | break the derivative ON PURPOSE to watch the transpose check catch it (default off): in the backward (adjoint) code of KERNEL only, each change is scaled by SCALE (1.01: a 1 per cent error); the forward model and the ... |  |
| `--proof` | offer a result only when its check reads PASS (the remainder falling at second order over two decades above the window state's noise floor) |  |
| `--radiation-seed` pressure\|cell | the radiation cloud-sample seed rule (the forecast's config_radt_mcica_seed): pressure, MPAS's rule, re-draws a column's sub-columns whenever its lowest pressures move by one bit; cell draws them from the cell's global ... |  |
| `--radius-km` | Gaussian radius in km (default 1200) |  |
| `--rank-plans` | with --cards on a row with a rank split: the rank plan package PREFIX (PREFIX-r\<k>, each with its rank-gather.json) split from the one-card plan given with --plan (default: the table's package under the asset root) |  |
| `--record-ranks` N | with --init: record the forecast as N rank threads on the one card and cut the sealed plan into N rank plans, OUT/plan-r0 . |  |
| `--record-route` derivative\|forecast\|hrrrv5-rules | with --init: the forecast's kernel forms the recording runs (derivative, the default: the forms this release has derivative rows for; forecast: the forecast's own defaults, the same bits; hrrrv5-rules, the default with ... |  |
| `--reverse` window\|compiled | EXPERIMENTAL: how the adjoint runs. window (default): the recorded window of the whole forecast, unchanged. compiled: the compiled reverse of the dry v841 dynamical core step (dynamics and scalar transport, no physics) ... |  |
| `--reverse-precision` f32\|f64 | with --reverse compiled: the arithmetic of the compiled tangent and of the taped rules: f64 (the default: the true-double step, tangent, taped rules and their tapes in double; dot bar 1e-10) or f32 (single; dot bar ... |  |
| `--row` | operator row of the door table or the row cache (default: the table's default row) |  |
| `--runner` | window runner binary (default: the installed one) |  |
| `--seed` | test direction of the whole-state dot (the runner's --seeds; default: the table's, 1) |  |
| `--spill-dir` DIR | with --reverse compiled on a mesh above 60,000 cells: write the recorded snapshots of 4 MiB and up to a private folder under DIR (a fast local disk) instead of host memory; the folder is removed when the adjoint ends ... |  |
| `--steps` | model steps (default: the row's; on the 120 km rows this command runs 1 step unless told) |  |
| `--suite` | physics suite of the made row (default hrrrv5). gfs_v17 (experimental, opt-in): the coupled GFS v17 step over a window of --steps from your own --init on a global --mesh (docs/gfs-v17.md) |  |
| `--taylor` | comma list of Taylor step sizes h (default: the table's) |  |
| `--tempo-image` shipped\|f08\|f08-active | the taped TEMPO derivative image (default shipped: the row's own). f08 adds the PBL subgrid-radii path NOAA's hrrrv5 deck runs at every radiation step (bl held as constants). f08-active also differentiates qc_bl and ... |  |
| `--wait-card` | seconds to wait for the row's free memory on the card (default: refuse at once) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex ask`

Can be asked: what caused this (a low, rain); would another start have caught it (a low); a forecast (a low).

| Option | What it does | Default |
|---|---|---|
| `--at` | LAT,LON of the feature (for 'this low') |  |
| `--box` | S,N,W,E region |  |
| `--budget-min` | hard budget, minutes: a step that would pass it is not started, and a running one is stopped |  |
| `--card-class` | plan for this card class (24gb, 32gb, 48gb, 80gb, 96gb) instead of the card in this machine |  |
| `--card-runner` | command prefix for card steps, with {name} {vram} {host} {est} (default $WOOF_HEX_POOL_RUN; unset, the visible card) |  |
| `--cycle` | YYYY-MM-DDTHH: the case's start (default: the session's, else the newest whose lead has passed) |  |
| `--dry-run` | print the commands, run nothing |  |
| `--follow-ups` | follow-up questions an autonomous run may chain (default 1) |  |
| `--full-check` | check the gradient field by field, on ten sizes for the temperature (about 36 runs of the window); without it one direction over every field is checked, in 9 to 11 runs |  |
| `--json` | print JSON |  |
| `--kind` | the playbook kind, instead of reading it from the words (cause, start, forecast) |  |
| `--lead-h` | the lead the question is about, hours |  |
| `--measure` | what the question is about, instead of reading it from the words (low_depth, rain_box) |  |
| `--other-sources` | other starts to compare, comma separated (ifs, aifs, icon, gefs:N) |  |
| `--plan-only` | stop after the plan (the supervised path: approve, then run) |  |
| `--products` | also draw the run's standard product set (thousands of maps; about 23 min for a 72 h 60 km run) |  |
| `--radius-km` | with --at: how far from it to look |  |
| `--session` | session folder (default $WOOF_HEX_ASK_SESSION or ./hex-session); later questions in it reuse its runs |  |
| `--source` | the case's start (an init-source row; default gfs) |  |
| `--template` | the template, instead of reading it from the words |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex bench`

seconds per forecast hour from a finished run's own files, by the paper's statistics.

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex bench report`

print the statistic for one finished run.

| Option | What it does | Default |
|---|---|---|
| `--dt` | model time step in seconds, when the run does not record it |  |
| `--hours` | global: the run's last forecast hour, when the run does not record it |  |
| `--json` | print the result and its inputs as JSON |  |
| `--statistic` single-card\|regional\|global | the statistic; default from the run's kind and card count |  |

## `woof hex chem-sources`

decode table-declared chemistry inputs in Rust.

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex chem-sources fetch`

| Common option | What it does | Default |
|---|---|---|
| `--source` | the source model of the start (woof hex sources lists them) | required |
| `--valid-time` | the valid time, UTC | required |
| `--output` | file the result is written to | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--research-license` | the licence a research-only source is used under |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--table` | another table of rows (tests) |  |

## `woof hex chem-sources list`

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--table` | another table of rows (tests) |  |

## `woof hex chem-sources prepare`

| Common option | What it does | Default |
|---|---|---|
| `--source` | the source model of the start (woof hex sources lists them) | required |
| `--valid-time` | the valid time, UTC | required |
| `--output` | file the result is written to | required |
| `--input` | the file to read | required |
| `--mesh` | the registered mesh name | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--humidity-input` | file with the humidity the pressure levels need |  |
| `--map-bounds` | west, east, south and north edge of the map, degrees | [-180, 180, -90, 90] |
| `--map-output` | also write the fields on a lat-lon grid to this file |  |
| `--map-spacing-deg` | spacing of that lat-lon grid, degrees | 1.0 |
| `--max-distance-m` | farthest source point a cell may take a value from, m | 200000.0 |
| `--pressure-file` | file with the pressure levels' heights |  |
| `--pressure-variables` | variables to read on pressure levels |  |
| `--research-license` | the licence a research-only source is used under |  |
| `--species` | chemical species to prepare |  |
| `--threads` | processor threads to use | 4 |
| `--time-index` | which time of the input file |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--table` | another table of rows (tests) |  |

## `woof hex country`

compose operational doors from a country row.

| Common option | What it does | Default |
|---|---|---|
| `--row` | the table row that names the mesh and its settings |  |
| `--cycle` | YYYY-MM-DDTHH, the init cycle, or latest: the newest one the source has posted | required |
| `--hours` | forecast length, hours | 6.0 |
| `--source` | init-source row override, used for init and every boundary endpoint |  |
| `--work-dir` | folder the whole run is written to | required |
| `--stage` plan\|all\|prepare\|forecast\|products\|score | run all stages (default; score only with --score), one named stage, or print the plan |  |
| `--skip` STAGE | leave a stage out; repeat to leave out several |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--background-fit` exact\|nearest\|finer\|coarser | with --geometry 1 only: when --fine-dx-m does not halve into --background-km, move the background to a spacing that does (default exact: refuse, naming both) |  |
| `--background-km` | with --fine-dx-m: the cell size far from the region (default the table's 120 km) |  |
| `--boundary-cycle` YYYY-MM-DDTHH | cycle for regional lateral boundaries; for a named blend (hrrr-gfs) also the run its outside half starts from |  |
| `--boundary-interval-hours` H | boundary step of a table source on a geometry row |  |
| `--boundary-recipe` default\|noaa | boundary hydrometeors by parent model (default: the producer's existing recipe); noaa follows exrrfs_lbc.sh and can produce edge echoes with GFS |  |
| `--boundary-source` | source for regional lateral boundaries |  |
| `--boundary-stream` on\|off | on (default; $WOOF_HEX_BOUNDARY_STREAM): a region from hourly table endpoints starts its forecast once its first two boundary hours are written and writes the rest while it runs; off waits for every hour before the ... |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--deep-soil-temperature` era5\|islscp-i | a producer suite (hrrrv5): the deep-soil temperature its static is built with (default era5; islscp-i is NOAA's soiltemp_1deg, licence unclear) |  |
| `--devices`, `--samehost-devices` D0,D1,... | CUDA-visible card ordinals, one rank each (e.g. 0,1); default: the free cards that pay for themselves, about 65,000 columns each, more where only that holds the region |  |
| `--earth2-input` DIR | a generated source (earth2-*): the sealed forecast folder (woof fetch --source earth2-\<model>) the start and every boundary endpoint read, with no inference of their own |  |
| `--ellipse` LAT,LON,SEMI_MAJOR_KM,SEMI_MINOR_KM[,AZIMUTH_DEG] | an elliptical region (azimuth of the major axis from north) |  |
| `--endpoint-workers` | source hours (the start and each boundary time) downloaded and decoded at once |  |
| `--fast` on\|off | the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 (docs/fast-mode.md) |  |
| `--fine-dx-m` | with --point or --polygon: the region's cell size, in metres (default the table's 30 km) |  |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--geog` | WPS_GEOG root; defaults to rw_mpas_static's lookup (the root `woof fetch-geog` stages) |  |
| `--geometry` {1,2} | the generator's geometry. 2 (the default) builds every spacing as asked (no halving ladder), holds the fine spacing to the outline, grows it by one rate per cell (3.7 % for the default 18-cell width) and hands out no ... |  |
| `--grid` | the mesh's grid file |  |
| `--history-every-minutes` | minutes between history frames | 60 |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init` | the initial-condition file |  |
| `--lead-hours` H | start from this forecast hour of --cycle (a forecast source's own cadence, e.g. GFS 2026-10-23T18 --lead-hours 348): the init is that hour and the boundaries follow it |  |
| `--max-wait-minutes` | with --cycle latest: how long past its due time to wait for the newest due cycle to post before refusing (default 120) |  |
| `--member` | the member of an ensemble source |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--noaa-settings` | hrrrv5 with NOAA's own choices where this release makes others: TEMPO v3.0.3 and no corrections, RUC's own melting of snow, transpiration, water, ground cover and ground step, NOAA's soil start and edge drop counts ... |  |
| `--observation-config` | JSON file of the observations the forecast is scored against |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--outside-member` N | with a blended --source whose two halves are both ensembles (refs-gefs): the outside row's member; --member names the inside row's |  |
| `--point` | LAT,LON for an arbitrary limited-area cap |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--poll-seconds` | with --cycle latest: seconds between checks while waiting (default 60) |  |
| `--polygon` | Shape polygon JSON, vertices in latitude,longitude order |  |
| `--radius-km` | radius of the region, km |  |
| `--ramp-onset` WIDTHS | geometry 2 only: transition widths (0 to 6) over which the ramp's growth rises to its full rate, so the fine zone's line is a bend and not a corner; fewer cells that are not hexagons inside the core, a few per cent more ... |  |
| `--region` | registered limited-area row |  |
| `--score` | after the other stages, compare the run with radiosondes, stations, radar rain and the GFS and IFS forecasts, inside this command |  |
| `--shape` FILE | a drawn region: a Shape row (polygon with [lat, lon] vertices, lat_lon_box or cap) or GeoJSON, read as `regional --shape` reads it |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--staged` | folder that already holds the source's files (repeatable) |  |
| `--static` | the mesh's static file |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--gpuwm-checkout` | woof tree whose seam files the forecast runs (default: the installed engine) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--samehost-column-cost-model` tempo-start | experimental HRRRv5 TEMPO work estimate from the initialized forecast state |  |
| `--samehost-column-costs` FILE.npy | one finite positive work estimate or measured time per cell, in global grid cell order |  |
| `--samehost-layouts` | prebuilt N-rank K=3 layouts |  |
| `--samehost-part` | the partition file those layouts carry |  |
| `--samehost-partition` balanced-halo | experimental cut that balances cells, fine-core cells and optional column costs, then scores the actual three-ring halo |  |
| `--samehost-ranks` auto\|processes\|threads | each card's rank as its own process (auto: the default on Linux) or as threads of one process, which is slower than one card |  |
| `--source-table` | another table of sources (tests) |  |
| `--table` | another table of rows (tests) |  |

## `woof hex cull`

cut a limited-area grid, static and initial condition out of a global case.

| Option | What it does | Default |
|---|---|---|
| `--name` TEXT | file-name stem for the cut files (default: regional) |  |
| `--out-dir` DIR | existing directory for the culled files (default: .) |  |
| `--parent-grid` FILE | the global grid to cut from; required |  |
| `--parent-init` FILE | the global initial condition |  |
| `--parent-static` FILE | the global static file generated with that grid |  |
| `--receipt` FILE | provenance receipt path (default: \<out-dir>/\<name>.cull.json) |  |
| `--region` FILE | Shape row naming the piece to keep -- polygon, cap or lat_lon_box |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--clobber` | replace culled files that already exist |  |
| `--engine` FILE | rw_mpas_mesh executable (default: the shared engine ladder) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex cycle`

follow weather across cycles: plan, cull, force, forecast, render.

| Option | What it does | Default |
|---|---|---|
| `--fast` on\|off | the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 (docs/fast-mode.md) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex cycle plan`

what every cycle would place and what a delayed start would save -- nothing is cut and no device is opened.

| Option | What it does | Default |
|---|---|---|
| `--class-id` ID | the minted regional configuration class these culls belong to | graded-4457m-dt20-z7 |
| `--coarse-history` RECEIPT | the run receipt of the COARSE forecast the cascade detects in and drives its boundaries from |  |
| `--coarse-parent-grid` FILE | the coarse run's own grid/init, for rw_mpas_lbc |  |
| `--cycle-hours` H | how far apart two cycles are | 6.0 |
| `--cycles` N | how many cycles | 2 |
| `--dt` SECONDS | the fine grid's timestep, registered on each cull and run by its forecast (no anchor is required) | 20.0 |
| `--fine-hours` H | how long each fine forecast runs | 6.0 |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--history-every-minutes` M | minutes between history frames | 30 |
| `--lbc-interval-seconds` S | seconds between boundary times | 3600 |
| `--max-slots` N | how many admitted swaths a cycle actually runs | 1 |
| `--metrics` FILE | a file of the weather measures that place the fine regions |  |
| `--no-delayed-start` | REFUSE a late swath instead of starting it mid-window | on |
| `--no-render` | skip the frame; the forecast still runs | on |
| `--nominal-dx-m` METRES | the fine region's spacing, m | 4000.0 |
| `--out` DIR | a folder per cycle, plus one cascade receipt |  |
| `--parent-grid` FILE | the parent run's grid file |  |
| `--parent-history` RECEIPT | the run receipt of the PARENT's own integration |  |
| `--parent-init` FILE | the parent run's initial-condition file |  |
| `--parent-row` NAME | the REGISTERED mesh row the fine grids are cut from |  |
| `--parent-static` FILE | the parent run's static file |  |
| `--plan-window-hours` H | how much of the coarse forecast each cycle detects in | 12.0 |
| `--policy` FILE | a file of the rules that move or keep a fine region |  |
| `--state` FILE | a swath-state to continue from, so cycle 1 here is not cycle 1 of the world |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--gpuwm-checkout` DIR | a woof source tree to run instead of the installed engine |  |
| `--lbc-exe` FILE | another build of rw_mpas_lbc, the boundary builder |  |
| `--mesh-exe` FILE | another build of rw_mpas_mesh, the mesh generator |  |
| `--repo` DIR | a source checkout to run from (default: the installed package) |  |

## `woof hex cycle run`

run the loop: cull, mid-window init, boundaries, contract deck, full-physics fine forecast, frame.

| Common option | What it does | Default |
|---|---|---|
| `--parent-grid` FILE | the parent run's grid file |  |
| `--parent-static` FILE | the parent run's static file |  |
| `--parent-init` FILE | the parent run's initial-condition file |  |
| `--cycles` N | how many cycles | 2 |
| `--out` DIR | a folder per cycle, plus one cascade receipt |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--class-id` ID | the minted regional configuration class these culls belong to | graded-4457m-dt20-z7 |
| `--coarse-history` RECEIPT | the run receipt of the COARSE forecast the cascade detects in and drives its boundaries from |  |
| `--coarse-parent-grid` FILE | the coarse run's own grid/init, for rw_mpas_lbc |  |
| `--cycle-hours` H | how far apart two cycles are | 6.0 |
| `--dt` SECONDS | the fine grid's timestep, registered on each cull and run by its forecast (no anchor is required) | 20.0 |
| `--fine-hours` H | how long each fine forecast runs | 6.0 |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--history-every-minutes` M | minutes between history frames | 30 |
| `--lbc-interval-seconds` S | seconds between boundary times | 3600 |
| `--max-slots` N | how many admitted swaths a cycle actually runs | 1 |
| `--metrics` FILE | a file of the weather measures that place the fine regions |  |
| `--no-delayed-start` | REFUSE a late swath instead of starting it mid-window | on |
| `--no-render` | skip the frame; the forecast still runs | on |
| `--nominal-dx-m` METRES | the fine region's spacing, m | 4000.0 |
| `--parent-history` RECEIPT | the run receipt of the PARENT's own integration |  |
| `--parent-row` NAME | the REGISTERED mesh row the fine grids are cut from |  |
| `--plan-window-hours` H | how much of the coarse forecast each cycle detects in | 12.0 |
| `--policy` FILE | a file of the rules that move or keep a fine region |  |
| `--state` FILE | a swath-state to continue from, so cycle 1 here is not cycle 1 of the world |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--gpuwm-checkout` DIR | a woof source tree to run instead of the installed engine |  |
| `--lbc-exe` FILE | another build of rw_mpas_lbc, the boundary builder |  |
| `--mesh-exe` FILE | another build of rw_mpas_mesh, the mesh generator |  |
| `--repo` DIR | a source checkout to run from (default: the installed package) |  |

## `woof hex doctor`

report what this install can reach, and the command for each gap.

| Option | What it does | Default |
|---|---|---|
| `--explain` | print the evidence and the whole pasteable remedy for each finding |  |
| `--json` | emit the findings as JSON instead of the text report |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex ensemble`

hourly global MPAS ensemble, 20 members at 60 km by default.

| Common option | What it does | Default |
|---|---|---|
| `--manifest` | the JSON file that names the members | required |
| `--out` | folder the ensemble is written to | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--analysis` | hex analysis in the forecast mesh order; recenter perturbations |  |
| `--cycle-hours` | hours between the cycles of a lagged ensemble | 1 |
| `--deadline-seconds` | launch no member that would end after this many seconds (fits a backfill grant); unlaunched members are listed in the receipt for the next run |  |
| `--discard-history` | frame mode: delete each history frame once its products are written |  |
| `--discard-inputs` | delete a streamed member's prepared init after its forecast and products pass (not earlier: the driver re-verifies the init after the last step) |  |
| `--export-dir` | frame mode: where MPAS-JEDI member files go (default --out) |  |
| `--export-hours` | comma list of forecast hours to publish as MPAS-JEDI ensemble members while members run (frame mode); default: every hour, exported after all members finish |  |
| `--extract-grid-deg` | frame mode: regrid extracts to a global lat-lon grid of this step (compressed) |  |
| `--extract-levels` | frame mode: write per-frame pressure-level/MSLP extracts for verification |  |
| `--fast` on\|off | the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 (docs/fast-mode.md) |  |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--forecast-only` | retain closed histories for observational scoring; supports a one-member pilot, without covariance export or rollback snapshots |  |
| `--history-every-minutes` | member history cadence (default 60, the hourly covariance frames) |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--io-workers` | isolated CPU export processes (default 8) |  |
| `--member-root` | where member history/scratch live while running (e.g. a RAM disk); receipts stay in --out |  |
| `--member-seconds-estimate` | member wall used by --deadline-seconds until one member has finished | 900.0 |
| `--members` | distinct members; no upper count cap | 20 |
| `--members-per-card` | auto from existing footprint model, or a positive integer | auto |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--prepare-ahead` | streamed members prepared ahead of the running ones (CPU overlap) | 1 |
| `--recenter-humidity` relative\|specific | with --analysis: vapour, cloud and snow move as a ratio (relative, the default; never negative) or additively (specific; a negative member is refused) |  |
| `--resolution-km` | mesh spacing, km | 60 |
| `--sample-seconds` | GPU memory sample interval | 5.0 |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--gpuwm-checkout` | pinned physics engine checkout; normal seam checks apply |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex ensemble-prepare`

prepare source members and lagged cycles with a common valid time.

| Common option | What it does | Default |
|---|---|---|
| `--source-cycle` | YYYYMMDDHH or YYYY-MM-DDTHH | required |
| `--grid` | the mesh's grid file | required |
| `--static` | the mesh's static file | required |
| `--mesh-rows` | the mesh-rows.json file that registers the mesh | required |
| `--vertical-spec` | the vertical grid: a packaged name or a JSON file | required |
| `--out` | folder or file the result is written to | required |
| `--mesh` | the registered mesh name | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--jobs` | how many work side by side |  |
| `--lagged` | cycle offsets in hours, e.g. 0,6,12,18 |  |
| `--members` | total inputs across source members and lagged cycles | 20 |
| `--resolution-km` | mesh spacing, km | 60 |
| `--source` | the source model of the start (woof hex sources lists them) | gefs |
| `--source-hour` | forecast hour of the source to start from |  |
| `--vtable` | legacy check: must equal the source row Vtable |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--met-engine` | another build of the source decoder |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--table` | another table of rows (tests) |  |

## `woof hex examples`

print where the runnable examples are, or copy them to a folder.

| Option | What it does | Default |
|---|---|---|
| `--copy` DIR | copy the examples to DIR (DIR/differentiable/...); an existing different file stops it |  |
| `--force` | with --copy, replace files that differ |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex export`

a forecast's history on a lat-lon (or Lambert) grid as NetCDF, without drawing.

| Common option | What it does | Default |
|---|---|---|
| `--out` DIR | default: \<RUN_DIR>/export |  |
| `--grib2` | also write GRIB2: one wrfsfc and one wrfprs file a valid time, with a manifest, by the engine's exporter (`woof export-grib2`) |  |
| `--field-set` full\|surface | which fields are written: full, or surface alone | full |

### More options

| Option | What it does | Default |
|---|---|---|
| `--follow` | export each frame as the running forecast closes it (history-ready.jsonl), listing it in \<out>/export-ready.jsonl; needs --mesh, --init, --simulation-start and --follow-frames |  |
| `--follow-every-minutes` M | with --follow: export only frames valid at --follow-from (or the simulation start) plus a whole multiple of M minutes, the consumer's boundary interval (default: every frame) |  |
| `--follow-frames` N | with --follow: the number of history frames the forecast writes |  |
| `--follow-from` YYYY-MM-DD_HH:MM:SS | with --follow: skip the forecast's frames valid before this time (a nest added while the parent runs starts here) |  |
| `--follow-poll-seconds` S | with --follow: how often to look for a new frame, seconds | 1.0 |
| `--follow-timeout-minutes` MIN | with --follow: stop when the forecast lists no new frame for this long (default 240) |  |
| `--history` FILE | history frames, instead of a forecast folder |  |
| `--init` FILE | the run's init (default: the receipt's) |  |
| `--jobs` N | frames converted at once | 1 |
| `--keep-scratch` | keep the scratch folder |  |
| `--mesh` FILE | the run's grid (default: the receipt's) |  |
| `--model-label` | the model name the maps and files carry | hex |
| `--nc-format` netcdf4\|cdf5\|cdf2 | netcdf4 (default): compressed, for any reader of netCDF 4. cdf5 or cdf2: uncompressed classic files, for a reader that has nothing newer; cdf2 holds no variable over 4 GiB |  |
| `--overwrite` | replace existing output files |  |
| `--remap` product\|nearest | product: linear state, conservative accumulations (default); nearest: the nearest cell's value |  |
| `--scratch` DIR | folder for temporary files |  |
| `--simulation-start` YYYY-MM-DD_HH:MM:SS | start time of the forecast, YYYY-MM-DD_HH:MM:SS (default: read from the run) |  |
| `--view` NAME | folder name under --out (default: the window's view name; when another window in --out already holds that folder, the name with -w2, -w3 ...) |  |
| `--window` | global (the sphere at the mesh's spacing; on a variable-resolution mesh a stack of grids, each band of the mesh at its own spacing: wrfout_d01 the sphere at the outer spacing, d02.. each ring, the last the refined ... |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--convert-exe` FILE | another build of rw_mpas_convert, the grid converter |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex fetch-assets`

stage verified on-demand assets from the release or an offline directory.

| Option | What it does | Default |
|---|---|---|
| `--all` | fetch every pinned file, for other compilers and cards too |  |
| `--cache` DIR | cache root (assets are stored under DIR/assets) |  |
| `--from` DIR | offline source of bytes; pins come from this installation |  |
| `--json` | emit the results as JSON |  |
| `--list` | show pins and staged state without fetching |  |
| `--only` NAME | fetch these pinned files (default: the kernels of this machine's compiler and cards) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex forecast`

run the model on a registered mesh from an init (GPU).

| Common option | What it does | Default |
|---|---|---|
| `--mesh` NAME | registered mesh row (src/hexcore/drivers/mpas_mesh_binding.py) |  |
| `--grid` FILE | the row's grid netCDF; pinned by byte count and SHA-256 |  |
| `--static` FILE | the row's static netCDF, generated with that grid |  |
| `--init` FILE | initial conditions from `woof hex init` |  |
| `--start-time` YYYY-MM-DD_HH:MM:SS | asserted against the init's config_start_time; the init is the authority |  |
| `--hours` H | forecast length; must be a whole number of the row's timesteps |  |
| `--out` DIR | fresh directory for history frames and the run receipt |  |
| `--physics-suite` NAME | named physics suite (`woof hex physics list`) |  |
| `--dt` {auto,row,SECONDS} | model timestep. 'auto' (the default) is MPAS-A's rule, 6 s per km of the mesh's nominalMinDc rounded down to divide the hour and the history interval (15 km -> 90 s, 3.75 km -> 22.5 s, 250 m -> 1.5 s); 'row' is the ... |  |
| `--history-every-minutes` M | history cadence; must divide the run into whole steps |  |
| `--lbc-dir` DIR | lateral-boundary files (lbc.*.nc from `rw_mpas_lbc`) for a LIMITED-AREA grid |  |
| `--devices`, `--samehost-devices` D0,D1,... | CUDA-visible card ordinals (e.g. 0,1) |  |
| `--checkpoint-hours` H[,H...]\|every:N | forecast hours (between frames is experimental) at which to write a restart checkpoint, or every:N for one each N hours of the run, its end left out |  |
| `--restart-from` PKL | resume from a checkpoint this run wrote; --start-time/--hours name the ORIGINAL run |  |
| `--no-products` | end at the history frames instead of drawing the standard product set (maps on every view the mesh has, soundings, meteograms) into \<out>/products; prints the products command instead |  |
| `--preflight` | resolve, bind and admit without touching the integration |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--acoustic-substeps` | acoustic sub-steps per RK step (default 4, MPAS-A v8.4.2 Registry.xml:104; 2 was the default through v8.4.1 and costs less, at the price of small-scale noise in the jets) |  |
| `--analysis` BUNDLE | start from an MPAS analysis bundle (woof.hex.analysis_bundle, docs/analysis-bundle.md): a directory, its manifest.json, or s3://bucket/prefix/ |  |
| `--analysis-work` DIR | fresh directory for what the door derives from the bundle (background, remapped files, fetched bundle); default \<out>.analysis-work |  |
| `--background-hours` H[,H...] | write the background state file only at these forecast hours (history frames), not at every frame |  |
| `--balance-series` | write balance-series.jsonl: surface-pressure tendency statistics at every macro boundary (the initialization-shock measure) |  |
| `--boundary-fingerprint-every` STEPS | record the existing committed-state fingerprints every N steps (0 disables) |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--cam-coefficient` C | extra horizontal viscosity in the top levels (MPAS's config_mpas_cam_coef); 0 turns it off |  |
| `--cam-damping-levels` N | how many top levels --cam-coefficient acts on (default: 8 on hrrrv5, else 4) |  |
| `--case-label` TEXT | label recorded in the receipt |  |
| `--chemistry-config` | N aerosol species and GPU mixing/deposition/settling inputs (chemistry/v1 JSON) |  |
| `--convection` SCHEME | Cumulus selection |  |
| `--coupled-ocean-books` JSONL | --ocean-mode coupled: append every window's books to this file |  |
| `--coupled-ocean-cache-dir` DIR | --ocean-mode coupled: where the exchange weights are cached (default beside the grid) |  |
| `--coupled-ocean-device` K | --ocean-mode coupled: the card for the ocean (default: the atmosphere's card) |  |
| `--coupled-ocean-grid` GRID.npz | --ocean-mode coupled: the ocean grid (gpuwm-global ocean build-grid --kind tripolar_025) |  |
| `--coupled-ocean-init` INIT.npz | --ocean-mode coupled: the ocean's start on that grid (gpuwm-global ocean build-init) |  |
| `--coupled-ocean-sea-ice` held\|mevp | --ocean-mode coupled: sea-ice treatment (held: atmosphere ice; mevp: 5-category mEVP) |  |
| `--coupled-ocean-seconds` S | --ocean-mode coupled: the coupling window and ocean step (default 900; the tripolar ocean steps at 900 s only; the physics step must divide it) |  |
| `--coupled-ocean-sst-match`, `--no-coupled-ocean-sst-match` | --ocean-mode coupled: match the ocean's mixed layer to the atmosphere's analysis SST at the start (default off: the ocean and the atmosphere start from the ocean start's own SST) |  |
| `--coupled-ocean-start-currents` none\|geostrophic | --ocean-mode coupled (experimental): the ocean's start currents when its start file carries none (gpuwm-global 0.5.2's build-init writes u = v = 0). none (default): from rest; geostrophic: the surface geostrophic ... |  |
| `--coupled-ocean-subcells` N | --ocean-mode coupled: N x N samples per ocean cell for the exchange weights (default 6) |  |
| `--da-analysis` NC | DA-cycling restart: with --restart-from, replace the dycore state by this analysis; the ground takes the analysis's skin, soil and snow where they differ, all other physics resumes from the checkpoint |  |
| `--damping-start-m` M | height where the damping of vertical wind under the model top begins (MPAS's config_zd; default: 16000 on hrrrv5, else 22000) |  |
| `--device-bytes-per-cell` BYTES | this card's measured per-cell slope; supply with --device-fixed-mib |  |
| `--device-fixed-mib` MIB | this card's measured fixed footprint term; supply with --device-bytes-per-cell to replace the shipped row |  |
| `--dynamics` KEY=VALUE | set a dynamics option that has no flag of its own, by its MPAS namelist name (repeatable): config_apvm_upwinding=0.25, config_smdiv=0.2, config_coef_3rd_order=1.0, config_xnutr=0.2, config_positive_definite=true ... |  |
| `--fast` on\|off | the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 (docs/fast-mode.md) |  |
| `--fingerprint-every` STEPS | boundary identity fingerprint interval; zero disables recording |  |
| `--fullstep-local-timestep`, `--no-fullstep-local-timestep` | local time stepping: every size class of a variable mesh at its own whole step, physics included, so coarse cells take longer steps than fine ones |  |
| `--fullstep-lts-max-rate` 1\|2\|4\|8\|16\|32 | the coarsest class's step as a multiple of the finest's (default 8; 16 and 32 are experimental: a full-physics run at 16 went non-finite at 6 to 11 h) |  |
| `--grib2` | also write GRIB2: one wrfsfc and one wrfprs file a valid time, with a manifest, by the engine's exporter (`woof export-grib2`) on the run's own grid, into \<out>/export when the forecast has ended |  |
| `--headroom-mib` MIB | override the margin the admission decision holds back from the card |  |
| `--history-codec` deflate\|deflate-fast\|zstd | how history files are compressed, on both physics routes (sets WOOF_HEX_HISTORY_CODEC). deflate-fast (default): shuffle + libdeflate level 1, an ordinary deflate file that every netCDF reader opens. deflate (default ... |  |
| `--history-field` NAME | add a Registry field to MPAS's default output (history) stream on the MPAS-physics route (repeatable); a named --streams file is held as written |  |
| `--history-from-minutes` | write forecast output starting at this lead minute: history, diagnostics, radar and every other output stream; restart and analysis files keep their own times |  |
| `--history-ozone` first\|every | which history files of an MPAS-physics run carry the monthly ozone climatology (ozmixm, pin), which never changes in a forecast and is 21 to 27 percent of a file. first (default): the first file only; each later file ... |  |
| `--horiz-mixing` 2d_smagorinsky\|2d_fixed\|off | horizontal mixing lane; the default is the native Registry deformation-based 2-D Smagorinsky. 'off' is the pre-mixing control lane, reported as the configuration native itself cannot integrate on convective cases ... |  |
| `--host-memory` auto\|on\|off | on: a run that needs more memory than its card has free keeps the rest in the machine's own memory and moves it as the step needs it: the same forecast, slower (docs/manual/06-forecast.md, 6.2) |  |
| `--hosts` HOST:CARDS[,HOST:CARDS...] | run the forecast's ranks on several hosts, on either physics route (the MPAS-physics route, and the engine-column route: tempo_edmf and the WOOF-ArWen suites), one process per listed card: hostA:0-7,hostB:0-7 (cards a-b ... |  |
| `--iau` on\|off | with --analysis: 'on' starts from the background (analysis minus increment.nc) and admits the increment over the bundle's IAU window; 'off' inserts the analysis at the start |  |
| `--iau-analysis` INIT | incremental analysis update: --init is the background and this file the analysis (same mesh and cell order); their difference enters over --iau-window-seconds instead of being inserted at the start, by --iau-route |  |
| `--iau-increment` NC | MPAS IAU increments (u_amb, rho_amb, theta_amb, q*_amb) of --init's analysis; with --iau-window-seconds, the native route's input |  |
| `--iau-route` native\|hex | how an IAU increment enters (--analysis with --iau on, or --iau-analysis/--iau-increment): 'native' runs MPAS-A v8.4.2's own IAU kernels (woof.hex.iau_v842) on the uncoupled increments every step, word for word in exact ... |  |
| `--iau-window-seconds` S | IAU window length from the start of the run |  |
| `--ice-owner` published\|hex | hex uses one ice owner, also for fixed-SST controls; PWP always uses hex |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init-source` TEXT | provenance sentence for the init, recorded in the receipt (e.g. "GFS 2026-08-24 00Z") |  |
| `--invariant` FILE | the native invariant stream the vertical grid is read from, as MPAS-A does when a run configures one (default: the file the mesh row declares, when it sits beside --grid or --static; RRFS v2's conus12km and conus3km ... |  |
| `--jedi-background` | at every history frame also write the JEDI background file |  |
| `--jedi-soil-levels` 4\|9 | soil layers in the JEDI background; 4 preserves native Noah/Noah-MP, 9 selects RUC or the driver-labelled interim mapping |  |
| `--keep-checkpoints` N | keep only the newest N checkpoints this run writes; an older one is removed once a newer one is whole on disk (default 2 with --checkpoint-hours every:N, all of a list; 0 keeps all) |  |
| `--licence-opt-in` TERMS | run an MPAS suite selection whose upstream code is under terms that do not permit an Apache-2.0 distribution that may be sold, naming those terms (woof.hex.licence_gate; data/profiles/licence-gates.v1.json) ... |  |
| `--max-wind` M_PER_S | the largest horizontal wind the timestep stability estimate assumes (default 125 m/s, or the mesh row's own bound) |  |
| `--member-buffers` auto\|nvme | shared read-only tables: checked shm with NVMe fallback, or NVMe | auto |
| `--members` JSON | opt-in roster of resident members on one card: as many as its memory holds, at any mesh size and level count |  |
| `--memory-margin` FRACTION | the share over a one-card MPAS-route run's measured peak the door keeps free (default 0.10 or the measured row's reserve) |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--monotonic`, `--no-monotonic` | the native flux-corrected scalar limiter (default on, MPAS-A Registry.xml:239); --no-monotonic turns it off |  |
| `--mpas-source` | pinned read-only MPAS v8.4.2 source (Registry authority) |  |
| `--native-physics-library` | strict test-only MPAS physics library and ABI receipt |  |
| `--native-physics-tables` | additional pinned native table directory (repeatable) |  |
| `--native-pool-reader` | Rust MPAS Registry pool transport executable |  |
| `--nest-triggers` TOML | arm a [hex_nests] table: the loop looks on the card every cadence_s and writes each firing to \<out>/nest-triggers.jsonl for `add-nest --watch` |  |
| `--ngw` | EXPERIMENTAL, off by default: UGWP v1's non-stationary (non-orographic) gravity-wave drag, the same switch as --physics config_ngw_scheme=true (MPAS's key) |  |
| `--no-card` | experimental, with --preflight: on a host with no card, bind the mesh and read the start through the driver's own preflight; the card's memory and architecture are not asked (the host that runs the forecast asks them) |  |
| `--no-invariant` | read the vertical grid from the init file even when the mesh row's invariant stream is present (reproduces runs made before the invariant default) |  |
| `--noaa-settings` | hrrrv5 with NOAA's own choices where this release makes others: TEMPO v3.0.3 and no corrections, RUC's own melting of snow, transpiration, water, ground cover and ground step, NOAA's soil start and edge drop counts ... |  |
| `--nudge` off\|spectral\|grid | spectral: hold the large scales alone (--nudge-scale-km), so storms stay the forecast's own; grid: hold every scale; off (default) |  |
| `--nudge-dir` DIR | the driving model on this mesh, as lbc.*.nc files of `woof hex lbc` (default: --lbc-dir) |  |
| `--nudge-from-m` M | height above the ground where it begins; whole 1500 m higher (default 1500) |  |
| `--nudge-moisture` | hold the water vapour too (default: wind and temperature) |  |
| `--nudge-scale-km` KM | spectral: the wavelength held at half strength; longer ones more, shorter ones less (default 1000) |  |
| `--nudge-seconds` S | relaxation time (default 5000) |  |
| `--ocean-mode` prescribed\|prognostic\|pwp\|coupled | surface ocean: unchanged default, bulk prognostic, vertically resolved PWP, or coupled (experimental: gpuwm-global's dynamic ocean on its own grid, every --coupled-ocean-seconds; gfs_v17, WOOF-ArWen-physics and ... |  |
| `--orographic-statistics` FILE | the mesh's GSL drag statistics (\<mesh>.ugwp_oro_data.nc), read when the physics selects config_gwdo_scheme='bl_ugwp_gwdo' (default: the file of that name beside --grid) |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--pbl-cadence` {auto,SECONDS} | surface/PBL cadence in seconds (config_bldt_seconds); when absent the --preset row decides it. 'auto' is the PROVEN CONFIGURATION: welded to config_dt, so the surface layer, the land-surface model and the PBL run every ... |  |
| `--physics` KEY=VALUE | override one physics option, repeatable: an MPAS selector (config_microp_scheme, config_convection_scheme, config_pbl_scheme, config_sfclayer_scheme, config_lsm_scheme, config_gwdo_scheme, config_radt_lw_scheme ... |  |
| `--physics-backend` ROW | mpasphys selects the MPAS suite route (its Registry default is mesoscale_reference; --physics-suite or a namelist may select another) |  |
| `--physics-correct-skip` FINDING | leave one correction out of a correct-mode run (an observation A/B arm), by finding id (woof.hex.correct_mode.known_findings: the MPAS driver's CORRECTIONS_V842 and the WOOF-ArWen route's engine findings); repeatable or ... |  |
| `--physics-default-backend` hex-cuda\|native-cpu | the backend every MPAS-suite physics slot takes unless its config_*_backend names one |  |
| `--physics-mode` correct\|exact | physics.mode on every route. 'correct' (the default when the run names no mode: correct mode is the standard) applies the fixes this tree and the engine carry: on an MPAS suite route (--physics-suite or the namelist's ... |  |
| `--physics-namelist` FILE | an MPAS namelist.atmosphere whose physics the run takes (config_physics_suite, the scheme selectors, num_soil_layers, config_frac_seaice, the radiation interval) |  |
| `--physics-pin-set` | source pin set for an MPAS physics suite; omitted uses the suite route default |  |
| `--physics-profile` | a set of choices over an MPAS suite: hrrr-like-aerosol (the default under 10 km) or hrrr-like |  |
| `--physics-resources` | certified immutable resources for selected MPAS CUDA slots |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--preset` reference\|fast | named forecast preset (woof.hex.forecast_preset). 'reference': the proven configuration: legacy RRTMG, Noah-MP, revised MO and YSU, with the surface layer, Noah-MP and YSU called every model step. 'fast': the same ... |  |
| `--products-detached`, `--no-products-detached` | the product stage runs as its own CPU-only process, started with the forecast: it draws each hour's maps as the hour is written (log: \<out>/first-look.log) and the whole-run maps once the forecast has ended (log ... |  |
| `--pwp-analysis` | dated HYCOM/RTOFS/CF NetCDF T/S/current analysis; Rust decode and CUDA layer-mean remapping |  |
| `--pwp-analysis-source` hycom\|rtofs\|cf | ocean analysis that starts the mixed-layer ocean | hycom |
| `--pwp-options` JSON | PWP column parameters |  |
| `--pwp-profile` | NPZ columns[nCells,4,nLevels] in native cell order: T(K), S(PSU), u/v(m/s) |  |
| `--radiation-seconds` | radiation cadence in seconds (default 1800, MPAS-A's config_radtlw/sw_interval 00:30:00 at 5 km and coarser, 10 to 15 min on finer meshes; 3600 on gfs_v17, GFS's own; or the --physics-namelist's radiation interval) |  |
| `--rayleigh-u`, `--no-rayleigh-u` | damp the horizontal wind in the top six levels (MPAS's config_rayleigh_damp_u); --no-rayleigh-u turns it off (default: on for hrrrv5, else off) |  |
| `--receipt` FILE | run receipt path (default: \<out>/forecast-receipt.json) |  |
| `--remap` ROW | with --analysis: move the analysis onto this registered mesh row (regional or finer) with the moving nest's conservative operators (woof.hex.analysis_remap) and run there |  |
| `--remap-grid` FILE | with --analysis on another mesh: that mesh's grid file |  |
| `--remap-height` absolute\|terrain\|absolute-local | vertical setting of the move (woof.hex.moving_vertical.HEIGHT_REMAPS): absolute (default: physical heights, each donor extended hydrostatically below its ground); terrain (the previous default, columns stretched ground ... |  |
| `--remap-operator` NPZ | cache of the conservative remap weights (built and saved when absent) |  |
| `--remap-static` FILE | with --analysis on another mesh: that mesh's static file |  |
| `--remap-template` FILE | an initial-conditions file of the target mesh: its terrain, reference state and land state are kept, every atmospheric field comes from the analysis |  |
| `--remap-template-kind` initialized\|vertical | 'vertical': the template carries only the vertical grid (the land and surface state are carried from the analysis) | initialized |
| `--samehost-fingerprint-every` | identity boundary interval in steps; zero records only initial and final boundaries |  |
| `--samehost-reference` | single-card boundary fingerprints for the identity gate |  |
| `--samehost-transport` auto\|peer\|staged\|nccl | same-host halo copy route (nccl: NCCL point-to-point between rank processes, card to card where the box allows it, the route --hosts always takes; peer: that where every pair of cards reaches the other, else host ... | auto |
| `--scratch` DIR | kernel-cache dir OUTSIDE --out (default: sibling \<out>.forecast-scratch) |  |
| `--skeb`, `--no-skeb` | stochastic kinetic-energy backscatter (Shutts 2005; Berner et al. 2009); overrides the skeb key of --stochastic |  |
| `--smoke` day-before\|observed | wildfire smoke on an RRFS suite (hrrrv5): turns on NOAA's smoke scheme with the settings of NOAA's RRFS workflow and feeds it NOAA's RAVE satellite fires, fetched for each hour |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--sppt`, `--no-sppt` | stochastically perturbed parameterization tendencies (Buizza et al. 1999; Palmer et al. 2009); overrides the sppt key of --stochastic |  |
| `--stochastic` JSON | per-member SPPT/SKEB configuration, default off; see stochastic.py |  |
| `--stop-on-refusal` | when the forecast goes unstable, end the run as a short forecast instead of a failed one: exit 0, a receipt that says where and when it stopped, and maps of the frames already written |  |
| `--store`, `--no-store` | keep the run's store (every hour on every view of the mesh with the 'globe' keep profile's planes, or every plane with --store-record-all, under \<out>/products/\<case>/store, what the globe's layers, the soundings and ... |  |
| `--store-record-all` | the store's keeper keeps every plane the importer can make (woof hex store --record-all); default: the 'globe' keep profile |  |
| `--stream-input` NAME=FILE | bind an MPAS input stream to a file (repeatable) |  |
| `--stream-list-directory` | directory of the native stream field-list files |  |
| `--streams` | MPAS streams.atmosphere for the explicit MPAS physics route |  |
| `--tc-climate` RECIPE | opt-in GPU TC tracker and daily GPI; requires global WOOF-ArWen history every six hours including hour zero; see demos/tc-climate.md |  |
| `--time-integration-order` 2\|3 | RK order (default 2, MPAS-A Registry.xml:69) |  |
| `--training-cloud-onset` live\|hold-radius\|hold-radius-and-extinction | (experimental, training) hold the base radius at liquid-cloud onset, optionally also at extinction over boundary-layer cloud | live |
| `--training-decisions` DIR | (experimental, training) decision tape written by capture, or read by replay |  |
| `--training-smooth` capture\|replay | (experimental, training) capture the base forecast's cloud decisions, or use them for a training perturbation; unset: the forecast is unchanged |  |
| `--training-snow-donor` live\|hold-trace | (experimental, training) hold the base TEMPO donor decision for trace snow during training replay | live |
| `--uh-layers` on\|off | running-max updraft helicity (m2 s-2, reset each history frame) |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--wave-input` | Prepared wave pack with explicit analysis or spin-up provenance |  |
| `--wave-options` | JSON wave coupling knobs and source package |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |
| `--wind-farms` uswtdb\|TABLE\|off | opt-in Fitch turbine drag and TKE from the shared turbine tables |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--fullstep-lts-buffer-rings` | local time stepping: rings of cells round each class that also take its step |  |
| `--fullstep-lts-mode` shadow\|active | active (the default with --fullstep-local-timestep) runs it; shadow only measures: every column keeps the fixed step and the possible rates are counted |  |
| `--gpuwm-checkout` DIR | woof tree whose seam files run (default: the installed engine, recorded by version and pip's RECORD digest); a git clone at the pinned tag is recorded by commit instead |  |
| `--local-timestep` | OPT-IN, default off: advance coarse columns on fewer, longer acoustic sub-steps |  |
| `--local-timestep-buffer-rings` N | rings demoted to the finer rate at a class boundary (default: 1) |  |
| `--local-timestep-classing` NPZ | A/B INSTRUMENT, not a feature: per-cell acoustic rates from a .npz (key cell_rate) instead of the grid file's dcEdge, so a class interface can be placed in a cull's interior and measured |  |
| `--local-timestep-rates` LADDER | acoustic rate ladder; strictly increasing, starts at 1 (default: 1,3) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--repo` DIR | accepted for older scripts and not used: the forecast drivers ship in the package since 0.3.2 |  |
| `--samehost-column-cost-model` tempo-start | experimental HRRRv5 TEMPO work estimate from the initialized forecast state |  |
| `--samehost-column-costs` FILE.npy | one finite positive work estimate or measured time per cell, in global grid cell order |  |
| `--samehost-layouts` | N-rank K=3 partition layouts with native regional padding |  |
| `--samehost-part` | partition file whose hash the layouts carry |  |
| `--samehost-partition` balanced-halo | experimental cut that balances cells, fine-core cells and optional column costs, then scores the actual three-ring halo |  |
| `--samehost-ranks` auto\|processes\|threads | run each card's rank as its own process (auto: the default on Linux, on both physics routes, so the ranks' host work runs on one core each on any Python) or as threads of this process (threads; with the GIL their host ... |  |
| `--source-table` FILE | release a passive tracer at a point or along a track: a text table, one waypoint a line, columns time, lat, lon, height_m (above ground), rate_kg_s |  |

## `woof hex global`

one command: global mesh, native static, init, forecast, products, export (and --score).

| Common option | What it does | Default |
|---|---|---|
| `--row` | required (except with --list): a row of data/global-runs.v1.json (see --list) |  |
| `--cycle` | required (except with --list): YYYY-MM-DDTHH, the init cycle; or latest: the source's newest due cycle, waited for until it posts (see --max-wait-minutes) |  |
| `--hours` | forecast length (default: the row's) |  |
| `--source` | init-source row (default gfs; see init-source --list) |  |
| `--work-dir` | required (except with --list): the run folder (mesh link, start, forecast, maps) |  |
| `--physics-row` | override the row's physics arm: mpas (MPAS-A's suite by mesh; the arm under gfs_v17, the default of a global run from a gfs_v17 start source), arwen, morrison |  |
| `--history-every-minutes` | minutes between history frames |  |
| `--devices` D0,D1,... | cards to run on (default: the free cards that pay for themselves, about 65,000 columns each, more where only that holds the run); one card (--devices 1) runs the forecast alone on that card, two or more split it into ... |  |
| `--stage` plan\|all\|mesh\|static\|init\|forecast\|products\|export\|score | plan prints the run plan; all (default) runs every stage in order, score only with --score |  |
| `--skip` STAGE | leave one stage out of 'all', repeatable; ensemble-products leaves out the maps of the ensemble (mean, spread, chance) that a run with --members ends with |  |
| `--members` SPEC | source members, or generated stochastic identities for a deterministic source, e.g. 1-30: each member's init, then the members resident on the card in groups (see --members-per-card) |  |
| `--list` | print the rows and exit |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--accept-licence` LICENCE | research-only model opt-in naming each exact code/weight licence |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--cache-dir` | mesh and static cache (default $WOOF_HEX_GLOBAL_CACHE, else $XDG_CACHE_HOME/gpuwm-hex/global, else ~/.cache/gpuwm-hex/global) |  |
| `--cards-per-member` N\|auto | cards one member runs on (the forecast door's same-host ranks; default auto: 1 when a member fits one card, else the fewest cards whose per-rank price fits) |  |
| `--chemistry-config` | N-species chemistry transport configuration, forwarded to forecast |  |
| `--earth2-input` DIR | for a generated --source (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder (`woof fetch --source earth2-\<model>`) every start reads in place, with no inference (--members k reads member k) |  |
| `--ensemble-percentiles` | experimental, off by default: with --members, draw the ensemble maps with the 10th, 25th, 50th (median), 75th and 90th percentiles across the members of precipitation, 10 m wind and gust (products --ensemble ... |  |
| `--export-field-set` surface\|full | which fields the export stage writes: surface, or full with the pressure levels | surface |
| `--fast` on\|off | the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 (docs/fast-mode.md) |  |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--from-last-hour` | start from the source's LAST forecast hour for --cycle (IFS HRES 00/12Z: 360 h) and run --hours on: the hours past the source are a free run of our own model, and the receipt says so |  |
| `--geog` | WPS_GEOG root for the static (default: rw_mpas_static's own, which `woof fetch-geog` stages) |  |
| `--grib2` | also write GRIB2: one wrfsfc and one wrfprs file a valid time, with a manifest, by the engine's exporter (`woof export-grib2`) in the export stage |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init-jobs` N\|auto | member inits built at once (default auto: one per four cores, bounded by host RAM) |  |
| `--json` | with --list, print JSON |  |
| `--lagged` | earlier source-cycle offsets in hours, e.g. 0,6,12,18; Cartesian product with --members |  |
| `--lead-hours` H | start from this forecast hour of --cycle (a forecast source's own cadence, e.g. GFS 2026-10-23T18 --lead-hours 348); the run's start is cycle + H |  |
| `--max-wait-minutes` | with --cycle latest: how long past its due time to wait for the newest due cycle to post before refusing (default 120) |  |
| `--member` | one member of an ensemble source (e.g. gefs) |  |
| `--members-per-card` N\|auto | resident members per group, 1 or more; the card's priced memory refuses what does not fit (default: the co-tenancy table's limit, capped by what the card's memory holds) |  |
| `--memory-margin` FRACTION | passed to the forecast door: the share over a one-card MPAS-route run's peak kept free (default 0.10); lower only to run a mesh that fills its card, with a warning |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--observation-config` | observation scorecard overrides (the region stays the row's) |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--poll-seconds` | with --cycle latest: seconds between checks while waiting (default 60) |  |
| `--prepare-ahead`, `--no-prepare-ahead` | with --members, each member's forecast starts as soon as its own start (and a region's boundaries) is written, while the other members are still being prepared (default on; groups form from the members ready, and the ... |  |
| `--rebuild-init` | rebuild the init even when present |  |
| `--score` | after the other stages, compare the run with radiosondes, stations, radar rain and the GFS and IFS forecasts, inside this command |  |
| `--sea` forecast\|start | sea temperature and sea ice during a gfs_v17 run: forecast (the default past 24 hours) follows the dated records of the source's own forecast, or GFS's for a source without them; start keeps the first hour's |  |
| `--skeb`, `--no-skeb` | stochastic kinetic-energy backscatter (Shutts 2005; Berner et al. 2009); overrides the skeb key of --stochastic |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--sppt`, `--no-sppt` | stochastically perturbed parameterization tendencies (Buizza et al. 1999; Palmer et al. 2009); overrides the sppt key of --stochastic |  |
| `--staged` | directory already holding the source's files (init-source --staged) |  |
| `--stochastic` JSON | member options; default SPPT+SKEB on for every ensemble of more than one member |  |
| `--stochastic-seed` | seed of the members' random physics (default: made from the forecast's start time, so another day draws other patterns and the same order repeats) |  |
| `--vertical-spec` | versioned vertical grid and runtime settings: a file, or a packaged declaration's name (l127-v3: the 127-level grid, lid at 66.3 km, with the wind sponge; l127-v2, lid at 45 km, stays selectable by name; packaged ... |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |
| `--wind-farms` uswtdb\|TABLE\|off | opt-in Fitch turbine drag and TKE |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--table` | alternative table (tests) |  |

## `woof hex global-cycle`

run a global row every cycle into a parent store (latest, schedule, retention, status feed).

| Option | What it does | Default |
|---|---|---|
| `--accept-licence` LICENCE | research-only model opt-in naming each exact code/weight licence |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--cache-dir` | mesh and static cache (default $WOOF_HEX_GLOBAL_CACHE, else $XDG_CACHE_HOME/gpuwm-hex/global, else ~/.cache/gpuwm-hex/global) |  |
| `--cards-per-member` N\|auto | cards one member runs on (the forecast door's same-host ranks; default auto: 1 when a member fits one card, else the fewest cards whose per-rank price fits) |  |
| `--chemistry-config` | N-species chemistry transport configuration, forwarded to forecast |  |
| `--cycle` | required (except with --list): YYYY-MM-DDTHH, the init cycle; or latest: the source's newest due cycle, waited for until it posts (see --max-wait-minutes) | latest |
| `--devices` D0,D1,... | cards to run on (default: the free cards that pay for themselves, about 65,000 columns each, more where only that holds the run); one card (--devices 1) runs the forecast alone on that card, two or more split it into ... |  |
| `--earth2-input` DIR | for a generated --source (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder (`woof fetch --source earth2-\<model>`) every start reads in place, with no inference (--members k reads member k) |  |
| `--ensemble-percentiles` | experimental, off by default: with --members, draw the ensemble maps with the 10th, 25th, 50th (median), 75th and 90th percentiles across the members of precipitation, 10 m wind and gust (products --ensemble ... |  |
| `--export-field-set` surface\|full | which fields the export stage writes: surface, or full with the pressure levels | surface |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--forever` | keep the source's schedule: run each cycle as it posts (default: one cycle) |  |
| `--from-last-hour` | start from the source's LAST forecast hour for --cycle (IFS HRES 00/12Z: 360 h) and run --hours on: the hours past the source are a free run of our own model, and the receipt says so |  |
| `--geog` | WPS_GEOG root for the static (default: rw_mpas_static's own, which `woof fetch-geog` stages) |  |
| `--grib2` | also write GRIB2: one wrfsfc and one wrfprs file a valid time, with a manifest, by the engine's exporter (`woof export-grib2`) in the export stage |  |
| `--history-every-minutes` | minutes between history frames |  |
| `--hours` | forecast length (default: the row's) |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init-jobs` N\|auto | member inits built at once (default auto: one per four cores, bounded by host RAM) |  |
| `--keep` | finished cycles kept in the store (default 4) |  |
| `--lagged` | earlier source-cycle offsets in hours, e.g. 0,6,12,18; Cartesian product with --members |  |
| `--lead-hours` H | start from this forecast hour of --cycle (a forecast source's own cadence, e.g. GFS 2026-10-23T18 --lead-hours 348); the run's start is cycle + H |  |
| `--max-wait-minutes` | with --cycle latest: how long past its due time to wait for the newest due cycle to post before refusing (default 120) |  |
| `--member` | one member of an ensemble source (e.g. gefs) |  |
| `--members` SPEC | source members, or generated stochastic identities for a deterministic source, e.g. 1-30: each member's init, then the members resident on the card in groups (see --members-per-card) |  |
| `--members-per-card` N\|auto | resident members per group, 1 or more; the card's priced memory refuses what does not fit (default: the co-tenancy table's limit, capped by what the card's memory holds) |  |
| `--memory-margin` FRACTION | passed to the forecast door: the share over a one-card MPAS-route run's peak kept free (default 0.10); lower only to run a mesh that fills its card, with a warning |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--observation-config` | observation scorecard overrides (the region stays the row's) |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--physics-row` | override the row's physics arm: mpas (MPAS-A's suite by mesh; the arm under gfs_v17, the default of a global run from a gfs_v17 start source), arwen, morrison |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--poll-seconds` | with --cycle latest: seconds between checks while waiting (default 60) |  |
| `--prepare-ahead`, `--no-prepare-ahead` | with --members, each member's forecast starts as soon as its own start (and a region's boundaries) is written, while the other members are still being prepared (default on; groups form from the members ready, and the ... |  |
| `--rerun` | run a cycle again even when the store has it done |  |
| `--row` | required (except with --list): a row of data/global-runs.v1.json (see --list) |  |
| `--sea` forecast\|start | sea temperature and sea ice during a gfs_v17 run: forecast (the default past 24 hours) follows the dated records of the source's own forecast, or GFS's for a source without them; start keeps the first hour's |  |
| `--skeb`, `--no-skeb` | stochastic kinetic-energy backscatter (Shutts 2005; Berner et al. 2009); overrides the skeb key of --stochastic |  |
| `--skip` STAGE | leave one stage of woof hex global out, repeatable |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--source` | init-source row (default gfs; see init-source --list) |  |
| `--sppt`, `--no-sppt` | stochastically perturbed parameterization tendencies (Buizza et al. 1999; Palmer et al. 2009); overrides the sppt key of --stochastic |  |
| `--staged` | directory already holding the source's files (init-source --staged) |  |
| `--stochastic` JSON | member options; default SPPT+SKEB on for every ensemble of more than one member |  |
| `--stochastic-seed` | seed of the members' random physics (default: made from the forecast's start time, so another day draws other patterns and the same order repeats) |  |
| `--store` | the parent store root (STORE/\<row>/...) |  |
| `--vertical-spec` | versioned vertical grid and runtime settings: a file, or a packaged declaration's name (l127-v3: the 127-level grid, lid at 66.3 km, with the wind sponge; l127-v2, lid at 45 km, stays selectable by name; packaged ... |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |
| `--wind-farms` uswtdb\|TABLE\|off | opt-in Fitch turbine drag and TKE |  |
| `--work-dir` | required (except with --list): the run folder (mesh link, start, forecast, maps) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--table` | alternative table (tests) |  |

## `woof hex globe`

a hex run to a globe in one command: keep its store if it has none, then draw its data tiles (cell for cell, with the mesh's cell file); --follow does both hour by hour while the forecast runs.

| Option | What it does | Default |
|---|---|---|
| `--again` | draw again the hours that are already whole in the folder (default: an hour drawn from the same store hour, products and renderer is left as it is) |  |
| `--basemap-dir` DIR | folder of the map outlines (default: the installed ones) |  |
| `--case` | the case folder or file the command reads |  |
| `--centre-read` | experimental: write each fine area only down to the level whose texel is under 0.707 of its smallest cell, which is all a page that reads each cell at its centre (run.cells) needs; smaller tiles (about 40 % of an hour's ... |  |
| `--columns` | also write the level planes' column companion (cross sections and native soundings read it): about 0.8 GB an hour at 20 km, 127 levels, so off by default |  |
| `--cpu-threads` | cores to draw on (default: all this process may use); one renderer start takes 4 |  |
| `--default-layer` SLUG | the product a page opens this run on (the manifest's run.defaultLayer; default none, or the profile's) |  |
| `--follow` | the forecast is still running: keep and tile each hour as it is written; an hour appears on the globe once it is whole |  |
| `--forecast-done` FILE | with --follow: the forecast has ended once FILE exists |  |
| `--forecast-pid` PID | with --follow: the forecast's process; the follow ends once it has ended and its last hour is whole |  |
| `--heavy` | allow the heavy products (the ECAPE family) |  |
| `--hours` | without --follow: hours to tile (default all) |  |
| `--idle-minutes` | with --follow: stop when no new hour has come for this long (default 360) |  |
| `--init` FILE | the initial-condition file |  |
| `--keep-route` frame\|views-all\|keep | how each view-hour is kept (default views-all: one converter call an hour for every view, from one read of the history, then an import a view; frame where the converter predates --views, said in the log; frame: a ... |  |
| `--landmask` FILE | with --levels: the run's static or init file, for the soil layers' land mask |  |
| `--levels` FIELDS | also write the native model levels (all, demo or a,b,...): every 3-D field on every model level, cell for cell, into the same folder; a lot of bytes (about 1.9 GB an hour at 20 km, 127 levels), so off by default |  |
| `--levels-from` DIR | with --levels: the folder holding the history frames (default RUN) |  |
| `--mesh` FILE | the mesh's grid file, when the run's receipt does not name it |  |
| `--no-cell-centres` | do not write cells.wcc (the mesh's cell centres, named in the manifest as run.cells: the page draws each cell to its own edge with it) |  |
| `--no-cells` | draw a hex store's tiles bilinearly from its grids, as before (not cell for cell), with no cells.wcc |  |
| `--no-keep` | with --follow: the store is being kept by another process (the forecast door's own keeper); only tile it |  |
| `--out` DIR | the tile folder, as the site reads it |  |
| `--products` | comma-separated slugs (default: every product of the renderer's table every view draws) |  |
| `--profile` NAME | a named globe product profile (data/globe-profiles.v1.json): draw exactly its products and open the run on its default layer; globe-demo is the published 20 km demo set |  |
| `--record-all` | keep every plane the importer can make (the 'all' keep profile, every store's set before 27 Nov 2026); default: the 'globe' profile, every plane the globe's tiles, soundings, product recipes and hex's own var: maps read ... |  |
| `--remap` cells\|product | how a new store takes the mesh's fields: cells (the default: each cell's own value) or product (interpolated) |  |
| `--run-id` | the manifest's run id (default hex-\<case>) |  |
| `--run-name` | the manifest's run name (default the store's label) |  |
| `--simulation-start` YYYY-MM-DD_HH:MM:SS | start time of the forecast, YYYY-MM-DD_HH:MM:SS (default: read from the run) |  |
| `--store-out` DIR | the case folder to keep store/ in (default \<RUN>/products/\<case>) |  |
| `--tiles-root` DIR | in place of --out: the site's folder of tile folders; the run goes to DIR/\<YYYYMMDDHH of its start>, the name the site lists it by |  |
| `--until-hour` | with --follow: stop once this hour is whole |  |
| `--zgrid` FILE | with --levels: the run's zgrid (its init.nc, or a file holding zgrid) for the level heights; default RUN/meta/zgrid*.nc or init.nc, else worked out hydrostatically |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--columns-exe` FILE | rw_mpas_columns (default: beside the level writer) |  |
| `--convert-exe` FILE | another build of rw_mpas_convert, the grid converter |  |
| `--keep-work` | (for this command's own helpers) |  |
| `--levels-exe` FILE | rw_mpas_levels (default: beside rw_wxtiles) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--poll-seconds` | (for this command's own helpers) | 30.0 |
| `--renderer-exe` FILE | another build of the map renderer |  |
| `--tiles-exe` FILE | rw_wxtiles (default: beside the renderer) |  |

## `woof hex globe-check`

the publish gate of a globe tile folder: decode every plane as the page does and refuse blank fills and missing hours before upload; with the bucket's listing, refuse a published key that would get new bytes, and after upload a file whose checksum differs or a key the manifest names that is not there.

| Option | What it does | Default |
|---|---|---|
| `--hours` | hours that must be in the folder: all (default: the manifest's), 6, 0-24, f006,f012 |  |
| `--plan` FILE | when the check passes, write the upload order here: the files to send, the manifest last (removed when it refuses) |  |
| `--prefix` | cut from each key of a JSON listing (default: its 'prefix') |  |
| `--profile` NAME | the folder must list exactly this globe profile's products and open on its layer |  |
| `--published` LISTING | what the bucket holds under the run's prefix: a stand-in directory, or a JSON listing (S3 Contents rows with Key, ETag and Size, or key -> [etag, size]) |  |
| `--stage` before\|files\|after | before (default): the folder, and with --published no changed key; files: after the files are sent, every one but the manifest is in the bucket with its MD5; after: after the manifest, the manifest too and every key it ... |  |
| `--workers` | decoding processes (default: every core) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex globe-store`

experimental: write a finished hex run's globe store (every field in a frame, every level and hour, rw-store's native-mesh layout, the store the globe page reads) with the engine's own writer.

| Common option | What it does | Default |
|---|---|---|
| `--out` STORE_DIR | the store folder: run.json, mesh-*.rwm, hours/*.rwm (validate/ beside, not for upload) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--again` | write again hours run.json already lists |  |
| `--check` | also check every hour file against its frame (rw_mpas_store check: every field, level and cell within half its step) |  |
| `--cpu-threads` | the writer's threads (default every core) |  |
| `--forecast-hours` | the forecast's length, when no receipt states it (default: its receipt, else the last frame's hour) |  |
| `--hours` | hours: all, 6, 0-12, f006,f012 (default all) |  |
| `--init` FILE | the init the run started from, for its level heights and terrain (default: the run's meta/zgrid.nc, else on the MPAS route the init its receipt names) |  |
| `--limited-area` auto\|none\|S,W,N,E | a limited-area run's box in degrees; auto (default) reads it from a mesh with boundary rings (bdyMaskCell), none for a global run |  |
| `--mesh` FILE | the mesh's grid file, when no static file is found |  |
| `--name` | the run's caption in run.json (default 'Run \<id>') |  |
| `--no-durable-marks` | take frames with no durable mark (a finished run written without them) |  |
| `--previews` | experimental: also write the store's low-detail level (rw_store_preview) into STORE_DIR/previews for every whole hour without one, and check it, so the page draws a whole-Earth first picture before the whole map is read |  |
| `--run-id` | the run's id in run.json (default the start as YYYYMMDDHH) |  |
| `--simulation-start` YYYY-MM-DD_HH:MM:SS | the run's start (default: its receipt's, else its first frame) |  |
| `--static` FILE | the mesh's static file (geometry and land mask; default the run's own) |  |
| `--top-level` | the level the page opens on |  |
| `--zgrid` FILE | a file holding the run's zgrid and ter |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--store-exe` FILE | rw_mpas_store (default: the bundled one) |  |
| `--store-mesh-exe` FILE | rw_store_mesh (default: the bundled one) |  |
| `--store-preview-exe` FILE | rw_store_preview, for --previews (default: the bundled one) |  |

## `woof hex hillclimb`

EXPERIMENTAL: a gfs_v17 60 km benchmark an AI agent climbs (options, recipes, runs, scores, gradients).

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex hillclimb batch`

EXPERIMENTAL: preview or run matched dev cases in parallel waves.

| Common option | What it does | Default |
|---|---|---|
| `--cases` | dev or an ordered comma-separated dev list | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--devices` | dedicated card ordinals separated by commas, without a pool |  |
| `--execute` | actually run missing jobs (default preview) |  |
| `--like` | preview using this stored trial's engine and card |  |
| `--max-new` | maximum new recipe-case jobs per invocation |  |
| `--min-pairs` | minimum pairs before optional dropping (>=2) | 3 |
| `--root` | benchmark root |  |
| `--stop-below` | drop if paired pooled 90% upper end falls below this gain |  |
| `--store` | case library | hillclimb/trials |
| `--wave` | complete cases per decision, in the supplied order | 1 |
| `--work` | new bench run folders | hillclimb/batch |
| `--workers` | concurrent processes, one pool lease per forecast | 1 |

## `woof hex hillclimb bench cases`

list the frozen cases.

| Option | What it does | Default |
|---|---|---|
| `--json` | print JSON for a program instead of text |  |
| `--root` | the bench root (frozen cases, truth, references) |  |
| `--split` dev\|test\|all | which part of the benchmark cases | all |

## `woof hex hillclimb bench fetch`

build the cases' starts, truth packs and GFS references, all hashed.

| Option | What it does | Default |
|---|---|---|
| `--cases` | which benchmark cases, comma separated, or all | all |
| `--jobs` | how many work side by side | 4 |
| `--root` | the bench root (frozen cases, truth, references) |  |
| `--what` start\|truth\|refs\|all | which files to download | all |

## `woof hex hillclimb bench manifest`

write the input manifest (--freeze: into the package).

| Option | What it does | Default |
|---|---|---|
| `--freeze` | write the manifest as the fixed one |  |
| `--root` | the bench root (frozen cases, truth, references) |  |

## `woof hex hillclimb bench reduce`

reduce again a run folder's kept history against the current truth.

| Option | What it does | Default |
|---|---|---|
| `--keep-output` | keep the forecast's output after scoring |  |
| `--root` | the bench root (frozen cases, truth, references) |  |

## `woof hex hillclimb bench reference`

score a reference row (gfs: NOAA's own forecasts).

| Common option | What it does | Default |
|---|---|---|
| `--out` | folder or file the result is written to | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--final` | mark the reference as final |  |
| `--root` | the bench root (frozen cases, truth, references) |  |
| `--split` | which part of the benchmark cases | dev |

## `woof hex hillclimb bench run`

run a recipe on frozen dev cases and score it (writes receipt.json).

| Common option | What it does | Default |
|---|---|---|
| `--out` | folder or file the result is written to | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--cases` | which benchmark cases, comma separated, or all | dev |
| `--keep-output` | keep the history files (deleted once reduced) |  |
| `--no-score` | run the cases and do not score them |  |
| `--root` | the bench root (frozen cases, truth, references) |  |
| `--workers` | concurrent cases on a homogeneous forecast pool | 1 |

## `woof hex hillclimb bench score`

score a run folder by the fixed rules (writes receipt.json).

| Option | What it does | Default |
|---|---|---|
| `--json` | print JSON for a program instead of text |  |
| `--root` | the bench root (frozen cases, truth, references) |  |
| `--select` | JSON filter of the components, e.g. {"var": "mslp"} |  |

## `woof hex hillclimb bench submit`

the one final submission: run and score the locked test set.

| Common option | What it does | Default |
|---|---|---|
| `--out` | folder or file the result is written to | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--keep-output` | keep the forecast's output after scoring |  |
| `--preflight` DEV_CASE | rehearse submission on one fresh dev forecast, without opening the locked split or consuming a submission |  |
| `--root` | the bench root (frozen cases, truth, references) |  |
| `--workers` | concurrent cases on a homogeneous forecast pool | 1 |

## `woof hex hillclimb bench tolerance`

measure the cross-card tolerance from receipts on two card classes.

| Common option | What it does | Default |
|---|---|---|
| `--out` | folder or file the result is written to | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--factor` | how many times the reruns' own scatter counts as a real difference | 3.0 |
| `--root` | the bench root (frozen cases, truth, references) |  |

## `woof hex hillclimb compare`

EXPERIMENTAL: paired dev scores, weighted terms and field changes.

| Option | What it does | Default |
|---|---|---|
| `--components` | include all matched field rows, or give filters |  |
| `--family` | include matched components with this family |  |
| `--lead-h` | include matched components with this lead_h |  |
| `--metric` | include matched components with this metric |  |
| `--region` | include matched components with this region |  |
| `--threshold-mm` | include matched components with this threshold_mm |  |
| `--truth` | include matched components with this truth |  |
| `--var` | include matched components with this var |  |

## `woof hex hillclimb edit`

EXPERIMENTAL: physically balanced state edits run as members beside an unedited control, with difference maps, a numbers table and a receipt.

| Option | What it does | Default |
|---|---|---|
| `--check` | validate the edit set and plan the base; build, download and run nothing |  |
| `--devices` D0,D1,... | cards (indices within CUDA_VISIBLE_DEVICES) the members are spread over, one forecast per card at a time (default: the spec's devices, else the visible card) |  |
| `--forecast-prefix` 'CMD ...' | a command each forecast runs under, e.g. a card queue's lease command ending in --; {member} is replaced by the member's name |  |
| `--keep-history` yes\|no | keep each forecast's history after the products (default yes) |  |
| `--members` NAME,... | run only these members (the control always runs) |  |
| `--no-noise` | run no noise twin (the control's start one float32 ulp apart in one value, run by default beside two or more members to mark differences within noise) |  |
| `--no-products` | run the forecasts and the balance check only |  |
| `--one-lease` 'CMD ...' | run every forecast back to back inside one run of this command (a card queue's lease command ending in --), so they ask for the card once; an aim's gradient and the first hour of a mesh-plan base run before them, each ... |  |
| `--out` RUN | the run folder |  |
| `--print-schema` | print the edit set's JSON Schema and exit |  |
| `--products-only` | draw the products of --out, whose forecasts have run, and rewrite its receipt |  |
| `--spec` EDITS.json | the edit set (gpuwm-hex.hillclimb-edit-set/v1; --print-schema prints its JSON Schema) |  |

## `woof hex hillclimb fast prepare`

check the hex-era5-v1 archive and stage 2016 and 2017 once (CPU, zarr 3).

| Option | What it does | Default |
|---|---|---|
| `--cache` | empty output folder for the 120 km screen | required |

## `woof hex hillclimb fast run`

fit a column network and report four-member fair CRPS on 2017.

| Common option | What it does | Default |
|---|---|---|
| `--cache` | output of fast prepare (default: None) | required |
| `--out` | new weights, manifest, recipe and receipt folder (default: None) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--batch` | full native windows per update, 1 through 8 (default: 4) |  |
| `--compile` | compile the training loss inside the wall budget (default: False) |  |
| `--curriculum`, `--no-curriculum` | grow from 6 to 12 to 24 h (default: True) |  |
| `--decay` | AdamW weight decay (default: 0.01) |  |
| `--lr` | AdamW learning rate (default: 0.001) |  |
| `--minutes` 5\|15 | wall budget after admission (default: 5) |  |
| `--penalty` | regularize the squared local response in noise units (default: 0.01) |  |
| `--precision` fp32\|bf16 | training matmuls only |  |
| `--root` | benchmark root for weights registration (default: None) |  |
| `--seed` | initialization, minibatches and training noise (default: 20261120) |  |
| `--store` | local history shown by trials list (default: hillclimb/trials) |  |
| `--updates` | stop early after this many AdamW steps (default: 512) |  |

## `woof hex hillclimb fast sweep`

one GPU lease and wall budget for a list of independent fast trials.

| Common option | What it does | Default |
|---|---|---|
| `--cache` | output of fast prepare | required |
| `--out` | new sweep and per-trial artifact directory | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--minutes` 5\|15 | total time for the whole list | 5 |
| `--root` | model registry root |  |
| `--seed` | reset to this seed before each fit | 20261120 |
| `--store` | trial history | hillclimb/trials |

## `woof hex hillclimb grad`

param-grad on a case's start: the multipliers' gradient of a scorer component's squared bias, and the step it proposes.

| Common option | What it does | Default |
|---|---|---|
| `--case` | a dev case id | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--budget` | a limit in card-hours for the whole climb (none unless given; stored in climb.json) |  |
| `--card-seconds` | with --from: the card time that run took, counted against the climb's budget |  |
| `--chunk-cols` | physics columns a chunk (default: param-grad fits it to the card's free memory) |  |
| `--climb` | the climb folder (default ./hillclimb) |  |
| `--component` | scorer component name (default the largest \|bias\| of a temperature, humidity or pressure component) |  |
| `--from` | read param-grad output (interrupted imports use individually checked fields only) instead of running it; needs --mesh and --steps |  |
| `--max-step` | largest change of one multiplier (default 0.05) |  |
| `--mesh` x1.163842\|x1.40962 | x1.40962 (120 km), a coarse direction, or x1.163842 (60 km) with --from; default by the card's memory |  |
| `--no-lease` | run on the visible card without the pool runner |  |
| `--steps` | window steps (default 2, the documented example's) |  |

## `woof hex hillclimb investigate approve`

approve a plan as shown, with a cheaper alternative, or with edited values.

| Common option | What it does | Default |
|---|---|---|
| `--by` | who approves (a person, or the supervising agent's name) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--budget-min` | largest card time to approve, minutes |  |
| `--choose` | an alternative's id |  |
| `--json` | print JSON for a program instead of text |  |
| `--set` KEY=VALUE | edit a plan value (JSON value) |  |

## `woof hex hillclimb investigate plan`

plan a question (nothing runs): steps, commands, quote, stated test.

| Option | What it does | Default |
|---|---|---|
| `--at` | LAT,LON of the feature (for 'this low') |  |
| `--box` | S,N,W,E region |  |
| `--card-class` | plan for this card class (24gb, 32gb, 48gb, 80gb, 96gb) instead of the card in this machine |  |
| `--cycle` | YYYY-MM-DDTHH: the case's start (default: the session's, else the newest whose lead has passed) |  |
| `--full-check` | check the gradient field by field, on ten sizes for the temperature (about 36 runs of the window); without it one direction over every field is checked, in 9 to 11 runs |  |
| `--json` | print JSON |  |
| `--kind` | the playbook kind, instead of reading it from the words (cause, start, forecast) |  |
| `--lead-h` | the lead the question is about, hours |  |
| `--measure` | what the question is about, instead of reading it from the words (low_depth, rain_box) |  |
| `--other-sources` | other starts to compare, comma separated (ifs, aifs, icon, gefs:N) |  |
| `--products` | also draw the run's standard product set (thousands of maps; about 23 min for a 72 h 60 km run) |  |
| `--radius-km` | with --at: how far from it to look |  |
| `--session` | session folder (default $WOOF_HEX_ASK_SESSION or ./hex-session); later questions in it reuse its runs |  |
| `--source` | the case's start (an init-source row; default gfs) |  |
| `--template` | the template, instead of reading it from the words |  |

## `woof hex hillclimb investigate propose`

write a recipe proposal for the bench from an investigation's finding.

| Option | What it does | Default |
|---|---|---|
| `--out` | folder or file the result is written to |  |

## `woof hex hillclimb investigate report`

print a question's evidence report.

| Option | What it does | Default |
|---|---|---|
| `--json` | print JSON for a program instead of text |  |

## `woof hex hillclimb investigate run`

run an approved plan under its budget and write the evidence report.

| Option | What it does | Default |
|---|---|---|
| `--autonomous` | the budget is the approval (an agent on its own) |  |
| `--budget-min` | hard budget, minutes: a step that would pass it is not started, and a running one is stopped |  |
| `--card-runner` | command prefix for card steps, with {name} {vram} {host} {est} (default $WOOF_HEX_POOL_RUN; unset, the visible card) |  |
| `--dry-run` | print the commands, run nothing |  |
| `--follow-ups` | follow-up questions an autonomous run may chain (default 1) |  |
| `--json` | print JSON for a program instead of text |  |
| `--redo` KIND | with --resume: run the steps of this kind again (e.g. maps) |  |
| `--resume` | continue a run that failed or met its budget: the steps it finished are not run again |  |
| `--until` KIND | stop before the first step of this kind (status paused; --resume continues) |  |

## `woof hex hillclimb investigate session`

a session's case, questions and cached runs; --adopt takes in a global run folder.

| Option | What it does | Default |
|---|---|---|
| `--adopt` RUN_DIR | a finished investigation folder this session may read (repeatable) |  |
| `--session` | name of the session |  |

## `woof hex hillclimb investigate templates`

the playbook: kinds of question and the experiment each gets.

| Option | What it does | Default |
|---|---|---|
| `--json` | print JSON for a program instead of text |  |

## `woof hex hillclimb maps`

EXPERIMENTAL: paired dev maps from reduced runs, no forecast or GPU.

| Common option | What it does | Default |
|---|---|---|
| `--case` | common dev case | required |
| `--out` | map directory | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--bounds` | west,east,south,north in degrees | -180,180,-89,89 |
| `--difference-span` | symmetric difference scale in display units |  |
| `--leads` | forecast hours to draw | [72, 120] |
| `--root` | benchmark root |  |
| `--truth` era5\|gfs-analysis | the analysis the maps are compared with | era5 |
| `--var` z500\|t850\|mslp | the field to draw | z500 |

## `woof hex hillclimb moves bracket`

baseline recipe to perturb both ways.

| Common option | What it does | Default |
|---|---|---|
| `--option` | settable float, for example mult.qv | required |
| `--step` | positive half width, never clipped | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--out` | also write canonical recipes to this directory |  |

## `woof hex hillclimb moves combine`

baseline and two or more disjoint recipe files.

| Option | What it does | Default |
|---|---|---|
| `--out` | also write canonical recipes to this directory |  |

## `woof hex hillclimb moves interaction`

four matched trial ids in order base, A, B, combination.

| Option | What it does | Default |
|---|---|---|
| `--cases` | explicit common dev subset |  |
| `--store` | dev trial library | hillclimb/trials |

## `woof hex hillclimb moves slope`

two matched trial ids differing in one float.

| Option | What it does | Default |
|---|---|---|
| `--cases` | explicit common dev subset |  |
| `--store` | dev trial library | hillclimb/trials |

## `woof hex hillclimb options`

the option catalogue: every engine option, what the bench allows, its range, cost, conflicts and gradient.

| Option | What it does | Default |
|---|---|---|
| `--allowed` | only options a recipe may set |  |
| `--gradient` | only options with a gradient |  |
| `--id` | one option id (e.g. forecast.dt, mult.theta, env.GPUWM_FWD_SPEED) |  |
| `--json` | print the rows as JSON |  |

## `woof hex hillclimb propose`

the next recipe to try (the default first, then gradient steps and single moves from the incumbent).

| Option | What it does | Default |
|---|---|---|
| `--budget` | a limit in card-hours for the whole climb (none unless given; stored in climb.json) |  |
| `--climb` | the climb folder (default ./hillclimb) |  |
| `--out` | write the recipe here as well |  |

## `woof hex hillclimb register`

verify a training manifest and register its weights by content hash.

| Option | What it does | Default |
|---|---|---|
| `--root` | benchmark root |  |

## `woof hex hillclimb run`

run a recipe on dev cases through the pool, score it, write its receipt.

| Option | What it does | Default |
|---|---|---|
| `--budget` | a limit in card-hours for the whole climb (none unless given; stored in climb.json) |  |
| `--cases` | dev (default) or dev case ids, comma separated; test is refused |  |
| `--climb` | the climb folder (default ./hillclimb) |  |
| `--devices` | card ordinals for the forecasts |  |
| `--keep-output` | keep the forecast output (deleted by default once the receipt holds its SHA-256) |  |
| `--no-lease` | run on the visible card without the pool runner |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--inside-lease` | (for this command's own helpers) |  |

## `woof hex hillclimb schema`

the recipe JSON Schema (and, with --out, the catalogue beside it).

| Option | What it does | Default |
|---|---|---|
| `--out` | directory to write recipe.schema.v1.json and options.v1.json into |  |

## `woof hex hillclimb score`

the climb's scores, or one recipe's (from its receipt).

| Option | What it does | Default |
|---|---|---|
| `--budget` | a limit in card-hours for the whole climb (none unless given; stored in climb.json) |  |
| `--card-seconds` | with --run-dirs: the card time they took, counted against the climb's budget |  |
| `--climb` | the climb folder (default ./hillclimb) |  |
| `--recipe` | with --run-dirs: the recipe JSON those folders ran |  |
| `--rescore` | with RECIPE_ID: score again from the folders its last run recorded (once the scorer's references are frozen) |  |
| `--run-dirs` | score folders made elsewhere (`hillclimb bench run` on another card): CASE=DIR,CASE=DIR; with --recipe |  |

## `woof hex hillclimb screen`

EXPERIMENTAL: check short leads and fewer cases against five-day rankings.

| Option | What it does | Default |
|---|---|---|
| `--cases` | comma-separated matched dev cases for the five-day target |  |
| `--fast` | compare cached 120 km skill with confirmed 60 km rankings and sign reversals |  |
| `--leads` | prefix hours, multiples of 12 | [24, 48, 72, 96] |
| `--screen-cases` | cases to use for the screen only (default all target cases) |  |
| `--store` | trial library | hillclimb/trials |

## `woof hex hillclimb status`

budget, incumbent, stop rule and history.

| Option | What it does | Default |
|---|---|---|
| `--budget` | a limit in card-hours for the whole climb (none unless given; stored in climb.json) |  |
| `--climb` | the climb folder (default ./hillclimb) |  |
| `--json` | print JSON for a program instead of text |  |

## `woof hex hillclimb tools`

the agent tool manifest (MCP style).

| Option | What it does | Default |
|---|---|---|
| `--json` | print JSON for a program instead of text |  |

## `woof hex hillclimb train`

EXPERIMENTAL: train a bounded column network through the 60 km adjoint.

| Common option | What it does | Default |
|---|---|---|
| `--cases` | comma-separated frozen dev cases | required |
| `--out` | new output directory | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--duration-steps` | initial steps to correct in training and forecast, 0 for all |  |
| `--learning-rate` | Adam step size | 0.001 |
| `--plan` | check metadata only, use no card |  |
| `--root` | benchmark root with prepared starts |  |
| `--seed` | column initialization seed | 20261120 |
| `--steps` | 360 s steps in each native reverse | 1 |

## `woof hex hillclimb trials add`

check sealed bench runs and cache each case without the forecast files.

| Option | What it does | Default |
|---|---|---|
| `--root` | bench root with frozen truth packs |  |
| `--store` | dev trial library (default hillclimb/trials) |  |

## `woof hex hillclimb trials list`

show regular scores and matching fast trajectory trials.

| Option | What it does | Default |
|---|---|---|
| `--store` | dev trial library (default hillclimb/trials) |  |

## `woof hex hillclimb trials pair`

recompute the paired composite and its interval on matched cases.

| Option | What it does | Default |
|---|---|---|
| `--cases` | explicit dev subset, comma separated (default identical sets) |  |
| `--store` | dev trial library (default hillclimb/trials) |  |

## `woof hex hillclimb validate`

check a recipe against the catalogue (exit 3 with every refusal).

| Option | What it does | Default |
|---|---|---|
| `--json` | also print the argv and environment it runs with |  |
| `--root` | benchmark root containing registered models |  |

## `woof hex hillclimb verify`

EXPERIMENTAL: re-run a hillclimb receipt and check it.

| Option | What it does | Default |
|---|---|---|
| `--cases` | comma-separated case ids (default: every case of the receipt) |  |
| `--out` | folder or file the result is written to |  |
| `--reuse-run` | a bench run folder of the same recipe on this machine whose cases count as the re-run |  |
| `--root` | the bench root (frozen cases, truth, references) |  |

## `woof hex init`

build MPAS initial conditions with native-free vertical construction or explicit capsule compatibility.

| Option | What it does | Default |
|---|---|---|
| `--boundary-recipe` default\|noaa | boundary hydrometeors by parent model (default: the producer's existing recipe); noaa follows exrrfs_lbc.sh and can produce edge echoes with GFS |  |
| `--capsule` | explicit compatibility-only native init-class capsule |  |
| `--coef-3rd-order` | config_coef_3rd_order |  |
| `--condensate-balance` yes\|no | include cloud, rain, ice, snow and graupel in the final hydrostatic balance at the source's lowest pressure (default yes; no under strict numerics, where the init is the producer's own, as MPAS-A and NOAA's RRFS fork ... |  |
| `--deep-soil-donor` | the deep-soil donor's source id, for the receipt |  |
| `--deep-soil-keep-above-m` M | the source row's deep-soil donor: levels below this depth carry the donor's moisture, moved onto the init's land-model hydraulics by relative wetness; levels above are kept |  |
| `--deep-soil-model` | the deep-soil donor's soil model (a row of woof's land-state table, e.g. noah) |  |
| `--deep-soil-moisture` reproduce-fortran\|corrected | how the deep soil moisture is made: as the Fortran does, or with its defect mended |  |
| `--deep-soil-temperature` era5\|islscp-i | deep-soil temperature of a fork static built here (default era5: soiltemp_era5_1deg, permissive; islscp-i is NOAA's soiltemp_1deg, licence unclear, selected by name only) |  |
| `--extrap-airtemp` constant\|linear\|lapse-rate | config_extrap_airtemp |  |
| `--first-guess-hydrometeors` yes\|no | start from the first guess's own hydrometeors (QC QR QI QS QG) and numbers (QNC QNI QNR) when it carries them (default yes; no under strict numerics, where the init is MPAS-A v8.4.2 case 7's, which reads none) |  |
| `--frac-seaice` yes\|no | config_frac_seaice |  |
| `--geog` | WPS geography root: builds the suite's own static when --static lacks its fields, and the GSL drag statistics when it holds topo_ugwp_30s and topo_ugwp_2.5m |  |
| `--grid` | grid file; required in native-free mode |  |
| `--land-surface` noah\|noahmp\|ruc | target soil geometry; defaults to the physics suite, or Noah |  |
| `--landuse-table` | config_landuse_data |  |
| `--lbc-dir` | where lbc.*.nc go (default: beside --out) |  |
| `--lbc-met` TIME=MET | a boundary time and its WPS intermediate (repeat per hour); writes lbc.*.nc |  |
| `--masked-skintemp` yes\|no | interpolate skin temperature (and so sst) to water cells from water source points and to land cells from land points, the WPS rule (default yes; no under strict numerics, where the init is MPAS-A v8.4.2 case 7's ... |  |
| `--met` | WPS intermediate file, or a directory holding exactly one |  |
| `--nfglevels` | config_nfglevels |  |
| `--nfgsoillevels` | config_nfgsoillevels |  |
| `--out` | init NetCDF to write |  |
| `--physics` KEY=VALUE | a single scheme choice over a WOOF-ArWen-route suite, repeatable, as the forecast door takes it (config_microp_scheme=mp_nssl2m): the init carries the chosen scheme's species and soil levels instead of the suite's own |  |
| `--physics-pin-set` | source pin set of the suite route whose producer initializes this case |  |
| `--physics-profile` | profile initialization row, including verified monthly aerosols |  |
| `--physics-suite` | initialize this suite's soil and complete species row |  |
| `--receipt` | provenance receipt path |  |
| `--reference` | explicit compatibility-only native reference |  |
| `--rrfs-worker` | rw_mpas_init_v831 (default $WOOF_HEX_RW_MPAS_INIT_V831, then the engine ladder) |  |
| `--ruc-soil-step` corrected\|top-kept\|pull-332\|1d6e370e | how RUC's nine soil levels are made from a source's four soil layers: corrected (default) holds each layer at its middle and keeps the water of its two metres; top-kept is that without the drying of the surface to ... |  |
| `--seaice-met` | optional fractional sea-ice WPS input |  |
| `--sfc-met` | optional surface WPS input; enables config_input_sst |  |
| `--soil-contract` | explicit packaged soil hydraulic table id |  |
| `--soil-donor` | co-located native soil analysis required by the hydraulic contract |  |
| `--soil-remap` auto\|on\|off | table-selected cold soil hydraulic conversion: auto (default) applies it where its contract holds and otherwise keeps the cold-start soil, naming why; on refuses instead; off never applies it, and keeps soil water from ... |  |
| `--start-time` | YYYY-MM-DD_HH:MM:SS (config_start_time) |  |
| `--static` | generated/published static file |  |
| `--theta-adv-order` | config_theta_adv_order; must agree with vertical spec |  |
| `--tsk-seaice-threshold` | config_tsk_seaice_threshold, K |  |
| `--ugwp-oro` gsl-oro\|hex-ugwp-oro | who makes ugwp_oro_data.nc (default: the producer row's, the GSL generator) |  |
| `--use-spechumd` yes\|no | config_use_spechumd |  |
| `--vertical-artifact` | durable constructed artifact path, built fresh (default: the vertical cache) |  |
| `--vertical-cache` DIR | keep constructed vertical artifacts here between inits (default $WOOF_HEX_VERTICAL_CACHE, else $WOOF_HEX_CACHE_ROOT/vertical, else $XDG_CACHE_HOME/gpuwm-hex/vertical, else ~/.cache/gpuwm-hex/vertical; 'off' builds one ... |  |
| `--vertical-spec` | versioned JSON declaration for native-free construction |  |
| `--virtual-factor` reproduce-fortran\|consistent | the constant that turns temperature into virtual temperature: as the Fortran, or one everywhere |  |
| `--wait-for-all-boundaries` | wait for the complete series (default: start after the initial boundary pair) |  |
| `--wif-climatology` | explicit WIF dataset; missing or invalid named input refuses |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--engine` | rw_mpas_init executable (default $RW_MPAS_INIT) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--oned-underflow` preserve\|reproduce-ifx-ftz | keep the smallest numbers, or drop them as an Intel Fortran build does |  |

## `woof hex init-source`

build a hex init from any source row of the init-source table.

| Common option | What it does | Default |
|---|---|---|
| `--source` | source id or alias (see --list) |  |
| `--cycle` | YYYY-MM-DDTHH, or latest: the newest cycle the source has posted |  |
| `--grid` | the mesh's grid file |  |
| `--static` | the mesh's static file |  |
| `--out-dir` | directory for products, intermediate, init and receipt |  |
| `--lead-hours` | forecast lead from source cycle; init clock is cycle + lead |  |
| `--physics-suite` | suite initialization row |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--accept-licence` LICENCE | research-only opt-in naming each exact model code/weight licence |  |
| `--blend-core` LAT,LON,KM | with a blended source: centre and radius of the inner model's part, LAT,LON,KM |  |
| `--blend-fallback` refuse\|outside | with a blended source: refuse where the inner model has no data, or use the outer one | refuse |
| `--boundary-cycle` YYYY-MM-DDTHH | for a named blend: outside source cycle, with its lead counted to the start |  |
| `--coverage` global\|limited_area | the coverage the caller's mesh needs (default global); the regional door passes limited_area for a limited-area row on the table road (ICON-EU, ICON-D2), which a global mesh refuses |  |
| `--earth2-input` DIR | for a generated row (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder (the earth2-run.json of `woof fetch --source earth2-\<model>`, any members and length) whose frames this start reads in place, verified ... |  |
| `--from-decoded` | build the init from the products and WPS intermediate an earlier --stop-after decode of this same request wrote into --out-dir (the zoom-globe door decodes beside its mesh and static) |  |
| `--geog` | WPS geography root for a suite whose init has its own producer (hrrrv5, rrfs_*): that suite builds its own static from it when --static lacks the fields it reads |  |
| `--hex-order` | the cell order file the start is written in |  |
| `--jobs` | parallel range requests per product (default: the product's declared streams, else 3; open-data hosts throttle bursts with 503 Slow Down) |  |
| `--keep-unordered` | keep init.nc after ordering (default: removed; its digest stays in the provenance) |  |
| `--list` | print the table's rows and exit |  |
| `--max-wait-minutes` | with --cycle latest: how long past its due time to wait for the newest due cycle to post before refusing (default 120) |  |
| `--member` | ensemble member (ensemble rows only); for a named blend, the inside row's member (refs-gfs, refs-gefs: REFS m001..m005 as 1..5) |  |
| `--objects-at-once` N | objects fetched at once when each comes on one stream (DWD's ICON); default 12, at most 64 |  |
| `--order-map` | file that maps the start's cell order to another one |  |
| `--outside-init` INIT.nc | for a named blend on a limited-area mesh (conus3km): the whole mesh's init, already built with its boundaries by the regional or deck producer, used as the outside half instead of running the outside row; the inside ... |  |
| `--outside-member` N | for a named blend whose outside row is an ensemble (hrrr-gefs, refs-gefs): that row's member (GEFS 0..30); experimental |  |
| `--physics` KEY=VALUE | a single scheme choice over a WOOF-ArWen-route suite, repeatable; passed to the init |  |
| `--physics-profile` | profile initialization row, including verified monthly aerosols |  |
| `--poll-seconds` | with --cycle latest: seconds between checks while waiting (default 60) |  |
| `--remap-window` S,W,N,E | for a row remapped from an unstructured grid (ICON): remap and decode only the target points covering this window, in degrees (a region's boundary hour); for a row whose engine fetch takes an area (ERA5): fetch and ... |  |
| `--remapper` | gdt101_remap executable (rows whose source grid is unstructured) |  |
| `--soil-remap` auto\|on\|off | table-selected cold soil conversion: auto (default) applies it where its contract holds and otherwise keeps the source's own soil, naming why; on refuses instead; off retains legacy raw soil |  |
| `--source-cache` DIR | for a named blend over REFS: a fetch cache for companion objects shared between members of one cycle and lead |  |
| `--staged` | directory already holding product files by their table filename |  |
| `--start-condensate` auto\|source\|companion | for a named blend over REFS (refs-gfs, refs-gefs): auto (default) gives the REFS member, whose files carry none, the deterministic RRFS's cloud and precipitation; source leaves it dry, as published; companion is auto ... |  |
| `--stop-after` acquire\|decode\|init | end after this step |  |
| `--vertical-spec` | the vertical grid: a packaged name or a JSON file |  |
| `--writer` | met_intermediate executable |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--case-template` | a history or init file whose cell order the start is written in |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--table` | alternative table (tests) |  |

## `woof hex intermediate`

write regular lat-lon WPS intermediates from a projected regional source (HRRR) through the engine's own decoder and operator.

| Common option | What it does | Default |
|---|---|---|
| `--grib-dir` DIR | where `woof fetch --source hrrr` wrote the cycle | required |
| `--cycle` YYYY-MM-DDTHH | the cycle the files came from (UTC) | required |
| `--out-dir` DIR | folder the result is written to | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--decoder` FILE | the engine's decoder binary (default: woof's bridge ladder) |  |
| `--from-plan` JSON | derive the target box from a mesh-plan --point receipt's cull region |  |
| `--grid` MESH.nc | derive the target box from every cell of an MPAS mesh (grid, static or init file; relaxation and specified rings included), trimmed to the source |  |
| `--hours` SPEC | forecast hours to write, contiguous (default 0-3) |  |
| `--lead-hours` L | the series starts at lead L of --cycle (a time-lagged start); --hours must then run from L (default 0) |  |
| `--margin-km` KM | ground kept past the reach (default 30) |  |
| `--member` N | the member of an ensemble row (rrfs-ens: 1-5, NOAA's m001..m005), fetched by its tag and sealed into the compose |  |
| `--physics-suite` SUITE | the suite the init is for: an RRFS suite (hrrrv5, ...) reads the source's own soil nodes (RUC's nine), every other suite the interpolated Noah layers |  |
| `--point` LAT,LON | centre of the target box (with --radius-km) instead of --from-plan |  |
| `--prefix` TEXT | file prefix, ungrib style PREFIX:YYYY-MM-DD_HH (default MET) |  |
| `--radius-km` KM | half-reach of the target box around --point |  |
| `--source` ROW | a row of SOURCE_ROWS (hrrr), or any packaged woof source with a table fetch route (gem-hrdps, gem-rdps, ...), which takes the packaged road (woof.hex.packaged_intermediate) | hrrr |
| `--source-cache` DIR | a fetch cache for companion objects shared between members of one cycle and lead |  |
| `--source-parameters` | table-declared KEY=VALUE selectors |  |
| `--spacing-deg` DEG | target lat-lon spacing (default 0.025) |  |
| `--start-condensate` auto\|source\|companion | auto (default): the row's declared companion lends its cloud and precipitation when it has one (rrfs-ens, whose files carry none), else the row's own; source: as published; companion: refused when the row has none or it ... |  |
| `--storm-center` LAT,LON | vitals/tracker storm center in degrees |  |
| `--storm-merge` SOURCE | inner-core donor source; opt-in balanced initialization |  |
| `--storm-merge-grid` SOUTH,WEST,DEGREES,NX,NY | initialization lattice; background is resampled before insertion |  |
| `--storm-merge-input` FILE | a donor source file (repeatable; required with --storm-merge): the files the donor source's ordinary fetch writes |  |
| `--storm-merge-into-member` | the background is one ensemble member and the donor a deterministic core: each member takes the same inner core and keeps its own environment |  |
| `--storm-merge-perturb-member` K/N | TC-VP1: member K of an N-member ensemble takes its own balanced perturbation of the merged core (intensity, RMW, position) drawn from the packaged table |  |
| `--storm-merge-perturb-row` ROW | row of woof/data/tc/vortex_perturbation.json (default: default) |  |
| `--storm-merge-perturb-table` TABLE.json | a vortex perturbation table other than the packaged one |  |
| `--storm-merge-perturb-vitals` VITALS.json | tc-vitals/1 document (rw_tc_vitals) whose record at the initial time centres the draws |  |
| `--storm-merge-radius-km` | radius around --storm-center inside which the donor core replaces the background whole (default 150 km) |  |
| `--storm-merge-supplement` ROLE=FILE | a supplementary donor file under the role its packaged composition names (repeatable) |  |
| `--storm-merge-width-km` | width of the ring outside that radius over which the donor blends smoothly into the background (default 150 km) |  |
| `--workers` N | decoder workers, 1..13 (default 4) |  |
| `--write-hours` SPEC | of --hours, the hours whose MET files are written (default: every hour); the decoder still reads the whole --hours series |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex lbc`

build lateral boundary files with rw_mpas_lbc from hourly WPS intermediates.

| Common option | What it does | Default |
|---|---|---|
| `--grid` INIT.nc | the child's initial-conditions file (the culled init) | required |
| `--met-dir` DIR | directory of WPS intermediates, one per boundary time | required |
| `--out-dir` DIR | folder the result is written to | required |
| `--start-time` YYYY-MM-DD_HH:MM:SS | start time, YYYY-MM-DD_HH:MM:SS | required |
| `--stop-time` YYYY-MM-DD_HH:MM:SS | end time, YYYY-MM-DD_HH:MM:SS | required |
| `--nfglevels` | number of levels in the first-guess file | required |
| `--extrap-airtemp` constant\|linear\|lapse-rate | MPAS config_extrap_airtemp: how temperature is carried below the source's lowest level | required |
| `--use-spechumd` yes\|no | MPAS config_use_spechumd: take the source's specific humidity, not its relative humidity | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--boundary-recipe` default\|noaa | boundary hydrometeors by parent model (default: the producer's existing recipe); noaa follows exrrfs_lbc.sh and can produce edge echoes with GFS |  |
| `--coef-3rd-order` | MPAS config_coef_3rd_order: weight of the upwind part of third-order advection | 0.25 |
| `--first-guess-hydrometeors` yes\|no | carry the driving model's cloud water, cloud ice, rain, snow and graupel on every boundary time (default: what the start's receipt beside --grid says it took, else yes; no under strict numerics) |  |
| `--physics-mode` correct\|exact | correct (default): boundary winds extrapolate like the initial conditions (IN4), every boundary file must carry its valid time (IN5), first-guess relative humidity below 0 is read as 0 (IN6) and the driving model's ... |  |
| `--physics-pin-set` | source pin set of the suite route whose producer writes the boundaries |  |
| `--physics-suite` | the run's suite; one with an init producer row gets that producer's boundaries |  |
| `--rrfs-worker` | rw_mpas_init_v831 (default $WOOF_HEX_RW_MPAS_INIT_V831, then the engine ladder) |  |
| `--stream` | publish each hash-checked LBC hour as its MET marker lands |  |
| `--stream-interval-hours` H | with --stream: hours between the series' boundary times (default 1; 3 for a source whose boundary times are 3 h apart) |  |
| `--theta-adv-order` | MPAS config_theta_adv_order: order of the temperature's advection | 3 |
| `--wif-climatology` | TEMPO's monthly aerosol climatology when the first guess carries none |  |
| `--workers` N | rw_mpas_lbc processes writing boundary times at once (default: one per time, bounded by CPUs, 16 and half the available host memory) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--lbc-exe` FILE | another build of rw_mpas_lbc, the boundary builder |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--oned-underflow` preserve\|reproduce-ifx-ftz | keep the smallest numbers, or drop them as an Intel Fortran build does | preserve |

## `woof hex lbc-wait`

wait until every scheduled boundary file of a run's lbc folder is complete (ready receipts checked).

| Option | What it does | Default |
|---|---|---|
| `--timeout` SECONDS | the whole wait's bound (default 3600) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex levels`

write a hex run's native model levels for the globe: every 3-D field on every model level and hour, one cell-exact plane each, beside its tiles (off by default elsewhere: globe/tiles --levels).

| Option | What it does | Default |
|---|---|---|
| `--again` | write again hours that are already whole |  |
| `--columns` | also write the level planes' column companion (cross sections and native soundings read it): about 0.8 GB an hour at 20 km, 127 levels, so off by default |  |
| `--cpu-threads` | processor threads to use (default: chosen from the machine) |  |
| `--fields` | all (default), demo, or comma-separated field ids |  |
| `--follow` | write each hour as its frame lands |  |
| `--forecast-hours` | the forecast's length, when no receipt states it (the index is complete once every hour to it is whole) |  |
| `--hours` | hours: all, 6, 0-12, f006,f012 (default all) |  |
| `--idle-minutes` | with --follow: stop when no new hour has come for this long | 360.0 |
| `--landmask` FILE | the run's static or init file, for the soil layers' land mask (default: a *.static.nc in RUN/mesh, RUN/meta or RUN, or beside the mesh) |  |
| `--levels-subset` L,L,A-B | only these levels of each field (a carry-away demo set) |  |
| `--mesh` FILE | the mesh's grid file (for cells.wcc) |  |
| `--no-durable-marks` | take frames with no durable mark (a finished run written without them) |  |
| `--out` DIR | the run's tile folder |  |
| `--simulation-start` YYYY-MM-DD_HH:MM:SS | the run's start (default: its first frame) |  |
| `--tiles-root` DIR | in place of --out: the folder of tile folders; the run goes to DIR/\<YYYYMMDDHH> |  |
| `--until-hour` | with --follow: stop once this forecast hour is whole |  |
| `--zgrid` FILE | a file holding the run's zgrid |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--columns-exe` FILE | rw_mpas_columns (default: beside the level writer) |  |
| `--levels-exe` FILE | another build of rw_mpas_levels, the pressure-level program |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--poll-seconds` | (for this command's own helpers) | 30.0 |
| `--tiles-exe` FILE | another build of rw_wxtiles, the tile program |  |

## `woof hex mesh-check`

validate an MPAS mesh.

| Option | What it does | Default |
|---|---|---|
| `--grid` | the mesh's grid file |  |
| `--grid-only` | validate the grid file alone (a culled regional grid exists before its static does); any --static is not read in this mode and the receipt records static: null |  |
| `--static` | the mesh's static file |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex mesh-plan`

size a mesh before it is built, build it, and with --global-mesh run a forecast on it (`woof hex zoom` is that forecast in one short command).

| Common option | What it does | Default |
|---|---|---|
| `--point` LAT,LON | centre of the fine core; the spec is the registered 937.5 m ladder recipe moved to this point |  |
| `--fine-dx-m` M | the cell size of the fine area, in metres: any size (default 937.5) |  |
| `--radius-km` KM | how far the fine area reaches from the point (default 100) |  |
| `--global-mesh` | price/build the whole global mesh, without a limited-area cull |  |
| `--region` | products view NAME=region:CLAT,CLON,W_KM,H_KM |  |
| `--spec` | the resolution spec JSON rw_mpas_mesh would be given, or a mesh ROW (gpuwm-hex.mesh-ask/v1: background, zones, grading, globe or region; docs/mesh-rows.md), or --point, below |  |
| `--generate` | build the pair, admit it, register it as a runtime row beside it, and cull it |  |
| `--run` | with --global-mesh --generate: init-source, forecast and Rust products |  |
| `--source` | an init-source table row |  |
| `--cycle` | YYYY-MM-DDTHH, or latest: the source's newest posted cycle |  |
| `--hours` | forecast length, hours | 12.0 |
| `--out-dir` DIR | where --generate writes (required with --generate) |  |
| `--cards` N | same-host cards the forecast runs on, one rank per card (default: the --samehost-devices count, else 1); the plan prices the largest rank (on the MPAS route from the rank ledger the forecast door admits it with) and ... |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--background-fit` exact\|nearest\|finer\|coarser | with --geometry 1 only: what to do when --fine-dx-m does not halve into --background-km: move the background to the nearest, the finer or the coarser spacing that does (default exact: refuse, naming both) |  |
| `--background-km` KM | the cell size far from the fine area (default 120) |  |
| `--boundary-cycle` YYYY-MM-DDTHH | for a named blend: outside source cycle, possibly earlier than the start |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--card` | the card to size the run for: a memory size (24gb) or a card's name (rtx-3090) |  |
| `--cards-per-member` N\|auto | cards one member runs on (the forecast door's same-host ranks; default auto: 1 when a member fits one card, else the fewest cards whose per-rank price fits) |  |
| `--cull-pad-scale` X | the limited-area cut, as a multiple of the core radius (default 1.35, the measured knee) |  |
| `--earth2-input` DIR | for a generated --source (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder (`woof fetch --source earth2-\<model>`) every start reads in place, with no inference: a member's start reads that member's frames ... |  |
| `--ellipse` LAT,LON,SEMI_MAJOR_KM,SEMI_MINOR_KM[,AZIMUTH_DEG] | a drawn elliptical fine core; the azimuth is the major axis's bearing clockwise from north (default 0) |  |
| `--ensemble-percentiles` | experimental, off by default: with --members, draw the ensemble maps with the 10th, 25th, 50th (median), 75th and 90th percentiles across the members of precipitation, 10 m wind and gust (products --ensemble ... |  |
| `--fast` on\|off | the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 (docs/fast-mode.md) |  |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--from-last-hour` | with --run: start from the source's LAST forecast hour for --cycle and run --hours on (a free run of our own model past the source; the receipt says so) |  |
| `--geog` DIR | WPS_GEOG root for the static (default: woof's fetch-geog ladder) |  |
| `--geometry` {1,2} | the generator's geometry. 2 (the default) builds every spacing as asked (no halving ladder), holds the fine spacing to the outline, grows it by one rate per cell (3.7 % for the default 18-cell width) and hands out no ... |  |
| `--growth-per-cell` G | how fast the cells grow away from the fine area, as a fraction a cell (0.04 is 4 %) |  |
| `--halo-km` KM | how far beyond the cut the halo reaches (default 1600) |  |
| `--history-every-minutes` M | minutes between saved frames; must divide --hours into whole steps |  |
| `--hold-fine` | with --geometry 1 only: hold the fine spacing on the whole radius asked |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init-jobs` N\|auto | member inits built at once (default auto: one per four cores, bounded by host RAM) |  |
| `--jobs` | how many work side by side | 8 |
| `--json` | print the whole receipt instead of the report |  |
| `--lagged` | earlier source-cycle offsets in hours, e.g. 0,6,12,18; Cartesian product with --members |  |
| `--lattice` EXPERIMENT.toml | with --roster: the experiment `woof domain` wrote for the roster's regional members, whose grid every pooled hour is put on (default: the roster's own regional.domain) |  |
| `--lead-hours` H | with --run: start from this forecast hour of --cycle (a forecast source's own cadence, e.g. GFS 2026-10-23T18 --lead-hours 348); the run's start is cycle + H |  |
| `--max-wait-minutes` | with --cycle latest: how long past its due time to wait for the newest due cycle to post before refusing (default 120) |  |
| `--member` | the member of an ensemble --source (gefs 0..30); for a named blend, the inside row's member (refs-gfs, refs-gefs: REFS 1..5) |  |
| `--member-physics` SUITE[,SUITE...] | with --members: the members' physics suites, dealt in turn (hrrrv5,convection_permitting: every other member); MEMBER=SUITE gives one member its own |  |
| `--members` SPEC | source members, or generated stochastic identities for a deterministic source, e.g. 1-30: each member's init, then the members resident on the card in groups (see --members-per-card) |  |
| `--members-per-card` N\|auto | resident members per group, 1 or more; the card's priced memory refuses what does not fit (default: the co-tenancy table's limit, capped by what the card's memory holds) |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--name` TEXT | file-name stem and spec name (default: derived from the point) |  |
| `--native-subpixels` | with --generate: make MPAS-A's own static for a run in --physics-mode exact |  |
| `--no-products` | with --roster: draw no map of a member's own and no ensemble map here; the pooled ensemble is drawn from the members' pools (woof ensemble-products --members) |  |
| `--out` | write the receipt here as well |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--outside-member` N | for a named blend whose outside row is an ensemble (hrrr-gefs, refs-gefs): that row's member (GEFS 0..30); experimental |  |
| `--parent-static` | with --generate: build the geography and the vertical grid on the whole parent, so the parent row is runnable too (minutes of global geography); by default they are built on a halo around the cut and the cut's files are ... |  |
| `--physics-suite` SUITE | the physics suite the forecast will run (hrrrv5, convection_permitting, ...): the plan prices its card memory and time on it, and --run forecasts with it |  |
| `--plan-only` | price a mesh row (or the --point ladder) and stop: columns in all and in each zone, spacing percentiles, the admitted time step, card memory for 1, 2, 4 and 8 cards |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--poll-seconds` | with --cycle latest: seconds between checks while waiting (default 60) |  |
| `--prepare-ahead`, `--no-prepare-ahead` | with --members, each member's forecast starts as soon as its own start (and a region's boundaries) is written, while the other members are still being prepared (default on; groups form from the members ready, and the ... |  |
| `--prepare-only` | EXPERIMENTAL, with --roster or --members: plan, mesh, static and every member's start (a roster's perturbed starts with their checks) on this host's cores, then stop before any card is asked; RUN/ensemble.json records ... |  |
| `--ramp-cells` N | the number of cells over which the spacing doubles (with --geometry 1, the width of each ring's ramp to the next, in its own cells) |  |
| `--ramp-onset` WIDTHS | geometry 2 only: transition widths (0 to 6) over which the ramp's growth rises to its full rate, so the fine zone's line is a bend and not a corner; fewer cells that are not hexagons inside the core, a few per cent more ... |  |
| `--rim-km` KM | limited-area cut: its distance outside the core's outline (default: the pad) |  |
| `--rim-spacing-km` KM | limited-area cut: the spacing held from the end of the rings out to the cut and across the boundary rings |  |
| `--ring-cells` N | with --geometry 1 only: the flat width of each ring, in its own cells (0: none) |  |
| `--ring-factor` X | with --geometry 1 only: how many ramps of the next finer rung a ring sits outside it (default 3) |  |
| `--roster` ROSTER.json | EXPERIMENTAL, off by default: a gpuwm.roster.v1 member roster; its rows whose engine is hex run as the members of one zoom-globe ensemble (each row's start, outside run, perturbation, stochastic physics and hours; the ... |  |
| `--shape` FILE | a drawn fine core instead of --point/--radius-km: a Shape row JSON (kind polygon with vertices_deg [[lat, lon], ...], lat_lon_box or cap) or GeoJSON (Polygon, MultiPolygon, Feature, FeatureCollection; the largest outer ... |  |
| `--skeb`, `--no-skeb` | stochastic kinetic-energy backscatter (Shutts 2005; Berner et al. 2009); overrides the skeb key of --stochastic |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--source-cache` DIR | for a named blend over REFS: a companion fetch cache shared between members of one cycle and lead |  |
| `--sppt`, `--no-sppt` | stochastically perturbed parameterization tendencies (Buizza et al. 1999; Palmer et al. 2009); overrides the sppt key of --stochastic |  |
| `--staged` | folder that already holds the source's files (repeatable) |  |
| `--start-condensate` auto\|source\|companion | for a named blend over REFS: auto (default) gives the member, whose files carry none, the deterministic RRFS's cloud and precipitation; source leaves it dry, as published; companion is auto, refused when they cannot be ... |  |
| `--stochastic` JSON | member options; default SPPT+SKEB on for every ensemble of more than one member |  |
| `--stochastic-seed` | seed of the members' random physics (default: made from the forecast's start time, so another day draws other patterns and the same order repeats) |  |
| `--storm-cells` N | the whole globe's cells (default: what the card holds, the card named by --card or the one in this computer) |  |
| `--storm-count` N | the most storms given a fine area (default 8) |  |
| `--storm-dx-m` M | the cell size of the storms' fine areas, in metres (default 3000) |  |
| `--storm-guidance` FILE | read the storms from this archive (.npz: lats, lons, land_mask and the 24 h keys of woof.hex.storm_regions) instead of GFS; --storms writes the one it reads to storm-regions/storm-guidance.npz |  |
| `--storms` | find the storms of the next 24 h in the GFS run of --cycle (rain, 10 m wind and gusts, sea-level pressure, 850 hPa vorticity and CAPE), rank them toward land and give each a storm-shaped fine area, as many as ... |  |
| `--template-only` | with --global-mesh --generate: build (or fetch) only the point's cap-family rotation template, staged into WOOF_HEX_PREP_STORE_OUTBOX for an image bake; no static, no run |  |
| `--transition-factor` X | how slowly the cells grow away from the fine area, in cells: a larger number grows them slower and makes more of them (default 18: 3.7 % a cell) |  |
| `--vertical-spec` JSON | with --generate: mint the parent's native-free vertical artifact from this gpuwm-hex.vertical-spec/v1 declaration and cull it, so the cull can be initialised from a regional source |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--vram-gib` | a device budget instead of the named card's own memory |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |
| `--zone` JSON\|FILE | one more zone: {"shape": {...}, "fine_dx_m": M} (repeat) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--clobber` | replace existing output files |  |
| `--mesh-exe` | another build of rw_mpas_mesh, the mesh generator |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--source-table` | another table of sources (tests) |  |
| `--static-exe` FILE | another build of rw_mpas_static, the static builder |  |

## `woof hex mesh-rotate`

move a one-cap variable-resolution global mesh's fine cap to a new centre and build its static there.

| Common option | What it does | Default |
|---|---|---|
| `--grid` | the source global grid (MPAS grid file) | required |
| `--center-lat` | the new centre's latitude, degrees | required |
| `--center-lon` | the new centre's longitude, degrees | required |
| `--out` | the folder the rotated grid, static and receipt go in | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--concentric-tolerance` | the widest p98/p02 spacing ratio a ring about the centre may hold (default 2.0) |  |
| `--from-center` LAT,LON | the cap's centre in --grid (default: the mean direction of its finest cells) |  |
| `--geog` | WPS_GEOG root for the static (default: as mesh-plan) |  |
| `--no-static` | rotate the grid only |  |
| `--nominal-dx-m` | the finest nominal spacing the static records (default: nominalMinDc of --grid or --static, else the measured finest spacing) |  |
| `--static` | the source static: read for its nominal spacing only, never rotated (the static is built again at the new place) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--static-exe` | rw_mpas_static to use (default: the engine's) |  |

## `woof hex moving`

a moving fine region that follows a storm (follow; or check, stage, prepare, run, fixed).

| Option | What it does | Default |
|---|---|---|
| `--fast` on\|off | the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 (docs/fast-mode.md) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex moving case`

author a case from tc-tracks JSON or a best-track analysis row.

| Common option | What it does | Default |
|---|---|---|
| `--storm` | track identifier or IBTrACS SID; required for multiple tracks |  |
| `--source` | init-source row for staging | gfs |
| `--cycle` | UTC source cycle (with a track: an exact valid position) | required |
| `--hours` | forecast length, hours | 12.0 |
| `--fine-km` | fine spacing, km | 3.0 |
| `--out` | new case JSON; never overwrites a case | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--background-km` | background spacing (default: a power-of-two multiple of fine spacing, at least 48 km) |  |
| `--best-track` | best-track JSON rows/row, or IBTrACS CSV with --storm SID |  |
| `--boundary-field` dewpoint\|theta_e\|temperature | the boundary target's surface field: dewpoint (dryline), theta_e or temperature (front) | dewpoint |
| `--check-minutes` | how often the target is fixed and the region may move (default 30; 15 also works) |  |
| `--dt-seconds` | override spacing-derived step; must align all clocks |  |
| `--fine-radius-km` | radius of the fine core, km | 200.0 |
| `--from-last-hour` | start from the source's last forecast hour for this cycle (extend a run past its horizon) |  |
| `--geometry` {1,2} | the generator's geometry. 2 (the default) builds every spacing as asked (no halving ladder), holds the fine spacing to the outline, grows it by one rate per cell (3.7 % for the default 18-cell width) and hands out no ... |  |
| `--lead-hours` | start from the source's forecast at this lead: the run begins at cycle + lead |  |
| `--member` | the source's member to start from, for a source with members of its own (GEFS: 0 is the control); written as the case's init_member, which stage reads |  |
| `--object-field` | the object target's history field (default refl10cm) |  |
| `--object-threshold` | the object target's threshold |  |
| `--path` | timed points {"rows":[{"time","lat","lon"}...]} the region follows (--target path) |  |
| `--physics-arg` | forecast physics argument (repeatable) |  |
| `--point` | LAT,LON: where a setup target starts (any --target) |  |
| `--ramp-onset` WIDTHS | geometry 2 only: transition widths (0 to 6) over which the ramp's growth rises to its full rate, so the fine zone's line is a bend and not a corner; fewer cells that are not hexagons inside the core, a few per cent more ... |  |
| `--segment` | LAT,LON,LAT,LON: a dryline or front as drawn (--target boundary) |  |
| `--static-zones` FILE | experimental: fixed areas on the same globe, a JSON list of mesh-ask zones (or a mesh-ask row with zones; see docs/mesh-rows.md) at their own spacings, held in every member while the fine region follows; geometry 2 only |  |
| `--target` tc\|low\|cape-shear\|boundary\|path\|object | what the fine region follows: a tropical cyclone (tc), a surface low, the dominant CAPE x 0-6 km shear area, a dryline/front (boundary), the user's path, or a thresholded feature (object, e.g. reflectivity) | tc |
| `--target-config` | JSON merged into the case tracker block (per-target tuning) |  |
| `--template` | existing case geometry/physics; event metadata is replaced |  |
| `--tracks` | tc-tracks tracks.json (select --storm TRACK_ID) |  |

## `woof hex moving check`

the reduced-mesh jolt check: moving vs fixed, with and without balance.

| Option | What it does | Default |
|---|---|---|
| `--arms` | fixed (reference), baseline (balance off), balanced (the default path) |  |
| `--budget` | largest relative mass change per move | 1e-09 |
| `--cards` K | with --lts: cut every rate class across K cards of this host (the multi-card class blocks a --cards moving run uses) | 1 |
| `--cases` | fixture cases, comma separated: gentle (0-100 m terrain, 8 levels) and steep (a 2,700 m plateau with an inversion, the production 55 levels) |  |
| `--device` gpu\|cpu | where the work runs | gpu |
| `--keep-meshes` | keep the generated fixture meshes |  |
| `--limit` | largest admissible jolt ratio (default 1.5) |  |
| `--lts` | the production full-step LTS executor with changing classes (CUDA only) |  |
| `--out` | receipt folder (default ./moving-check) |  |
| `--rate-shift` | LTS class boundary shift at each move, radians (default 0.25) |  |

## `woof hex moving fixed`

the fixed-region control: the same member and flags, no moves.

| Common option | What it does | Default |
|---|---|---|
| `--case` | the case file (see docs/moving-nest.md) | required |
| `--casedir` | the case folder (staged inputs and members) | required |
| `--out` | folder or file the result is written to | required |
| `--hours` | forecast length, hours | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--cards` K | split the region across the first K visible cards of this host (default 1) |  |
| `--device` N_OR_UUID | where the work runs |  |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--history-every-minutes` | minutes between history frames | 60.0 |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--member` | the member of an ensemble source | start |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--engine` DIR | another build of the engine program this step runs |  |

## `woof hex moving follow`

follow a storm or a place in one command: case, stage, prepare, run and products.

| Common option | What it does | Default |
|---|---|---|
| `--cycle` | UTC start cycle | required |
| `--hours` | forecast length in hours | required |
| `--out` | folder for the case, its start and the run | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--background-km` | spacing of the globe around it (default: as `moving case` picks it) |  |
| `--best-track` | best-track JSON, or an IBTrACS CSV with --storm SID |  |
| `--cards` K | split the region across the first K visible cards of this host (default 1) |  |
| `--check-minutes` | how often the target is fixed and the region may move (default: the case's) |  |
| `--device` N_OR_UUID | visible card index or UUID for the run (default: as inherited) |  |
| `--fine-km` | spacing of the moving region (default 3 km) |  |
| `--fine-radius-km` | radius of the fine region (default 200) |  |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--geog` | WPS_GEOG root for the statics |  |
| `--ibtracs-subset` | IBTrACS list for --storm (last3years, ALL) | last3years |
| `--path` | timed points {"rows":[{"time","lat","lon"}...]} (--target path) |  |
| `--physics-arg` | forecast physics argument (repeatable) |  |
| `--point` | LAT,LON: where the region starts (with --target) |  |
| `--resume` | go on with a stopped run in --out (the same command does so without this word too) |  |
| `--run-arg` | one more word for `moving run` (repeatable, e.g. --run-arg=--no-resident) |  |
| `--segment` | LAT,LON,LAT,LON: a dryline or front (--target boundary) |  |
| `--source` | init-source row (default gfs) |  |
| `--staged` | directory already holding the source's files (repeatable) |  |
| `--storm` | IBTrACS SID (alone: fetched from IBTrACS, with its best track for verification), or a track identifier of --tracks |  |
| `--target` tc\|low\|cape-shear\|boundary\|path\|object | what the region follows (default tc; a place without a storm: low, cape-shear, ...) |  |
| `--tracks` | tc-tracks tracks.json (with --storm TRACK_ID) |  |

## `woof hex moving operator`

conservative overlap operator between two member grids.

| Option | What it does | Default |
|---|---|---|
| `--carry` | frozen-far-field members: identity on the cells both share, overlap on the changed zone only (a static-zone case's whole-domain move) |  |

## `woof hex moving plan`

plan-only count of a member of a case (the start, or --at LAT,LON).

| Common option | What it does | Default |
|---|---|---|
| `--case` | the case folder or file the command reads | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--at` | LAT,LON of the member (default: the start centre) |  |
| `--samples` | census lattice points (default the plan's) |  |

## `woof hex moving prepare`

the start member (and a corridor case's frame and template).

| Common option | What it does | Default |
|---|---|---|
| `--case` | the case file (see docs/moving-nest.md) | required |
| `--casedir` | the case folder (staged inputs and members) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--geog` | WPS_GEOG root for the statics (default: rw_mpas_static's own) |  |
| `--threads` | Rust tool threads | all this computer's cores |
| `--tile-workers` | static tile decode workers | all this computer's cores |

## `woof hex moving prepare-member`

one member at a centre (run starts these itself).

| Common option | What it does | Default |
|---|---|---|
| `--case` | the case file (see docs/moving-nest.md) | required |
| `--casedir` | the case folder (staged inputs and members) | required |
| `--name` | a name for it | required |
| `--lat` | latitude, degrees north | required |
| `--lon` | longitude, degrees east | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--folder` | members folder (default: --casedir) |  |
| `--geog` | WPS_GEOG root for the statics (default: rw_mpas_static's own) |  |
| `--prev` | build a frozen-far-field member from this member |  |
| `--rotate-from` MEMBER | rotate an existing concentric global mesh in --folder; rebuild static and init |  |
| `--stitch` | stitch from the corridor frame and template |  |
| `--threads` | Rust tool threads | all this computer's cores |
| `--tile-workers` | static tile decode workers | all this computer's cores |

## `woof hex moving products`

join moving-run track and intensity diagnostics across meshes.

| Option | What it does | Default |
|---|---|---|
| `--best-track` | best-track JSON, verification only |  |
| `--out` | folder or file the result is written to |  |

## `woof hex moving run`

the closed-loop moving run on one card.

| Common option | What it does | Default |
|---|---|---|
| `--case` | the case file (see docs/moving-nest.md) | required |
| `--out` | the run folder (must not exist unless --resume) | required |
| `--hours` | forecast length, hours | required |
| `--casedir` | the staged and prepared case folder (woof hex moving stage, then prepare) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--anticipate-hours` | do not prepare for moves predicted further ahead than this | 36.0 |
| `--anticipate-moves` | prepare members for this many future moves along the predicted motion (0 disables anticipation) | 3 |
| `--await-within-minutes` | wait for a moved member's preparation only when the move is this near, minutes | 120.0 |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--cards` K | split the region across the first K visible cards of this host (default 1) |  |
| `--chain-min-fit` | deprecated compatibility option; anticipation uses the last two model fixes | 0.5 |
| `--check-minutes` | history and tracker interval; whole macro steps that divide the run (default: the case tracker's placement.check_minutes, else 60) |  |
| `--device` N_OR_UUID | visible card index or UUID; default: as inherited |  |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--geog` DIR | WPS_GEOG root for member statics |  |
| `--hold-for-member-seconds` | when a move is decided and its member is still being prepared, hold the forecast at that frame up to this long so the move lands on the decided frame (0: do not hold) | 1800.0 |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--max-preparing` | concurrent member preparations (default: one for each 12 free cores, as many as the available memory holds, and 2 wherever it holds two) |  |
| `--max-retries` | how often a failed forecast segment is started again | 2 |
| `--max-speculative-members` 0\|1\|2\|3 | bound preparing plus ready future members (0 keeps unlimited admission); a decided move may still prepare its required target |  |
| `--member-clean-script` | retire stale owned member static/init files through this cleanup script; requires --rotate-template --no-member-fallback --no-prelaunch |  |
| `--member-fallback`, `--no-member-fallback` | after a numerical failure, continue from the recovery carrier on another member | on |
| `--member-retirement-evidence` DIR | opt-in: retire inactive owned grids/init after completed collector receipts in DIR; retain statics for later surface rendering |  |
| `--members` | folder for members prepared during the run (default: \<out>/members) |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--prelaunch`, `--no-prelaunch` | start the next member's forecast process while the current one runs | on |
| `--prep-threads` | threads of each member's preparation | all this computer's cores |
| `--prep-tile-workers` | static tiles built side by side | all this computer's cores |
| `--resident`, `--no-resident` | the forecast process continues the next segment after a move, with its state handed over in memory and the next member prepared beside the running segment (the MPAS suite route on one card; another route keeps one ... | on |
| `--resume` | go on with a run that stopped |  |
| `--reuse-km` | an existing member within this distance of an anticipated centre is used instead | 40.0 |
| `--rotate-template`, `--no-rotate-template` | members prepared during the run rotate the premade family template (else the start member's mesh) instead of generating their mesh; default: on for a concentric global family, off for a corridor or --zone-carry ... |  |
| `--scripted-track` | [[model seconds, lat, lon], ...]: replaces fixes, never the policy |  |
| `--seal-every-hours` | forecast hours between two restart points | 12.0 |
| `--segment-timeout` | stop a forecast segment that runs longer than this, seconds | 21600 |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--start-member` | name of the member the run starts on | start |
| `--tracker-config` | JSON TrackerConfig overrides (mode, tc, motion, placement) |  |
| `--tracker-module` | path of a staged woof/hex/storm_tracker.py (default: import it) |  |
| `--verdict-timeout` | how long the forecast waits at a frame for the decision to move, seconds | 600.0 |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |
| `--whole-domain-remap` | use the physical-height all-domain remap even for corridor or frozen-far-field members; retains their geometry but disables exact far-field carry |  |
| `--zone-carry` | frozen-far-field members: built from the current member, moved with an exact carry outside the changed zone (woof.hex.moving_zone) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--engine` DIR | woof tree whose seam files run (default: the installed engine) |  |

## `woof hex moving stage`

the case's initial-condition source -> one WPS intermediate.

| Common option | What it does | Default |
|---|---|---|
| `--case` | the case file (see docs/moving-nest.md) | required |
| `--casedir` | the case folder (staged inputs and members) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--best-track` | also fetch the storm's IBTrACS best track (verification only) |  |
| `--ibtracs-file` | a local IBTrACS v04 CSV instead |  |
| `--ibtracs-subset` | IBTrACS list (last3years, ALL, ...) | last3years |
| `--jobs` | how many work side by side | 3 |
| `--source` | init-source row (default: the case's init_source, else gfs; see init-source --list) |  |
| `--staged` | directory already holding the source's files |  |

## `woof hex moving template`

the premade rotation template of a cap family (the start member is rotated from it).

| Common option | What it does | Default |
|---|---|---|
| `--out-dir` | folder for the template grid | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--background-km` | background spacing (default: as `moving case` picks it) |  |
| `--fine-km` | fine spacing, km | 3.0 |
| `--fine-radius-km` | radius of the fine core, km | 200.0 |
| `--geometry` {1,2} | the generator's geometry. 2 (the default) builds every spacing as asked (no halving ladder), holds the fine spacing to the outline, grows it by one rate per cell (3.7 % for the default 18-cell width) and hands out no ... |  |
| `--ramp-onset` WIDTHS | geometry 2 only: transition widths (0 to 6) over which the ramp's growth rises to its full rate, so the fine zone's line is a bend and not a corner; fewer cells that are not hexagons inside the core, a few per cent more ... |  |
| `--threads` | Rust tool threads | all this computer's cores |

## `woof hex moving-ensemble`

moving-region members with physics diversity, track spread and intensity plumes.

| Common option | What it does | Default |
|---|---|---|
| `--case` | the case folder or file the command reads | required |
| `--casedir` | shared staged/prepared moving case; with --members, the folder the members' starts are staged and prepared in | required |
| `--hours` | forecast length, hours | required |
| `--out` | folder or file the result is written to | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--count` | how many members | 8 |
| `--devices` | visible card indices or UUIDs; default inherited visible cards |  |
| `--geog` | root of the geography data, WPS_GEOG (default: where woof fetch-geog put it) |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--manifest` | weighted roster (gpuwm-hex.moving-ensemble-roster/v1) |  |
| `--members` SPEC | the source's members to start from (1-8, all, m003, or a deterministic source's name; on a source with one forecast 1-8 is eight members from it): each is staged and prepared in --casedir/members and the roster is ... |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--prep-threads` | threads of each member's preparation | a quarter of this computer's cores |
| `--resume` | go on with this --out folder: keep the members that passed, continue each member whose controller left its state (moving run --resume), and run the others from their start |  |
| `--retire-member-raw` | delete each passed member's raw netCDF once its product stages and the ensemble's maps are done (with --skip ensemble-products, as each member finishes) |  |
| `--seed` | seed of the members' random physics (default: made from the case's start time, so another day draws other patterns and the same order repeats) |  |
| `--skip` ensemble-products | leave out the ensemble's own maps (mean, spread, chance, stamps) at the end |  |
| `--source` ID | with --members: the init-sources row they come from (default: the case's init_source, else gfs) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--engine` | another build of the engine program this step runs |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex noaa-mesh`

NOAA's public 3 km CONUS mesh with a start and hourly boundaries from GFS.

| Common option | What it does | Default |
|---|---|---|
| `--cycle` | the GFS cycle, YYYYMMDDHH at 00, 06, 12 or 18 UTC | required |
| `--hours` | the forecast length the boundaries cover | required |
| `--out` | a new folder for the mesh, start and boundaries | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--boundary-hours` N | hours between boundary times (default 1 through 120 h of GFS, else 3) |  |
| `--mesh` | the mesh of the set (default conus3km) |  |
| `--physics-suite` | the suite the start is made for (default hrrrv5) |  |
| `--source-profile` | the source profile that names the mesh set (default rrfs-v2) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex oracle-gate`

| Option | What it does | Default |
|---|---|---|
| `--grid` | the mesh's grid file |  |
| `--static` | the mesh's static file |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--fixtures` | folder of the recorded comparison cases |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex pair`

run one authored forecast twice -- with and without a point-source table -- and difference the two.

| Option | What it does | Default |
|---|---|---|
| `--acoustic-substeps` | acoustic sub-steps per RK step (default 4, MPAS-A v8.4.2 Registry.xml:104; 2 was the default through v8.4.1 and costs less, at the price of small-scale noise in the jets) |  |
| `--analysis` BUNDLE | start from an MPAS analysis bundle (woof.hex.analysis_bundle, docs/analysis-bundle.md): a directory, its manifest.json, or s3://bucket/prefix/ |  |
| `--analysis-work` DIR | fresh directory for what the door derives from the bundle (background, remapped files, fetched bundle); default \<out>.analysis-work |  |
| `--background-hours` H[,H...] | write the background state file only at these forecast hours (history frames), not at every frame |  |
| `--balance-series` | write balance-series.jsonl: surface-pressure tendency statistics at every macro boundary (the initialization-shock measure) |  |
| `--boundary-fingerprint-every` STEPS | record the existing committed-state fingerprints every N steps (0 disables) |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--cam-coefficient` C | extra horizontal viscosity in the top levels (MPAS's config_mpas_cam_coef); 0 turns it off |  |
| `--cam-damping-levels` N | how many top levels --cam-coefficient acts on (default: 8 on hrrrv5, else 4) |  |
| `--case-label` TEXT | label recorded in the receipt |  |
| `--checkpoint-hours` H[,H...]\|every:N | forecast hours (between frames is experimental) at which to write a restart checkpoint, or every:N for one each N hours of the run, its end left out |  |
| `--chemistry-config` | N aerosol species and GPU mixing/deposition/settling inputs (chemistry/v1 JSON) |  |
| `--convection` SCHEME | Cumulus selection |  |
| `--coupled-ocean-books` JSONL | --ocean-mode coupled: append every window's books to this file |  |
| `--coupled-ocean-cache-dir` DIR | --ocean-mode coupled: where the exchange weights are cached (default beside the grid) |  |
| `--coupled-ocean-device` K | --ocean-mode coupled: the card for the ocean (default: the atmosphere's card) |  |
| `--coupled-ocean-grid` GRID.npz | --ocean-mode coupled: the ocean grid (gpuwm-global ocean build-grid --kind tripolar_025) |  |
| `--coupled-ocean-init` INIT.npz | --ocean-mode coupled: the ocean's start on that grid (gpuwm-global ocean build-init) |  |
| `--coupled-ocean-sea-ice` held\|mevp | --ocean-mode coupled: sea-ice treatment (held: atmosphere ice; mevp: 5-category mEVP) |  |
| `--coupled-ocean-seconds` S | --ocean-mode coupled: the coupling window and ocean step (default 900; the tripolar ocean steps at 900 s only; the physics step must divide it) |  |
| `--coupled-ocean-sst-match`, `--no-coupled-ocean-sst-match` | --ocean-mode coupled: match the ocean's mixed layer to the atmosphere's analysis SST at the start (default off: the ocean and the atmosphere start from the ocean start's own SST) |  |
| `--coupled-ocean-start-currents` none\|geostrophic | --ocean-mode coupled (experimental): the ocean's start currents when its start file carries none (gpuwm-global 0.5.2's build-init writes u = v = 0). none (default): from rest; geostrophic: the surface geostrophic ... |  |
| `--coupled-ocean-subcells` N | --ocean-mode coupled: N x N samples per ocean cell for the exchange weights (default 6) |  |
| `--da-analysis` NC | DA-cycling restart: with --restart-from, replace the dycore state by this analysis; the ground takes the analysis's skin, soil and snow where they differ, all other physics resumes from the checkpoint |  |
| `--damping-start-m` M | height where the damping of vertical wind under the model top begins (MPAS's config_zd; default: 16000 on hrrrv5, else 22000) |  |
| `--device-bytes-per-cell` BYTES | this card's measured per-cell slope; supply with --device-fixed-mib |  |
| `--device-fixed-mib` MIB | this card's measured fixed footprint term; supply with --device-bytes-per-cell to replace the shipped row |  |
| `--devices`, `--samehost-devices` D0,D1,... | CUDA-visible card ordinals (e.g. 0,1) |  |
| `--dt` {auto,row,SECONDS} | model timestep. 'auto' (the default) is MPAS-A's rule, 6 s per km of the mesh's nominalMinDc rounded down to divide the hour and the history interval (15 km -> 90 s, 3.75 km -> 22.5 s, 250 m -> 1.5 s); 'row' is the ... |  |
| `--dynamics` KEY=VALUE | set a dynamics option that has no flag of its own, by its MPAS namelist name (repeatable): config_apvm_upwinding=0.25, config_smdiv=0.2, config_coef_3rd_order=1.0, config_xnutr=0.2, config_positive_definite=true ... |  |
| `--fingerprint-every` STEPS | boundary identity fingerprint interval; zero disables recording |  |
| `--fullstep-local-timestep`, `--no-fullstep-local-timestep` | local time stepping: every size class of a variable mesh at its own whole step, physics included, so coarse cells take longer steps than fine ones |  |
| `--fullstep-lts-max-rate` 1\|2\|4\|8\|16\|32 | the coarsest class's step as a multiple of the finest's (default 8; 16 and 32 are experimental: a full-physics run at 16 went non-finite at 6 to 11 h) |  |
| `--grib2` | also write GRIB2: one wrfsfc and one wrfprs file a valid time, with a manifest, by the engine's exporter (`woof export-grib2`) on the run's own grid, into \<out>/export when the forecast has ended |  |
| `--grid` FILE | the row's grid netCDF; pinned by byte count and SHA-256 |  |
| `--headroom-mib` MIB | override the margin the admission decision holds back from the card |  |
| `--history-codec` deflate\|deflate-fast\|zstd | how history files are compressed, on both physics routes (sets WOOF_HEX_HISTORY_CODEC). deflate-fast (default): shuffle + libdeflate level 1, an ordinary deflate file that every netCDF reader opens. deflate (default ... |  |
| `--history-every-minutes` M | history cadence; must divide the run into whole steps |  |
| `--history-field` NAME | add a Registry field to MPAS's default output (history) stream on the MPAS-physics route (repeatable); a named --streams file is held as written |  |
| `--history-from-minutes` | write forecast output starting at this lead minute: history, diagnostics, radar and every other output stream; restart and analysis files keep their own times |  |
| `--history-ozone` first\|every | which history files of an MPAS-physics run carry the monthly ozone climatology (ozmixm, pin), which never changes in a forecast and is 21 to 27 percent of a file. first (default): the first file only; each later file ... |  |
| `--horiz-mixing` 2d_smagorinsky\|2d_fixed\|off | horizontal mixing lane; the default is the native Registry deformation-based 2-D Smagorinsky. 'off' is the pre-mixing control lane, reported as the configuration native itself cannot integrate on convective cases ... |  |
| `--host-memory` auto\|on\|off | on: a run that needs more memory than its card has free keeps the rest in the machine's own memory and moves it as the step needs it: the same forecast, slower (docs/manual/06-forecast.md, 6.2) |  |
| `--hosts` HOST:CARDS[,HOST:CARDS...] | run the forecast's ranks on several hosts, on either physics route (the MPAS-physics route, and the engine-column route: tempo_edmf and the WOOF-ArWen suites), one process per listed card: hostA:0-7,hostB:0-7 (cards a-b ... |  |
| `--hours` H | forecast length; must be a whole number of the row's timesteps |  |
| `--iau` on\|off | with --analysis: 'on' starts from the background (analysis minus increment.nc) and admits the increment over the bundle's IAU window; 'off' inserts the analysis at the start |  |
| `--iau-analysis` INIT | incremental analysis update: --init is the background and this file the analysis (same mesh and cell order); their difference enters over --iau-window-seconds instead of being inserted at the start, by --iau-route |  |
| `--iau-increment` NC | MPAS IAU increments (u_amb, rho_amb, theta_amb, q*_amb) of --init's analysis; with --iau-window-seconds, the native route's input |  |
| `--iau-route` native\|hex | how an IAU increment enters (--analysis with --iau on, or --iau-analysis/--iau-increment): 'native' runs MPAS-A v8.4.2's own IAU kernels (woof.hex.iau_v842) on the uncoupled increments every step, word for word in exact ... |  |
| `--iau-window-seconds` S | IAU window length from the start of the run |  |
| `--ice-owner` published\|hex | hex uses one ice owner, also for fixed-SST controls; PWP always uses hex |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init` FILE | initial conditions from `woof hex init` |  |
| `--init-source` TEXT | provenance sentence for the init, recorded in the receipt (e.g. "GFS 2026-08-24 00Z") |  |
| `--invariant` FILE | the native invariant stream the vertical grid is read from, as MPAS-A does when a run configures one (default: the file the mesh row declares, when it sits beside --grid or --static; RRFS v2's conus12km and conus3km ... |  |
| `--jedi-background` | at every history frame also write the JEDI background file |  |
| `--jedi-soil-levels` 4\|9 | soil layers in the JEDI background; 4 preserves native Noah/Noah-MP, 9 selects RUC or the driver-labelled interim mapping |  |
| `--keep-checkpoints` N | keep only the newest N checkpoints this run writes; an older one is removed once a newer one is whole on disk (default 2 with --checkpoint-hours every:N, all of a list; 0 keeps all) |  |
| `--lbc-dir` DIR | lateral-boundary files (lbc.*.nc from `rw_mpas_lbc`) for a LIMITED-AREA grid |  |
| `--licence-opt-in` TERMS | run an MPAS suite selection whose upstream code is under terms that do not permit an Apache-2.0 distribution that may be sold, naming those terms (woof.hex.licence_gate; data/profiles/licence-gates.v1.json) ... |  |
| `--max-wind` M_PER_S | the largest horizontal wind the timestep stability estimate assumes (default 125 m/s, or the mesh row's own bound) |  |
| `--member-buffers` auto\|nvme | shared read-only tables: checked shm with NVMe fallback, or NVMe | auto |
| `--members` JSON | opt-in roster of resident members on one card: as many as its memory holds, at any mesh size and level count |  |
| `--memory-margin` FRACTION | the share over a one-card MPAS-route run's measured peak the door keeps free (default 0.10 or the measured row's reserve) |  |
| `--mesh` NAME | registered mesh row (src/hexcore/drivers/mpas_mesh_binding.py) |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--monotonic`, `--no-monotonic` | the native flux-corrected scalar limiter (default on, MPAS-A Registry.xml:239); --no-monotonic turns it off |  |
| `--mpas-source` | pinned read-only MPAS v8.4.2 source (Registry authority) |  |
| `--native-physics-library` | strict test-only MPAS physics library and ABI receipt |  |
| `--native-physics-tables` | additional pinned native table directory (repeatable) |  |
| `--native-pool-reader` | Rust MPAS Registry pool transport executable |  |
| `--nest-triggers` TOML | arm a [hex_nests] table: the loop looks on the card every cadence_s and writes each firing to \<out>/nest-triggers.jsonl for `add-nest --watch` |  |
| `--ngw` | EXPERIMENTAL, off by default: UGWP v1's non-stationary (non-orographic) gravity-wave drag, the same switch as --physics config_ngw_scheme=true (MPAS's key) |  |
| `--no-card` | experimental, with --preflight: on a host with no card, bind the mesh and read the start through the driver's own preflight; the card's memory and architecture are not asked (the host that runs the forecast asks them) |  |
| `--no-invariant` | read the vertical grid from the init file even when the mesh row's invariant stream is present (reproduces runs made before the invariant default) |  |
| `--no-products` | end at the history frames instead of drawing the standard product set (maps on every view the mesh has, soundings, meteograms) into \<out>/products; prints the products command instead |  |
| `--nudge` off\|spectral\|grid | spectral: hold the large scales alone (--nudge-scale-km), so storms stay the forecast's own; grid: hold every scale; off (default) |  |
| `--nudge-dir` DIR | the driving model on this mesh, as lbc.*.nc files of `woof hex lbc` (default: --lbc-dir) |  |
| `--nudge-from-m` M | height above the ground where it begins; whole 1500 m higher (default 1500) |  |
| `--nudge-moisture` | hold the water vapour too (default: wind and temperature) |  |
| `--nudge-scale-km` KM | spectral: the wavelength held at half strength; longer ones more, shorter ones less (default 1000) |  |
| `--nudge-seconds` S | relaxation time (default 5000) |  |
| `--ocean-mode` prescribed\|prognostic\|pwp\|coupled | surface ocean: unchanged default, bulk prognostic, vertically resolved PWP, or coupled (experimental: gpuwm-global's dynamic ocean on its own grid, every --coupled-ocean-seconds; gfs_v17, WOOF-ArWen-physics and ... |  |
| `--orographic-statistics` FILE | the mesh's GSL drag statistics (\<mesh>.ugwp_oro_data.nc), read when the physics selects config_gwdo_scheme='bl_ugwp_gwdo' (default: the file of that name beside --grid) |  |
| `--out` DIR | fresh directory for history frames and the run receipt |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--pair-out` DIR | fresh directory for both legs, the manifest and the summary |  |
| `--pbl-cadence` {auto,SECONDS} | surface/PBL cadence in seconds (config_bldt_seconds); when absent the --preset row decides it. 'auto' is the PROVEN CONFIGURATION: welded to config_dt, so the surface layer, the land-surface model and the PBL run every ... |  |
| `--physics` KEY=VALUE | override one physics option, repeatable: an MPAS selector (config_microp_scheme, config_convection_scheme, config_pbl_scheme, config_sfclayer_scheme, config_lsm_scheme, config_gwdo_scheme, config_radt_lw_scheme ... |  |
| `--physics-backend` ROW | mpasphys selects the MPAS suite route (its Registry default is mesoscale_reference; --physics-suite or a namelist may select another) |  |
| `--physics-correct-skip` FINDING | leave one correction out of a correct-mode run (an observation A/B arm), by finding id (woof.hex.correct_mode.known_findings: the MPAS driver's CORRECTIONS_V842 and the WOOF-ArWen route's engine findings); repeatable or ... |  |
| `--physics-default-backend` hex-cuda\|native-cpu | the backend every MPAS-suite physics slot takes unless its config_*_backend names one |  |
| `--physics-mode` correct\|exact | physics.mode on every route. 'correct' (the default when the run names no mode: correct mode is the standard) applies the fixes this tree and the engine carry: on an MPAS suite route (--physics-suite or the namelist's ... |  |
| `--physics-namelist` FILE | an MPAS namelist.atmosphere whose physics the run takes (config_physics_suite, the scheme selectors, num_soil_layers, config_frac_seaice, the radiation interval) |  |
| `--physics-pin-set` | source pin set for an MPAS physics suite; omitted uses the suite route default |  |
| `--physics-profile` | a set of choices over an MPAS suite: hrrr-like-aerosol (the default under 10 km) or hrrr-like |  |
| `--physics-resources` | certified immutable resources for selected MPAS CUDA slots |  |
| `--physics-suite` NAME | named physics suite (`woof hex physics list`) |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--preflight` | resolve, bind and admit without touching the integration |  |
| `--preset` reference\|fast | named forecast preset (woof.hex.forecast_preset). 'reference': the proven configuration: legacy RRTMG, Noah-MP, revised MO and YSU, with the surface layer, Noah-MP and YSU called every model step. 'fast': the same ... |  |
| `--products-detached`, `--no-products-detached` | the product stage runs as its own CPU-only process, started with the forecast: it draws each hour's maps as the hour is written (log: \<out>/first-look.log) and the whole-run maps once the forecast has ended (log ... |  |
| `--pwp-analysis` | dated HYCOM/RTOFS/CF NetCDF T/S/current analysis; Rust decode and CUDA layer-mean remapping |  |
| `--pwp-analysis-source` hycom\|rtofs\|cf | ocean analysis that starts the mixed-layer ocean | hycom |
| `--pwp-options` JSON | PWP column parameters |  |
| `--pwp-profile` | NPZ columns[nCells,4,nLevels] in native cell order: T(K), S(PSU), u/v(m/s) |  |
| `--radiation-seconds` | radiation cadence in seconds (default 1800, MPAS-A's config_radtlw/sw_interval 00:30:00 at 5 km and coarser, 10 to 15 min on finer meshes; 3600 on gfs_v17, GFS's own; or the --physics-namelist's radiation interval) |  |
| `--rayleigh-u`, `--no-rayleigh-u` | damp the horizontal wind in the top six levels (MPAS's config_rayleigh_damp_u); --no-rayleigh-u turns it off (default: on for hrrrv5, else off) |  |
| `--receipt` FILE | run receipt path (default: \<out>/forecast-receipt.json) |  |
| `--remap` ROW | with --analysis: move the analysis onto this registered mesh row (regional or finer) with the moving nest's conservative operators (woof.hex.analysis_remap) and run there |  |
| `--remap-grid` FILE | with --analysis on another mesh: that mesh's grid file |  |
| `--remap-height` absolute\|terrain\|absolute-local | vertical setting of the move (woof.hex.moving_vertical.HEIGHT_REMAPS): absolute (default: physical heights, each donor extended hydrostatically below its ground); terrain (the previous default, columns stretched ground ... |  |
| `--remap-operator` NPZ | cache of the conservative remap weights (built and saved when absent) |  |
| `--remap-static` FILE | with --analysis on another mesh: that mesh's static file |  |
| `--remap-template` FILE | an initial-conditions file of the target mesh: its terrain, reference state and land state are kept, every atmospheric field comes from the analysis |  |
| `--remap-template-kind` initialized\|vertical | 'vertical': the template carries only the vertical grid (the land and surface state are carried from the analysis) | initialized |
| `--restart-from` PKL | resume from a checkpoint this run wrote; --start-time/--hours name the ORIGINAL run |  |
| `--samehost-fingerprint-every` | identity boundary interval in steps; zero records only initial and final boundaries |  |
| `--samehost-reference` | single-card boundary fingerprints for the identity gate |  |
| `--samehost-transport` auto\|peer\|staged\|nccl | same-host halo copy route (nccl: NCCL point-to-point between rank processes, card to card where the box allows it, the route --hosts always takes; peer: that where every pair of cards reaches the other, else host ... | auto |
| `--scratch` DIR | kernel-cache dir OUTSIDE --out (default: sibling \<out>.forecast-scratch) |  |
| `--skeb`, `--no-skeb` | stochastic kinetic-energy backscatter (Shutts 2005; Berner et al. 2009); overrides the skeb key of --stochastic |  |
| `--smoke` day-before\|observed | wildfire smoke on an RRFS suite (hrrrv5): turns on NOAA's smoke scheme with the settings of NOAA's RRFS workflow and feeds it NOAA's RAVE satellite fires, fetched for each hour |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--sppt`, `--no-sppt` | stochastically perturbed parameterization tendencies (Buizza et al. 1999; Palmer et al. 2009); overrides the sppt key of --stochastic |  |
| `--start-time` YYYY-MM-DD_HH:MM:SS | asserted against the init's config_start_time; the init is the authority |  |
| `--static` FILE | the row's static netCDF, generated with that grid |  |
| `--stochastic` JSON | per-member SPPT/SKEB configuration, default off; see stochastic.py |  |
| `--stop-on-refusal` | when the forecast goes unstable, end the run as a short forecast instead of a failed one: exit 0, a receipt that says where and when it stopped, and maps of the frames already written |  |
| `--store`, `--no-store` | keep the run's store (every hour on every view of the mesh with the 'globe' keep profile's planes, or every plane with --store-record-all, under \<out>/products/\<case>/store, what the globe's layers, the soundings and ... |  |
| `--store-record-all` | the store's keeper keeps every plane the importer can make (woof hex store --record-all); default: the 'globe' keep profile |  |
| `--stream-input` NAME=FILE | bind an MPAS input stream to a file (repeatable) |  |
| `--stream-list-directory` | directory of the native stream field-list files |  |
| `--streams` | MPAS streams.atmosphere for the explicit MPAS physics route |  |
| `--tc-climate` RECIPE | opt-in GPU TC tracker and daily GPI; requires global WOOF-ArWen history every six hours including hour zero; see demos/tc-climate.md |  |
| `--time-integration-order` 2\|3 | RK order (default 2, MPAS-A Registry.xml:69) |  |
| `--training-cloud-onset` live\|hold-radius\|hold-radius-and-extinction | (experimental, training) hold the base radius at liquid-cloud onset, optionally also at extinction over boundary-layer cloud | live |
| `--training-decisions` DIR | (experimental, training) decision tape written by capture, or read by replay |  |
| `--training-smooth` capture\|replay | (experimental, training) capture the base forecast's cloud decisions, or use them for a training perturbation; unset: the forecast is unchanged |  |
| `--training-snow-donor` live\|hold-trace | (experimental, training) hold the base TEMPO donor decision for trace snow during training replay | live |
| `--uh-layers` on\|off | running-max updraft helicity (m2 s-2, reset each history frame) |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--wave-input` | Prepared wave pack with explicit analysis or spin-up provenance |  |
| `--wave-options` | JSON wave coupling knobs and source package |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |
| `--wind-farms` uswtdb\|TABLE\|off | opt-in Fitch turbine drag and TKE from the shared turbine tables |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--fullstep-lts-buffer-rings` | local time stepping: rings of cells round each class that also take its step |  |
| `--fullstep-lts-mode` shadow\|active | active (the default with --fullstep-local-timestep) runs it; shadow only measures: every column keeps the fixed step and the possible rates are counted |  |
| `--gpuwm-checkout` DIR | woof tree whose seam files run (default: the installed engine, recorded by version and pip's RECORD digest); a git clone at the pinned tag is recorded by commit instead |  |
| `--local-timestep` | OPT-IN, default off: advance coarse columns on fewer, longer acoustic sub-steps |  |
| `--local-timestep-buffer-rings` N | rings demoted to the finer rate at a class boundary (default: 1) |  |
| `--local-timestep-classing` NPZ | A/B INSTRUMENT, not a feature: per-cell acoustic rates from a .npz (key cell_rate) instead of the grid file's dcEdge, so a class interface can be placed in a cull's interior and measured |  |
| `--local-timestep-rates` LADDER | acoustic rate ladder; strictly increasing, starts at 1 (default: 1,3) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--repo` DIR | accepted for older scripts and not used: the forecast drivers ship in the package since 0.3.2 |  |
| `--samehost-column-cost-model` tempo-start | experimental HRRRv5 TEMPO work estimate from the initialized forecast state |  |
| `--samehost-column-costs` FILE.npy | one finite positive work estimate or measured time per cell, in global grid cell order |  |
| `--samehost-layouts` | N-rank K=3 partition layouts with native regional padding |  |
| `--samehost-part` | partition file whose hash the layouts carry |  |
| `--samehost-partition` balanced-halo | experimental cut that balances cells, fine-core cells and optional column costs, then scores the actual three-ring halo |  |
| `--samehost-ranks` auto\|processes\|threads | run each card's rank as its own process (auto: the default on Linux, on both physics routes, so the ranks' host work runs on one core each on any Python) or as threads of this process (threads; with the GIL their host ... |  |
| `--source-table` FILE | release a passive tracer at a point or along a track: a text table, one waypoint a line, columns time, lat, lon, height_m (above ground), rate_kg_s |  |

## `woof hex param-grad`

gradient of a forecast metric to the physics constants of the row's parameter table; prints the table.

| Common option | What it does | Default |
|---|---|---|
| `--out` | output directory (receipt.json and the door's files) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--ad-backend` plan\|livetape | the derivative back end: plan (default) replays the recorded forecast with its derivative images; livetape (experimental, off by default) checks the tangent-linear and adjoint of the tempo_edmf suite's SA-TKE-EDMF ... |  |
| `--ad-preset` damped\|6h | EXPERIMENTAL, off by default: the engine's named stabilisation preset for the window's twins. damped: held convective and boundary-layer mass flux and TEMPO precipitation, Noah-MP's frozen-soil phase change and the ... |  |
| `--assets` | asset root of the operator rows (default: the installed runner package's) |  |
| `--box` | region S,N,W,E in degrees |  |
| `--branch-judge` | EXPERIMENTAL, off by default; adjoint-test and param-grad only: each comparison forward also records its discrete branch choices, and where the +h and -h forwards switch branches in some columns the check is also judged ... |  |
| `--card` | GPU index (default: the CUDA_VISIBLE_DEVICES a scheduler set, else 0) |  |
| `--cards` | GPU indices A,B,... for a row whose window runs on several cards (a mesh above the one-card size); the first card holds the dycore |  |
| `--case` | for a limited-area mesh: the regional door's work directory (woof hex regional .. |  |
| `--check` | also run the parameter tangent and report the parameter dot test (tangent vs adjoint) |  |
| `--check-all` | sensitivity: check every field written along itself (one ladder of forward runs a field); param-grad: check every multiplier with a gradient alone |  |
| `--check-precision` f32\|f64 | precision of the comparison forwards used by the door's finite-difference check (default: f32, the forecast's binary32 state; f64: end-to-end binary64 comparison forward over the same coupled step so check rounding ... |  |
| `--chunk-cols` | columns the physics runs at a time (default: the most that fit the card's free memory, by the door's measured cost) |  |
| `--circle` | region LAT,LON,RADIUS_KM (default: every cell) |  |
| `--columns` N | with --reverse compiled: N columns evenly spaced over the region's columns (default: every column; the non-orographic drag's reverse takes about 6 ms a column on a 24 GB card) |  |
| `--cumulus` cu_ntiedtke\|cu_grell_freitas | with --init: record the forecast with this cumulus scheme on (config_convection_scheme; default: the row's recorded deck where the row names one (record_physics: the 12 km row records none, as its example plan), else ... |  |
| `--dot-bar` roundings\|strict | the whole-state dot's bar: roundings (default: within 4 single-precision roundings of the dot, and with 8 or more directions no one-signed drift) or strict (1e-07 relative, 0.84 of one rounding); WOOF_HEX_DOT_BAR sets ... |  |
| `--dt` | timestep in s (default: hex's rule, 6 s per km of nominalMinDc dividing the radiation step) |  |
| `--gfs-start` | the gfs_v17 start's surface and land file (\<physics-init>.gfs_v17.nc; default: beside --init, else made by the gfs_v17 start door into OUT/start) |  |
| `--gradient-mesh` | native: on the mesh itself; NAME (such as 6km): on the table's coarser companion mesh of the same region, carried back to this mesh (sensitivity only; the receipt and the files say so); auto (default): this mesh's own ... |  |
| `--gradient-plan` | the companion mesh's plan package (a recording of the same start) in place of the table's |  |
| `--grid` | mesh grid file (default: the row's) |  |
| `--hrrrv5-rules` shipped\|experimental | experimental: window rules for the forecast route's paired tendency add, the two-month ozone, MYNN's correct-mode conversions and the HAILCAST diagnostics, for the recording and the window, on the double-precision cloud ... |  |
| `--init` | record a plan package from this init first (needs the recorder); not supported in WOOF 1.2.12: use --row's example plans |  |
| `--inner-model` full\|reduced\|simple | the linear model the windows run: full (default) is the row's own recorded derivative; reduced is that derivative with pieces left out by name (--inner-model-keep); simple is the purpose-built linear model a variational ... |  |
| `--inner-model-keep` PIECES | with --inner-model reduced: the pieces kept, a comma list of radiation, drag, land, ice, microphysics, boundary-layer (default: boundary-layer; the dynamics and the surface layer are always kept; every piece not listed ... |  |
| `--knobs` NAMES | with --reverse compiled: comma list of the constants to differentiate, or a family name (mynn, oro, sas, ngw); default: all 10 (sas_pgcon is refused by name: no output of the released SAS depends on it) |  |
| `--levels` | 1-based model levels, 'a-b' or 'a,b' (default: every level) |  |
| `--livetape-capture` | livetape: a capture written by python -m woof.hex.ad.livetape.capture |  |
| `--livetape-fields` | livetape: comma-separated input fields (default all) |  |
| `--livetape-max-columns` | livetape: check the first N columns only |  |
| `--livetape-plan` | livetape: a tempo_edmf run's global-plan.json; its forecast is run in this process up to the first boundary-layer launch and the arguments are captured there |  |
| `--mesh` | mesh name (found in WOOF_HEX_AD_MESH_PATH or the hex mesh cache), grid file, or directory |  |
| `--metric` | metric of the table (default theta_m): pressure_p, qc, qr, qv, rho, theta, theta_m, w |  |
| `--need-host-mib` | host memory the window needs (default: the row's measured need; a row with none is not checked) |  |
| `--need-mib` | free card memory to wait for before the window (default: the row's need) |  |
| `--no-self-dot` | skip the strict whole-state check of the parameter-carrier operator: the receipt's valid reads null (not checked), or false when a failed verdict is kept for this operator |  |
| `--oro` | GSL-drag orography file (default: \<mesh>.ugwp_oro_data.nc beside the grid) |  |
| `--params` | parameter table JSON (default: the row's) |  |
| `--physics-mode` exact\|correct | the forecast the tangent and adjoint are of (default exact: every plan is recorded in exact mode and the derivative rows are of that arithmetic) |  |
| `--plan` | a recorded plan package directory |  |
| `--proof` | offer a result only when its check reads PASS (the remainder falling at second order over two decades above the window state's noise floor) |  |
| `--radiation-seed` pressure\|cell | the radiation cloud-sample seed rule (the forecast's config_radt_mcica_seed): pressure, MPAS's rule, re-draws a column's sub-columns whenever its lowest pressures move by one bit; cell draws them from the cell's global ... |  |
| `--rank-plans` | with --cards on a row with a rank split: the rank plan package PREFIX (PREFIX-r\<k>, each with its rank-gather.json) split from the one-card plan given with --plan (default: the table's package under the asset root) |  |
| `--record-ranks` N | with --init: record the forecast as N rank threads on the one card and cut the sealed plan into N rank plans, OUT/plan-r0 . |  |
| `--record-route` derivative\|forecast\|hrrrv5-rules | with --init: the forecast's kernel forms the recording runs (derivative, the default: the forms this release has derivative rows for; forecast: the forecast's own defaults, the same bits; hrrrv5-rules, the default with ... |  |
| `--reverse` window\|compiled | EXPERIMENTAL: how the gradient runs. window (default): the row's recorded window, unchanged. compiled: the gradients of stated scalars of ONE call of the MYNN surface layer, the GSL orographic drag, the GFS SAS ... |  |
| `--reverse-precision` f32\|f64 | with --reverse compiled: the type of the derivatives (f64, the default; or f32) |  |
| `--row` | operator row of the door table or the row cache (default: the table's default row) |  |
| `--runner` | window runner binary (default: the installed one) |  |
| `--seed` | test direction of the whole-state dot (the runner's --seeds; default: the table's, 1) |  |
| `--self-dot` | run the strict check here even when an earlier param-grad on this plan and operator passed it and its verdict is kept (default: that verdict is taken and not run again) |  |
| `--steps` | model steps (default: the row's) |  |
| `--strict` | the same as --self-dot: run the answer check on this card |  |
| `--suite` | physics suite of the made row (default hrrrv5). gfs_v17 (experimental, opt-in): the coupled GFS v17 step over a window of --steps from your own --init on a global --mesh (docs/gfs-v17.md) |  |
| `--tempo-image` shipped\|f08\|f08-active | the taped TEMPO derivative image (default shipped: the row's own). f08 adds the PBL subgrid-radii path NOAA's hrrrv5 deck runs at every radiation step (bl held as constants). f08-active also differentiates qc_bl and ... |  |
| `--wait-card` | seconds to wait for the row's free memory on the card (default: refuse at once) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex physics`

list, resolve and import named physics suites (no GPU).

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex physics import`

a namelist.atmosphere, option by option.

| Option | What it does | Default |
|---|---|---|
| `--mesh` | the registered mesh name |  |

## `woof hex physics list`

every suite in plain words: what it is for, its spacing, its source model.

| Common option | What it does | Default |
|---|---|---|
| `--json` | every suite, scheme, engine option and refusal, for a program to read |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--mesh` | a registered mesh row, for suites with per-mesh selectors |  |

## `woof hex physics resolve`

what one request runs.

| Common option | What it does | Default |
|---|---|---|
| `--physics-suite` NAME | the physics suite (woof hex physics list describes them) |  |
| `--physics` KEY=VALUE | one scheme choice, KEY=VALUE (repeatable) |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--mesh` | the registered mesh name |  |
| `--physics-mode` correct\|exact | as on the forecast door: an MPAS suite route runs correct unless exact is named |  |

## `woof hex physics-resources`

fetch MPAS DATA resources, or explicitly build native referee tools from source.

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex physics-resources build`

rebuild the packet and the MPAS-Model tree from pinned sources; --build-native-library also compiles the native referee (C and Fortran compilers).

| Option | What it does | Default |
|---|---|---|
| `--build-native-library` | also compile the native referee library (libmpasphys_native.so, and libmpasphys_native_rrfs.so for --pin-set rrfs) from source with C and Fortran compilers; only native-cpu referee runs and module replays use it |  |
| `--cache` | cache directory (default $WOOF_HEX_CACHE_ROOT/physics-resources, else $XDG_CACHE_HOME/gpuwm-hex/physics-resources, else ~/.cache/gpuwm-hex/physics-resources) |  |
| `--jobs` | parallel make jobs (default: cores, max 16) |  |
| `--landuse` | the Noah LANDUSE.TBL section the case's static uses (default MODIFIED_IGBP_MODIS_NOAH) |  |
| `--licence-opt-in` TERMS | compile the native library WITH the upstream code under these terms instead of its licence stub (repeatable or comma-separated; or WOOF_HEX_LICENCE_OPT_IN): 'ucar-noahmp' builds MPAS's Noah-MP v5.0 (UCAR terms: no sale ... |  |
| `--mpas-source` | a local MPAS-Model v8.4.2 tree (with MPAS-Data tables in physics_wrf/files) to read pinned files from instead of fetching them |  |
| `--mpich` | an existing MPICH install prefix (bin/mpif90, bin/mpicc) instead of building the pinned MPICH 4.3.2 |  |
| `--native-library` | adopt an existing libmpasphys_native.so (with its abi.json and build-receipt.json beside it) instead of compiling one here |  |
| `--no-native-library` | build no native library for any pin set (none is built unless --build-native-library asks for it) |  |
| `--offline` | never fetch; fail by name instead |  |
| `--pin-set` SET | build only these native pin sets (repeatable or comma-separated): 'v8.4.2' (the MPAS-A v8.4.2 suites) and 'rrfs' (RRFS-MPAS: the GSL v8.3.1 fork); default both |  |
| `--rrfs-source` | a local RRFSx/MPAS-Model 1d6e370e checkout with its submodules to read pinned files from instead of fetching them |  |
| `--thompson-tables` | a directory holding the strict native MP_THOMPSON_*.DBL tables (and optionally auxiliary.bin) instead of generating them with gfortran |  |

## `woof hex physics-resources fetch`

fetch DATA and assemble wheel resources; no compiler needed.

| Option | What it does | Default |
|---|---|---|
| `--cache` | folder the downloads are kept in |  |
| `--cycle` YYYY-MM-DDTHH | also fetch the gfs_v17 tables of a start at this time (the default globe): about 2 GB more, the aerosol climatology of its two months |  |
| `--from` | offline directory containing release ZIPs and the pinned upstream table files |  |
| `--jobs` | parallel download/extraction workers (default: up to 8) |  |
| `--pin-set` v8.4.2\|rrfs\|rrfs-44c0849 | fetch only this set of tables (repeatable; default: v8.4.2 and rrfs-44c0849, the tables of the MPAS suites and of hrrrv5, about 1.3 GB) |  |

## `woof hex physics-resources resolve`

print the installed path behind a portable resource key.

| Option | What it does | Default |
|---|---|---|
| `--cache` | folder the downloads are kept in |  |

## `woof hex products`

forecast history -> the standard product set (maps, soundings, meteograms) through the Rust renderer, on any mesh.

| Common option | What it does | Default |
|---|---|---|
| `--out` DIR | delivered tree root: \<out>/\<case>/\<domain>/\<product>/\<valid-day>/ |  |
| `--region` NAME=region:CLAT,CLON,W_KM,H_KM | an extra regional view (repeatable); dx from the mesh cells inside it |  |
| `--jobs` N | views drawn side by side (default 3; each is its own converter and renderer pass over the frames) |  |
| `--no-points` | draw no soundings and meteograms |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--basemap-dir` DIR | folder of the map outlines (default: the installed ones) |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram, e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z' (at most 120 characters); default: composed from the run's own records ... |  |
| `--case` | case folder name (default: \<mesh>-\<YYYYMMDDHH> from the data) |  |
| `--curved-quivers` | the same arrows bent along the flow through each point |  |
| `--draw-latest` | import this history prefix incrementally and draw only its latest frame, including windows |  |
| `--ensemble` RUN | experimental: an ensemble's run folder (the --work-dir of woof hex regional --members or global --members, holding ensemble.json, or the --out of moving-ensemble): draw its ensemble maps (mean, spread, min, max ... |  |
| `--ensemble-frames` export\|convert\|export-only | with --ensemble: export (default) takes each member frame the global door's export step already converted (members/\<run_id>/export) and converts only the frames no export holds; convert converts every member's history ... |  |
| `--ensemble-gust` | experimental, with --ensemble: make each member's 10 m gust from its converted frame (the single-run 10m_wind_gusts formula) so the ensemble gust maps are drawn |  |
| `--ensemble-jobs` N | with --ensemble: members converted side by side (default: a quarter of the cores) |  |
| `--ensemble-out` DIR | with --ensemble: where the maps and manifest go (default RUN/ensemble-products) |  |
| `--ensemble-percentiles` | experimental, off by default: with --ensemble, also draw the 10th, 25th, 50th (median), 75th and 90th percentiles across the members of 1, 3 and 6 h and total precipitation, 10 m wind and gust |  |
| `--ensemble-percentiles-only` | experimental: with --ensemble, draw only the percentile maps (as --ensemble-percentiles draws them), for a host that draws the other ensemble maps by another route |  |
| `--ensemble-valid-time` YYYY-MM-DD_HH:MM:SS | with --ensemble: only these valid times (repeatable) |  |
| `--ensemble-window` WINDOW | with --ensemble: the converter window every member is drawn on (default mesh: the members' shared mesh; for a storm-following ensemble the box around every member's refined area) |  |
| `--forecast` DIR | the same folder, by flag |  |
| `--frame-jobs` N\|auto | frames each view converts and imports at a time. auto (default): from the host's available memory and cores (8 history files of memory per frame in flight, half of what is available, at most 8); 1 where memory cannot be ... |  |
| `--global-size` | size of a global map, WIDTHxHEIGHT in pixels | 1800x1000 |
| `--history` FILE | history frames, instead of --forecast |  |
| `--init` FILE | the run's init file: zgrid for pressure-level maps and soundings |  |
| `--keep-frame-cache` | leave this run's converted frames for a later pass to reuse (the live draws pass it; the full pass reuses them and removes them) |  |
| `--keep-scratch` | keep the scratch folder |  |
| `--live-frames` FILE | the first look's live-frames.json: frames it rendered into this tree keep their maps; this pass draws missing maps and the points (the doors pass it) |  |
| `--map-set` full\|standard\|lite | which maps every view draws: full (default), every map the run carries the fields for; standard, the shorter set of 0.7.13, for a quicker pass; lite, the standard set with the parcel, helicity and shear maps left out of ... |  |
| `--mesh` FILE | the run's grid file (cell centres, connectivity, areas) |  |
| `--model-label` | the model the maps and soundings name, top left (the mesh spacing is added, e.g. 'hex 121 km'; a map's row takes 32 characters, a longer name ends in its whole words and '...'); default: hex |  |
| `--no-global` | draw no global maps |  |
| `--no-member-frames` | with --ensemble: do not keep the members' converted frames beside the manifest (woof ensemble-products needs them to score against MRMS) |  |
| `--no-mesh-view` | draw no maps of the whole mesh |  |
| `--no-store` | do not keep the run's store (\<case>/store: every hour on every view of the mesh, with the 'globe' keep profile's planes, which `woof hex redraw` draws the globe's layers, the soundings and every offered map from after ... |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--quiver-reference` KT | the key arrow's speed in knots; default: one speed a level, the same at every hour |  |
| `--quivers` | draw the wind as straight arrows scaled by speed, with a key, in place of barbs |  |
| `--regional-size` | size of a regional map, WIDTHxHEIGHT in pixels | 1400x1000 |
| `--remap` auto\|product\|nearest | see `woof hex render --help`; default: product (linear state, conservative precipitation) |  |
| `--requested-point` LAT,LON | the place the run was asked for: without --points its sounding and meteogram come first, before the cities (the doors pass it) |  |
| `--scratch` DIR | folder for temporary files |  |
| `--simulation-start` YYYY-MM-DD_HH:MM:SS | start time of the forecast, YYYY-MM-DD_HH:MM:SS (default: read from the run) |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--source-label` TEXT | source credit printed on each map (1-160 printable ASCII characters), e.g. which ensemble member it came from; default: WOOF-HEX-A and the version, where the renderer supports it |  |
| `--store-record-all` | the store this stage starts keeps every plane the importer can make (the 'all' keep profile, as woof hex store --record-all); default: the 'globe' profile |  |
| `--tiles` none\|auto\|regional | regional tiles on the regional views (see `woof hex render --tiles`): auto (default) adds the six cuts where a view has more grid points across than its picture has pixels (a 3 km CONUS domain); regional always; none ... |  |
| `--units` auto\|us\|metric | the units of every map, sounding and meteogram: us (F, inches), metric (C, mm), or auto (default): US units inside the United States and metric elsewhere, by the place the run was made for, one system a view |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--convert-exe` FILE | another build of rw_mpas_convert, the grid converter |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--points-exe` FILE | another build of rw_mpas_points, the sounding program |  |
| `--renderer-exe` FILE | another build of the map renderer |  |

## `woof hex recentre`

experimental: recentre an ensemble's starts on a supplied analysis (GPU; rim taper on limited-area meshes).

| Common option | What it does | Default |
|---|---|---|
| `--analysis` INIT.nc | a hex init on the members' mesh at their start time | required |
| `--ensemble` RUN | an ensemble's work folder (its ensemble.json) or the ensemble.json itself | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--no-rim-taper` | recentre the boundary zone fully too (a limited-area member then starts on the analysis in its specified rows while its boundary frame is recentred to match) |  |
| `--recenter-humidity`, `--humidity` relative\|specific | vapour, cloud and snow as a ratio (relative, default) or additively (specific) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex redraw`

draw any product, hour and view of a kept run again from its store alone (no model files needed).

| Common option | What it does | Default |
|---|---|---|
| `--list` | list the store's views, hours and products |  |
| `--products` | comma-separated slugs from the renderer's product list, var:PLANE for any stored plane, or all (every product the store can draw; no heavy one without --heavy) |  |
| `--hours` | hours: all, 6, 0-12, f006,f012 (default all) |  |
| `--view` | the store view(s) to draw: a name from --list, comma-separated, or all; with --bare-frame, auto (default) takes every view the box touches |  |
| `--out` DIR | where the pictures go |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--again` | draw again the hours that are already whole in the folder (default: an hour drawn from the same store hour, products and renderer is left as it is) |  |
| `--bare-frame` W,E,S,N | draw bare equirectangular frames of this box (degrees; the order of the renderer's --bounds): the filled field alone, transparent where the product draws nothing, row 0 north, every view the box touches laid finest over ... |  |
| `--basemap-dir` DIR | folder of the map outlines (default: the installed ones) |  |
| `--centre-read` | experimental: write each fine area only down to the level whose texel is under 0.707 of its smallest cell, which is all a page that reads each cell at its centre (run.cells) needs; smaller tiles (about 40 % of an hour's ... |  |
| `--cpu-threads` | cores to draw on (default: all this process may use); one renderer start takes 4 |  |
| `--default-layer` SLUG | the product a page opens this run on (the manifest's run.defaultLayer; default none, or the profile's) |  |
| `--heavy` | allow the heavy products (the ECAPE family; they about double the work) |  |
| `--no-cell-centres` | do not write cells.wcc (the mesh's cell centres, named in the manifest as run.cells: the page draws each cell to its own edge with it) |  |
| `--no-cells` | draw a hex store's tiles bilinearly from its grids, as before (not cell for cell), with no cells.wcc |  |
| `--only-drawable` | draw each named product on the views that can draw it, and list the rest by name (REDRAW not drawable here: ...) instead of stopping before anything is drawn (for a caller drawing a long list, such as the globe feed) |  |
| `--profile` NAME | a named globe product profile (data/globe-profiles.v1.json): draw exactly its products and open the run on its default layer; globe-demo is the published 20 km demo set |  |
| `--run-id` | the manifest's run id (default hex-\<case>) |  |
| `--run-name` | the manifest's run name (default the store's label) |  |
| `--size` WxH | picture size (default 1400x1000; 2048x1024 for a bare frame) |  |
| `--tiles` | draw the globe's data tiles into --out instead of maps (woof hex tiles): every product of the renderer's table (or --products) for --hours, cell for cell on a hex mesh |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--keep-work` | (for this command's own helpers) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--renderer-exe` FILE | rw_wrfbatch (default: the one that wrote the store, else the door's) |  |
| `--tiles-exe` FILE | rw_wxtiles (default: beside the renderer) |  |

## `woof hex regional`

one command: limited-area hex at a point from a regional source (mesh, intermediate, init, boundaries, forecast, products; the contract deck runs only with --stage contract).

| Common option | What it does | Default |
|---|---|---|
| `--point` LAT,LON | centre of a circular fine core (or draw one: --shape, --ellipse) |  |
| `--fine-dx-m` | fine spacing (default: the row's) |  |
| `--radius-km` | fine core radius (default: the row's) |  |
| `--cycle` YYYY-MM-DDTHH | the source cycle (UTC), or latest: the newest one the source has posted for a run of this length; not given when the region is cut from a kept hex run (--parent-*) |  |
| `--hours` | forecast length (default: the row's) |  |
| `--source` | init-source row: a limited-area row, or a global row such as gfs, which drives the region from its own later leads (default: hrrr where its grid holds the whole region, gfs elsewhere); `woof hex sources` lists them |  |
| `--work-dir` DIR | folder the whole run is written to | required |
| `--history-every-minutes` | minutes between history frames |  |
| `--shape` FILE | a drawn fine core: a Shape row JSON (polygon with [lat, lon] vertices, lat_lon_box or cap) or GeoJSON; the outline is grown by one ramp so the whole drawn area gets the fine spacing |  |
| `--ellipse` LAT,LON,SEMI_MAJOR_KM,SEMI_MINOR_KM[,AZIMUTH_DEG] | a drawn elliptical fine core (azimuth of the major axis from north) |  |
| `--boundary-source` | source for lateral boundaries (the start row's default) |  |
| `--devices`, `--samehost-devices` D0,D1,... | CUDA-visible card ordinals, one rank each (e.g. 0,1); default: the free cards that pay for themselves, about 65,000 columns each, more where only that holds the region |  |
| `--stage` plan\|all\|mesh\|intermediate\|init\|lbc\|forecast\|products\|analysis\|contract\|recentre\|ensemble-products | run all stages (default), one named stage, or print the plan |  |
| `--no-products` | end at the history frames |  |
| `--members` SPEC | source members, or generated stochastic identities for a deterministic source, e.g. 1-30: each member's init, then the members resident on the card in groups (see --members-per-card) |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--background-km` | the halving ladder's coarsest spacing; --fine-dx-m must be a rung of it (background / 2^k) |  |
| `--boundary-cycle` YYYY-MM-DDTHH | boundary source cycle, possibly earlier than the start cycle; for a named blend (hrrr-gfs) also the run its outside half starts from |  |
| `--boundary-interval-hours` H | boundary step of a table source (gfs, ifs, gefs ...) |  |
| `--boundary-member` TOKEN | experimental: the boundary source's member when it differs from the start's (a REFS start with GEFS, IFS ENS or AIFS ENS edges: --boundary-source gefs --boundary-member 3; or another REFS member: --boundary-member m001) |  |
| `--boundary-recipe` default\|noaa | boundary hydrometeors by parent model (default: the producer's existing recipe); noaa follows exrrfs_lbc.sh and can produce edge echoes with GFS |  |
| `--boundary-stream` on\|off | on (default; $WOOF_HEX_BOUNDARY_STREAM): a table-road region on a suite with no producer of its own, and a packaged source (RRFS, a REFS member) on any suite, starts its forecast once its first two boundary times are ... |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--card` | a measured card key, so the mesh plan prices the cull on it |  |
| `--cards` N | with --roster: the cards the members run on, 0 to N-1, one member a card while there are cards enough |  |
| `--cards-per-member` N\|auto | cards one member runs on (the forecast door's same-host ranks; default auto: 1 when a member fits one card, else the fewest cards whose per-rank price fits) |  |
| `--deep-soil-temperature` era5\|islscp-i | a producer suite (hrrrv5): the deep-soil temperature its static is built with (default era5; islscp-i is NOAA's soiltemp_1deg, licence unclear) |  |
| `--earth2-input` DIR | for a generated --source (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder (`woof fetch --source earth2-\<model>`, holding the member and the run's hours) the start and every boundary hour read, with no ... |  |
| `--ensemble-percentiles` | experimental, off by default: with --members, draw the ensemble maps with the 10th, 25th, 50th (median), 75th and 90th percentiles across the members of precipitation, 10 m wind and gust (products --ensemble ... |  |
| `--fast` on\|off | the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 (docs/fast-mode.md) |  |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--geog` | WPS_GEOG root for the static |  |
| `--geometry` {1,2} | the generator's geometry. 2 (the default) builds every spacing as asked (no halving ladder), holds the fine spacing to the outline, grows it by one rate per cell (3.7 % for the default 18-cell width) and hands out no ... |  |
| `--grib-dir` | already-fetched source files (default: \<work-dir>/grib; missing hours are fetched) |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init-jobs` N\|auto | member inits built at once (default auto: one per four cores, bounded by host RAM) |  |
| `--lagged` | earlier source-cycle offsets in hours, e.g. 0,6,12,18; Cartesian product with --members |  |
| `--lattice` EXPERIMENT.toml | with --roster: the experiment `woof domain` wrote for the roster's regional members, whose grid every pooled hour is put on (default: the roster's own regional.domain) |  |
| `--lbc-jobs` N | boundary frames remapped at once |  |
| `--lead-hours` L | start from the source cycle's forecast at lead L: its fields at cycle + L are the start state, valid at cycle + L, and its later leads drive the boundary (table sources, and rrfs-ens, rrfs and hrrr through their own ... |  |
| `--max-wait-minutes` | with --cycle latest: how long past its due time to wait for the newest due cycle to post before refusing (default 120) |  |
| `--member` TOKEN | the member of an ensemble source: rrfs-ens m001..m005 (m003, 3 and 003 are the same member; NOAA publishes no control), gefs 0 (the control) to 30; the start and every boundary hour read it |  |
| `--member-physics` SUITE[,SUITE...] | with --members: the members' physics suites, dealt in turn (hrrrv5,convection_permitting: every other member); MEMBER=SUITE gives one member its own |  |
| `--members-per-card` N\|auto | resident members per group, 1 or more; the card's priced memory refuses what does not fit (default: the co-tenancy table's limit, capped by what the card's memory holds) |  |
| `--mesh-spec` ROW.json | a mesh row (gpuwm-hex.mesh-ask/v1) with a region domain: zones of any shape and spacing, nesting, grading, background, rim distance and rim spacing; instead of --point/--shape/--ellipse, --fine-dx-m, --radius-km and ... |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--noaa-settings` | hrrrv5 with NOAA's own choices where this release makes others: TEMPO v3.0.3 and no corrections, RUC's own melting of snow, transpiration, water, ground cover and ground step, NOAA's soil start and edge drop counts ... |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--outside-member` TOKEN | with a blended --source whose two halves are both ensembles (refs-gefs): the outside row's member; --member names the inside row's |  |
| `--parent-grid` FILE | the parent's grid |  |
| `--parent-history-dir` DIR | the parent's native history frames (*history.YYYY-MM-DD_HH.MM.SS.nc) |  |
| `--parent-init` FILE | the parent's init (its geometry, vertical grid and reference state) |  |
| `--parent-start` YYYY-MM-DDTHH[:MM] | the parent frame the region starts from |  |
| `--parent-static` FILE | the parent's static |  |
| `--poll-seconds` | with --cycle latest: seconds between checks while waiting (default 60) |  |
| `--prepare-ahead`, `--no-prepare-ahead` | with --members, each member's forecast starts as soon as its own start (and a region's boundaries) is written, while the other members are still being prepared (default on; groups form from the members ready, and the ... |  |
| `--ramp-onset` WIDTHS | geometry 2 only: transition widths (0 to 6) over which the ramp's growth rises to its full rate, so the fine zone's line is a bend and not a corner; fewer cells that are not hexagons inside the core, a few per cent more ... |  |
| `--recenter-humidity` relative\|specific | with --recenter-on: vapour, cloud and snow move as a ratio (relative, the default; never negative) or additively (specific; a negative member is refused) |  |
| `--recenter-on` INIT.nc | experimental: recentre every member's start on this analysis (a hex init on the same mesh and start time): analysis plus member minus the members' mean, on the GPU, the increment tapered to zero over the boundary zone ... |  |
| `--roster` ROSTER.json | EXPERIMENTAL, off by default: a gpuwm.roster.v1 member roster whose hex.mesh is "region"; its rows whose engine is hex run as the members of one region (each row's start, boundary run and stochastic physics; the roster ... |  |
| `--row` | limited-area row of data/countries.v1.json (default: the table's own default) |  |
| `--skeb`, `--no-skeb` | stochastic kinetic-energy backscatter (Shutts 2005; Berner et al. 2009); overrides the skeb key of --stochastic |  |
| `--skip` STAGE | leave a stage out; repeat to leave out several |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--source-cache` DIR | a fetch cache shared between runs of one cycle: a REFS member's deterministic companion objects are fetched once per cycle and lead and linked into each member's grib folder |  |
| `--source-parameters` | table-declared KEY=VALUE selectors |  |
| `--sppt`, `--no-sppt` | stochastically perturbed parameterization tendencies (Buizza et al. 1999; Palmer et al. 2009); overrides the sppt key of --stochastic |  |
| `--start-condensate` auto\|source\|companion | auto (default): a REFS member, which publishes no cloud and no precipitation, takes them from the deterministic RRFS of the same cycle and lead (its clouds, on the member's winds), and is built as published, with one ... |  |
| `--stochastic` JSON | member options; default SPPT+SKEB on for every ensemble of more than one member |  |
| `--stochastic-seed` | seed of the members' random physics (default: made from the forecast's start time, so another day draws other patterns and the same order repeats) |  |
| `--storm-center` LAT,LON | vitals/tracker storm center in degrees |  |
| `--storm-merge` SOURCE | inner-core donor source; opt-in balanced initialization |  |
| `--storm-merge-grid` SOUTH,WEST,DEGREES,NX,NY | initialization lattice; background is resampled before insertion |  |
| `--storm-merge-input` FILE | a donor source file (repeatable; required with --storm-merge): the files the donor source's ordinary fetch writes |  |
| `--storm-merge-into-member` | the background is one ensemble member and the donor a deterministic core: each member takes the same inner core and keeps its own environment |  |
| `--storm-merge-perturb-member` K/N | TC-VP1: member K of an N-member ensemble takes its own balanced perturbation of the merged core (intensity, RMW, position) drawn from the packaged table |  |
| `--storm-merge-perturb-row` ROW | row of woof/data/tc/vortex_perturbation.json (default: default) |  |
| `--storm-merge-perturb-table` TABLE.json | a vortex perturbation table other than the packaged one |  |
| `--storm-merge-perturb-vitals` VITALS.json | tc-vitals/1 document (rw_tc_vitals) whose record at the initial time centres the draws |  |
| `--storm-merge-radius-km` | radius around --storm-center inside which the donor core replaces the background whole (default 150 km) |  |
| `--storm-merge-supplement` ROLE=FILE | a supplementary donor file under the role its packaged composition names (repeatable) |  |
| `--storm-merge-width-km` | width of the ring outside that radius over which the donor blends smoothly into the background (default 150 km) |  |
| `--vertical-spec` | the vertical grid: a file, or a packaged grid's name (l127-v3: 127 levels to 66.3 km with its upper damping, from gfs; l127-v2: 127 levels to 45 km; l59-v1, experimental: 59 levels to 30 km with HRRRv5's 18 m lowest ... |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |
| `--workers` | intermediate decoder workers | 4 |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--gpuwm-checkout` | woof tree whose seam files the forecast runs (default: the installed engine) |  |
| `--mesh-exe` FILE | another build of rw_mpas_mesh for the mesh stage (default: the one this install resolves, WOOF_HEX_RW_MPAS_MESH first); passed to mesh-plan as given |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--samehost-column-cost-model` tempo-start | experimental HRRRv5 TEMPO work estimate from the initialized forecast state |  |
| `--samehost-column-costs` FILE.npy | one finite positive work estimate or measured time per cell, in global grid cell order |  |
| `--samehost-layouts` | prebuilt N-rank K=3 layouts |  |
| `--samehost-part` | the partition file those layouts carry |  |
| `--samehost-partition` balanced-halo | experimental cut that balances cells, fine-core cells and optional column costs, then scores the actual three-ring halo |  |
| `--samehost-ranks` auto\|processes\|threads | each card's rank as its own process (auto: the default on Linux) or as threads of one process, which is slower than one card |  |
| `--shared-edges` | (for this command's own helpers) |  |
| `--table` | alternative row table (tests) |  |

## `woof hex render`

MPAS history -> product PNGs through the Rust path (rw_mpas_convert + rw_wrfbatch).

| Common option | What it does | Default |
|---|---|---|
| `--out` DIR | delivered PNG tree root (\<domain>/\<product>/\<valid-day>/) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--basemap-dir` DIR | the renderer's map geometry (natural_earth_10m/, natural_earth_110m/, us_counties_5m/) |  |
| `--compose` FILE | compose SEVERAL runs of the same hours into one frame: the coarse run everywhere, each fine run inside the ground that fine run actually resolves |  |
| `--compose-base-only` | with --compose, frame the same window from the same sources but convert the BASE alone |  |
| `--curved-quivers` | the same arrows bent along the flow through each point |  |
| `--diagnostics` FILE | the diag stream file (diag.T.nc) of exactly one --history's valid time, when it is not already beside the history under that name: the door pairs the two where the converter reads a history's diag stream, and refuses a ... |  |
| `--field-set` full\|surface\|record | converter field set (default: full). record also carries every other 2-D plane of the history under its own name (MPAS_\<NAME>), drawn as var:wrf_mpas_\<name>: the GFS v17 history stream (gfs-sfcf.*.nc ... |  |
| `--frame-jobs` N | frames converted at a time and, with --series, imported at a time (rw_mpas_convert --jobs, rw_wrfbatch --import-jobs) |  |
| `--frames` | renderer frame selection within each store (default: all) |  |
| `--grid-label` TEXT | the picture's headline grid name in place of the mesh's (e.g. 'Core zoom {spacing}'; '{spacing}' becomes the spacing of the mesh cells the picture samples, finest first: 'Core zoom 8-38 km'), at most 32 characters |  |
| `--heavy` | include the heavy product family (off by default) |  |
| `--history` FILE | MPAS history netCDF file(s), one frame each |  |
| `--init` FILE | the run's init netCDF (the file the forecast started from) |  |
| `--keep-scratch` | keep the scratch dir after a clean run |  |
| `--label` MODEL_MESH | leading token of every delivered filename, which reads \<label>_\<YYYYMMDD>_\<HH>z_f\<lead>_\<product>.png (default: hex_ plus the mesh file's name without its role tokens, e.g. hex_x1.2621442); the plots name the model from ... |  |
| `--mesh` FILE | the run's grid/static netCDF with cell coordinates |  |
| `--model-label` NAME | the model the plots name (metadata row and headline grid label, e.g. 'hex 15 km'), at most 32 characters, the metadata row's limit; a longer name is shortened to its whole words that fit, with '...', and the door says ... |  |
| `--nc-format` netcdf4\|cdf5\|cdf2 | format of the converted frames kept with --keep-scratch: netcdf4 (default, compressed), or cdf5 or cdf2, the uncompressed classic formats |  |
| `--overlays` FILE.json | points, lines and labels drawn on every map over the graticule (the renderer's --overlays schema: report rings, city names) |  |
| `--products` | renderer product selection: all\|direct\|derived\|heavy\|windowed or comma-separated slugs (default: all) |  |
| `--quiver-reference` KT | the key arrow's speed in knots; default: one speed a level, the same at every hour |  |
| `--quivers` | draw the wind as straight arrows scaled by speed, with a key, in place of barbs |  |
| `--remap` auto\|product\|nearest | how mesh fields reach the render grid. 'product' (the default for a single run): linear barycentric on the mesh's own Delaunay triangles for state, first-order area-conservative for accumulated precipitation (the frame ... |  |
| `--scratch` DIR | conversion/render scratch dir OUTSIDE --out (default: sibling \<out>.render-scratch) |  |
| `--series` | import every frame into ONE store and draw the series with one renderer start |  |
| `--simulation-start` YYYY-MM-DD_HH:MM:SS | run start, for true lead hours in filenames |  |
| `--size` | output pixels as WIDTHxHEIGHT (default: 1200x900) |  |
| `--source-label` TEXT | source credit printed on each picture (1-160 printable ASCII characters); default: WOOF-HEX-A and the version, where the renderer supports it |  |
| `--tiles` none\|auto\|regional | regional tiles: the whole window plus six cuts of it (nw, nc, ne, sw, sc, se: three columns by two rows, overlapping), each an exact sub-grid of the window, filed as \<view>/\<product>/\<tile>/\<valid-day>/ with 'full' for ... |  |
| `--units` auto\|us\|metric | the units of every map, sounding and meteogram: us (F, inches), metric (C, mm), or auto (default): US units inside the United States and metric elsewhere, by the place the run was made for, one system a view |  |
| `--view` NAME | what the window shows, as the folder and filename token (north-america, polar, ...); lower case, digits and '-' |  |
| `--window` | render window. 'mesh' is DERIVED from the mesh you pass: the cells within 2x the minimum spacing are its refined region, and the window is centred on them at their median spacing. 'global' is the whole sphere at the ... |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--convert-exe` FILE | rw_mpas_convert binary (else $WOOF_HEX_RW_MPAS_CONVERT, then PATH) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--renderer-exe` FILE | rw_wrfbatch binary (else $WOOF_HEX_RW_WRFBATCH, $WOOF_RW_WRFBATCH, then PATH) |  |

## `woof hex resume`

go on with a forecast that stopped, or run a finished one longer.

| Option | What it does | Default |
|---|---|---|
| `--hours` N | run on to N forecast hours instead |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex run-plan`

print a global row's run plan as JSON (paths, commands, card estimate) and exit.

| Common option | What it does | Default |
|---|---|---|
| `--row` | required (except with --list): a row of data/global-runs.v1.json (see --list) |  |
| `--cycle` | required (except with --list): YYYY-MM-DDTHH, the init cycle; or latest: the source's newest due cycle, waited for until it posts (see --max-wait-minutes) |  |
| `--hours` | forecast length (default: the row's) |  |
| `--source` | init-source row (default gfs; see init-source --list) |  |
| `--work-dir` | required (except with --list): the run folder (mesh link, start, forecast, maps) |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--accept-licence` LICENCE | research-only model opt-in naming each exact code/weight licence |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--cache-dir` | mesh and static cache (default $WOOF_HEX_GLOBAL_CACHE, else $XDG_CACHE_HOME/gpuwm-hex/global, else ~/.cache/gpuwm-hex/global) |  |
| `--cards-per-member` N\|auto | cards one member runs on (the forecast door's same-host ranks; default auto: 1 when a member fits one card, else the fewest cards whose per-rank price fits) |  |
| `--chemistry-config` | N-species chemistry transport configuration, forwarded to forecast |  |
| `--devices` D0,D1,... | cards to run on (default: the free cards that pay for themselves, about 65,000 columns each, more where only that holds the run); one card (--devices 1) runs the forecast alone on that card, two or more split it into ... |  |
| `--earth2-input` DIR | for a generated --source (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder (`woof fetch --source earth2-\<model>`) every start reads in place, with no inference (--members k reads member k) |  |
| `--ensemble-percentiles` | experimental, off by default: with --members, draw the ensemble maps with the 10th, 25th, 50th (median), 75th and 90th percentiles across the members of precipitation, 10 m wind and gust (products --ensemble ... |  |
| `--export-field-set` surface\|full | which fields the export stage writes: surface, or full with the pressure levels | surface |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--from-last-hour` | start from the source's LAST forecast hour for --cycle (IFS HRES 00/12Z: 360 h) and run --hours on: the hours past the source are a free run of our own model, and the receipt says so |  |
| `--geog` | WPS_GEOG root for the static (default: rw_mpas_static's own, which `woof fetch-geog` stages) |  |
| `--grib2` | also write GRIB2: one wrfsfc and one wrfprs file a valid time, with a manifest, by the engine's exporter (`woof export-grib2`) in the export stage |  |
| `--history-every-minutes` | minutes between history frames |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init-jobs` N\|auto | member inits built at once (default auto: one per four cores, bounded by host RAM) |  |
| `--lagged` | earlier source-cycle offsets in hours, e.g. 0,6,12,18; Cartesian product with --members |  |
| `--lead-hours` H | start from this forecast hour of --cycle (a forecast source's own cadence, e.g. GFS 2026-10-23T18 --lead-hours 348); the run's start is cycle + H |  |
| `--max-wait-minutes` | with --cycle latest: how long past its due time to wait for the newest due cycle to post before refusing (default 120) |  |
| `--member` | one member of an ensemble source (e.g. gefs) |  |
| `--members` SPEC | source members, or generated stochastic identities for a deterministic source, e.g. 1-30: each member's init, then the members resident on the card in groups (see --members-per-card) |  |
| `--members-per-card` N\|auto | resident members per group, 1 or more; the card's priced memory refuses what does not fit (default: the co-tenancy table's limit, capped by what the card's memory holds) |  |
| `--memory-margin` FRACTION | passed to the forecast door: the share over a one-card MPAS-route run's peak kept free (default 0.10); lower only to run a mesh that fills its card, with a warning |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--observation-config` | observation scorecard overrides (the region stays the row's) |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--physics-row` | override the row's physics arm: mpas (MPAS-A's suite by mesh; the arm under gfs_v17, the default of a global run from a gfs_v17 start source), arwen, morrison |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--poll-seconds` | with --cycle latest: seconds between checks while waiting (default 60) |  |
| `--prepare-ahead`, `--no-prepare-ahead` | with --members, each member's forecast starts as soon as its own start (and a region's boundaries) is written, while the other members are still being prepared (default on; groups form from the members ready, and the ... |  |
| `--sea` forecast\|start | sea temperature and sea ice during a gfs_v17 run: forecast (the default past 24 hours) follows the dated records of the source's own forecast, or GFS's for a source without them; start keeps the first hour's |  |
| `--skeb`, `--no-skeb` | stochastic kinetic-energy backscatter (Shutts 2005; Berner et al. 2009); overrides the skeb key of --stochastic |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--sppt`, `--no-sppt` | stochastically perturbed parameterization tendencies (Buizza et al. 1999; Palmer et al. 2009); overrides the sppt key of --stochastic |  |
| `--staged` | directory already holding the source's files (init-source --staged) |  |
| `--stochastic` JSON | member options; default SPPT+SKEB on for every ensemble of more than one member |  |
| `--stochastic-seed` | seed of the members' random physics (default: made from the forecast's start time, so another day draws other patterns and the same order repeats) |  |
| `--vertical-spec` | versioned vertical grid and runtime settings: a file, or a packaged declaration's name (l127-v3: the 127-level grid, lid at 66.3 km, with the wind sponge; l127-v2, lid at 45 km, stays selectable by name; packaged ... |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |
| `--wind-farms` uswtdb\|TABLE\|off | opt-in Fitch turbine drag and TKE |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--table` | alternative table (tests) |  |

## `woof hex s2s`

multi-week (7 days and longer) global ensembles with persistent checkpoint recovery.

| Common option | What it does | Default |
|---|---|---|
| `--row` | required (except with --list): a row of data/global-runs.v1.json (see --list) | required |
| `--source` | init-source row (default gfs; see init-source --list) |  |
| `--cycle` | required (except with --list): YYYY-MM-DDTHH, the init cycle; or latest: the source's newest due cycle, waited for until it posts (see --max-wait-minutes) | required |
| `--members` COUNT | total output member count (1 or more, default: 4); balanced across --lagged offsets |  |
| `--days` | forecast days (7 or more); the minimum is the week-1 product window; verification covers the first ten days or the whole shorter run; shorter experiments are not seasonal-skill qualification | required |
| `--work-dir` | required (except with --list): the run folder (mesh link, start, forecast, maps) | required |
| `--devices` D0,D1,... | cards to run on (default: the free cards that pay for themselves, about 65,000 columns each, more where only that holds the run); one card (--devices 1) runs the forecast alone on that card, two or more split it into ... |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--accept-licence` LICENCE | research-only model opt-in naming each exact code/weight licence |  |
| `--analysis-reference` SOURCE:CYCLE=INIT.nc | prepared gfs\|era5 analysis and source receipt for direct GPU verification; GFS is fetched otherwise |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--cache-dir` | mesh and static cache (default $WOOF_HEX_GLOBAL_CACHE, else $XDG_CACHE_HOME/gpuwm-hex/global, else ~/.cache/gpuwm-hex/global) |  |
| `--cards-per-member` N\|auto | cards one member runs on (the forecast door's same-host ranks; default auto: 1 when a member fits one card, else the fewest cards whose per-rank price fits) |  |
| `--chemistry-config` | N-species chemistry transport configuration, forwarded to forecast |  |
| `--climatology` | ERA5 window climatology on the product grid |  |
| `--dry-run` | print the complete plan without downloads or GPU work |  |
| `--earth2-input` DIR | for a generated --source (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder (`woof fetch --source earth2-\<model>`) every start reads in place, with no inference (--members k reads member k) |  |
| `--energy-climatology` | dated energy window climatology for historical energy anomalies |  |
| `--energy-table` | table-driven turbine and horizontal PV proxy rows |  |
| `--ensemble-percentiles` | experimental, off by default: with --members, draw the ensemble maps with the 10th, 25th, 50th (median), 75th and 90th percentiles across the members of precipitation, 10 m wind and gust (products --ensemble ... |  |
| `--export-field-set` surface\|full | which fields the export stage writes: surface, or full with the pressure levels | full |
| `--fast` on\|off | the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 (docs/fast-mode.md) |  |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--from-last-hour` | start from the source's LAST forecast hour for --cycle (IFS HRES 00/12Z: 360 h) and run --hours on: the hours past the source are a free run of our own model, and the receipt says so |  |
| `--geog` | WPS_GEOG root for the static (default: rw_mpas_static's own, which `woof fetch-geog` stages) |  |
| `--grib2` | also write GRIB2: one wrfsfc and one wrfprs file a valid time, with a manifest, by the engine's exporter (`woof export-grib2`) in the export stage |  |
| `--history-every-minutes` | minutes between history frames |  |
| `--history-hours` 6\|24 | hours between history frames | 6 |
| `--hours` | forecast length (default: the row's) |  |
| `--hub-heights` | comma-separated hub heights in metres AGL, (10,1000] | 80,100 |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init-jobs` N\|auto | member inits built at once (default auto: one per four cores, bounded by host RAM) |  |
| `--lagged` | offsets in hours; balance total members across them; deterministic default uses earlier published cycles |  |
| `--lead-hours` H | start from this forecast hour of --cycle (a forecast source's own cadence, e.g. GFS 2026-10-23T18 --lead-hours 348); the run's start is cycle + H |  |
| `--max-wait-minutes` | with --cycle latest: how long past its due time to wait for the newest due cycle to post before refusing (default 120) |  |
| `--member` | one member of an ensemble source (e.g. gefs) |  |
| `--members-per-card` N\|auto | resident members per group, 1 or more; the card's priced memory refuses what does not fit (default: the co-tenancy table's limit, capped by what the card's memory holds) |  |
| `--memory-margin` FRACTION | passed to the forecast door: the share over a one-card MPAS-route run's peak kept free (default 0.10); lower only to run a mesh that fills its card, with a warning |  |
| `--mjo-reference` | qualified fixed RMM/BSISO EOFs and dated backgrounds JSON |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--observation-config` | observation scorecard overrides (the region stays the row's) |  |
| `--ocean-mode` prognostic\|prescribed | coupled mixed-layer ocean and thermodynamic ice (default); prescribed uses dated records |  |
| `--ocean-options` JSON | declared mixed-layer/sea-ice parameter overrides; recorded and checked on restart |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--physics-row` | override the row's physics arm: mpas (MPAS-A's suite by mesh; the arm under gfs_v17, the default of a global run from a gfs_v17 start source), arwen, morrison |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--poll-seconds` | with --cycle latest: seconds between checks while waiting (default 60) |  |
| `--prepare-ahead`, `--no-prepare-ahead` | with --members, each member's forecast starts as soon as its own start (and a region's boundaries) is written, while the other members are still being prepared (default on; groups form from the members ready, and the ... |  |
| `--prepared-init` CYCLE[:MEMBER]=PATH | reuse an existing init with its matching init-source-receipt.json |  |
| `--product-region` NAME:SOUTH,NORTH,WEST,EAST | additional regional S2S maps; repeatable; west>east crosses the date line |  |
| `--research-data-license` copernicus-products | ERA5 data licence recorded in the receipt (Licence to Use Copernicus Products: commercial use permitted with attribution; default) |  |
| `--s2s-export-window` | existing export door window; full fields for every member | global |
| `--s2s-observations` | qualified weekly ERA5 NetCDF and daily observed RMM manifest |  |
| `--s2s-reference-license` | explicit research opt-in for a non-permissive reference data licence |  |
| `--sea` forecast\|start | sea temperature and sea ice during a gfs_v17 run: forecast (the default past 24 hours) follows the dated records of the source's own forecast, or GFS's for a source without them; start keeps the first hour's |  |
| `--seed` | seed of the members' random physics (default: made from --cycle, so another day draws other patterns and the same order repeats) |  |
| `--skeb`, `--no-skeb` | stochastic kinetic-energy backscatter (Shutts 2005; Berner et al. 2009); overrides the skeb key of --stochastic |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--sppt`, `--no-sppt` | stochastically perturbed parameterization tendencies (Buizza et al. 1999; Palmer et al. 2009); overrides the sppt key of --stochastic |  |
| `--stage` all\|mesh\|static\|init\|surface\|forecast\|export\|products\|diagnostics\|verify | run one stage, or all | all |
| `--staged` | directory already holding the source's files (init-source --staged) |  |
| `--stochastic` JSON | member options; default SPPT+SKEB on for every ensemble of more than one member |  |
| `--stochastic-seed` | seed of the members' random physics (default: made from the forecast's start time, so another day draws other patterns and the same order repeats) |  |
| `--surface-cycle` | surface forecast cycle for a source whose row carries a surface forecast block (CFS, GFS); default 48 hours before the earliest member init |  |
| `--surface-series` | existing dated native case-8 series for --ocean-mode prescribed; otherwise build it |  |
| `--surface-source` | surface forcing source; default CFS forecasts cover the whole future window |  |
| `--tc-climate` RECIPE | opt-in per-member GPU TC trajectories and daily GPI |  |
| `--vertical-spec` | versioned vertical grid and runtime settings: a file, or a packaged declaration's name (l127-v3: the 127-level grid, lid at 66.3 km, with the wind sponge; l127-v2, lid at 45 km, stays selectable by name; packaged ... |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |
| `--wind-farms` uswtdb\|TABLE\|off | opt-in Fitch turbine drag and TKE |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--table` | alternative table (tests) |  |

## `woof hex score`

score a retained hex forecast against observations through Rust.

| Option | What it does | Default |
|---|---|---|
| `--budget` | seconds all downloads together may take (default 3600) |  |
| `--config` | observation/reference metadata overrides |  |
| `--leads` | comma-separated whole forecast hours, default every retained frame |  |
| `--out` | folder or file the result is written to |  |
| `--timeout` | seconds one download may take (default 180) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex sensitivity`

adjoint of a scalar forecast metric to the initial state; writes the sensitivity fields and a map.

| Common option | What it does | Default |
|---|---|---|
| `--out` | output directory (receipt.json and the door's files) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--ad-backend` plan\|livetape | the derivative back end: plan (default) replays the recorded forecast with its derivative images; livetape (experimental, off by default) checks the tangent-linear and adjoint of the tempo_edmf suite's SA-TKE-EDMF ... |  |
| `--ad-grad-prec` f64\|f32\|auto | EXPERIMENTAL, with --reverse compiled: the type the reverse accumulates its gradients in. f64 (the default, also when the word is absent and HEX_AD_GRAD_PREC is unset), f32, or auto: f32 when --reverse-precision f32 ... |  |
| `--ad-preset` damped\|6h | EXPERIMENTAL, off by default: the engine's named stabilisation preset for the window's twins. damped: held convective and boundary-layer mass flux and TEMPO precipitation, Noah-MP's frozen-soil phase change and the ... |  |
| `--assets` | asset root of the operator rows (default: the installed runner package's) |  |
| `--boundary-layer` taped\|tape-free\|guarded\|floored\|training-live | training-live differentiates the weak-shear mixing coefficients on generated hrrrv5 rows |  |
| `--box` | region S,N,W,E in degrees |  |
| `--branch-judge` | EXPERIMENTAL, off by default; adjoint-test and param-grad only: each comparison forward also records its discrete branch choices, and where the +h and -h forwards switch branches in some columns the check is also judged ... |  |
| `--card` | GPU index (default: the CUDA_VISIBLE_DEVICES a scheduler set, else 0) |  |
| `--cards` | GPU indices A,B,... for a row whose window runs on several cards (a mesh above the one-card size); the first card holds the dycore |  |
| `--case` | for a limited-area mesh: the regional door's work directory (woof hex regional .. |  |
| `--check` full\|one | --suite gfs_v17: how the gradient is checked against the window's own forward. full (default): the temperature part on ten sizes and every other field on its own (about 36 forward runs), and a field those call wrong or ... |  |
| `--check-all` | sensitivity: check every field written along itself (one ladder of forward runs a field); param-grad: check every multiplier with a gradient alone |  |
| `--check-precision` f32\|f64 | precision of the comparison forwards used by the door's finite-difference check (default: f32, the forecast's binary32 state; f64: end-to-end binary64 comparison forward over the same coupled step so check rounding ... |  |
| `--checked-forward` | run the gradient window with every step boundary of the forward compared with the recording, as the answer check's windows do (slower; one program per objective; default: the row's gradient line where it has one) |  |
| `--chunk-cols` | columns the physics runs at a time (default: the most that fit the card's free memory, by the door's measured cost) |  |
| `--circle` | region LAT,LON,RADIUS_KM (default: every cell) |  |
| `--cloud-derivative` gated\|number\|number-taped\|shipped | on a row whose gradient line names the option (the 3 km storm row): the cloud scheme's derivative with rain and droplet number following the forecast (number), its experimental double tangent with taped reverse ... |  |
| `--compiled-card-mib` MIB | with --compiled-model regional-moist: the card memory the model and its step tape may hold (default: 92% of the card's free memory when it starts); a step that needs more stops by name |  |
| `--compiled-dycore-kernels` stock\|hoisted | EXPERIMENTAL, off by default, with --reverse compiled: the reverses of the dynamical core's kernels. stock (the default): the gather reverses, unchanged. hoisted: level-hoisted binary32 reverses of ten of the step's ... |  |
| `--compiled-model` regional-moist | EXPERIMENTAL, off by default, with --reverse compiled in place of --dycore-only. regional-moist: a limited-area mesh (--grid, its regional --init) with the v841 dynamical core, the eight TEMPO scalars transported and ... |  |
| `--compiled-start` FILE | with --compiled-model regional-moist: the state at the window start, a history (or init) file of the same mesh (default: --init) |  |
| `--compiled-tempo` generated\|zero-tape | EXPERIMENTAL, with --compiled-model regional-moist: the reverse of the model's TEMPO v3.2.5 twin. generated (the default): the generated twin's reverse, as before. zero-tape: the same forward, bit for bit; a ... |  |
| `--compiled-tempo-smooth` Q | EXPERIMENTAL, with --compiled-model regional-moist: run a SMOOTHED TEMPO and take its derivative (not TEMPO's): qc, qr, qi, qs, qg enter TEMPO as q r^3/(1+r^3), r = q/Q, the rest passes it untouched (mass kept; Q ... |  |
| `--cumulus` cu_ntiedtke\|cu_grell_freitas | with --init: record the forecast with this cumulus scheme on (config_convection_scheme; default: the row's recorded deck where the row names one (record_physics: the 12 km row records none, as its example plan), else ... |  |
| `--dot-bar` roundings\|strict | the whole-state dot's bar: roundings (default: within 4 single-precision roundings of the dot, and with 8 or more directions no one-signed drift) or strict (1e-07 relative, 0.84 of one rounding); WOOF_HEX_DOT_BAR sets ... |  |
| `--dt` | timestep in s (default: hex's rule, 6 s per km of nominalMinDc dividing the radiation step) |  |
| `--dycore-levels` N | with --reverse compiled: model levels of the dynamical core (default 45, 30 km top) |  |
| `--dycore-only` | with --reverse compiled: run the dry dynamical core step only (dynamics and scalar transport, no physics) started from --init on --grid |  |
| `--first-gradient` direct\|recorded | how a first gradient of a new forecast is made: recorded (record the forecast first, then every gradient on it replays the recording) or direct (no recording first; not in this build: the door says why and where it ... |  |
| `--gfs-start` | the gfs_v17 start's surface and land file (\<physics-init>.gfs_v17.nc; default: beside --init, else made by the gfs_v17 start door into OUT/start) |  |
| `--gradient-mesh` | native: on the mesh itself; NAME (such as 6km): on the table's coarser companion mesh of the same region, carried back to this mesh (sensitivity only; the receipt and the files say so); auto (default): this mesh's own ... |  |
| `--gradient-plan` | the companion mesh's plan package (a recording of the same start) in place of the table's |  |
| `--grid` | mesh grid file (default: the row's) |  |
| `--hrrrv5-rules` shipped\|experimental | experimental: window rules for the forecast route's paired tendency add, the two-month ozone, MYNN's correct-mode conversions and the HAILCAST diagnostics, for the recording and the window, on the double-precision cloud ... |  |
| `--init` | record a plan package from this init first (needs the recorder); not supported in WOOF 1.2.12: use --row's example plans |  |
| `--inner-model` full\|reduced\|simple | the linear model the windows run: full (default) is the row's own recorded derivative; reduced is that derivative with pieces left out by name (--inner-model-keep); simple is the purpose-built linear model a variational ... |  |
| `--inner-model-keep` PIECES | with --inner-model reduced: the pieces kept, a comma list of radiation, drag, land, ice, microphysics, boundary-layer (default: boundary-layer; the dynamics and the surface layer are always kept; every piece not listed ... |  |
| `--inner-physics` simplified | EXPERIMENTAL, off by default, with --compiled-model regional-moist: simplified adds, after TEMPO each step, SIMPLIFIED linearised physics for an inner loop (a grey broadband radiation, a bulk surface layer with a ... |  |
| `--inner-physics-keep` PIECES | with --inner-physics simplified: the pieces that run, a comma list of radiation, boundary-layer, land (default: all three); a piece left out is absent from the model; land without radiation is refused (its gradient ... |  |
| `--keep-forward` on\|off | on a row and route that name it (the 3 km storm row's default route): a further target in the same command and a later command that attaches take the forward of the gradient before, when their start is the same, and go ... |  |
| `--levels` | 1-based model levels, 'a-b' or 'a,b' (default: every level) |  |
| `--livetape-capture` | livetape: a capture written by python -m woof.hex.ad.livetape.capture |  |
| `--livetape-fields` | livetape: comma-separated input fields (default all) |  |
| `--livetape-max-columns` | livetape: check the first N columns only |  |
| `--livetape-plan` | livetape: a tempo_edmf run's global-plan.json; its forecast is run in this process up to the first boundary-layer launch and the arguments are captured there |  |
| `--map-level` | 1-based model level of the map (default: the level that carries most of the drawn field: dJ/dqv for a qv measure, dJ/dtheta for any other) |  |
| `--mesh` | mesh name (found in WOOF_HEX_AD_MESH_PATH or the hex mesh cache), grid file, or directory |  |
| `--metric` | metric of the table (default theta_m): pressure_p, qc, qr, qv, rho, theta, theta_m, w |  |
| `--need-host-mib` | host memory the window needs (default: the row's measured need; a row with none is not checked) |  |
| `--need-mib` | free card memory to wait for before the window (default: the row's need) |  |
| `--no-map` | write the fields only |  |
| `--no-self-dot` | skip the strict check: the receipt's valid reads null (not checked), or false when a failed verdict is kept for this operator |  |
| `--objectives` | a JSON list of objectives ({metric, levels, box, circle, name}; a word an entry leaves out is this command's): every one in this command, each in its own folder oNN under --out with its own sensitivity.nc, map and ... |  |
| `--oro` | GSL-drag orography file (default: \<mesh>.ugwp_oro_data.nc beside the grid) |  |
| `--physics-mode` exact\|correct | the forecast the tangent and adjoint are of (default exact: every plan is recorded in exact mode and the derivative rows are of that arithmetic) |  |
| `--plan` | a recorded plan package directory |  |
| `--proof` | offer a result only when its check reads PASS (the remainder falling at second order over two decades above the window state's noise floor) |  |
| `--radiation-seed` pressure\|cell | the radiation cloud-sample seed rule (the forecast's config_radt_mcica_seed): pressure, MPAS's rule, re-draws a column's sub-columns whenever its lowest pressures move by one bit; cell draws them from the cell's global ... |  |
| `--rank-plans` | with --cards on a row with a rank split: the rank plan package PREFIX (PREFIX-r\<k>, each with its rank-gather.json) split from the one-card plan given with --plan (default: the table's package under the asset root) |  |
| `--record-ranks` N | with --init: record the forecast as N rank threads on the one card and cut the sealed plan into N rank plans, OUT/plan-r0 . |  |
| `--record-route` derivative\|forecast\|hrrrv5-rules | with --init: the forecast's kernel forms the recording runs (derivative, the default: the forms this release has derivative rows for; forecast: the forecast's own defaults, the same bits; hrrrv5-rules, the default with ... |  |
| `--reverse` window\|compiled | EXPERIMENTAL: how the adjoint runs. window (default): the recorded window of the whole forecast, unchanged. compiled: the compiled reverse of the dry v841 dynamical core step (dynamics and scalar transport, no physics) ... |  |
| `--reverse-precision` f32\|f64 | with --reverse compiled: the arithmetic of the compiled tangent and of the taped rules: f64 (the default: the true-double step, tangent, taped rules and their tapes in double; dot bar 1e-10) or f32 (single; dot bar ... |  |
| `--row` | operator row of the door table or the row cache (default: the table's default row) |  |
| `--runner` | window runner binary (default: the installed one) |  |
| `--seed` | test direction of the whole-state dot (the runner's --seeds; default: the table's, 1) |  |
| `--self-dot` | run the strict check here even when an earlier command on this plan (same runner, kernel set, card family, steps and row) passed it and its verdict is kept (default: that verdict is taken and the check is not run again ... |  |
| `--session` on\|off | on a row with a gradient line the command leaves its program loaded and the next sensitivity command for the same plan, build and settings uses it (its first line says ATTACHED or STARTED FRESH); off: the program ends ... |  |
| `--session-idle-s` | seconds with no request after which a session this command starts ends and frees the card (default 600) |  |
| `--session-list` | list this user's loaded sessions and exit |  |
| `--session-name` | the session's name (default: card\<N> for card N) |  |
| `--session-stop` NAME | stop the session NAME (every session of this user without a name), after the command it is serving, and exit |  |
| `--spill-dir` DIR | with --reverse compiled on a mesh above 60,000 cells: write the recorded snapshots of 4 MiB and up to a private folder under DIR (a fast local disk) instead of host memory; the folder is removed when the adjoint ends ... |  |
| `--steps` | model steps (default: the row's) |  |
| `--strict` | the same as --self-dot: run the answer check on this card, even where a verdict was kept here or shipped with the packed example (made by the publisher on its card family) |  |
| `--strict-from` | bind the strict check of a passing adjoint-test receipt.json of the same plan, row, runner, steps, kernel set and refuse list instead of running it (default: run the self-dot and its NaN-poison proof windows here) |  |
| `--suite` | physics suite of the made row (default hrrrv5). gfs_v17 (experimental, opt-in): the coupled GFS v17 step over a window of --steps from your own --init on a global --mesh (docs/gfs-v17.md) |  |
| `--tempo-image` shipped\|f08\|f08-active | the taped TEMPO derivative image (default shipped: the row's own). f08 adds the PBL subgrid-radii path NOAA's hrrrv5 deck runs at every radiation step (bl held as constants). f08-active also differentiates qc_bl and ... |  |
| `--wait-card` | seconds to wait for the row's free memory on the card (default: refuse at once) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--plant-error` | (for this command's own helpers) |  |

## `woof hex sounding`

draw the full sounding window at any place, from a run's stored columns.

| Common option | What it does | Default |
|---|---|---|
| `--point` LAT,LON | the place: LAT,LON or NAME@LAT,LON; repeat for more | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--every-hours` H | hours between soundings (default: 1, every stored hour of an hourly run) |  |
| `--grid` NAME | draw from this grid (global, north-america, refined-core, ...) instead of the finest one that covers the place |  |
| `--out` DIR | where the pictures go (default: RUN/soundings) |  |
| `--setting` KEY=VALUE | a setting of the sounding window, such as theme=light or sm=user; repeat |  |
| `--threads` | processor threads (default 4) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex soundings`

The full sounding window (skew-T, hodograph, parcels, indices) at any place and every stored hour of a finished or running forecast, from the columns the run stored with its maps: no history file is read.

| Common option | What it does | Default |
|---|---|---|
| `--point` LAT,LON | the place: LAT,LON or NAME@LAT,LON; repeat for more | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--every-hours` H | hours between soundings (default: 1, every stored hour of an hourly run) |  |
| `--grid` NAME | draw from this grid (global, north-america, refined-core, ...) instead of the finest one that covers the place |  |
| `--out` DIR | where the pictures go (default: RUN/soundings) |  |
| `--setting` KEY=VALUE | a setting of the sounding window, such as theme=light or sm=user; repeat |  |
| `--threads` | processor threads (default 4) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex sources`

list init sources and global rows (--json for machines).

| Option | What it does | Default |
|---|---|---|
| `--json` | print JSON for a program instead of text |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--table` | alternative global table (tests) |  |

## `woof hex store`

keep a run's store (every plane, every view of its mesh) from its history files, hour by hour.

| Common option | What it does | Default |
|---|---|---|
| `--follow` | keep each history of a running forecast as it finishes, until the forecast's receipt is written (or --until-hour) |  |
| `--until-hour` | with --follow: stop once this forecast hour is whole |  |

### More options

| Option | What it does | Default |
|---|---|---|
| `--after-forecast` | without --follow: the forecast is not running any more (it died, or its keeper was stopped with it): keep every whole hour it left and record in the index whether it completed or died and which hours are kept |  |
| `--case` | the case folder or file the command reads |  |
| `--cpu-threads` | processor threads to use (default: chosen from the machine) |  |
| `--forecast-done` FILE | with --follow: the forecast has ended once FILE exists (the forecast door writes \<out>/store-forecast-ended.json with its exit status; a live cycle names its own mark): every hour on disk is then kept, the follow stops ... |  |
| `--forecast-pid` PID | with --follow: the forecast's process; once it has ended, the last history is kept and the follow stops (the forecast door passes its own) |  |
| `--heavy` | also import the heavy products (the ECAPE family; about doubles an hour's import) |  |
| `--history` FILE | one history file, or the folder that holds them |  |
| `--init` FILE | the initial-condition file |  |
| `--keep-route` frame\|views-all\|keep | how each view-hour is kept (default views-all: one converter call an hour for every view, from one read of the history, then an import a view; frame where the converter predates --views, said in the log; frame: a ... |  |
| `--log` FILE | with --follow: write this command's lines to FILE once the first history exists (the forecast door names \<out>/store.log) |  |
| `--mesh` FILE | the registered mesh name |  |
| `--model-label` | the model name the maps and files carry | hex |
| `--out` DIR | the delivered tree: the store goes to \<out>/\<case>/store (default \<RUN_DIR>/products) |  |
| `--record-all` | keep every plane the importer can make (the 'all' keep profile, every store's set before 27 Nov 2026); default: the 'globe' profile, every plane the globe's tiles, soundings, product recipes and hex's own var: maps read ... |  |
| `--remap` cells\|product | how a new store's views take the mesh's fields: cells (the default: every grid point holds the value of the mesh cell it falls in, so maps and tiles drawn from the store show each cell as itself) or product (the ... |  |
| `--simulation-start` YYYY-MM-DD_HH:MM:SS | start time of the forecast, YYYY-MM-DD_HH:MM:SS (default: read from the run) |  |
| `--store-out` DIR | the case folder to put store/ in, in place of \<out>/\<case> |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--convert-exe` FILE | another build of rw_mpas_convert, the grid converter |  |
| `--cpu-threads-ended` | (for this command's own helpers) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--poll-seconds` | (for this command's own helpers) | 30.0 |
| `--renderer-exe` FILE | another build of the map renderer |  |

## `woof hex surface-series`

produce timed SST and sea-ice forcing with the Rust case-8 remap.

| Common option | What it does | Default |
|---|---|---|
| `--source` | the source model of the start (woof hex sources lists them) | required |
| `--cycle` | the source cycle, UTC, YYYY-MM-DDTHH | required |
| `--hours` | forecast length, hours | required |
| `--static` | the mesh's static file | required |
| `--out` | folder or file the result is written to | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--forecast-cycle` | use one source forecast cycle for every dated record |  |
| `--interval-hours` | hours between two times of the series |  |
| `--jobs` | how many work side by side |  |
| `--receipt` | file the record of this step is written to |  |
| `--staged` | folder that already holds the source's files (repeatable) |  |
| `--threads` | processor threads to use |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--engine` | another build of the engine program this step runs |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--table` | another table of rows (tests) |  |

## `woof hex surface-update`

build MPAS SST and sea-ice update records.

| Common option | What it does | Default |
|---|---|---|
| `--sfc-prefix` | path and prefix of the first-guess surface files | required |
| `--static` | the mesh's static file | required |
| `--out` | folder or file the result is written to | required |
| `--start-time` | start time, YYYY-MM-DD_HH:MM:SS | required |
| `--stop-time` | end time, YYYY-MM-DD_HH:MM:SS | required |
| `--fg-interval` | seconds between the first-guess files | required |
| `--surface-interval` | seconds between two times of the surface update file | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--receipt` | file the record of this step is written to |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--engine` | another build of the engine program this step runs |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex swath`

decide where the fine grid goes, from a coarse forecast (CPU).

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex swath explain`

why each candidate was placed or declined.

| Option | What it does | Default |
|---|---|---|
| `--plan` | a swath-plan.json |  |
| `--slot` | the time slot to explain |  |

## `woof hex swath metrics`

print the armed threat rows and what the coarse run must publish.

| Option | What it does | Default |
|---|---|---|
| `--metrics` | a file of the weather measures that place the fine regions |  |
| `--publication-manifest` | print only the history variables the armed rows need |  |

## `woof hex swath plan`

place this cycle's swaths and write the plan.

| Option | What it does | Default |
|---|---|---|
| `--card` | a measured card key for the footprint column of the sizing receipt |  |
| `--cycle-index` | which cycle of a cycled run this placement is for |  |
| `--grid` | the mesh the forecast was integrated on, when the history does not carry its own connectivity and no run receipt names it |  |
| `--history` | the coarse forecast to read: either a self-describing history file, or the run receipt 'woof hex forecast' writes beside its frames (which names the whole sequence, its times and its grid) |  |
| `--metrics` | a threat-metrics document, replacing the one that ships |  |
| `--no-size` | skip the generator dry-run | on |
| `--out` | write documents here |  |
| `--policy` | a placement-policy document, replacing the one that ships |  |
| `--state` | the previous cycle's swath-state, which is what makes a slot continue |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--mesh-exe` | another build of rw_mpas_mesh, the mesh generator |  |

## `woof hex tangent`

tangent-linear steps of a row from a perturbed initial state; writes the tangent state at the window end.

| Common option | What it does | Default |
|---|---|---|
| `--out` | output directory (receipt.json and the door's files) | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--ad-backend` plan\|livetape | the derivative back end: plan (default) replays the recorded forecast with its derivative images; livetape (experimental, off by default) checks the tangent-linear and adjoint of the tempo_edmf suite's SA-TKE-EDMF ... |  |
| `--ad-preset` damped\|6h | EXPERIMENTAL, off by default: the engine's named stabilisation preset for the window's twins. damped: held convective and boundary-layer mass flux and TEMPO precipitation, Noah-MP's frozen-soil phase change and the ... |  |
| `--amplitude` | peak in K (default 1) |  |
| `--assets` | asset root of the operator rows (default: the installed runner package's) |  |
| `--at` | bump centre LAT,LON in degrees (default 20.4,-26.2 on a globe; on a limited-area mesh that does not reach it, the cell nearest the mesh's centre) |  |
| `--boundary-layer` taped\|tape-free\|guarded\|floored\|training-live | the boundary-layer linear model for tangent |  |
| `--branch-judge` | EXPERIMENTAL, off by default; adjoint-test and param-grad only: each comparison forward also records its discrete branch choices, and where the +h and -h forwards switch branches in some columns the check is also judged ... |  |
| `--card` | GPU index (default: the CUDA_VISIBLE_DEVICES a scheduler set, else 0) |  |
| `--cards` | GPU indices A,B,... for a row whose window runs on several cards (a mesh above the one-card size); the first card holds the dycore |  |
| `--case` | for a limited-area mesh: the regional door's work directory (woof hex regional .. |  |
| `--check-all` | sensitivity: check every field written along itself (one ladder of forward runs a field); param-grad: check every multiplier with a gradient alone |  |
| `--check-precision` f32\|f64 | precision of the comparison forwards used by the door's finite-difference check (default: f32, the forecast's binary32 state; f64: end-to-end binary64 comparison forward over the same coupled step so check rounding ... |  |
| `--chunk-cols` | columns the physics runs at a time (default: the most that fit the card's free memory, by the door's measured cost) |  |
| `--cloud-derivative` gated\|number\|number-taped\|shipped | on a row whose gradient line names the option (the 3 km storm row): the cloud scheme's derivative with rain and droplet number following the forecast (number), its experimental double tangent with taped reverse ... |  |
| `--cumulus` cu_ntiedtke\|cu_grell_freitas | with --init: record the forecast with this cumulus scheme on (config_convection_scheme; default: the row's recorded deck where the row names one (record_physics: the 12 km row records none, as its example plan), else ... |  |
| `--dot-bar` roundings\|strict | the whole-state dot's bar: roundings (default: within 4 single-precision roundings of the dot, and with 8 or more directions no one-signed drift) or strict (1e-07 relative, 0.84 of one rounding); WOOF_HEX_DOT_BAR sets ... |  |
| `--dt` | timestep in s (default: hex's rule, 6 s per km of nominalMinDc dividing the radiation step) |  |
| `--fields` | comma list of output fields (default: the table's) |  |
| `--gfs-start` | the gfs_v17 start's surface and land file (\<physics-init>.gfs_v17.nc; default: beside --init, else made by the gfs_v17 start door into OUT/start) |  |
| `--gradient-mesh` | native: on the mesh itself; NAME (such as 6km): on the table's coarser companion mesh of the same region, carried back to this mesh (sensitivity only; the receipt and the files say so); auto (default): this mesh's own ... |  |
| `--gradient-plan` | the companion mesh's plan package (a recording of the same start) in place of the table's |  |
| `--grid` | mesh grid file (default: the row's) |  |
| `--hrrrv5-rules` shipped\|experimental | experimental: window rules for the forecast route's paired tendency add, the two-month ozone, MYNN's correct-mode conversions and the HAILCAST diagnostics, for the recording and the window, on the double-precision cloud ... |  |
| `--init` | record a plan package from this init first (needs the recorder); not supported in WOOF 1.2.12: use --row's example plans |  |
| `--inner-model` full\|reduced\|simple | the linear model the windows run: full (default) is the row's own recorded derivative; reduced is that derivative with pieces left out by name (--inner-model-keep); simple is the purpose-built linear model a variational ... |  |
| `--inner-model-keep` PIECES | with --inner-model reduced: the pieces kept, a comma list of radiation, drag, land, ice, microphysics, boundary-layer (default: boundary-layer; the dynamics and the surface layer are always kept; every piece not listed ... |  |
| `--level` | 1-based model level of the bump centre (default 32) |  |
| `--level-width` | Gaussian width in levels (default 4) |  |
| `--livetape-capture` | livetape: a capture written by python -m woof.hex.ad.livetape.capture |  |
| `--livetape-fields` | livetape: comma-separated input fields (default all) |  |
| `--livetape-max-columns` | livetape: check the first N columns only |  |
| `--livetape-plan` | livetape: a tempo_edmf run's global-plan.json; its forecast is run in this process up to the first boundary-layer launch and the arguments are captured there |  |
| `--mesh` | mesh name (found in WOOF_HEX_AD_MESH_PATH or the hex mesh cache), grid file, or directory |  |
| `--need-host-mib` | host memory the window needs (default: the row's measured need; a row with none is not checked) |  |
| `--need-mib` | free card memory to wait for before the window (default: the row's need) |  |
| `--no-self-dot` | skip the strict check: the receipt's valid reads null (not checked), or false when a failed verdict is kept for this operator |  |
| `--oro` | GSL-drag orography file (default: \<mesh>.ugwp_oro_data.nc beside the grid) |  |
| `--physics-mode` exact\|correct | the forecast the tangent and adjoint are of (default exact: every plan is recorded in exact mode and the derivative rows are of that arithmetic) |  |
| `--plan` | a recorded plan package directory |  |
| `--proof` | offer a result only when its check reads PASS (the remainder falling at second order over two decades above the window state's noise floor) |  |
| `--radiation-seed` pressure\|cell | the radiation cloud-sample seed rule (the forecast's config_radt_mcica_seed): pressure, MPAS's rule, re-draws a column's sub-columns whenever its lowest pressures move by one bit; cell draws them from the cell's global ... |  |
| `--radius-km` | Gaussian radius in km (default 1200) |  |
| `--rank-plans` | with --cards on a row with a rank split: the rank plan package PREFIX (PREFIX-r\<k>, each with its rank-gather.json) split from the one-card plan given with --plan (default: the table's package under the asset root) |  |
| `--record-ranks` N | with --init: record the forecast as N rank threads on the one card and cut the sealed plan into N rank plans, OUT/plan-r0 . |  |
| `--record-route` derivative\|forecast\|hrrrv5-rules | with --init: the forecast's kernel forms the recording runs (derivative, the default: the forms this release has derivative rows for; forecast: the forecast's own defaults, the same bits; hrrrv5-rules, the default with ... |  |
| `--row` | operator row of the door table or the row cache (default: the table's default row) |  |
| `--runner` | window runner binary (default: the installed one) |  |
| `--seed` | test direction of the whole-state dot (the runner's --seeds; default: the table's, 1) |  |
| `--self-dot` | run the strict check here even when an earlier command on this plan (same runner, kernel set, card family, steps and row) passed it and its verdict is kept (default: that verdict is taken and the check is not run again ... |  |
| `--steps` | model steps (default: the row's) |  |
| `--strict` | the same as --self-dot: run the answer check on this card, even where a verdict was kept here or shipped with the packed example (made by the publisher on its card family) |  |
| `--strict-from` | bind the strict check of a passing adjoint-test receipt.json of the same plan, row, runner, steps, kernel set and refuse list instead of running it (default: run the self-dot and its NaN-poison proof windows here) |  |
| `--suite` | physics suite of the made row (default hrrrv5). gfs_v17 (experimental, opt-in): the coupled GFS v17 step over a window of --steps from your own --init on a global --mesh (docs/gfs-v17.md) |  |
| `--tempo-image` shipped\|f08\|f08-active | the taped TEMPO derivative image (default shipped: the row's own). f08 adds the PBL subgrid-radii path NOAA's hrrrv5 deck runs at every radiation step (bl held as constants). f08-active also differentiates qc_bl and ... |  |
| `--wait-card` | seconds to wait for the row's free memory on the card (default: refuse at once) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex tc-verify`

score TC forecasts against observed best tracks and generate storm pages.

| Option | What it does | Default |
|---|---|---|
| `--version` | print the version |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex tiles`

draw a kept run's data tiles for the globe from its store alone, every product and hour, cell for cell on a hex mesh, each hour listed only once it is whole.

| Common option | What it does | Default |
|---|---|---|
| `--out` DIR | the tile folder (manifest.json, cells.wcc, style/, planes/, marks/, hours/), as the site reads it | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--again` | draw again the hours that are already whole in the folder (default: an hour drawn from the same store hour, products and renderer is left as it is) |  |
| `--basemap-dir` DIR | folder of the map outlines (default: the installed ones) |  |
| `--centre-read` | experimental: write each fine area only down to the level whose texel is under 0.707 of its smallest cell, which is all a page that reads each cell at its centre (run.cells) needs; smaller tiles (about 40 % of an hour's ... |  |
| `--columns` | also write the level planes' column companion (cross sections and native soundings read it): about 0.8 GB an hour at 20 km, 127 levels, so off by default |  |
| `--cpu-threads` | cores to draw on (default: all this process may use); one renderer start takes 4 |  |
| `--default-layer` SLUG | the product a page opens this run on (the manifest's run.defaultLayer; default none, or the profile's) |  |
| `--follow` | tile each hour as the store gets it (a run whose store is still being kept), until the store's index says the forecast ended |  |
| `--heavy` | allow the heavy products (the ECAPE family) |  |
| `--hours` | hours: all, 6, 0-12, f006,f012 (default all) |  |
| `--idle-minutes` | with --follow: stop when no new hour has come for this long (default 360) |  |
| `--landmask` FILE | with --levels: the run's static or init file, for the soil layers' land mask |  |
| `--levels` FIELDS | also write the native model levels (all, demo or a,b,...): every 3-D field on every model level, cell for cell, into the same folder; a lot of bytes (about 1.9 GB an hour at 20 km, 127 levels), so off by default |  |
| `--levels-from` DIR | with --levels: the folder holding the history frames (default RUN) |  |
| `--no-cell-centres` | do not write cells.wcc (the mesh's cell centres, named in the manifest as run.cells: the page draws each cell to its own edge with it) |  |
| `--no-cells` | draw a hex store's tiles bilinearly from its grids, as before (not cell for cell), with no cells.wcc |  |
| `--products` | comma-separated slugs (default: every product of the renderer's table every view draws; var:PLANE for a stored plane) |  |
| `--profile` NAME | a named globe product profile (data/globe-profiles.v1.json): draw exactly its products and open the run on its default layer; globe-demo is the published 20 km demo set |  |
| `--run-id` | the manifest's run id (default hex-\<case>) |  |
| `--run-name` | the manifest's run name (default the store's label) |  |
| `--until-hour` | with --follow: stop once this hour is whole |  |
| `--zgrid` FILE | with --levels: the run's zgrid (its init.nc, or a file holding zgrid) for the level heights; default RUN/meta/zgrid*.nc or init.nc, else worked out hydrostatically |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--columns-exe` FILE | rw_mpas_columns (default: beside the level writer) |  |
| `--keep-work` | (for this command's own helpers) |  |
| `--levels-exe` FILE | rw_mpas_levels (default: beside rw_wxtiles) |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--poll-seconds` | (for this command's own helpers) | 30.0 |
| `--renderer-exe` FILE | rw_wrfbatch with the tile writer (default: the one that wrote the store) |  |
| `--tiles-exe` FILE | rw_wxtiles (default: beside the renderer) |  |

## `woof hex verify-dycore`

build or locate pinned native MPAS and check one dry step.

| Option | What it does | Default |
|---|---|---|
| `--backend` cpu\|cuda\|both | which side is compared: the NumPy path, the card, or both | cuda |
| `--cached-deck` | verify a pinned cached dycore forecast without rebuilding native |  |
| `--compiler` gnu\|ifx | GNU with MPI/PnetCDF, or Intel oneAPI; records the actual toolchain | gnu |
| `--jobs` 1\|2\|3\|4\|5\|6\|7\|8\|9\|10\|11\|12\|13\|14\|15\|16\|17\|18\|19\|20\|21\|22\|23\|24\|25\|26\|27\|28\|29\|30\|31\|32 | how many work side by side | 8 |
| `--receipt` | file the record of this step is written to |  |
| `--work-root` | folder the comparison builds and runs in | .native-dry-reference |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--comparator` | another build of the word-by-word comparison program |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--ratchet` | file of the recorded results to compare with |  |

## `woof hex verify-mpas`

compare every native MPAS stream word and enforce the ratchet.

| Common option | What it does | Default |
|---|---|---|
| `--deck` | folder of the native run's namelist and streams | required |
| `--receipt` | file the record of this step is written to | required |
| `--work-root` | fresh owned scratch directory | required |

### More options

| Option | What it does | Default |
|---|---|---|
| `--failed-model-exit` 1\|2\|3\|4\|5\|6\|7\|8\|9\|10\|11\|12\|13\|14\|15\|16\|17\|18\|19\|20\|21\|22\|23\|24\|25\|26\|27\|28\|29\|30\|31\|32\|33\|34\|35\|36\|37\|38\|39\|40\|41\|42\|43\|44\|45\|46\|47\|48\|49\|50\|51\|52\|53\|54\|55\|56\|57\|58\|59\|60\|61\|62\|63\|64\|65\|66\|67\|68\|69\|70\|71\|72\|73\|74\|75\|76\|77\|78\|79\|80\|81\|82\|83\|84\|85\|86\|87\|88\|89\|90\|91\|92\|93\|94\|95\|96\|97\|98\|99\|100\|101\|102\|103\|104\|105\|106\|107\|108\|109\|110\|111\|112\|113\|114\|115\|116\|117\|118\|119\|120\|121\|122\|123\|124\|125\|126\|127\|128\|129\|130\|131\|132\|133\|134\|135\|136\|137\|138\|139\|140\|141\|142\|143\|144\|145\|146\|147\|148\|149\|150\|151\|152\|153\|154\|155\|156\|157\|158\|159\|160\|161\|162\|163\|164\|165\|166\|167\|168\|169\|170\|171\|172\|173\|174\|175\|176\|177\|178\|179\|180\|181\|182\|183\|184\|185\|186\|187\|188\|189\|190\|191\|192\|193\|194\|195\|196\|197\|198\|199\|200\|201\|202\|203\|204\|205\|206\|207\|208\|209\|210\|211\|212\|213\|214\|215\|216\|217\|218\|219\|220\|221\|222\|223\|224\|225\|226\|227\|228\|229\|230\|231\|232\|233\|234\|235\|236\|237\|238\|239\|240\|241\|242\|243\|244\|245\|246\|247\|248\|249\|250\|251\|252\|253\|254\|255 | count partial output after an interrupted outer job; always FORECAST-FAILED |  |
| `--hex-output` | compare existing output; labels receipt COMPARISON-ONLY |  |
| `--render` | Rust-render native/hex difference maps bound by the deck |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--comparator` | rw_mpas_verify stored-word comparator |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--ratchet` | read-only integrator baseline; unknown entries start at zero |  |

## `woof hex version`

report the installed distribution and version.

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |

## `woof hex zoom`

one command: a forecast on a globe with one fine area (mesh, start, forecast, maps).

| Common option | What it does | Default |
|---|---|---|
| `--point` LAT,LON | the centre of the fine area, LAT,LON |  |
| `--fine-dx-m` M | the cell size of the fine area, in metres (default 3000) |  |
| `--radius-km` KM | how far the fine area reaches from the point (default 200, or less where the card does not hold that) |  |
| `--background-km` KM | the cell size of the rest of the globe (default 96) |  |
| `--shape` FILE | a drawn fine core instead of --point/--radius-km: a Shape row JSON (kind polygon with vertices_deg [[lat, lon], ...], lat_lon_box or cap) or GeoJSON (Polygon, MultiPolygon, Feature, FeatureCollection; the largest outer ... |  |
| `--source` | the analysis to start from (default: the finest one that covers the fine area, else GFS; `woof hex sources` lists them) |  |
| `--cycle` | the start time in UTC, YYYY-MM-DDTHH, or latest, the source's newest posted cycle (default latest) |  |
| `--hours` | how long to forecast (default 24) |  |
| `--work-dir` DIR | a new folder for everything the run writes (the same as --out-dir) |  |
| `--history-every-minutes` M | minutes between saved states, and so between maps (default 60, or the longest step under it that divides the run) |  |
| `--card` | the card to size the run for: a memory size (24gb) or a card's name (rtx-3090) |  |
| `--cards` N | same-host cards the forecast runs on, one rank per card (default: the --samehost-devices count, else 1); the plan prices the largest rank (on the MPAS route from the rank ledger the forecast door admits it with) and ... |  |
| `--stage` plan\|all | plan: print the size, memory and time of the run, and start nothing | all |

### More options

| Option | What it does | Default |
|---|---|---|
| `--background-fit` exact\|nearest\|finer\|coarser | with --geometry 1 only: what to do when --fine-dx-m does not halve into --background-km: move the background to the nearest, the finer or the coarser spacing that does (default exact: refuse, naming both) |  |
| `--boundary-cycle` YYYY-MM-DDTHH | for a named blend: outside source cycle, possibly earlier than the start |  |
| `--brand` TEXT | bold text at the top right of every sounding and meteogram (e.g. 'WOOF-HEX-A · Global 120 km · Init GFS 22 Oct 2026 00Z'); forwarded to the product stage |  |
| `--cards-per-member` N\|auto | cards one member runs on (the forecast door's same-host ranks; default auto: 1 when a member fits one card, else the fewest cards whose per-rank price fits) |  |
| `--earth2-input` DIR | for a generated --source (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder (`woof fetch --source earth2-\<model>`) every start reads in place, with no inference: a member's start reads that member's frames ... |  |
| `--ellipse` LAT,LON,SEMI_MAJOR_KM,SEMI_MINOR_KM[,AZIMUTH_DEG] | a drawn elliptical fine core; the azimuth is the major axis's bearing clockwise from north (default 0) |  |
| `--ensemble-percentiles` | experimental, off by default: with --members, draw the ensemble maps with the 10th, 25th, 50th (median), 75th and 90th percentiles across the members of precipitation, 10 m wind and gust (products --ensemble ... |  |
| `--fast` on\|off | the fast binary32 configuration, the default of every suite; off runs the default of woof hex 0.7.13 (docs/fast-mode.md) |  |
| `--forecast-arg` ARG | one forecast flag in the older spelling, repeatable: --forecast-arg=--physics-suite=NAME is --physics-suite NAME |  |
| `--from-last-hour` | with --run: start from the source's LAST forecast hour for --cycle and run --hours on (a free run of our own model past the source; the receipt says so) |  |
| `--geog` DIR | WPS_GEOG root for the static (default: woof's fetch-geog ladder) |  |
| `--geometry` {1,2} | the generator's geometry. 2 (the default) builds every spacing as asked (no halving ladder), holds the fine spacing to the outline, grows it by one rate per cell (3.7 % for the default 18-cell width) and hands out no ... |  |
| `--growth-per-cell` G | how fast the cells grow away from the fine area, as a fraction a cell (0.04 is 4 %) |  |
| `--hold-fine` | with --geometry 1 only: hold the fine spacing on the whole radius asked |  |
| `--icechunk-store` URL | Output store base: local path or s3://bucket/prefix; domain and member paths are appended (default RUN/icechunk) |  |
| `--init-jobs` N\|auto | member inits built at once (default auto: one per four cores, bounded by host RAM) |  |
| `--jobs` | how many work side by side | 8 |
| `--json` | print the whole receipt instead of the report |  |
| `--lagged` | earlier source-cycle offsets in hours, e.g. 0,6,12,18; Cartesian product with --members |  |
| `--lattice` EXPERIMENT.toml | with --roster: the experiment `woof domain` wrote for the roster's regional members, whose grid every pooled hour is put on (default: the roster's own regional.domain) |  |
| `--lead-hours` H | with --run: start from this forecast hour of --cycle (a forecast source's own cadence, e.g. GFS 2026-10-23T18 --lead-hours 348); the run's start is cycle + H |  |
| `--max-wait-minutes` | with --cycle latest: how long past its due time to wait for the newest due cycle to post before refusing (default 120) |  |
| `--member` | the member of an ensemble --source (gefs 0..30); for a named blend, the inside row's member (refs-gfs, refs-gefs: REFS 1..5) |  |
| `--member-physics` SUITE[,SUITE...] | with --members: the members' physics suites, dealt in turn (hrrrv5,convection_permitting: every other member); MEMBER=SUITE gives one member its own |  |
| `--members` SPEC | source members, or generated stochastic identities for a deterministic source, e.g. 1-30: each member's init, then the members resident on the card in groups (see --members-per-card) |  |
| `--members-per-card` N\|auto | resident members per group, 1 or more; the card's priced memory refuses what does not fit (default: the co-tenancy table's limit, capped by what the card's memory holds) |  |
| `--model-label` NAME | the model the maps and soundings name, top left (e.g. 'WOOF-HEX-A'; the mesh spacing is added; a map's row takes 32 characters, a longer name ends in its whole words and '...'); forwarded to the product stage |  |
| `--name` TEXT | file-name stem and spec name (default: derived from the point) |  |
| `--native-subpixels` | with --generate: make MPAS-A's own static for a run in --physics-mode exact |  |
| `--no-products` | with --roster: draw no map of a member's own and no ensemble map here; the pooled ensemble is drawn from the members' pools (woof ensemble-products --members) |  |
| `--out` | write the receipt here as well |  |
| `--out-dir` DIR | where --generate writes (required with --generate) |  |
| `--output-config` TOML | Read [output] formats and icechunk_store from TOML; CLI values override it |  |
| `--output-format` FORMATS | Output-format table rows, comma separated (default netcdf); netcdf,icechunk adds atomic native Zarr v3 history |  |
| `--outside-member` N | for a named blend whose outside row is an ensemble (hrrr-gefs, refs-gefs): that row's member (GEFS 0..30); experimental |  |
| `--physics-suite` SUITE | the physics suite the forecast will run (hrrrv5, convection_permitting, ...): the plan prices its card memory and time on it, and --run forecasts with it |  |
| `--plan-only` | the same as --stage plan |  |
| `--points` 'Name@LAT,LON;...' | the places a sounding and a meteogram are drawn at |  |
| `--poll-seconds` | with --cycle latest: seconds between checks while waiting (default 60) |  |
| `--prepare-ahead`, `--no-prepare-ahead` | with --members, each member's forecast starts as soon as its own start (and a region's boundaries) is written, while the other members are still being prepared (default on; groups form from the members ready, and the ... |  |
| `--prepare-only` | EXPERIMENTAL, with --roster or --members: plan, mesh, static and every member's start (a roster's perturbed starts with their checks) on this host's cores, then stop before any card is asked; RUN/ensemble.json records ... |  |
| `--ramp-cells` N | the number of cells over which the spacing doubles (with --geometry 1, the width of each ring's ramp to the next, in its own cells) |  |
| `--ramp-onset` WIDTHS | geometry 2 only: transition widths (0 to 6) over which the ramp's growth rises to its full rate, so the fine zone's line is a bend and not a corner; fewer cells that are not hexagons inside the core, a few per cent more ... |  |
| `--region` | products view NAME=region:CLAT,CLON,W_KM,H_KM |  |
| `--rim-km` KM | limited-area cut: its distance outside the core's outline (default: the pad) |  |
| `--rim-spacing-km` KM | limited-area cut: the spacing held from the end of the rings out to the cut and across the boundary rings |  |
| `--ring-cells` N | with --geometry 1 only: the flat width of each ring, in its own cells (0: none) |  |
| `--ring-factor` X | with --geometry 1 only: how many ramps of the next finer rung a ring sits outside it (default 3) |  |
| `--roster` ROSTER.json | EXPERIMENTAL, off by default: a gpuwm.roster.v1 member roster; its rows whose engine is hex run as the members of one zoom-globe ensemble (each row's start, outside run, perturbation, stochastic physics and hours; the ... |  |
| `--skeb`, `--no-skeb` | stochastic kinetic-energy backscatter (Shutts 2005; Berner et al. 2009); overrides the skeb key of --stochastic |  |
| `--sounding-every-hours` H | draw a sounding every H hours |  |
| `--source-cache` DIR | for a named blend over REFS: a companion fetch cache shared between members of one cycle and lead |  |
| `--spec` | the resolution spec JSON rw_mpas_mesh would be given, or a mesh ROW (gpuwm-hex.mesh-ask/v1: background, zones, grading, globe or region; docs/mesh-rows.md), or --point, below |  |
| `--sppt`, `--no-sppt` | stochastically perturbed parameterization tendencies (Buizza et al. 1999; Palmer et al. 2009); overrides the sppt key of --stochastic |  |
| `--staged` | folder that already holds the source's files (repeatable) |  |
| `--start-condensate` auto\|source\|companion | for a named blend over REFS: auto (default) gives the member, whose files carry none, the deterministic RRFS's cloud and precipitation; source leaves it dry, as published; companion is auto, refused when they cannot be ... |  |
| `--stochastic` JSON | member options; default SPPT+SKEB on for every ensemble of more than one member |  |
| `--stochastic-seed` | seed of the members' random physics (default: made from the forecast's start time, so another day draws other patterns and the same order repeats) |  |
| `--storm-cells` N | the whole globe's cells (default: what the card holds, the card named by --card or the one in this computer) |  |
| `--storm-count` N | the most storms given a fine area (default 8) |  |
| `--storm-dx-m` M | the cell size of the storms' fine areas, in metres (default 3000) |  |
| `--storm-guidance` FILE | read the storms from this archive (.npz: lats, lons, land_mask and the 24 h keys of woof.hex.storm_regions) instead of GFS; --storms writes the one it reads to storm-regions/storm-guidance.npz |  |
| `--storms` | find the storms of the next 24 h in the GFS run of --cycle (rain, 10 m wind and gusts, sea-level pressure, 850 hPa vorticity and CAPE), rank them toward land and give each a storm-shaped fine area, as many as ... |  |
| `--transition-factor` X | how slowly the cells grow away from the fine area, in cells: a larger number grows them slower and makes more of them (default 18: 3.7 % a cell) |  |
| `--vertical-spec` JSON | with --generate: mint the parent's native-free vertical artifact from this gpuwm-hex.vertical-spec/v1 declaration and cull it, so the cull can be initialised from a regional source |  |
| `--view-label` VIEW=TEXT | the headline of one view's maps (repeatable), e.g. 'refined-core=Core zoom 8-38 km'; '{spacing}' in TEXT becomes the spacing of the mesh cells the picture samples, '·' and '→' are drawn as ' ' and '-', at most 32 ... |  |
| `--vram-gib` | a device budget instead of the named card's own memory |  |
| `--waves` off\|on | spectral ocean waves on native wet cells (default: off) |  |
| `--waves-options` JSON | wave spectral, coupling, preparation and feedback options |  |
| `--zone` JSON\|FILE | one more zone: {"shape": {...}, "fine_dx_m": M} (repeat) |  |

### For work on hex itself

| Option | What it does | Default |
|---|---|---|
| `--clobber` | replace existing output files |  |
| `--mesh-exe` | another build of rw_mpas_mesh, the mesh generator |  |
| `--numerics` fast\|strict | kernel numerics: 'fast' (the default) compiles with FMA contraction and flush-to-zero (IEEE division and square root kept; land surface keeps its subnormals); 'strict' compiles every kernel the way the bitwise proofs ... |  |
| `--source-table` | another table of sources (tests) |  |
| `--static-exe` FILE | another build of rw_mpas_static, the static builder |  |

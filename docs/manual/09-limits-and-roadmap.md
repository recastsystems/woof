# 9. Limits and roadmap

## 9.1 Standing limits, consolidated

Each of these appears in its chapter; they are gathered here so no reader has to
hunt for them.

- **An authored mapping runs through the stage commands.** It prepares with
  `woof prep --source mapped` and runs with `woof sim` as source `mapped`
  (section 5.4).
- **Not every registered source has a one-command launch.** `woof sources`
  lists each registered source with what it can do in the installed release;
  a row `woof go` cannot launch, the generic `mapped` adapter among them, is
  refused at the door with its own reason (section 5.8).
- **Certification is not uniform across sources.** A few rows are
  `certified_stock_wrf`; most runnable rows are
  `runnable_mapping_not_stock_wrf_certified`, and `woof sources` names each
  row's status in the installed release (section 5.1).
- **Only GRIB2 preparations are sliced per valid time.** The host-memory scale
  bound that stood here -- the 3 km CONUS 7-valid-time prep peaking near 107
  GiB of host RSS, passing on 123 GiB nodes and exhausting smaller boxes -- is
  RETIRED: that prep now peaks at 26.9 GiB, rising 0.04 GiB per forcing hour
  (section 5.7). What remains is narrower. Every declared format other than
  GRIB2 is decoded whole and then carved, so a NetCDF or GRIB1 series still
  holds one whole decode; a composition's donors and terrain supplements stay
  resident for the whole compose; and `inspect` decodes the whole series.
- **A compressed field-per-file source pays wall clock for that slicing.** The
  per-valid-time road inventories every object before decoding any, so a source
  that ships one bz2-compressed message per file decompresses twice and the
  inventory half is serial: measured on ICON-EU, a 6 h window (876 objects)
  takes 99.8 s against 27.6 s whole-decode, of which 37.5 s is the inventory
  pass alone. An uncompressed multi-message source shows no such cost (RAP, 6
  valid times: 13.34 s against 13.33 s).
- **No vertical nesting in a live tree** (section 2.2); the solver admits 1,024 levels and each scheme's own column bound is refused by name (section 2.2). Sub-km children of a RUNNING tree take their
  parents' level count, which makes the inline nested 250 m capability coarse LES at
  the gray-zone edge (effective dz 96.7 m measured in-PBL on the 49-level tree,
  section 2.8). An OFFLINE child escapes this: `woof downscale --child-levels`
  gives a standalone child its own deeper ladder through a conservative remap, which
  is the route for LES downscaling off an archived parent (section 2.2).
- **Two-way feedback is experimental and unmeasured**; it feeds back dynamic
  state only and is stamped in provenance (section 2.4).
- **A nest relocation invalidates restart claims and prepared caches** (section
  2.5.3).
- **Effective resolution is measured on one grid** (6.7 dx at 500 m, forecast
  hour 2, gray-zone configuration); the 3 km and 2 km readings are retracted,
  the 6 km case produced no number, and the spectral tail is over-damped
  everywhere measured (section 7.3).
- **Below about 200 km, changing the initialization gives a different forecast,
  not a shifted one**, by the project's own spectral campaign (section 7.2).
- **The t=0 full-state comparison against WRF is a FAIL on all four domains** of
  the reference case; decay tables mix initial-state difference with forecast
  divergence (section 7.1).
- **67 of 107 implemented physics options carry implemented-unverified** (108
  registered), with their evidence stated per option in the current registry
  [woof/physics_registry_v2.json]. 27 are `supported`, 9
  `experimental-runtime`, 3 `wrf-matched-run-candidate` (NSSL-2, WDM5, WDM7) and
  1 `wrf-matched-run` (Thompson); YSU and Noah are among the 67, so every
  template that selects them is capped there unless an owner decision exempts
  it. Several schemes
  (MYJ, WDM6, Milbrandt-Yau, RRTM 1/1) have no oracle comparison
  against the WRF Fortran at all, and mp=28's 22 end-to-end column fixtures leave
  three missing the flat gate field by field with one clearing only under a named
  allowance (chapter 3).
- **SASE's physics is unvalidated** (2 of 7 acceptance bars on one case), its
  subgrid TKE magnitudes are not to be believed, and it has not completed a
  certified forecast on operational data (section 3.8).
- **The DA/nowcast surface is demo-grade**, with a limited single-case radar
  comparison and per-frame scoring where observations exist. This is not a
  broad validation record (section 7.5).
- **The perturbation ensemble engine is experimental** and off any certified
  path; "ensembles ship" means members-as-source-data and ensemble products,
  not the perturbation engine (sections 5.6, 6.3, 9.2).
- **Dual-run byte comparison is not ECC** and its non-detections are enumerated
  (section 4.4).
- **No tile-streaming full-physics capacity multiplier exists**; dry numbers may
  not be projected (section 6.5).
- **This manual's throughput and capacity reference is the 1.5.0 receipt**
  (section 8.1); current releases are timed in the README, the benchmarks page
  and the hardware guide.

## 9.2 Roadmap

Each item below was future work when this chapter was written against 2.5.0;
where one has shipped since, it says so. Nothing here is a commitment to a date.

**A global spectral core (Level-3).** Regional spectral numerics (Level-2) ship
as an opt-in, off by default and bitwise inert when off
[docs/public/LEVEL2_SPECTRAL_NUMERICS.md]. The global spectral core is research
work: its numbers have not been audited into this manual and no capability
claim is made for it here.

**An MPAS-class core against the same physics.** This has shipped: the MPAS
mesh model is the separate `woof hex` package, run beside WOOF-ArWen (see the
[README](../../README.md) and
[WOOF-ArWen with woof hex](../public/WITH-GPUWM-HEX.md)). What follows is the
direction as written for 2.5.0. The physics orchestration is
already exposed as a persistent column-batch seam
(`woof.core.physics.run_mpas_column_batch`): C-contiguous CuPy float32 arrays
in `[level, column]` layout, exact integer-step cadence bookkeeping, the full
WSM6 species set, native surface-classification override with a receipt naming
which source decided, and restart identity that refuses across a changed sea-ice
threshold [docs/mpas-seam.md]. woof hex, the GPU port of the MPAS-Atmosphere dynamical
core, installs beside WOOF-ArWen in one environment [docs/public/WITH-GPUWM-HEX.md].
The direction is a second dynamical core driving
the same physics through that seam rather than a fork. Those options keep
their individual evidence limits: some have WRF column comparisons and
others smoke/self-consistency checks only. A shared seam is not
validation against observations.

**A proper coarse-grid effective-resolution measurement.** The 3 km measurement
that was retracted after an independent recompute defines its own successor: a larger domain (more modes
per band), 12-24 h of spin-up, and the own-slope knee criterion formalized in
place of the fixed -5/3 reference. Queued as post-cut science
[receipt:ARWEN-EFFECTIVE-RESOLUTION-2026-08-18.md].

**Oracle campaigns for the unmeasured schemes.** MYJ, WDM6, Milbrandt-Yau,
and the RRTM 1/1 pair are declared next-stage oracle subjects in the physics
page; closing them moves real forecast options up the maturity ladder (chapter
3). P3 has a twelve-fixture WRF Fortran comparison; its open items are
the `qib` residual, F09 and the missing matched forecast comparison.

**Two-way feedback evidence.** The experimental `feedback = 1` path needs a
gate, a receipt, or a measurement before it can be more than stamped (section
2.4).

**Spectral v2 pin-owner items.** The calibration zero-variance guard and the
coherence/correlation gate dedup found during the instrument's known-answer checks (section
7.2).

**Two condensate products the renderer does not draw (2.7.7).** Both were
asked for by a programme reading this engine's output, and neither exists in
the product catalog today.

- *A layer-bounded supercooled liquid water path.* The vertical integral of
  cloud water over the levels whose temperature lies between two stated
  bounds (an icing layer, say -20 C to 0 C rather than the whole column), in
  kg/m^2, as a map with its bounds in the title. `woof/cells/catalog.py:109`
  already computes the whole-column, below-freezing form of this as a cell
  metric (`slwp_max_kg_m2`); what is missing is the layer bounds and the map.
- *An isotherm-height map.* The height of a stated temperature surface, for
  example the -10 C level, in metres MSL, with the cells that never reach it
  masked rather than filled. Takes the temperature as an argument so one
  product serves every isotherm, and states which crossing it took where a
  column crosses more than once.

**The perturbation ensemble engine.** Currently a self-limiting experimental
tool (no mass/wind balance, shared lateral boundaries, lateral taper only); the
path to shipping it is closing those stated limits, not relabeling them
(section 6.3).

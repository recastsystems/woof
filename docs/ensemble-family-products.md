# Family products from a saved ensemble

`woof ensemble-products RUN --out OUT` reads an existing ensemble receipt and
its retained diagnostics. It launches no forecast. It reduces on the GPU and
renders through `woof.rustwx` and `rw_wrfbatch`. An `rw_ensbatch` whose
`rw_wrfbatch` beside it is from another build is refused in the launcher's one
line (exit 2) before any member is read or any output is written; install or
build the two together.

`RUN` can name a mass launcher's `ensemble-set.json`, a native
`ensemble-manifest.json`, or a folder containing one manifest. Select an explicit
manifest for a run with several domains. Native replay needs the deferred typed
diagnostic packs and their coordinate file, or retained member histories. An
aggregate ensemble mean cannot recover family distributions. Finish this pass
before retiring the retained diagnostic inputs.
Histories and packs can coexist in one manifest. A retained history takes
precedence for the same member and valid time; packs fill the other members and
hours, with their committed identities and duplicate membership checked.

Each member's provenance supplies `parent_family` and `family_weight`. Source
and model names never select a reducer. A recorded family mass is divided among
its members in proportion to their existing member weights; changing the number
of members in another family does not change that mass. Without
`--family-weights` a family's mass is its members' share: of their number, or
of their own weights where they have any; the run's own maps count by the same
masses, and a set branched from several parents by its parents' weights. A family with zero
combined weight still has its own conditional products. Older receipts require
an explicit `--member-map member-map.json`, for example:

```json
{"0": {"family": "ai", "family_weight": 0.7},
 "1": {"family": "physics", "family_weight": 0.3}}
```

Supply the actual parents' families. A map labels existing members; it does not
create an AI forecast or establish missing lineage. If every family weight is
absent, equal family masses are the recorded default. Partial or inconsistent
recorded weights are refused.

For every whole output hour the command writes per-family and combined mean,
spread, exceedance probabilities and existing PMM fields. Fields and thresholds
are the ones the manifest's `products` declares (the shared ensemble product
table when it declares none), with 30 and 40 dBZ added to reflectivity for
verification. NMEP and LPMM radii the manifest declares are reduced and drawn
only with `--neighbourhood` (experimental, off by default; LPMM is left out of
a group whose members carry unequal weights). Fields other than reflectivity
are drawn when `--render-fields` names them, when they carry neighbourhood
products, or when the manifest declares thresholds other than the table's;
each drawn field gets its own family sheet.
PMM samples the member-weighted reflectivity distribution using the weighted
mean's spatial ranks. Tied ranks share their matched value, and no cell gets
more than its strongest member or less than its weakest; echo below 0 dBZ
counts as 0 in the mean, the spread and PMM. Combined PMM is
computed from the weighted member distribution, not from averaging family PMMs.
Product NetCDF attributes retain family masses, member probability weights,
the full input provenance and the PMM definition. A nonfinite member masks the
cell rather than changing its probability denominator.

`family-products.json` records each saved frame, products, panel paths, missing
diagnostics, MRMS object identity, scan time offset, regrid contract and scores.
`scores.csv` repeats the numeric score rows. FSS and CSI use the engine's Rust
verification kernels and a common observation/forecast validity mask. They score
both ensemble mean and PMM at 30 and 40 dBZ. Default FSS box widths are 1, 3, 7,
11 and 21 cells (3, 9, 21, 33 and 63 km on a 3 km grid; `box_length_m` is measured from
each grid's own points, or counted from `--dx-m`). Undefined values are
JSON null, and no common observed cells are labelled explicitly.

Each comparison sheet has MRMS followed by each family and the combined
product. Rows show each reflectivity exceedance threshold, then PMM. MRMS comes
through the shared `MrmsCompositeCache` and native regrid path, with the chosen
scan's offset in the receipt. `--offline` requires an existing matching cache.
An absent or unreachable observation is recorded as unavailable and exits 2.

Use `--valid-time YYYY-MM-DDTHH:MM:SS` repeatedly to select saved instants,
including sub-hour frames, or `--all-frames` for every saved instant. Member
files may use the MPAS history name form (`history.YYYY-MM-DD_HH.MM.SS.nc`). History precipitation is relative to the earliest
retained history for that domain, which is recorded in its product attributes.
Preserve the initial frame if a full forecast accumulation is required.

On a host whose card is shared, run it under that host's card scheduler with a VRAM request that covers its real peak:

```sh
python -m woof.cli ensemble-products RUN --out OUT
```

The 1536 MiB value is the measured small-control envelope, not a universal
capacity estimate. Choose an envelope that covers the saved grid and roster.

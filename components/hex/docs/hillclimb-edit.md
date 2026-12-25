# `woof hex hillclimb edit`: balanced state edits beside a control (experimental)

Experimental, off by default: nothing here runs unless `woof hex hillclimb edit` is typed, and no forecast changes
because the command exists.

An edit set asks "how would this forecast change if the start were different here?": a warmer layer, drier air in a
moisture feed, a vortex that is not in the analysis (or one that is, taken out), a trough a few hundred kilometres
further on, a warmer sea, different physics constants. Each member is the same forecast as an unedited control with
its edits made in physically balanced form, so the difference between the two is the forecast's response to the
edit rather than to an initial shock. The uses are what-if and attribution experiments and forecast sensitivity.

```
woof hex hillclimb edit --print-schema > edit-set.schema.json   # the format (JSON Schema)
woof hex hillclimb edit --spec edits.json --check               # validate and plan; runs nothing
woof hex hillclimb edit --spec edits.json --out RUN             # base, edits, forecasts, products
woof hex hillclimb edit --out RUN --products-only               # the products again from a finished run
```

## The edit set

```json
{
  "schema": "gpuwm-hex.hillclimb-edit-set/v1",
  "base": {"mesh": "global-60km", "source": "gfs", "cycle": "2026-12-16T12", "suite": "gfs_v17",
           "hours": 120, "history_every_hours": 6},
  "members": [
    {"name": "warm-layer", "edits": [{"kind": "thermal",
      "region": {"circle": {"lat": 37.0, "lon": -101.7, "radius_km": 400, "taper_km": 250}},
      "layer": {"bottom_hpa": 850, "top_hpa": 600}, "delta_t_k": 2.0}]},
    {"name": "dry-feed", "edits": [{"kind": "moisture",
      "region": {"circle": {"lat": 26.5, "lon": -94.0, "radius_km": 500}},
      "layer": {"bottom_hpa": 1050, "top_hpa": 700}, "scale": 0.5}]}
  ]
}
```

`base.mesh` is a global row (`woof hex global --list`; default `global-60km`) or `{"mesh_plan": ROW}`, a variable
global mesh built by `mesh-plan --global-mesh --generate`. The control is added by the command. `restart_at` (hours)
applies the edits to the control's state at that hour instead of the start (below). `devices` spreads the
forecasts over cards, one at a time on each. `products` and `balance` are described below; `aim` too.

## The edits

Every edit reads the start file and nothing else, and every field it does not move keeps its bytes.

| kind | what moves | balance |
|---|---|---|
| `thermal` | temperature at fixed height, by `delta_t_k` in a region and pressure layer | mass rebuilt by the start's own discrete hydrostatic relation (MPAS-A init case 7's stencil with total water), each column keeping its surface pressure (`anchor: surface`, default) or its model-top pressure (`top`); the wind takes the geostrophic increment of the new pressure field on height surfaces (`balance: balanced`, default; `hydrostatic` for mass only; `none` writes the field alone, which jolts) |
| `moisture` | vapour, by `scale`, `delta_rh` or `delta_g_per_kg`; never below zero, never raised past `max_rh` | as `thermal` |
| `vortex` `insert` | tangential wind V(r) = Vmax (r/R) exp(1 - r/R), to zero at `outer_radius_km`, weakening through its depth to zero at `top_hpa` | pressure from gradient-wind balance on each level, temperature from the hydrostatic relation of that pressure (a warm core) |
| `vortex` `remove` | the azimuthal-mean tangential wind about the surface-pressure minimum found within `search_km` | the same relations, taken away; the asymmetric part of the storm stays |
| `shift` | temperature and vapour carried by a displacement field (`east_km`, `north_km` times the region's weight), read on height surfaces; a whole column also carries its wind and surface pressure (to the new terrain height); a `layer` moves alone | mass rebuilt hydrostatically; a layer's wind is the geostrophic wind of its rebuilt pressure (a layer moved with its own wind jolted: 7.7 hPa/h over its first hour at 60 km); condensate is left as it was. A move longer than pi/2 of the region's taper folds the field over itself and is refused by name; a taper of about pi times the move keeps every gradient within twice its own |
| `sst` | open-water sea-surface, skin and deep-soil temperature by `delta_k` | none needed |
| `physics` | named constants of hex's parameter table times a multiplier, for the whole run | refused by name on a suite that does not run the scheme the constant lives in |

Regions are circles or latitude-longitude boxes with a cos-squared taper outside; layers are pressure ranges of the
unedited state with a taper. Each edit's receipt records the fields it moved with their statistics before and after
over the cells it touched, the balance it applied (pressure change, the rebuilt temperature against its target, the
geostrophic or gradient wind added) and the hydrostatic residual of the edited columns against the start's own.

A balanced wind keeps the column's mass divergence. The first step's surface pressure tendency is -g times the
divergence of the column's horizontal mass flux; a geostrophic wind on the sphere, a column squeezed by its taper and
the new density all change it, and a gravity wave would carry the difference off in the first hour. After every
`balanced` thermal or moisture edit, vortex and shift, the gradient of one potential over the cells the wind change
reaches, weighted in the vertical as that change is, takes the change away: the target is the start's own net
outflow, read upstream for a column moved whole. The rotational wind is untouched. The receipt's `column_mass`
records the implied first-step tendency beyond the target before and after (hPa/h) and the correction (m/s).
`hydrostatic` and `none` edits keep their wind as asked.

Python: `woof.hex.hillclimb.edit.apply_edits(edits, init_in, init_out)` applies one member's edits to a start and
returns that receipt; `validate_edit(edit, track="start")` lists the refusals of one edit.

## What runs

1. The base: the global door's mesh, static and start (or mesh-plan's), and its plan's forecast argument vector.
2. The edits, on copies of the start.
3. The forecasts: the control and each member through the forecast door with that vector; only the start, the output
   folder and the case label differ. `--forecast-prefix 'CMD ... --'` runs each under a card queue's lease.
4. The balance check (below).
5. The products (below) and `RUN/hillclimb-edit-receipt.json`.

With `restart_at: H` the control also writes a checkpoint and its state at hour H (`--checkpoint-hours H` and
`--background-hours H` on the ArWen physics route; the MPAS suite route writes its state at every frame); each
member's edits are applied to that state and the member resumes from the checkpoint with it as its analysis, so the
control and the members share their first H hours. In correct mode (the default) the edited
state is inserted only where it differs from the control's, and the checkpoint's own words are kept everywhere else:
a member whose edit is zero continues the control exactly (60 km gfs_v17, restart at 12 h: 0 of 188,090,332 values
different at 18 h and 24 h). A `sst` edit cannot ride a restart (the restart takes the surface from the checkpoint)
and is refused by name.

## The balance check

Every forecast samples its surface-pressure tendency at every step over the cells each member's edits can touch
(`--balance-series` with named cell sets). A member's first-hour mean |dps/dt| over its cells is read against the
control's over the same cells. Past `max_excess_hpa_per_h` (default 1.0 hPa/h) or `max_ratio` (default 2) the
member is named a jolt: warned of in its row (`policy: warn`, default), or stopped after its first hour and recorded
as refused (`policy: refuse`).

The surface tendency reads only the columns' mass. An edit written without its mass rebuild (`balance: none`) keeps
that mass and jolts in the vertical instead: on the 60 km start a 2 K layer written alone passed the first-hour bound
(0.21 hPa/h more than the control) while its edited columns' hydrostatic residual was 11,760 times the start's. The
static check is read with it: a member whose edited columns exceed 1.1 times the start's residual is named a jolt
too, and with `policy: refuse` it is refused before its run.

## Products

Under `RUN/products/`:

- `maps/<member>/<map>/<member>-minus-control_<map>[_edits]_f<HHH>.png`: MSLP, 500 hPa, total precipitation and 2 m
  temperature differences from the Rust renderer's run difference, on the globe and on a window around the member's
  edits, every `products.every_hours` and at the last hour; `track` for a member with a vortex edit (the member's and
  the control's MSLP-minimum tracks over the MSLP difference at the last hour).
- `numbers.json` and `numbers.csv`: per member and lead, each difference's minimum, maximum, mean and area-weighted
  RMS over the globe and over the edit window, and the window's MSLP minimum and its position in the member and the
  control (MSLP and the 500 hPa height are derived from the model levels when the history carries neither; the
  receipt names the method).
- `tracks.json`.

The receipt holds the spec as given and with its defaults, every edit's statistics, the start and the edited starts'
SHA-256, each forecast's wall time, seconds per forecast hour (from its history frames' write times, start-up
excluded) and the card memory peak its process held.

## The noise twin

A float32 forecast does not keep a local change local. Round-off travels at the scheme's numerical domain of
dependence, and physics thresholds amplify it, so a change of one float32 ulp in one cell differs across the globe
within hours. On the 120 km gfs_v17 globe at 6 h, the column-maximum theta difference beyond 10,000 km had a median
of 0.015 K and a largest of 4.8 K for a one-ulp twin, and 0.015 K and 3.7 K for a 1 K edit (one cell, levels 3 to
19). A difference map alone cannot tell an edit from that growth.

With two or more members, the set runs one more forecast, named `noise`. It starts from the control's start with
theta one float32 ulp higher in one value: the cell nearest the centre of the members' edits, at model level 10 (with
`restart_at`, the control's state at that hour). Every other byte of the start is the control's. Its difference from
the control is what round-off alone grows into. It costs one forecast, like a member, and `--check` lists it among
the forecasts it prices. `noise.member` is `auto` (two or more members, the aim's member counted), `on` or `off`;
`--no-noise` turns it off. A member may not be named `noise` while the twin runs.

The noise envelope at a cell is the twin's largest |difference| over the cell and its neighbours `noise.rings` rings
out (default 2). A member's cell is within noise where its |difference| is at or under the envelope. Under
`RUN/products/`:

- `noise/envelope.npz`: the envelope per map and hour (`<map>_f<HHH>`, one value per mesh cell).
- `noise/<member>-within-noise.npz`: the marks, True within noise, by map and hour.
- `numbers.json` and `numbers.csv`: each member's rows gain `noise`. It holds, per map, the area fraction within
  noise over the globe, the edit window and outside it, both by the envelope and cell by cell against the twin's own
  |difference|. It also holds the member's |difference| beyond noise and the envelope's size.
- `maps/<member>/<map>/<member>-beyond-noise_<map>[_edits]_f<HHH>.png`: the member's difference with every cell within
  noise drawn as zero, on the native mesh (the Rust renderer's `meshdiff:`). A map keeps one colour scale for every
  hour. It reaches the largest difference in the member's window that a cell shares with most of its neighbours, at the
  hour where that is largest, rounded up to a plain number. Where a cell on the map lies past it, that end of the colour
  bar is pointed; the line under the title gives the largest. Differences under a tenth of the scale are drawn in the
  scale's middle colour. The member's minus-control map of the same field has the same range in bands twice as wide.
  `map_ranges` in the receipt lists the ranges.
- `maps/noise/<map>/noise-envelope_<map>[_edits]_f<HHH>.png`: the envelope (`mesh:`). The twin's own difference
  maps are filed like a member's (`maps/noise/<map>/noise-minus-control_...`), on the members' window.

The receipt's `noise` names the changed value. `products.noise.start_frame` counts the values of the twin's first
history frame that differ from the control's.

## The aim

`aim` runs `woof hex sensitivity` on the start for a measure (a metric the sensitivity door offers for the suite,
over a circle and levels at the end of a window of model steps) and moves the centre of a `thermal` or `moisture`
edit to where the first-order change of the measure is largest (or most positive, or most negative), writing the
proposal to `RUN/aim/aim.json`; `add_member: true` runs it as a member named `aimed`. Every place is scored by the
edit its member is given: the temperature, the vapour, the density of the rebuilt column and the balanced wind
(`predicted_parts`). The wind of a `balanced` edit can outweigh its temperature and turn the sign of the answer. The
prediction is for the end of the aim's window and to first order; the member's run is the answer. `aim.json` gives that
hour (`predicted_for_hour`) and whether a history frame stands there (`history_frame_then`). With the defaults none
does: 4 steps at 120 km end at 48 minutes and the first frame is at 6 h. `measure.steps` 5 with
`base.history_every_hours` 1 gives one at 1 h. On one case (gradient
at 120 km, edits at 60 km, 36 minutes) three edits gave 0.84, 1.15 and 1.39 of what was predicted, each with its sign. A `balanced` or
`hydrostatic` edit needs the gradient's density and wind fields to have passed the check; with `"balance": "none"` the
temperature is enough. `aim.mesh` takes the gradient on another global
row of the same source and cycle: no 60 km gfs_v17 gradient is offered, so a 120 km gradient aims a
60 km set. The gradient is checked against the model itself (`sensitivity --check one`). A `gfs_v17` gradient places
the edit when the check does not find it wrong and a 1 K change, up and down, gets between 0.7 and 1.3 of what it
predicts. `aim.json` gives that share, and the few columns where the model departs most from the gradient count for
nothing in where the edit goes. Any other gradient places no edit: `aimed` is left out, the receipt says why, and the
set's other members run. Where the check could judge the temperature alone, a `moisture` aim places no edit and says so.

The gfs_v17 window runs in strict binary64 physics (the sensitivity door's own choice), and its reverse sweep grows
with `measure.steps`. On a 32 GB card a 120 km window took about 125 s to start, then 19 to 28 s a step forward and
57 to 70 s a step for the reverse sweep, before its check. A window over 1 h gives the temperature's gradient alone
([known issues](known-issues.md)), so a `balanced`, `hydrostatic` or `moisture` aim on one is refused while the set is
planned, with the steps that fit; `"balance": "none"` on a `thermal` edit may use up to 3 h. Without `measure.steps` the
aim takes the door's 4 steps, or fewer where 4 do not fit.

## Exit codes

0: every forecast ran and none jolted. 2: refused before any card was used, with one line on stderr (`woof hex:
...`). 3: the control ran and a member failed, was refused, or jolted (the receipt names each with its reason).

## Use a trained recipe in an edit set (experimental)

For a gfs_v17 member starting at hour zero, add a member-level recipe
object containing the contents of the trained recipe.json. Register the
weights and manifest in the local benchmark root first. The member can
also carry balanced edits. Give it an empty edits list if the recipe
alone is the change. Use the complete recipe object, never a model path.
The control keeps its original physics. The member receipt names the
recipe id and the applied model hashes. A restart cannot reproduce the
initial-column network's input and duration, so this form requires the
original start.

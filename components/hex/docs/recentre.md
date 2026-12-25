# Recentring an ensemble on an analysis (experimental, opt-in)

```sh
woof hex recentre --analysis A.nc --ensemble RUN [--recenter-humidity relative|specific]
woof hex regional ... --members SPEC --recenter-on A.nc [--recenter-humidity relative|specific]
woof hex ensemble --manifest M --out O --analysis A.nc [--recenter-humidity relative|specific]
```

Every member's start becomes the analysis plus the member's departure from the members' mean,
`x_i' = a + (x_i - mean)`. The centre is the supplied analysis; the spread is the members' own. The arithmetic
runs on the GPU in float64, block by block along the mesh's cells or edges, so any hex mesh fits one card (a
3 km region, a variable global mesh, a uniform globe). A process that sees no card stops with one line; there is
no CPU path.

`A.nc` is a hex init on the members' mesh at their start time: the same cell and edge order, vertical grid,
reference state and `xtime` (each is checked; a start from another mesh or clock is refused by name). For a
region ensemble the natural analysis is the init a deterministic door wrote on the same region, for example
`woof hex regional --source rrfs ... --stage init` with the ensemble's `--point/--radius-km/--fine-dx-m`.

## What moves

`woof.hex.recentre.FIELD_KINDS` is the table; a new field is a row.

| Kind | Fields | Rule |
|---|---|---|
| additive | u, w, 10 m winds, reconstructed winds, pressure perturbation | `a + x - mean`; for `w` see below |
| positive | theta, rho, surface pressure, pressure, skin and soil temperature, 2 m temperature | additive; refused at or below zero |
| fraction | soil moisture (total and liquid) | additive; refused outside 0..1 |
| vapour | vapour, 2 m humidity | `relative`: `a * x / mean` (`a` where every member has none), never negative; `specific`: additive, refused below zero |
| cloud | the six condensate species, snow water and depth | `relative`: `a * (x + a) / (mean + a)`, never negative; `specific`: additive, refused below zero |
| count | number concentrations (nc, ni, nr, ns, ng, nh), graupel and hail volumes, TKE | `a * (x + a) / (mean + a)` under either setting |
| aerosol | nifa, nwfa | `a * x / mean` under either setting |

Cloud, rain and their numbers count the analysis once more in member and mean. Most of the air has none, and with the
plain ratio the one member of eight that has rain at a point got eight times the analysis's rain and the others none.
With 2 g/kg in the analysis and 3 g/kg in one member of eight that member now gets 4.2 and the others 1.7; a trace in one
member gives 2 to all. The members' mean is the analysis in every case. (Florida, 20 August 2026 17:15 UTC, five members:
the largest column of rain, snow and graupel is 34 kg/m2 in the analysis; it was 157 in one member and is 61.)

The updraft `w` of a storm that both the analysis and a member hold would be the sum of the two. Where a result would
pass the strongest up- or downdraft that the analysis and the members have at that point by more than 1 m/s, the
members' departures there are made smaller, all by one factor, so the mean stays the analysis.

A field not in the table is the analysis's. A table field the members carry and the analysis does not is each
member's own. Nothing is clipped: a nonphysical result is refused with the field, the member and the count.

Members that start dry (a REFS member as published: no cloud or precipitation) take the analysis's cloud,
precipitation and their number concentrations, because the members' mean there is zero and the ratio is one.

## The rim (limited-area meshes)

A regional member's lateral boundaries are its own forecast. The increment `recentred - member` is therefore
tapered over the boundary zone by `bdyMaskCell` (`bdyMaskEdge` for winds): weight 1 inside, a linear ramp over the
five relaxation rows (5/6 on the innermost, 1/6 on the outermost) and 0 on the two specified rows, which stay the
member's own. The member's boundary frame at the start time takes the same increment, for
cloud and counts never below zero, so start and first frame differ on every boundary cell as they did before. Later frames
are untouched. `woof hex recentre --no-rim-taper` recentres the boundary zone fully as well. A global mesh has
no boundary zone.

## Where things go

A region (or global) ensemble is recentred in place. For each member of `RUN/ensemble.json` with a start on disk
that its `missing` list does not name:

- `<member>/recentre/before/` keeps the member's own start and first boundary frame (hard links); a second
  recentre, on another analysis, starts from these again, and a door that rebuilt the start replaces them;
- `<member>/recentre/recentre-receipt.json`: analysis and its sha256, humidity, fields and kinds, rim weights,
  the increment's RMS per field, the boundary frame's fields and sha256 before and after, the card;
- `<frame>.ready.json`, the boundary producer's marker beside the first frame, is rewritten with the new size and
  sha256, because the forecast admits a frame only when its bytes match that marker;
- `RUN/recentre-receipt.json`: the spread before and after per field (root of the squares of member minus mean over n - 1, all cells and the
  interior), the members, the card and the wall time.

The same command run again on the same analysis says the members are already recentred and changes nothing.

In `regional --members`, `recentre` is a stage between `lbc` and `forecast` that runs only with `--recenter-on`;
`--stage recentre` runs it alone (on the card) and `--skip recentre` leaves it out of a CPU preparation. A refusal
stops the ensemble before any forecast, so no member runs unrecentred under the option. The forecast stage checks
it again: under `--recenter-on A` a member whose start is not the one a recentre on `A` wrote is left out with one
sentence (run `--stage recentre` first). A recentred member's forecast names its start
`<source words>; recentred on <analysis file> (sha256 <12 hex>)`: it is derived from the member, not the member
as published.

`woof hex ensemble --analysis` (the hourly global ensemble) calls the same code, writing
`O/recentered/member-NNN.nc` and `O/recentered/recentre-receipt.json`. The three commands take the same two humidity words
with the same default, `relative`; `additive`, the word and the default of `ensemble` before 0.8.0, is read as `specific`.
`--analysis` and `--recenter-on` are read by all three.

## Limits

- The analysis must already be on the members' mesh; this does not regrid.
- Balance is the cold start's: hex rebuilds the coupled state from the recentred theta, rho, vapour and winds.
- In the relaxation rows the forecast pulls the state toward the member's own later boundary frames, so the
  analysis's influence there fades over the first boundary interval.
- Not judged against observations.

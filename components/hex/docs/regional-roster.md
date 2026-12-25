# A member roster on a region (experimental, opt-in)

    woof hex regional --roster ROSTER.json --cards N --geog WPS_GEOG --work-dir RUN [--lattice EXPERIMENT.toml] [--no-products]

`--roster` reads a `gpuwm.roster.v1` member table and runs every row whose `engine` is `hex` as a member of ONE
limited-area region: one mesh, every start prepared beside the others, one card queue that takes a member the moment its
own start is ready. Rows of other engines are left to them. `hex.mesh` names the mesh: `"region"` here, `"zoom"` or
nothing for a [zoom globe](zoom-roster.md); the rest of the table is the same for both. Without `--roster` the door is
unchanged.

The roster names the place (`place`), the region (`hex.coreRadiusKm` is its radius, `hex.fineDxM`, `hex.backgroundKm`),
the suite (`hex.physics`), the cycle, the length and every member, so `--point`, `--radius-km`, `--source`, `--cycle`,
`--hours`, `--members`, `--boundary-source`, `--sppt` and the like are refused beside it.

## A row on a region

A start that names a blend on a zoom globe (one source inside the core, another outside) names the same two here: the
inside source is the region's start, the outside source its lateral boundaries, each from the run the row names.

| `start.source` | start | boundaries |
|---|---|---|
| `hrrr-gfs`, `hrrr-ifs` | HRRR | GFS, IFS |
| `rrfs-gfs` | RRFS | GFS |
| `refs-gfs` with `member` (`1`, `m001` or `r1`) | that REFS member | GFS |
| `hrrr-gefs` with `member` | HRRR | that GEFS member |
| any other row | that row | its own later hours, or the row's default |

- `start.cycle` and `start.leadHours`: a start from an earlier run's forecast, valid at the roster's cycle. HRRR posts
  18 hours of most runs and 48 of the 00, 06, 12 and 18 UTC ones.
- `start.boundaryCycle` (or `outsideCycle`): the boundary run. Its hours must be posted at every boundary time: GFS is
  hourly, IFS every 3 hours, so an IFS row needs a start a multiple of 3 hours after the IFS run.
- `start.cycle` earlier, with no lead: the member starts at that run's own analysis, runs longer (`hours`), and keeps
  history from the roster's cycle.
- `stochastic`: `{sppt, skeb, seed}`, or `null` for none.
- `perturbation` is refused on a region (a zoom globe takes it). Members whose large scale differs are `hrrr-gefs` rows.
- `--start-condensate companion` applies to the REFS rows alone.

A row this engine cannot run is refused by name, before any download, and the others run.

## At the edge of HRRR's map

HRRR, RRFS and REFS end a little outside the contiguous US, and a region's graded rim and boundary rings reach past its
radius: a 400 km region asks for about 650 km round its point. Over Houston, New Orleans, Orlando, Seattle or Boston that is
more than those maps hold. There a blend row does what it does on a zoom globe: the region starts from the outside
source, and the inside source is blended over it where its map reaches, tapering over 300 km (HRRR) or 400 km (RRFS,
REFS). The outside start and its boundaries are made once per outside run, in `RUN/outsides/`. `RUN/ensemble.json` says
which members were made this way (`blended`). Rain and cloud from the inside source thin out with the taper, so a
member's first hours are weaker toward that edge.

## Boundaries are made once

Every member's downloads start beside the mesh. Boundary files depend on the boundary run, the mesh and the suite, not
on a member's start (the same values whichever member's start they are built on). Members whose rows name the
same boundary run read one series, made in the first such member's folder; if that member is lost, the next one makes it.

## What it writes while it runs

- `RUN/members/<id>/pool/`: the member's hours as woof's own member pool (`gpuwm.member-pool.v1`: `pool.json`,
  `coordinates.nc` and the frames `pool.json` lists), each written as soon as the forecast closes that hour. It holds
  the fields, units and rain windows a woof regional member's pool holds, made by woof's own diagnostics, and is
  blank outside the region's 3 km core. `woof ensemble-products --members LIST.json` draws one set of ensemble maps
  from any list of such folders, of either engine.
- `RUN/members/<id>/columns/d01/<stamp>Z.wcol`: the same hour's column store, for soundings of that member.
- `RUN/members/<id>/roster-member.json` (`gpuwm.roster-member.v1`): the row, its start, and at the end its `outcome`:
  `succeeded`, `failed`, `refused`, or `no pool`.
- `RUN/ensemble.json`: every member's stages, seconds, card and files; its `outcome` while the run goes on is
  `preparing`, `prepared`, then `ran` or `missing`; and the `missing` list with the reason.
- `RUN/member-pool.json`: when each pooled hour was closed and written.

`--lattice EXPERIMENT.toml` puts the pools on the grid of that experiment's first domain: name the file `woof domain`
wrote for the roster's regional members, because woof pools members on one grid only. Without it the grid is the
roster's own `regional.domain` at `regional.dxKm`, right when every member is a hex one. Lambert grids only.

`--no-products` draws no map of a member's own and no ensemble map here: the pooled ensemble is the product.

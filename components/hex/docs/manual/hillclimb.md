# Comparing forecast recipes with hillclimb

Use `woof hex hillclimb` to compare an experimental recipe with a control.
An ordinary forecast keeps its existing settings. No recipe tried so far
scored above the default on the 15 locked cases ([results](#results-so-far)).
The regular benchmark
runs the 60 km global mesh for five days. Start with one dev case to check
the launch, then use the same larger set for the control and candidate.

## Inspect the controls without taking a card

```sh
woof hex hillclimb options --allowed --gradient
woof hex hillclimb options --id ml.cap_theta
woof hex hillclimb bench cases --split dev
woof hex hillclimb tools --json
```

The catalog gives ranges and reasons for refusals. The tool list is also
available over stdio with `woof hex hillclimb mcp`. See the
[benchmark guide](../hillclimb-bench.md) for data, storage, pool setup
and the `bench fetch` command. Use only dev cases while choosing a recipe.

## Compare two forecasts

With the dev inputs prepared, put the following in `physics.json`.

```json
{"options":{"mult.qv":1.05}}
```

This is an example change to the water-vapour tendency. Evaluate it on
your cases before using it.

```sh
woof hex hillclimb validate physics.json
woof hex hillclimb bench run default --cases c-2025010600 --out baseline
woof hex hillclimb bench run physics.json --cases c-2025010600 --out trial
woof hex hillclimb compare baseline trial --components
woof hex hillclimb maps baseline trial --case c-2025010600 --var z500 --leads 72 120 --out maps
woof hex hillclimb trials add baseline trial
woof hex hillclimb trials list
```

The comparison reports trial minus baseline. A positive composite change
is better. Inspect the individual terms and the change in absolute error
on the maps. One case cannot establish a reliable gain. Extend both runs
by repeating the two `bench run` commands with `--cases dev` and the same
output directories and build. Add the resulting runs to the trial library
and use `trials pair` with the two IDs from `trials list` to estimate the
uncertainty in the pooled change. The [agent guide](../hillclimb-agents.md)
covers scheduling a batch, stopping between groups of cases, combining
moves and testing short-lead screens.

## Add a learned correction

With the torch extra and native reverse resources, check the plan before
requesting a 60 km training run. The second command uses a large GPU.

```sh
woof hex hillclimb train --cases c-2025010600 --steps 1 --out fit --plan
woof hex hillclimb train --cases c-2025010600 --steps 1 --out fit
woof hex hillclimb moves combine default physics.json fit/recipe.json --out joint
```

Use the printed recipe path in `bench run`. Compare it with the physics
recipe on other dev cases. When moving to another machine, keep the
manifest alongside the weights and run `hillclimb register` on that folder.
A short fit minimizes simulated drift. It can make a five-day forecast
worse. For cheaper screening on archived trajectories, see
[fast training at 120 km](../hillclimb-agents.md#fast-120-km-ml-screen).
The fast score and the regular composite use different variables and units.

The [edit guide](../hillclimb-edit.md) covers balanced changes at the start.
The [investigation guide](../hillclimb-investigate.md) covers questions
that need a map or a sensitivity experiment. Freeze the final recipe
before using `bench submit`. Each recipe gets one locked submission.

## Results so far

Composite score, higher is better. Five-day `gfs_v17` forecasts at 60 km from
GFS starts, on a development build of 0.7.12. The two columns cover different
dates, so compare recipes within a column.

| Recipe | 20 development cases | 15 locked cases |
| --- | ---: | ---: |
| Default | -0.211837 | -0.130698 |
| Cloud water tendency x 1.05, cloud ice x 1.020416 | -0.210137 | -0.130832 |
| The same, with a trained column correction | -0.214796 | -0.132324 |

The cloud change scored higher on the development cases by 0.0017, with a 90 %
paired range from -0.0003 to +0.0040, and lower on the locked ones. The
correction was fitted on one 360 s step of one case. The defaults are unchanged.

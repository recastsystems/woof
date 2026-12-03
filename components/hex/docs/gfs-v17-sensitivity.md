# Sensitivity of a GFS v17 forecast

A tangent estimates how a small change to the initial state changes the forecast. An adjoint works backwards from a chosen quantity at the end of the forecast. For example, it can map which initial temperatures affect the mean temperature over a region. Each command compares its derivative to new forward forecasts started with small perturbations.

**What was read.** On this release's code at 120 km (x1.40962, 55 levels, two 720 s steps from GFS 2024-05-21 00Z), one 96 GB card each: `tangent` printed AGREES TO FIRST ORDER (centred ratio 0.995308 to 1.001971 at 7 sizes, h 1 to 0.001), offering `theta_m_tl` and `rho_tl`; `qv_tl`, `rho_u_tl` and `rho_w_tl` printed NOT JUDGEABLE and were written to `tangent.UNCHECKED.nc`. `sensitivity` printed AGREES TO FIRST ORDER (0.995475 to 0.999564 at 4 sizes, h 0.00316 to 0.0001), offering `dJ_dtheta_m`. `adjoint-test` and `param-grad` did not complete their check on this release's code before it was cut; on earlier builds of the same window `adjoint-test` read AGREES TO FIRST ORDER (woof engine af58fd3b2e) and `param-grad` AGREES, with the vapour and turbulence-energy multipliers NOT JUDGEABLE and not offered (woof engine 9628f11f60).

## Start from a forecast

Install the AD extra in a separate Python 3.14 environment as described in the [installation guide](../README.md#install). Prepare a global analysis using the forecast command. Keep the run folder, including its mesh, initial state and GFS physics start. The example uses a 120 km mesh, 55 levels and two 720-second steps. Step counts on the derivative commands refer to this short forecast window.

```sh
woof hex global --row global-120km --cycle 2024-05-21T00 --hours 1 --work-dir start120 \
    --forecast-arg=--physics-suite=gfs_v17 --skip products --skip score --skip export
```

## Choose a command

```sh
woof hex tangent --suite gfs_v17 --mesh x1.40962 --init start120 --steps 2 --out tangent120
woof hex adjoint-test --suite gfs_v17 --mesh x1.40962 --init start120 --steps 2 --out check120
woof hex sensitivity --suite gfs_v17 --mesh x1.40962 --init start120 --steps 2 \
    --metric theta_m --box 30,45,-100,-80 --levels 1-10 --map-level 5 --out gradient120
woof hex param-grad --suite gfs_v17 --mesh x1.40962 --init start120 --steps 2 \
    --circle 20.4,-26.2,1500 --out params120
```

| Command | What to read |
|---|---|
| `tangent` | Prints the predicted change and the corresponding changes from perturbed forecasts. Each available end-field projection gets its own check on the same ladder of perturbation sizes. The field list names `theta_m_tl`, `qv_tl`, `rho_tl`, `rho_u_tl` and `rho_w_tl` for temperature, vapour, density, horizontal edge momentum and vertical momentum. Read each verdict before opening `tangent.nc`. |
| `adjoint-test` | Prints the tangent–adjoint dot products, the result for a zero perturbation, and the change in the chosen metric against perturbed forecasts. Read each check in `receipt.json`. A whole-state or grouped-tracer dot product can hide an error in an individual tracer such as vapour. |
| `sensitivity` | Prints the final metric, a check on its initial-temperature gradient and the status of each output field. Writes a map of `dJ_dtheta_m` in the output folder for inspection. Add `--check-all` to check vapour, density and the two momenta along their own directions. The default gradient file contains `dJ_dtheta_m`. Unchecked fields go in `sensitivity.UNCHECKED.nc`. |
| `param-grad` | Prints the metric change per unit multiplier on the physics tendencies for theta, horizontal winds, moisture species, number concentrations, turbulence energy and ozone. It checks up to four individually, choosing the largest magnitudes at least 2% of the largest, then checks the offered group together. Use `--check-all` to check every nonzero multiplier individually. Inspect the offered and withheld names in the receipt. |

Each output folder contains a machine-readable `receipt.json`. Read its `check` section before using a NetCDF field or quoting a parameter gradient. A result for one field or multiplier applies only to that quantity and window.

## Read the verdict

| Printed verdict | Meaning | Exit |
|---|---|---|
| PASS | Across a resolved range of perturbations, the remaining error shrinks at second order and the centred differences agree. The applicable dot-product and zero checks also pass. | 0 |
| AGREES TO FIRST ORDER | Forward changes track the prediction within the reported tolerance over a range of sizes. The test cannot establish second-order convergence. The result is offered at this stated accuracy. | 0 |
| FAIL | A resolved check contradicts the derivative, or a required transpose or zero check failed. Affected outputs carry `.FAILED-CHECK`. | 3 |
| NOT JUDGEABLE | Rounding or changes in forecast behaviour prevented the test from resolving the derivative over enough sizes. Affected outputs carry `.NOT-JUDGEABLE`. | 4 |

Use `--proof` to require PASS. In ordinary mode a first-order result has `offered: true` and `pass: false`. A refusal before the run is a separate outcome.

`adjoint-test` checks one transpose pair for each end field of the window state. The moisture species (vapour, the condensates and their number concentrations) are one field there and share one pair, so an error in the vapour adjoint alone is not checked separately in this release. One limit is known: the adjoint of the step that hands the microphysics' precipitation to the land surface of the next step fails an independent transpose check over the forecast window (read at one and at two steps; its matched pair passes), so a sensitivity that passes through that hand-over is not verified to the transpose bar in this release.

## Worked example: temperature over the eastern United States

The sensitivity command above averages modified potential temperature (`theta_m`) over 30–45° N, 100–80° W and model levels 1–10 at the end of the window. Its map shows how that average responds to a change in initial modified potential temperature at level 5. The positive patch lies inside the box. The image comes from an earlier build's run of this command, which printed NOT JUDGEABLE and withheld the file; on this release's code the same window prints AGREES TO FIRST ORDER. The colour shows the calculated gradient even when its check is inconclusive. [Example receipt](img/0.7/theta-sensitivity.receipt.json)

![Withheld initial-temperature gradient at model level 5 for the two-step regional mean](img/0.7/theta-sensitivity.NOT-JUDGEABLE.png)

## Limits and cost

Use one card and strict numerics. The coupled window uses binary32 dynamics and binary64 physics. Where available, `--check-precision f64` runs higher-precision comparison forecasts and checks their unperturbed metric against the original. The derivative still belongs to the original window. Its checkpoints, reverse pass and repeated forward comparisons require more memory and time than a forward forecast. Extra field and multiplier checks add comparison runs. Host memory and temporary disk can also limit the run. Plan the example on one 96 GB card. Measured on this release's code at 120 km, two steps: `tangent` 82 min, 25,206 MiB on the card and 20,364 MiB of host memory; `sensitivity` 86 min, 68,766 MiB on the card and 23,420 MiB of host memory.

Choose `theta_m`, `theta`, `qv` or `ps` where the command takes a metric. Column-mass surface pressure (`ps`) integrates the whole column and refuses `--levels`. A reflectivity metric has no derivative on this route. Use `--mesh` and `--init` here. The `--row`, `--plan` and `--case` forms select other forecast or derivative routes. Multi-card windows, a derivative through the coupled ocean, user parameter files and the correction physics mode are outside this interface. For forecast setup and restart, see [GFS v17 forecasts](gfs-v17.md).

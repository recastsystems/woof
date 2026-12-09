# Sensitivity of a GFS v17 forecast

A tangent estimates how a small change to the initial state changes the forecast. An adjoint works backwards from a chosen quantity at the end of the forecast. For example, it can map which initial temperatures affect the mean temperature over a region. Each command compares its derivative to new forward forecasts started with small perturbations.

**What was read.** All at 120 km (x1.40962, 55 levels, two 720 s steps from GFS 2024-05-21 00Z). On the 0.7.1 code before its adjoint patch (hex fe3900efb, woof engine afc6c47fea), one 32 GB card, 1 h 05 min, card peak 24,812 MiB: `tangent`'s rows give AGREES TO FIRST ORDER (centred ratio 0.995536 to 1.006285 at 8 sizes, h 1 to 0.000316), offering `theta_m_tl` (0.999066 to 1.001155 at 8 sizes, h 1 to 0.000316) and `rho_tl` (0.995240 to 1.004158 at 9 sizes, h 1 to 0.0001); `qv_tl`, `rho_u_tl` and `rho_w_tl` are NOT JUDGEABLE and go to `tangent.UNCHECKED.nc`. That run itself printed FAIL and exited 3, because the rule then in force called `rho_w_tl` FAIL. This release corrects that rule (see the changelog); the verdicts above are the same run's rows judged by the corrected rule. On the 0.7.0 code, one 96 GB card each: `tangent` printed AGREES TO FIRST ORDER (centred ratio 0.995308 to 1.001971 at 7 sizes, h 1 to 0.001), offering `theta_m_tl` and `rho_tl`; `qv_tl`, `rho_u_tl` and `rho_w_tl` printed NOT JUDGEABLE and were written to `tangent.UNCHECKED.nc`. `sensitivity` printed AGREES TO FIRST ORDER (0.995475 to 0.999564 at 4 sizes, h 0.00316 to 0.0001), offering `dJ_dtheta_m`. `adjoint-test` and `param-grad` did not complete their check on this release's code before it was cut; on earlier builds of the same window `adjoint-test` read AGREES TO FIRST ORDER (woof engine af58fd3b2e) and `param-grad` AGREES, with the vapour and turbulence-energy multipliers NOT JUDGEABLE and not offered (woof engine 9628f11f60).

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
| `adjoint-test` | Prints the tangent–adjoint dot products, the result for a zero perturbation, and the change in the chosen metric against perturbed forecasts. Read each check in `receipt.json`. Each moisture species is checked on its own transpose pair, at the window end and on the returned start gradient, so an error in one tracer such as vapour is not hidden by the others. |
| `sensitivity` | Prints the final metric, a check on its initial-temperature gradient and the status of each output field. Writes a map of `dJ_dtheta_m` in the output folder for inspection. Vapour, density and the two momenta are also checked by default, each along its own direction; the gradient file holds every field whose check passed, and a field whose check did not pass goes in `sensitivity.UNCHECKED.nc` with its reason in the receipt. `--check-all` runs each field's full ladder of sizes. |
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

`adjoint-test` checks one transpose pair for each end field of the window state, and one more for each of the ten scalars (vapour, the condensates, their number concentrations, turbulence energy and ozone) at the window end and on the returned start gradient. One limit is known: the adjoint of the step that hands the microphysics' precipitation to the land surface of the next step fails an independent transpose check over the forecast window (read at one and at two steps; its matched pair passes), so a sensitivity that passes through that hand-over is not verified to the transpose bar in this release.

## Worked example: temperature over the eastern United States

The sensitivity command above averages modified potential temperature (`theta_m`) over 30–45° N, 100–80° W and model levels 1–10 at the end of the window. Its map shows how that average responds to a change in initial modified potential temperature at level 5. The positive patch lies inside the box. The image comes from an earlier build's run of this command, which printed NOT JUDGEABLE and withheld the file; on this release's code the same window prints AGREES TO FIRST ORDER. The colour shows the calculated gradient even when its check is inconclusive. [Example receipt](img/0.7/theta-sensitivity.receipt.json)

![Withheld initial-temperature gradient at model level 5 for the two-step regional mean](img/0.7/theta-sensitivity.NOT-JUDGEABLE.png)

## Record-and-replay adjoint (experimental)

`WOOF_GFS_V17_ANALYTICAL_AD=1` switches `tangent` to a faster tangent that records the forward window once. It is off by default. With the switch on, `tangent` runs and ends with its own check; the fast tangent passed that check at 120 km and at 60 km over 2 steps. The fast reverse pass is not yet the exact transpose of that tangent: at 120 km over 2 steps its whole-state transpose check failed (relative gap 1.00). So with the switch on, `adjoint-test`, `sensitivity` and `param-grad` refuse before any work and name the reason; unset the switch for the default adjoint. With the switch on, the door also counts the fast path's copy of the window start kept on the card, so 60 km over 2 steps is refused by name on a 96 GB card. `WOOF_AD_STABILIZE=1` adds damping meant for long windows; it is also off by default.

This release also changes some of the reverse kernels the commands use without the switch, so a run without it is not byte-for-byte the 0.7.0 calculation; each command still checks its own result.

## Limits and cost

Use one card and strict numerics. The coupled window uses binary32 dynamics and binary64 physics. Where available, `--check-precision f64` runs higher-precision comparison forecasts and checks their unperturbed metric against the original. The derivative still belongs to the original window. Its checkpoints, reverse pass and repeated forward comparisons require more memory and time than a forward forecast. Extra field and multiplier checks add comparison runs. Host memory and temporary disk can also limit the run. Plan the example on one 96 GB card. Measured on this release's code at 120 km, two steps: `tangent` 82 min, 25,206 MiB on the card and 20,364 MiB of host memory; `sensitivity` 86 min, 68,766 MiB on the card and 23,420 MiB of host memory.

Known issue (0.7.6): on cards of compute capability 8.6 and 8.9 (the Ampere and Ada families, the 48 GB class among them) the `gfs_v17` derivative commands (`tangent`, `adjoint-test`, `sensitivity`, `param-grad`) stop at the TEMPO twin's first record with cudaErrorIllegalAddress and write no numbers (gpuwm 3.0.13, a real 120 km start, a 24 GB card of compute capability 8.9: 40 of 41 blocks of columns stop); a card of compute capability 12.0 runs every cell of the same start. The forecast itself is not affected.

Choose `theta_m`, `theta`, `qv` or `ps` where the command takes a metric. Column-mass surface pressure (`ps`) integrates the whole column and refuses `--levels`. A reflectivity metric has no derivative on this route. Use `--mesh` and `--init` here. The `--row`, `--plan` and `--case` forms select other forecast or derivative routes. Multi-card windows, a derivative through the coupled ocean, user parameter files and the correction physics mode are outside this interface. For forecast setup and restart, see [GFS v17 forecasts](gfs-v17.md).

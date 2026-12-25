# Differentiable engine examples

These files travel in the wheel. `woof hex examples` prints the folder they are installed in, and
`woof hex examples --copy DIR` copies them to a folder of yours.

The two shell scripts and their measurement example are meant to run end to end from a plain install (`pip install "recast-woof[ad-example]"` in a Python 3.14 environment of its own, not on top of `[gpu]`) and
fetch their own inputs, once, each checked by SHA-256. `run-32gb.sh` ran whole that way on 0.6.0's published wheel
and on a pre-release build of 0.6.1 (one RTX 5090, empty home). `run-96gb.sh` has not been run whole: each of its
commands was read on a 96 GB card on builds of 0.6.0. `expected.json` holds the numbers to expect and the run each
was read from. All need an NVIDIA card of compute capability 12.0 (GeForce RTX 50 series, RTX PRO Blackwell); on another card
every command stops before any download and says why.

| script | card | host memory | what it runs | about |
|---|---|---|---|---|
| `run-32gb.sh [OUT]` | 32 GB (28,700 MiB free) | 47,104 MiB | the 12 km example: `adjoint-test` (PASS on the bump and the gradient's descent), `sensitivity`, then `own_measure.py` | 12 min |
| `run-96gb.sh [OUT]` | 96 GB (96,600 MiB free) | 258,057 MiB | the 120 km install check (all four commands) and the 3 km storm `sensitivity` | 25 to 30 min |
| `own_measure.py [OUT]` | 32 GB | 47,104 MiB | two gradients of your own measures from Python (`woof.hex.ad_session.SensitivitySession`) | 2 to 3 min |

Each shell script prints each command's exit status and ends with the highest of them (0 only when every command ended 0).

What the output means: `docs/differentiable/FIRST-HOUR.md`. What is not yet right: `docs/differentiable/LIMITS.md`.


## PyTorch weather interface

`hybrid.py` is a separate, experimental example with the torch extra.
`python hybrid.py pack --out model` saves and reloads the default hillclimb recipe
without a device. Supply `--recipe recipe.json --root BENCH` to include a registered
column network. The regional example uses your own limited-area grid and initialized
case. Run `python hybrid.py regional --help` for the state, memory and step arguments.
See docs/differentiable/WEATHER.md for the optional AI frame layout.

### Backpropagate through Hex into WeatherNext 2

With Transformers 5.26.0, a local WeatherNext 2 or Mini checkpoint and its
feature extractor, use the same example for a six-hour AI step followed by
a short regional refinement.

```sh
python hybrid.py weathernext --grid grid.nc --init init.nc --dt 20 \
    --model local-forecast-model --frames input-frames --fraction 0.08 \
    --steps 45 --segment-steps 9 --cache-mib 2800 --obs stations.json
```

The two input times precede the initial time in init.nc by 12 and 6 hours.
In input-frames put unbatched NumPy arrays named 0-NAME.npy and 6-NAME.npy,
with NAME from the feature extractor's input_variables. Include static
fields only at 0. Omit computed forcing fields. For example,
0-temperature.npy holds [13,181,360] for Mini, 6-2m_temperature.npy
holds [181,360]. For the quarter-degree model replace 181,360 with
721,1440. Use physical units and south-to-north latitude. Include the
locally saved attention mask and normalization statistics with the model.
No model or inputs are downloaded.

Use the case's own time step. Here the lead for the station reports is
15 minutes. Use the training station JSON with unit set to minutes and
a by_lead entry named 15. Without --obs the objective is mean interior
2 m temperature. The example prints the gradient norm of the network
head. It holds other weights fixed and writes no new weights. The
regional exterior transitions from the background to the mapped state
over this short window. For longer runs supply time-matched forecasts
as boundaries using the library API.

To measure the gradient, add `--check-gradient 0.08` to the WeatherNext 2
command. Six extra forward calls use the same case and random draw. They
perturb only the in-memory head in the direction of the unit gradient.
The centered derivative should approach the gradient norm. Halving the
perturbation should divide the first-order Taylor remainder by about four
in a smooth range. Thresholds in the physics and round-off can spoil that
trend. The example prints the actual errors and restores the weights.

# Weather models in one PyTorch program

Experimental, opt-in. An ordinary forecast does not import PyTorch. Install
`recast-woof[training]` in an environment of its own; it needs a driver that serves
CUDA 13. A forecast that only runs a trained network needs `recast-woof[gpu,torch]`.
Keep PyTorch and CuPy on the same CUDA major. The optional Transformers adapter
uses Transformers 5.26.0. It loads a local folder and runs no remote Python.

## Start with an installed wheel

```sh
woof hex examples --copy examples
python examples/differentiable/hybrid.py pack --out local-model
python examples/differentiable/hybrid.py regional --grid grid.nc --init init.nc \
    --dt 20 --steps 2 --cache-mib 4096
```

The first example saves and reloads a physics recipe on the CPU. The second
requires a real limited-area MPAS grid and matching cold start with eight
TEMPO scalars, land and soil fields. Use the case's time step. It differentiates
the interior mean 2 m temperature. Add `--ai-frame analysis.npz --degrees 1`
to differentiate a temperature offset in a physical AI frame. Use
`numpy.savez("analysis.npz", **fields)` with the names and shapes below for
a fixed input. Pass tensors directly for an end-to-end gradient.

## Checkpoint a hillclimb result

A local training run already contains the recipe, weights and manifest. Read
those files together with `Hex.from_training("trial")`. This checks the same
provenance as registration without writing to a benchmark root. For example,
after extracting the installed examples, run

```sh
python hybrid.py pack --training trial --out local-model
```

For a recipe that names an artifact already in the registry, use the root
that holds it. To change physics and a fitted network together, use the
new weights and their bound settings. For example, for two fits of the
same architecture,

```python
from woof.hex.torch_bridge import HexForWeatherForecasting as Hex

original = Hex.from_training("trial")
replacement = Hex.from_training("another-trial")
changes = {k:v for k,v in replacement.recipe.options.items() if k.startswith("ml.")}
mixed = original.edit({**changes, "mult.qv": 1.05}, assets=replacement.assets)
mixed.save_pretrained("mixed")
```

Unspecified options keep their original values. Pass `root="bench"`
instead of `assets` to resolve a different digest from the registry.
A physical edit alone reuses the current validated weights.

```python
from woof.hex.torch_bridge import HexForWeatherForecasting as Hex

model = Hex.from_recipe("recipe.json", root="bench")
model.save_pretrained("experiment")
loaded = Hex.from_pretrained("experiment")
print(loaded.recipe.recipe_id, loaded.recipe.apply())
changed = loaded.edit({"mult.qv": 1.02})
```

The model folder contains `config.json`, `recipe.json` and a model card.
A recipe with `ml.weights` also carries `assets/manifest.json` and the
hash-matched `weights.npz` or `weights.pt`. A benchmark root locates a trained
artifact at `models/<sha256>`. Loading checks the canonical recipe, the file
hashes, the training method and the benchmark's provenance rules. Network
parameters, caps, scale, duration and physics edits travel together. Save
to an empty folder. Fine-tuned weights need their own training manifest.
Grid files, input weather and cache paths stay with the caller.

```python
from woof.hex.torch_bridge.huggingface import register_transformers
from transformers import AutoModel

register_transformers()
wrapped = AutoModel.from_pretrained("experiment", local_files_only=True)
print(wrapped.hex.recipe.recipe_id)
```

Registration affects this Python process only. `wrapped.hex` exposes the
same methods as `loaded`. Model folders are local and contain no custom
code. `loaded.register_artifact(root="bench")` explicitly installs the
checked artifact in another benchmark root.

### Run, edit and score

```python
runs = loaded.generate(case_ids=["c-2025020812"], root="bench", out_dir="run")
scores = loaded.score({"c-2025020812": "run/c-2025020812"}, root="bench")
print(scores["composite"])
```

The development case needs the [benchmark inputs](../hillclimb-bench.md).
This path runs the recipe through the standard forecast and verification
tools. Only the benchmark submission command can score locked cases.
`Hex.apply_edits(edits, init_in, init_out, grid=grid)` applies a sequence of
validated [physical edits](../hillclimb-edit.md). `Hex.hillclimb_train(cases,
out, root=root, steps=1, plan=True)` returns the training plan. Omit `plan=True`
to fit through the global reverse under the same hardware and provenance
checks as `hillclimb train`. `model.train()` retains its PyTorch meaning.

Use `HillclimbLoss` on reduced forecast dictionaries and their truth packs.
For example, `HillclimbLoss(["t850_rmse"])(forecast, truth)` consumes
`fc_12_t850` through `fc_120_t850` on the scorer's grid at 12-hour intervals,
the corresponding analysis and the terrain mask. Forecast values are tensors,
truth may contain arrays. For multiple cases pass parallel lists. Minimize
negative skill, with selected weights renormalized. The default includes the
two anomaly correlations and five RMSE terms. The exact metric also counts
thresholded rain events and computes bootstrap intervals. Use `score` for
those. Supply all leads, finite data on the verification support and nonzero
anomaly variance. No backward pass through file reduction is implied.

## Physical frame contract

Each frame has one valid time. Time is an integer UTC second outside the
graph. A step takes `(state, valid_time)`, and returns physical fields at
the next valid time. Bind the earlier history, static fields and a fixed noise
draw for a repeatable WeatherNext 2 step. Supply an analysis correction in
the same units as the corresponding state field. Rates use units per second.

| Field | SI quantity |
|---|---|
| `temperature` | K |
| `geopotential` | m²/s² |
| `u_component_of_wind`, `v_component_of_wind` | east and north m/s |
| `vertical_velocity` | pressure velocity in Pa/s |
| `specific_humidity` | kg/kg moist air |
| `2m_temperature`, `2m_dewpoint_temperature`, `sea_surface_temperature` | K |
| `mean_sea_level_pressure`, `surface_pressure` | Pa |
| `10m_u_component_of_wind`, `10m_v_component_of_wind` and the 100 m pair | m/s |

Use physical float32 or float64 on the mesh device. Casting physical
pressure and geopotential to FP16 can overflow. BF16 can round away a
substantial fraction of a kelvin. Keep any reduced precision inside
the normalized network.

Use `[batch, levels, latitude, longitude]` aloft and `[batch, latitude,
longitude]` at the surface. A single atmospheric trajectory takes one member.
`WeatherGrid.weathernext(1., device="cuda")` has 181 by 360 points.
`.weathernext(.25, device="cuda")` has 721 by 1440. Latitude increases
south to north, longitude east from zero without a repeated endpoint.
Levels increase in hPa through 50, 100, 150, 200, 250, 300, 400, 500, 600,
700, 850, 925 and 1000. The time step is six hours.

```python
from woof.hex.torch_bridge.weather import WeatherNextStep, WeatherGrid
from woof.hex.torch_bridge.remap import Mesh, StateMap

step = WeatherNextStep(ai, extractor, previous, static, noise)
frame = step(current, utc_seconds)
mesh, background = Mesh.from_init("init.nc")
mapping = StateMap(WeatherGrid.weathernext(1., device="cuda"), mesh)
physical = mapping.to_hex(frame, background, fraction=0.1)
returned = mapping.from_hex(physical, parent=frame)
```

Use `WeatherNext2FeatureExtractor.from_pretrained` to load the attention
mask with the checkpoint. The adapter decodes normalized residuals with
the checkpoint's statistics, preserving the path to forecast weights.
Refresh the previous frame and noise explicitly between steps. No weights
or data are distributed. See the [Mini](https://huggingface.co/weathernext-community/weathernext2-mini)
and [quarter-degree](https://huggingface.co/weathernext-community/weathernext2)
model cards for input requirements and attribution.

For Earth2Studio, `Channels(grid, "earth2studio", names, north_first=True)`
uses `[B,1,variable,Y,X]`. For Anemoi, including AIFS channel conventions,
`Channels(grid, "anemoi", names)` uses `[B,1,1,point,variable]`. Supply
the checkpoint's order, for example `t850` versus `t_850`, and all levels
of each selected field. `pack(frame)` and `unpack(tensor)` handle a single
lead or one history time and member. A reduced grid uses `WeatherGrid(lat,
lon, levels, paired=True)` with one coordinate pair per point. Prescribed
forcings and model-specific normalization belong to the model. This adapter
does not infer channel names or fetch a checkpoint.

For a full channel list that contains extra fields, explicitly name the ones
to keep from the parent at the output time. For example, use
`Channels(grid, "anemoi", names, carry=("lsm", "z", "tp"))` to leave the
land mask, terrain geopotential and accumulated precipitation with the
parent. Here `z` names a single surface channel, distinct from `z_500`.
`unpack` returns only the active fields. `pack(fields, parent=tensor)`
replaces only their planes, retaining the other values and derivatives.
`weather_step` also needs this parent. Unrecognized channels without an
explicit choice are refused. The regional surface model can return 2 m
dewpoint (`2d` or `d2m`) using the station loss's humidity convention.
Use the checkpoint's actual coordinates on reduced Gaussian grids. Points
on different latitude rings need not have the same count.

### Labelled Earth2Studio fields

The optional [Earth2Studio 1.0](https://pypi.org/project/earth2studio/1.0.0/)
adapter runs one bound Hex window. Its input can be an analysis or a labelled
prediction from a parent model. Labels are checked before the forecast. Use
the case's valid time, which is the sum of the source's initialization time
and its lead. Coordinates are in UTC. Output preserves the initialization
and advances the lead by the configured Hex duration.

```python
from earth2studio.utils import from_torch
from woof.hex.torch_bridge.earth2studio import HexForecast

# model is already bound. Use a StateMap on model.geometry.mesh.
forecast = HexForecast(model, mapping, names, north_first=True)
coords = forecast.input_coords()
x = from_torch(analysis, coords, backend="torch")
target = forecast.output_coords(x)
outside = from_torch(parent_prediction, target, backend="torch")
y = forecast(x, parent=outside, driving=(x, outside), fraction=.1)
prediction, _ = y.e2s.to_torch()
```

Both tensors in this example have shape `[1,1,variable,lat,lon]`.
Use one initialization, lead and ensemble member per window. The trailing
dimensions are `time, lead_time, variable, lat, lon`. Set the ordered
`names` from the AI model. For a regional forecast the parent supplies
points outside the domain at the output time. Omit `driving` to leave the
native boundary in place. A global model has no lateral boundaries.

Earth2Studio's torch storage preserves the graph from the AI model through
Hex to `prediction`. Converting to NumPy drops that history. Use a torch
loss on the returned tensor. The underlying model is available as
`forecast.hex`, including its scorer, training and edit methods. This
adapter deliberately advances a single physical window. Reuse on another
cycle requires the corresponding native case, including its surface and
clock. The tensor-only `Channels` path above has no Earth2Studio dependency.

### What the map does

`StateMap` samples a periodic rectangle bilinearly. Irregular point sets and
the return map use four neighbors in spherical chord distance. A CPU tree is
built once for fixed geometry. The tensor operations run on the selected
device. `mapping.support` marks the interior on a regional return grid.
Outside it the result uses `parent` or NaN. Neither round trip is a lossless
change of basis.

The cold start requires temperature, specific humidity and both winds.
Temperature and moisture are interpolated in log pressure, with constant
endpoint extension and a smooth transition to the background above the
second pressure surface. Pressure comes from the supplied surface pressure,
a hypsometric reduction of MSLP, or the background. The loaded MPAS
hydrostatic stencil and moist equation of state are solved together, then
the fields are interpolated again. A uniform pressure adjustment preserves
total dry mass by default. This balances the vertical column only. Land,
soil and condensate come from the background. Geopotential on output uses
the native level heights. Pressure velocity uses the hydrostatic approximation
`omega = -rho_total g w`. Winds use the mesh's signed edge normals and
reconstruction coefficients. The 100 m diagnostic interpolates at height
above terrain. No rainfall or cyclone diagnostic is synthesized.

For a full mesh with limited device memory, pass `recompute=True` to
`mapping.to_hex`, `model.map_frame` or `model.weather_step` during
reverse-mode training. The map replays the pressure solves, vertical
interpolations and edge projection in backward. Only deterministic
transforms of the supplied fields are replayed. The model's
`segment_steps` setting controls the later physics replay separately.

For a loss on many columns, iterate over `ColumnMap.tiles(path, grid)`.
Each item is `(slice, op, background)`. `op.columns(frame, background)`
returns pressure-anchored columns with cell winds. Consume and differentiate
one tile at a time. Tile boundaries do not define a mass constraint. Use
`StateMap` for a global dry-mass adjustment and edge velocities.

## Differentiate a forecast

```python
from woof.hex.torch_bridge import HexConfig
from woof.hex.torch_bridge.pretrained import HexForWeatherForecasting as Hex

model = Hex(HexConfig(physics="regional-surface", dt_seconds=20,
                      steps=45, segment_steps=9, offload=True))
model.bind_regional("grid.nc", "init.nc", cache_mib=4096)
try:
    mapping = StateMap(WeatherGrid.weathernext(1., device="cuda"),
                       model.geometry.mesh)
    x = model.map_frame(mapping, frame, fraction=0.08)
    later = model.map_frame(mapping, next_frame, fraction=0.08)
    out = model(x, boundaries=[(0., x), (21600., later)])
    loss = (out.surface["t2m"][station_cells] - observed_kelvin).square().mean()
    loss.backward()
finally:
    model.close()
```

Times in `boundaries` are seconds from the start. The model interpolates
the driving zone linearly and holds the endpoint outside the supplied
times. The reverse sends the boundary cotangent to both driving frames.
Omitting the series holds the native start zone. `regional-moist` uses
dynamics and TEMPO. `regional-surface` adds simplified radiation, land
and boundary-layer physics and diagnoses 2 m and 10 m fields. Neither
configuration reproduces the operational hrrrv5 suite. See
[compiled reverse](COMPILED-REVERSE.md) for its derivative limits.

`forward` returns `prediction` in native coupled units plus optional surface
diagnostics and loss. Give `labels` for a mean of per-field squared losses
or `loss_fn(prediction, labels)` for a custom loss. `generate(state)` is
inference. `weather_step(mapping, frame, channels=layout, parent=parent)`
accepts and returns one packed frame when `layout` is a Channels object.
Omit `channels` for dictionaries. A mapped forecast requires the requested
diagnostics to exist. Pass a parent forecast at the **output** time.

A checkpoint replays a segment with the original clock and incoming
microphysics heating. The reverse passes that heating's gradient back.
`offload=True` moves saved PyTorch inputs to CPU. `cache_mib` selects a
cache for native launch snapshots and sends excess snapshots to host RAM.
It is not a cap on all device allocations. A differentiable `update(step,
state)` can act at segment ends, including after each step with
`segment_steps=1`. The native adjoints support first derivatives.

### Global window and tendency networks

Use a complete global GFS v17 run directory, including its native plan,
start and grid. Set `GPUWM_NUMERICS=strict` and
`WOOF_HEX_NUMERICS=strict` before starting Python. The forecast compiler
should build before PyTorch initializes a CUDA runtime. In a card allocation
with enough device and host memory for the native derivative window:

```python
from woof.hex.torch_bridge import global_case

with global_case(mesh="x1.163842", grid="x1.163842.grid.nc", init="forecast",
                 work_dir="tape", steps=1, dt_seconds=360) as run:
    import torch
    from woof.hex.torch_bridge import HexForWeatherForecasting as Hex

    model = Hex().bind_global(run.window)
    alpha = torch.tensor(1., device="cuda", requires_grad=True)
    result = model(multipliers={"theta":alpha}, fields=("rho_theta",))
    result.prediction["rho_theta"][:10].mean().backward()
    print(alpha.grad.item())
```

`global_case` applies the native rule and memory checks. Allow additional
space for your PyTorch inputs and outputs. It limits the number of recorded
steps to the requested budget and closes the card monitor on exit. For a
physical state map pass `init=run.case["init"]` to `bind_global`. To use a
trained network, load the local bundle with `Hex.from_pretrained(...).cuda()`
before binding and supply its column features.
The native window owns its tape. Call backward before the next recording.
A column checkpoint takes fixed start features from
`woof.hex.torch_bridge.column_features.column_features(init, grid)`.
Supply a float32 tensor of those features on the network's device.
`model(features=x)` applies the saved physical tendency multipliers and
bounded column rates. The underlying `global_window.run_global` accepts
explicit correction tables in `[level,cell]` or `[step,level,cell]`.
Pass `multipliers={"theta": alpha}` to try a positive scalar tensor in the
same graph as the neural rates. These runtime values override the matching
recipe multipliers for this call only. Use `edit` to save a selected value.
The multiplier scales the native tendency before the neural rate is added.
An active multiplier saves one extra host field per step. Its reverse uses
the same inner product as `param-grad`. For a directional derivative, use
`torch.autograd.forward_ad.dual_level()` and pass dual tensors for desired
initial fields, multipliers or rates. This uses the coupled GFS tangent
operator. The reverse, tangent and recording must use the same built
window. Re-recording invalidates the previous graph. A native operation
without a required derivative rule or an unresolved pointer table stops
both the tangent and reverse paths by name. The exceptions are the
diagnostic-only operations excluded by the GFS derivative door.
For non-column recipes use the benchmark execution path. External AI
frames require the library path and do not enter the frozen benchmark.

On the existing callback interface, `model.run_window(engine, network,
window)` selects `v0`, `v0i`, `v0x` or `v1` using the training manifest or
`ml.autograd`. The whole-window `v0` holds network inputs fixed. Use
`v0x` or `v1` for state-dependent inputs with a pausing reverse.
`SpectralNudging(mesh, wavelength_m=..., timescale_s=...)` in
`woof.hex.torch_bridge.nudging` filters the discrepancy with the native
finite-volume Laplacian. `rates(state, target)` returns per-second rates.
Use unpadded cell fields on the complete mesh.

For example, the following relaxation uses an AI target on the same
regional grid after every nine model steps. The elapsed time here assumes
45 steps, exactly five full segments. Use the actual elapsed time if
the final segment is shorter.

```python
from woof.hex.torch_bridge.nudging import SpectralNudging

low = SpectralNudging(model.geometry.mesh, wavelength_m=120000., timescale_s=3600.)
target = model.map_frame(mapping, frame)
def relax(step, state):
    return model.layer.relax(state, target, low, 9*model.config.dt_seconds)

out = model(steps=45, segment_steps=9, update=relax)
```

The update filters differences in dry potential temperature, water vapour
mixing ratio and geographic winds. Choose a subset with
`fields=("theta", "wind")`. The wind increment changes edge momentum
and the terrain term of vertical momentum. Boundary cells, held edges,
land and dry mass stay fixed. The update can carry gradients to a target
that changes with the segment time.

### Train a network on the evolving regional columns

Build the regional model above first. This example trains through three
complete steps, including the path from an earlier update to the input
features of the next one. Supply station indices and temperatures in K.

```python
from woof.hex.torch_bridge.feedback import RegionalCorrection, new_network

network = new_network("ColumnNet", model.layer.nz).to(model.geometry.mesh.lat.device)
opt = torch.optim.AdamW(network.parameters(), lr=1.e-4)
correction = RegionalCorrection(model.layer, "init.nc", network, scale=0.5)
opt.zero_grad(set_to_none=True)
out = model(steps=3, segment_steps=1, offload=True, update=correction)
error = out.surface["t2m"][station_cells] - observed_kelvin
error.square().mean().backward()
opt.step()
```

Use either `ColumnNet` or `PhysConvNetV2` with the cold start's level count.
A custom module takes `(features, aux)` and returns rates of shape
`[cell,4,level]` for dry potential temperature, water vapour mixing ratio,
eastward wind and northward wind. Use K/s, kg/kg/s and m/s². The same
17 features and pressure mask as slot inference are evaluated in slabs
of 4096 columns. The final slab includes padding. Each column must be
independent of its neighbours in the batch. The update multiplies by the
scale and pressure mask, enforces the physical caps and applies one step
of rates. The default limits are 10 K, 5 g/kg and 15 m/s per day. Hidden
activations are recomputed during backward. `recompute=False` keeps them.

This is a split scheme. The regional solver advances first. The network
reads that state and clock and changes the endpoint seen by the next step.
The resident MPAS slot below reads the state at the *start* of the step
and adds the rates inside the physics coupling. The two integrations can
therefore give different answers. Keep `segment_steps=1` for this update.
For segmented runs `duration_steps` counts from the forecast start.

To run a validated stepwise recipe, pass a regional `HexConfig` to
`Hex.from_training` or `Hex.from_recipe`, then call `bind_regional`.
The model installs its own update and exposes the trainable network as
`model.correction`. The checkpoint, caps and scale travel with the
model. A changed network needs fresh provenance before saving a recipe.
A raw experiment like the one above carries no benchmark eligibility.

### Partitioned learned forecasts

For the MPAS suite with the resident tendency slot, set
`WOOF_HEX_LEARNED_CORRECTION` to a local PyTorch state dictionary
before calling `woof hex forecast`. Select `PhysConvNetV2` (default) or
`ColumnNet` with `GPUWM_HEX_LEARNED_CORRECTION_ARCH`. The scale is
`GPUWM_HEX_LEARNED_CORRECTION_SCALE` (default 1). The input checkpoint and
complete cold start must be readable on every host. Use the normal
[rank options](../manual/12-same-host-ranks.md). Each worker loads its own
network on its assigned device and gathers its owned cells. A final
short batch is padded so that a change of partition does not change the
convolution shape. The resident wind exchange follows the local correction.
To check coverage, set `WOOF_HEX_EXTERNAL_TENDENCY_RECEIPT` to an
absolute JSON Lines path and check that the
owned counts sum to the global cell count. This is an inference path.
The coupled GFS adjoint still runs on one device.

### Compare a physical forecast with radar

Use fixed, geolocated Doppler gates. Angles are degrees at each gate,
azimuth clockwise from true north and elevation above horizontal. The
caller supplies the beam geometry, heights in metres above sea level,
a quality mask and observations in m/s, positive away from the radar.

```python
from woof.hex.torch_bridge.radial import DopplerGates

gates = DopplerGates(model.geometry.mesh, lat, lon, height_m, azimuth, elevation)
physical = model.geometry.physical(out.prediction)
velocity = gates(physical)
radar_loss = gates.loss(velocity, observed_ms, nyquist=nyquist_ms, valid=quality)
radar_loss.backward()
```

The operator reconstructs the two horizontal wind components from edge
velocities. It interpolates those winds and layer-centred vertical velocity
in geometric height in each of the four nearest columns, excluding the
boundary zone and unsupported heights. Off-mesh gates return NaN and
are masked from the loss. Inspect `gates.support` to count valid geometry.
By default this is an air velocity. Pass `fall_speed` in m/s downward for
a supplied fall speed per gate. The loss uses squared error without
`nyquist`. With a Nyquist velocity N, it uses the mean of
`((2*N/pi)*sin(pi*error/(2*N)))**2`. This periodic loss accounts for
Doppler folding but cannot determine the absolute fold. It measures radial
velocity only. For gridded analysis data use `weather_step` and a loss
restricted to `mapping.support`, or give `forward` native labels.

### Cached batches

When a trajectory is already on disk, compute `column_features(init, grid)`
once per start and stack the features on the device. The normalization is
per case. With a loaded column checkpoint the following keeps the inputs
and both heads in the gradient graph.

```python
from woof.hex.torch_bridge.fast_columns import batched_rates

theta, qv = batched_rates(model.correction, features)
```

Features are float32 `[case, cell, 31]`. Each output has axes
`[case, 10, cell]`, with level zero nearest the ground. Units are K/s and
kg/kg/s. Use `chunk_cases` to limit temporary batch size. This is the
network alone. The caller chooses the trajectory, masks and objective.
A cached trajectory gradient does not include a new physics reverse.

After preparing the cache with the hillclimb tools, run a fixed-budget
trial and export its recipe and provenance together.

```python
from woof.hex.torch_bridge import HexForWeatherForecasting as Hex

trial = Hex.hillclimb_fast("cache", "trial", root="bench", minutes=5, seed=20261120)
learned = Hex.from_recipe("trial/recipe.json", root="bench")
learned.save_pretrained("candidate")
```

The cached trajectory score screens candidates. Use the development
benchmark to measure a fresh physics forecast. A trajectory manifest has
no live reverse form for `run_window`. Its weights can be used by
`bind_global`. Fixed rates are stored once and selected inside the native
step for the recipe's `ml.duration_steps`. The free function `run_global`
uses `rate_steps` for this setting. Zero means all steps.

For several independent proposals in one GPU admission, use the same
`hillclimb_fast` method with a list. The seed and five- or fifteen-minute
limit are shared. Only completed fits enter the ranking.

```python
from pathlib import Path
from woof.hex.torch_bridge import HexForWeatherForecasting as Hex

folder = Path("comparison")
report = Hex.hillclimb_fast("cache", folder, root="bench", minutes=5,
                            proposals=[{"lr": .001}, {"lr": .0005}])
if report["best"] is not None:
    model = Hex.from_training(folder / report["best"])
    model.save_pretrained("best-screened")
```

The ranking compares the fixed-trajectory metric. Check the exported
recipe with the full forecast scorer before drawing a conclusion about
weather skill.

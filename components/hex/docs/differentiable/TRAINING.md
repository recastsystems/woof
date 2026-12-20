# Training a correction through the native forecast (experimental)

Opt-in and experimental. Nothing on this page runs unless asked: an ordinary forecast, and every derivative command,
is unchanged when none of these options or modules is used. The modules are commands in the installed package:
`python -m woof.hex.torch_bridge.training.<module> --help`.

What it is: the gradient of a station loss (METAR 2 m temperature and dewpoint at the window end) with respect to the
weights of a small correction, taken through the native forecast's recorded trajectory by the window runner's reverse
(RUNNER.md), and used to train that correction. Two corrections exist:

- a surface-flux correction (two weights on a land mask and top-soil wetness, a Bowen-ratio adjustment of the
  sensible and latent heat fluxes), carried by the ordinary forecast's `WOOF_HEX_SURFACE_FLUX_TABLE` slot;
- a low-level column tendency (a 7,764-weight network giving potential-temperature and water-vapour tendencies in
  the lowest ten levels), carried by the `WOOF_HEX_EXTERNAL_TENDENCY` slot (section 5).

Scope of what was measured (20-22 Nov 2026; 30 km limited-area HRRR starts, hrrrv5 strict numerics, one
card): each one-hour segment replayed its plan word for word; on three days never used in training, 18 h forecasts
with the column network trained on two-hour night windows changed pooled station error from 1.674 to 1.655 K
(temperature) and 2.235 to 2.188 K (dewpoint), almost all of it on the snow night, with storms unchanged. That is a
small, one-signed gain on three days, not a verified forecast improvement.

The one-hour surface-flux window, from a recorded plan:

```sh
python -m woof.hex.torch_bridge.training.train_case \
    --plan PLAN --flux FLUX.npy --addresses ADDRESSES.json --history HISTORY.nc --init INIT.nc --obs OBS \
    --lib libhexad_phys.so --kernels KERNELS --bundle BUNDLE --manifest MANIFEST --out OUT --weights 0 0
```

It replays every boundary of the recording against the forecast before it reverses (the replay check) and writes
`OUT/result.json` with the loss, the gradient, the replay counts and the hashes of the images it ran.

## 1. Training kernel cache

The strict forward can build its MYNN and TEMPO training images before reserving a GPU. On a CPU machine with the same engine source, physics resources and CUDA NVRTC library as the forecast host, run the following with the target card architecture and the level count from the mesh.

```sh
CUDA_VISIBLE_DEVICES='' python -m woof.hex.torch_bridge.training.build_training_images \
    --arch sm_120 --levels 59 --tempo-math /path/to/mp-tempo-rrfs-maths.cuh --cache /path/to/kernel-cache
```

Copy the resulting cache into the forecast lane and set `WOOF_HEX_TRAINING_KERNEL_CACHE` to that directory. The files are indexed by source, architecture, compiler options and the SHA-256 of the loaded NVRTC library. The loader checks the cubin against its receipt. Build once per architecture, and once per distinct TEMPO level count or maths source. The demonstrated training route uses HRRRv5 strict numerics, pinned MYNN c6d08709 and TEMPO v3.0.3 on one GPU.

For forecasts using `--training-cloud-onset hold-radius`, add the same option to the prebuild command. The two TEMPO images can share the same cache.

## 2. Training with fixed cloud decisions

Use the single-rank HRRRv5 forecast and the strict TEMPO warp route. At each optimizer iterate record an ordinary forecast for the PyTorch slot, and run the same initial conditions, flux table and window with `--training-smooth capture --training-decisions DIR`. A separate capture directory belongs to each date and parameter vector. Compare the base forecast with capture and with zero-offset replay before using its gradient. The training forward retains the executed shortwave and longwave McICA occupancies, the MYNN condensation threshold and the first TEMPO ice-saturation vote used for microphysics entry on each substep. The condensate paths, radii, rates and tendencies still respond to the current state. The receipt in `training-smooth.json` gives the call counts and tape hash.

Compute the native gradient at that base with `python -m woof.hex.torch_bridge.training.train_case` and the matching F08-active library and manifest. At the base, the derivative of the selected branches is the derivative of the replay using its own decisions. For a signed perturbation or a line search, run the physical forecast with `--training-smooth replay --training-decisions DIR`. Ordinary forecasts omit both flags. For an eight-date update, `python -m woof.hex.torch_bridge.training.smooth_step propose` takes the daily full-loss gradients and their scored base captures via `--gradients` and `--captures`. Each physical line-search receipt must match the base capture hash. `python -m woof.hex.torch_bridge.training.smooth_step score` takes the physical line-search receipts and optionally the separate ordinary forecasts at the proposed weights. Recenter and record a new trajectory for the next gradient. A gradient taken off-center using an ordinary native trajectory need not differentiate an earlier tape.

The existing `python -m woof.hex.torch_bridge.training.check_direction --training-smooth` builds a zero-weight tape for one plan and evaluates the signed test against the same METAR temperature/dewpoint objective. Other physics switches and float32 rounding still act inside this forecast. An independent nonlinear direction test measures the resulting agreement.

The separate `--training-cloud-onset hold-radius` experiment keeps liquid optical radius fixed only at locations where the last radiative microphysics substep starts without grid liquid and ends with grid liquid. It keeps the water path live. Use this option on both the capture and replay forecasts. On the native station reverse, add `python -m woof.hex.torch_bridge.training.train_case --training-cloud-onset-tape DIR` at the same base weights. This applies the matching zero/one projection before the TEMPO reverse and after the TEMPO tangent. The native operator manifest pins the physics tape; mask shape, step and bytes are checked before use.

## 3. Training against ordinary station forecasts

Use `python -m woof.hex.torch_bridge.training.ordinary_step propose` with the daily native `--gradients`, the last accepted `--center-ordinary` scores, the training `--split`, and a trust radius. It averages the daily gradients and scales the largest absolute weight change to that radius. `--halvings 1`, `2`, or `3` halve the step successively. Evaluate each proposed weight pair on every training date with sampling and physics switches live. Give the resulting daily scores to `python -m woof.hex.torch_bridge.training.ordinary_step judge --proposal PROPOSAL --ordinary SCORES --out DECISION`. An update is accepted when the equally weighted mean daily joint temperature and dewpoint loss falls. Start the next native recording at the accepted weights. A failed third halving ends the search.

The physical forecast consumes the ordinary `WOOF_HEX_SURFACE_FLUX_TABLE` slot. Generate its three flux fields for each initial condition using `python -m woof.hex.torch_bridge.training.bowen INIT.nc TABLE.npy --checkpoint WEIGHTS.json --device cuda`. The checkpoint schema is `surface-bowen-weights/v1`.

## 4. Native reverse on a 16 GiB Linux GPU

The 30 km single-rank station reverse can use full, uncompressed disk checkpoints and a bounded fallback for the large reverse workspace. Set `boundary_ram_gib=0` and `device_anchors=false` in the native library options. `HEXAD_LOW_HOST_BOUNDARIES=1` limits the read cache to two checkpoints. `HEXAD_MAP_REVERSE_WORKSPACE=1` makes those checkpoints read-only file mappings and permits eligible workspace allocations from 2 GiB to under 4 GiB to use managed memory after a device allocation fails. The total live managed allocation is capped at 4 GiB. `AD_P7_LW_BLOCKS` caps the radiation kernel's launch grid for its existing grid-stride loop.

The tested profile also uses the reduced TEMPO, MYNN, scratch and tape budgets recorded in the April 2024 calibration. Reserve the entire GPU for the reverse. Check disk space for every boundary plus the working reserve using the case's allocation catalog, and monitor actual host memory throughout the run. On the April case this profile produced all 200,520 reference flux cotangent words exactly.

## 5. Bounded low-level theta and water-vapour tendencies

This optional correction reads the initial atmospheric column, terrain and skin temperature. Its two heads predict potential-temperature and water-vapor mixing-ratio tendencies in the lowest ten model levels. The absolute limits are 0.003 K/s and 0.000002 kg/kg/s. The forecast applies the same rates at each dynamics step.

### Apply a checkpoint

Encode the weights separately for each initialization and grid. Pass the table to the ordinary forecast process.

```sh
python -m woof.hex.torch_bridge.column_tendency encode \
  --weights column-tendency.npz --grid GRID.nc --init INIT.nc --out rates.npz
WOOF_HEX_EXTERNAL_TENDENCY="$PWD/rates.npz" python -m hexcore forecast "$@"
```

### Fit the weights

After an ordinary forecast, write its terminal station loss and derivatives on the CPU.

```sh
python -m woof.hex.torch_bridge.training.station_seed \
  --init INIT.nc --history HISTORY.nc --obs stations.json \
  --weights initial.npz --out station-seed.npz
```

Use the column weights that produced the forecast and the same cold start.
HISTORY.nc is a single time with native t2m, q2 and surface_pressure.
The command reads the verification lead from the two files' xtime values.
The station JSON uses the same stations and by_lead entries as train_case.
The optional unit key is hours (default), minutes or seconds. An optional
`--station-mask` is a boolean NPY vector in native cell order. The file
contains the original FP32 values, three FP64 gradients, the matched counts
and hashes of the inputs and matched rows. This is an experiment input.
Membership in a benchmark training set needs separate provenance checks.

Pass `--seed station-seed.npz` to native_column_gradient. That reader uses the
complete one-hour, 20-step, 30 km training window and compares the initial
hash, start time and replayed terminal fields. A seed from another lead can
be inspected independently. It cannot be used to reverse this window.

Start with `python -m woof.hex.torch_bridge.column_tendency init --out initial.npz` to reproduce the seeded near-zero heads. For a recorded training window, give the encoder `--steps` with enough slices for the recording, and set `WOOF_HEX_EXTERNAL_TENDENCY_RECEIPT` for the native address receipt and `WOOF_HEX_EXTERNAL_STATION_BINDING=1`, which adds the addresses of the station diagnostics (2 m temperature, 2 m humidity, surface pressure) to it. Run `python -m woof.hex.torch_bridge.training.native_column_gradient --help` for the plan, address, terminal station seed, kernel and manifest arguments. Its output includes the theta and water-vapor rate gradients summed over the window. The verifier checks each replay boundary and the station endpoint before extracting these gradients.

Give the dated rate-gradient files and their initial column features to `python -m woof.hex.torch_bridge.column_optimizer`. Supply the last accepted checkpoint and, after the first step, its accepted optimizer moments. This computes the equal-day PyTorch gradient and writes the full AdamW proposal and three half-sized alternatives. Score each proposal in order on all training dates with fresh ordinary forecasts. Keep the first lower mean daily station loss and its moments. Stop the search when the third halving also fails. The next gradient uses newly recorded trajectories at the accepted weights.

# WOOF Earth-2 quickstart

The example scripts use `woof earth2`; set `WOOF_BIN=woof` for the engine spelling.

These runs used Earth2Studio 0.19.0. For a separate environment, set
`WOOF_EARTH2_PYTHON` to that environment's Python executable.

FCN3 inference needs 17 GiB of free GPU memory, a 24 GB card or larger (measured peak 16,552 MiB; smaller cards refuse before any download).

Wind Gust AFNO is refused because its published weights use the NVIDIA Community Model License.

Run a short AI-driven WOOF-ArWen regional forecast on a 16 GB card:

```sh
woof earth2 --model ucast --cycle 2024-09-24T12 --hours 12 \
  --area 24,-90,30,-84 --out earth2-forecast
```

The runnable version is `examples/earth2/forecast.sh --short --out earth2-forecast`.
This short version uses UCast's 12 hour cadence. UCast inference peaked at
4.746 GiB of allocated GPU memory; the regional run with receipt-checked forcing
reuse completed in 146.3 seconds at 4,467 MiB peak device memory above baseline.
SFNO failed on the 16 GB card: its process used 14.1 GiB and its next
1.49 GiB allocation had only 1.36 GiB free.

Run a short storm nest on a 16 GB card using a completed FCN3 fetch:

```sh
woof earth2 --model fcn3 --storm auto --nest 2.5km --card 16gb \
  --cycle 2024-09-24T12 --hours 6 --earth2-input /path/to/completed-fetch --out earth2-storm
```

Fresh FCN3 inference requires the larger card described above. This six hour
short version reuses a completed larger-card fetch and runs tracking,
preparation and the 2.5 km nest on the 16 GB card. Keep the original receipt,
request and named forecast/analysis files together; reuse checks their receipt.
The input must match the model and cycle, contain every requested lead, and
cover the authored domain and moving corridor. A bounded explicit input defines
the area available to automatic storm search. An incompatible input refuses
before inference; omitting it keeps the normal model acquisition path.
The runnable version is
`examples/earth2/storm_nest.sh --short --fetch-receipt /path/to/earth2-run.json --out earth2-storm`.
It completed in 297.7 seconds at 3,218 MiB peak device
memory above baseline. The measured automatic center was 16.396 N, 99.821 W.

Run a short mixed ensemble on the same card:

```sh
woof earth2 --model ucast --mix ucast:1,gefs:1 \
  --cycle 2024-09-24T12 --hours 12 --area 24,-90,30,-84 --out earth2-mix
```

This small-N, 12 hour version uses one UCast member and one GEFS control.
The runnable version is `examples/earth2/mixed_ensemble.sh --short --out earth2-mix`.
It completed with receipt-checked acquisition reuse in 284.2 seconds at
6,633 MiB peak device memory above baseline. These two members demonstrate
the mixed-source workflow; they do not establish ensemble calibration.

Start 3 km WOOF-ArWen runs from a WeatherNext 2 global ensemble, one member to one member:

```sh
woof fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 30 \
  --member 0,1 --out wn2-fetch
woof earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 24 \
  --area 28,-100,38,-82 --earth2-input wn2-fetch --out wn2-arwen
woof earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 2 --ensemble 2 \
  --area 28,-100,38,-82 --earth2-input wn2-fetch --out wn2-arwen-ens
```

`--earth2-input` reads the completed fetch in place and runs no model. A single
run takes member 0 of a multi-member fetch. With `--ensemble N`, WOOF-ArWen member k
is started and bounded by member k of the fetch (noise members `n0333`,
`n0334`, ... from the row's first seed); each member's lineage records its
source member and generation seed, and the members get no physics or surface
draws of their own. The fetch must hold every requested member, the cycle, the
start source and the leads, or the job refuses before it runs. Without
`--earth2-input`, `--ensemble N` makes its own members on the card.
The WeatherNext 2 rows start from the IFS analysis and take land, soil, snow
and sea-surface fields from the same-cycle ECMWF open-data analysis (skin
temperature over water as the SST), with sea ice from the same-cycle GFS
analysis.

On one RTX PRO 6000 (96 GB) the fetch of two members to 30 hours took 101 s at
15,546 MiB peak card memory. The 24 hour single run (584 x 390 x 49 at 3 km,
default physics) completed in 1,088 s: preparation 150.5 s, simulation 904.0 s
at 17,882 MiB peak card memory, while another job shared the machine's eight
CPU cores. The two-member, two hour ensemble on the same grid completed in
227 s at 29,718 MiB peak.

Fetch the public FCN3 weights with the example below. It reads the model's
repository from the model authority and passes `token=False` to Hugging Face.

```sh
python3 examples/earth2/hf_fetch.py --model fcn3 --out earth2-weights
```

Use a Python environment with `huggingface_hub` installed and a new output
directory. The example writes `hf-fetch-receipt.json`, including the resolved
repository revision, file sizes and elapsed download time. It creates no account.


Export the regional forecast for Earth2Studio and calculate weights-free
10 m wind speed with its DerivedWS diagnostic:

```sh
woof earth2 --model ucast --export earth2 --diagnose derived-ws10m \
  --cycle 2024-09-24T12 --hours 12 --area 24,-90,30,-84 --out earth2-export
woof render --cf earth2-export/diagnostics/derived-ws10m/diagnostic.nc \
  --variable ws10m --bounds=-90,-84,24,30 --out earth2-export/diagnostic-maps \
  --receipt earth2-export/diagnostic-map-receipt.json
```

The runnable version is `examples/earth2/export_diagnostic.sh --short --out earth2-export`.
This 12 hour short version completed, including its native diagnostic map,
with receipt-checked forcing reuse in 151.2 seconds at
2,926 MiB peak device memory above baseline. DerivedWS needs no weights;
the map displays wind speed in knots.

## WeatherNext 2 (experimental)

WeatherNext 2 is Google DeepMind's global medium-range model, run here from its Hugging Face checkpoints
(`weathernext-community/weathernext2`, CC BY 4.0) with transformers 5.27.1 (Apache-2.0). It is a research model per
Google DeepMind's own model card, not an official warning system; its rows are experimental and never a default.
Initial conditions are the ECMWF IFS 0.25 degree analysis from ECMWF open data (CC BY 4.0, Google Cloud mirror), two
frames six hours apart, read anonymously with no account or token. Open data has no sea surface temperature, so the
row derives it from skin temperature over water, floored at 271.46 K, 271.46 K under sea ice, missing over land
(0.26 K mean absolute difference from ERA5's SST on a December test day).

Run a 10-day, 8-member global ensemble at 0.25 degree:

```sh
woof fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 240 \
  --member 0,1,2,3,4,5,6,7 --out wn2-ensemble
```

Each member and 6-hour lead is one NetCDF file (`earth2-weathernext2-<cycle>-m<member>-f<lead>.nc`) in the vocabulary
every Earth-2 row writes, carrying `earth2_member` and `earth2_generation_seed`. Member k uses seed 333 + k and the
row runs torch's deterministic algorithms, so a member run alone repeats bitwise. Measured on one RTX PRO 6000 (96 GB)
in the row's float32 with the Hub kernels: 1.7 to 2.3 minutes of inference per member for its 40 steps and a card peak
of 15,666 MiB; the command above took 23 minutes there end to end and wrote 110 GB. The row refuses a card with less
than 16 GiB free before any download, so the 0.25 degree rows need a 24 GB card or larger.

`weathernext2-model2`, `-model3` and `-model4` are the other three published training runs at the same size;
`weathernext2-mini` is the 1 degree model and needs 4 GiB.

<!-- earth2-models:begin -->
Generated from `woof/authorities/earth2-models.v1.json`.
Authority SHA-256: `2addefa139763e53b21132c7504e4526294b2b04a70f3de84e2da51af71834ed`.

These are authority declarations, not a list of measured forecasts.
Gated rows declared here: none.
Account-required rows declared here: none.

| ID | Model | Step (h) | Licence declared for weights | Use | Weight access declared | Profile | Inference memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ace2 | ACE2ERA5 | 6 | Apache-2.0 | See declared licence | No account declared | Not declared | Capacity floor not declared |
| aifs | AIFS | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aifs-ens | AIFSENS | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aifs2 | AIFS2 | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aifs2-ens | AIFS2ENS | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| atlas | Atlas CRPS, selected member | 6 | NVIDIA Open Model License | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| atlas-crps | Atlas CRPS | 6 | NVIDIA Open Model License | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| atlas-si | Atlas stochastic interpolant | 6 | NVIDIA Open Model License | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aurora | Aurora | 6 | MIT | Refused by runtime | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aurora15 | Aurora1p5 | 1 | MIT | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aurora15-6h | Aurora1p5_6h | 6 | MIT | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aurora15-ensemble | Aurora1p5Ensemble | 1 | MIT | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| aurora15-ensemble-6h | Aurora1p5Ensemble_6h | 6 | MIT | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| corrdiff | CorrDiff (km-scale diffusion downscaling) | Not declared | Not declared | See declared licence | Not declared | Not declared | Capacity floor not declared |
| derived-ws10m | Derived 10 m wind speed | Not declared | Apache-2.0 (Earth2Studio code; no weights) | See declared licence | No account declared | Not declared | Capacity floor not declared |
| dlesym | DLESyMLatLon | 6 | Apache-2.0 | See declared licence | No account declared | Not declared | Capacity floor not declared |
| dlwp | DLWP | 6 | unresolved: NGC checkpoint terms | See declared licence | No account declared | Not declared | Capacity floor not declared |
| fcn | FCN | 6 | unresolved: checkpoint has no explicit weight licence | See declared licence | No account declared | Not declared | Capacity floor not declared |
| fcn3 | FCN3 | 6 | Apache-2.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 17.0 GiB free; FCN3 inference needs 17 GiB of free GPU memory (a 24 GB card or larger) on the pinned stack (earth2studio 0.19.0, torch-harmonics 0.8.1 a632ca7, torch 2.14.1 cu13). Measured on an RTX PRO 6000 96 GB, 2026-10-21, woof fetch --source earth2-fcn3 --cycle 2024-10-08T00 --hours 24, one member, batch_size 1, under a 30,000 MiB card lease: card memory peak 16,552 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 13.969 GiB, max_memory_reserved 15.512 GiB (earth2-run.json). 17 GiB is that measured peak rounded up. The earlier 59 GiB floor (60,212 MiB card peak, 49.3 GiB allocated) measured the runner's DISCO band patch not applying to torch-harmonics 0.8.1, so its whole expanded convolution input and the einsum's permuted copy were resident at once; woof/earth2_runner.py now contracts that layout one channel slice and latitude band at a time. |
| fengwu | FengWu | 6 | unresolved: FengWu weight terms | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| fuxi | FuXi | 6 | unresolved: FuXi weight terms | See declared licence | No account declared | earth2-pl13-rh-netcdf-v1 | Capacity floor not declared |
| fuxi-s2s | FuXiS2S | 24 | CC BY-NC-ND 4.0 | Research-only | No account declared | Not declared | Capacity floor not declared |
| gencast-mini | GenCastMini | 12 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| graphcast-operational | GraphCastOperational | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| graphcast-small | GraphCastSmall | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| interpmodafno | InterpModAFNO | 1 | NVIDIA Community Model License | See declared licence | No account declared | Not declared | Capacity floor not declared |
| pangu | Pangu6 | 6 | CC BY-NC-SA 4.0 | Research-only | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| sfno | SFNO | 6 | Apache-2.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| stormcast | StormCast | 1 | Apache-2.0 | See declared licence | No account declared | earth2-stormcast-hrrr-netcdf-v1 | Capacity floor not declared |
| stormcast-conus | StormCastCONUS | 1 | OpenMDW-1.1 | See declared licence | No account declared | earth2-stormcast-conus-hrrr-netcdf-v1 | Capacity floor not declared |
| ucast | UCast | 12 | Apache-2.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| weathernext-cyclones | WeatherNext2Cyclones | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| weathernext-cyclones-mini | WeatherNext2CyclonesMini | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | Capacity floor not declared |
| weathernext2 | WeatherNext 2 | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 16.0 GiB free; WeatherNext 2 at 0.25 degree needs 16 GiB of free GPU memory (a 24 GB card or larger; a 16 GB card has less than 16 GiB free) in the row's float32 with the Hub kernels and deterministic algorithms, on the pinned stack (transformers 5.27.1, torch 2.14.1 cu13, Hub kernels activation 6064191d and weathernext2-banded-attention 5fb41c8e). Measured on an RTX PRO 6000 96 GB, 2026-12-18, woof fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 240 --member 0,1,2,3,4,5,6,7 (batch 1 per member): card memory peak 15,666 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 13.795 GiB, max_memory_reserved 14.605 GiB (earth2-run.json); 16 GiB is that peak rounded up. Deterministic algorithms leave the peak unchanged (15,568 against 15,566 MiB for one synthetic state). Without the Hub kernels one step peaks at 83,764 MiB (44.8 GiB allocated); in bfloat16 with them at 11,760 MiB (not the row's dtype). |
| weathernext2-mini | WeatherNext 2 Mini | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 4.0 GiB free; WeatherNext 2 Mini (1 degree) needs 4 GiB of free GPU memory in float32 with the Hub kernels, on the pinned stack (transformers 5.27.1, torch 2.14.1 cu13, Hub kernels activation 6064191d and weathernext2-banded-attention 5fb41c8e). Measured on an RTX PRO 6000 96 GB, 2026-12-18, woof fetch --source earth2 --model weathernext2-mini --cycle 2026-12-08T00 --hours 6 --member 0 through the managed Earth-2 environment: card memory peak 3,370 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 2.385 GiB, max_memory_reserved 2.598 GiB (earth2-run.json); 4 GiB is that peak rounded up. On an RTX 5070 Ti 16 GB, 2 members to 24 h, torch peaked at 2.425 GiB allocated. |
| weathernext2-model2 | WeatherNext 2 (training run 2) | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 16.0 GiB free; WeatherNext 2 at 0.25 degree needs 16 GiB of free GPU memory (a 24 GB card or larger; a 16 GB card has less than 16 GiB free) in the row's float32 with the Hub kernels and deterministic algorithms, on the pinned stack (transformers 5.27.1, torch 2.14.1 cu13, Hub kernels activation 6064191d and weathernext2-banded-attention 5fb41c8e). Measured on an RTX PRO 6000 96 GB, 2026-12-18, woof fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 240 --member 0,1,2,3,4,5,6,7 (batch 1 per member): card memory peak 15,666 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 13.795 GiB, max_memory_reserved 14.605 GiB (earth2-run.json); 16 GiB is that peak rounded up. Deterministic algorithms leave the peak unchanged (15,568 against 15,566 MiB for one synthetic state). Without the Hub kernels one step peaks at 83,764 MiB (44.8 GiB allocated); in bfloat16 with them at 11,760 MiB (not the row's dtype). This checkpoint has the weathernext2 architecture and file sizes; the floor was measured on weathernext2. |
| weathernext2-model3 | WeatherNext 2 (training run 3) | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 16.0 GiB free; WeatherNext 2 at 0.25 degree needs 16 GiB of free GPU memory (a 24 GB card or larger; a 16 GB card has less than 16 GiB free) in the row's float32 with the Hub kernels and deterministic algorithms, on the pinned stack (transformers 5.27.1, torch 2.14.1 cu13, Hub kernels activation 6064191d and weathernext2-banded-attention 5fb41c8e). Measured on an RTX PRO 6000 96 GB, 2026-12-18, woof fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 240 --member 0,1,2,3,4,5,6,7 (batch 1 per member): card memory peak 15,666 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 13.795 GiB, max_memory_reserved 14.605 GiB (earth2-run.json); 16 GiB is that peak rounded up. Deterministic algorithms leave the peak unchanged (15,568 against 15,566 MiB for one synthetic state). Without the Hub kernels one step peaks at 83,764 MiB (44.8 GiB allocated); in bfloat16 with them at 11,760 MiB (not the row's dtype). This checkpoint has the weathernext2 architecture and file sizes; the floor was measured on weathernext2. |
| weathernext2-model4 | WeatherNext 2 (training run 4) | 6 | CC BY 4.0 | See declared licence | No account declared | earth2-pl13-q-netcdf-v1 | 16.0 GiB free; WeatherNext 2 at 0.25 degree needs 16 GiB of free GPU memory (a 24 GB card or larger; a 16 GB card has less than 16 GiB free) in the row's float32 with the Hub kernels and deterministic algorithms, on the pinned stack (transformers 5.27.1, torch 2.14.1 cu13, Hub kernels activation 6064191d and weathernext2-banded-attention 5fb41c8e). Measured on an RTX PRO 6000 96 GB, 2026-12-18, woof fetch --source earth2 --model weathernext2 --cycle 2026-12-08T00 --hours 240 --member 0,1,2,3,4,5,6,7 (batch 1 per member): card memory peak 15,666 MiB (process-tree nvidia-smi sampler), torch max_memory_allocated 13.795 GiB, max_memory_reserved 14.605 GiB (earth2-run.json); 16 GiB is that peak rounded up. Deterministic algorithms leave the peak unchanged (15,568 against 15,566 MiB for one synthetic state). Without the Hub kernels one step peaks at 83,764 MiB (44.8 GiB allocated); in bfloat16 with them at 11,760 MiB (not the row's dtype). This checkpoint has the weathernext2 architecture and file sizes; the floor was measured on weathernext2. |
| windgust | Wind Gust AFNO | 1 | NVIDIA Community Model License | Explicit --accept-licence required | Not declared | Not declared | Capacity floor not declared |
<!-- earth2-models:end -->

Regenerate and check this table from the repository root:

```sh
python3 tools/earth2_models_doc.py
python3 tools/earth2_models_doc.py --check
```

Restricted diagnostic weights remain off by default. The existing spelling
`--accept-licence "NVIDIA Community Model License"` enables the licence gate
for `earth2 --diagnose windgust` and both `earth2-diagnose` forms. Acceptance
does not waive upstream production restrictions or bypass missing channels,
account requirements or other runtime refusals. The default export recipe uses
`--diagnose derived-ws10m`, which needs Apache-2.0 code and no weights.

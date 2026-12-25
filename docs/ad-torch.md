# The PyTorch front for the adjoints (woof.ad.torch)

**Experimental, opt-in.** `woof.ad.torch` lets `torch.autograd` treat a window of engine steps as one
differentiable function: its forward is the engine's own steps, its backward is the engine's native adjoint,
and tensors cross between PyTorch and the engine through DLPack on the card, with no copy to the host. It is
for training a learned term or a parameter through the engine, or for putting the engine inside a larger
PyTorch model.

Nothing changes for anyone who does not ask for it. PyTorch is not a dependency of woof; no forecast door
imports this package; importing `woof.ad.torch` itself imports neither PyTorch nor the engine until a name
that needs them is used.

## Install

```
pip install "recast-woof[gpu-cu13,regional-torch]"          # CUDA 13 (Linux)
pip install "recast-woof[gpu-cu12,regional-torch-cu12]"     # CUDA 12 (Linux)
```

PyTorch must be a build for the same CUDA major as CuPy. Once PyTorch is imported, CuPy compiles woof's
kernels with the NVRTC PyTorch brought, and an NVRTC of the other major cannot build them. The two extras
pair them:

- `[regional-torch]` is `recast-woof[gpu-cu13]` with `torch>=2.11`: PyPI's Linux builds of PyTorch from 2.11 on are CUDA 13
  builds. (Its first floor, `torch>=2.4`, let pip and uv choose torch 2.10.0, a CUDA 12.8 build, beside
  cupy-cuda13x, and no kernel compiled.) It also holds nvJitLink below 13.3, to the minor of the NVRTC torch 2.15.0
  pins (13.2.86); gpu-cu13 alone would take nvJitLink 13.4.92 beside it, which the ensemble's batched mixing refuses.
  It holds PyTorch below 2.16: torch 2.16.0 pins a cuBLAS (13.4.3.11) other than the one of the CUDA toolkit it
  pins (13.4.1.3 in cuda-toolkit 13.2.2), and `pip install "recast-woof[torch]"` stopped without installing.
- `[regional-torch-cu12]` is `recast-woof[gpu-cu12]` with `torch>=2.4`: beside cupy-cuda12x's CUDA 12 toolkit the resolver
  keeps a CUDA 12 build (2.10.0 from PyPI, or a CUDA 12 build from pytorch.org already installed).
- `recast-woof[gpu-cu12,regional-torch]` does not resolve (the two CUDA toolkits conflict), and pip says so at install time.
- Windows: PyPI's PyTorch for Windows is a CPU-only build. Install PyTorch from pytorch.org first, then woof:
  `pip install torch --index-url https://download.pytorch.org/whl/cu130` (`whl/cu128` for CUDA 12), then
  `pip install "recast-woof[gpu-cu13,regional-torch]"` (`recast-woof[gpu-cu12,regional-torch-cu12]`). The Windows lines were resolved, not
  run on a Windows card.

A mismatched pair is refused by name, never as a compile error from inside a CUDA header:

- `import woof.ad.torch` reads PyTorch's and CuPy's CUDA builds from the installed files (it loads neither)
  and stops with the versions found and the install line that fixes them;
- in any process with PyTorch loaded, woof's compile hook checks the NVRTC CuPy has bound before the first
  kernel it compiles (CuPy's own included) and stops the same way, so a plain `woof run` in such a process
  says why;
- `EngineModel` refuses a CPU-only PyTorch, with the line that installs a CUDA build.

**Importing PyTorch into a forecast process can change which compiler builds woof's kernels, and therefore
the forecast's bytes.** PyTorch's CUDA 13 builds pin their own NVRTC through `cuda-toolkit` (torch 2.15.0:
13.2.86; 2.14.1: 13.0.88), and pip keeps one NVRTC per environment, so an environment with the `[regional-torch]`
extra builds every kernel with PyTorch's NVRTC, whether PyTorch is imported or not. The released wheel on its
own installs NVRTC 13.4.92. On a real 3 km case (151 x 151 x 50, Thompson, YSU, RRTMG, Noah, 1 h, both history
files, 435 variables), on a 96 GB card of compute capability 12.0, the released wheel 3.0.6 with torch 2.15.0's NVRTC
13.2.86 against itself with 13.4.92 differed by 21,119,187 bytes in 83 variables (with 13.0.88: 21,117,906
bytes in 83). On a 24 GB card of compute capability 8.9, 13.2.86 and 13.4.92 gave the same bytes. So **0 bytes against the released
wheel holds only with the matching compiler.** With the front loaded, the forecast is the released wheel's to
the byte at the same NVRTC: on that case, on both cards, `woof run` in one process with PyTorch,
`woof.ad.torch` and the engine adapter loaded, from `pip install "recast-woof[gpu-cu13,regional-torch]"`, against the released
3.0.6 at the same NVRTC: 0 bytes; the same install with PyTorch never imported: 0 bytes.

To keep the released wheel's own NVRTC beside PyTorch, put it back over PyTorch's pin, in a fresh environment:

```
echo "nvidia-cuda-nvrtc==13.4.92" > nvrtc.txt
uv pip install --override nvrtc.txt "recast-woof[gpu-cu13,regional-torch]"
```

(pip has no override: `pip install "recast-woof[gpu-cu13,regional-torch]"`, then `pip install --no-deps nvidia-cuda-nvrtc==13.4.92`;
`pip check` then reports torch's `cuda-toolkit` pin as broken.) NVRTC 13.4 is the same library major as
PyTorch's 13.2. Measured on the same case, on the 96 GB card of compute capability 12.0 and on the 24 GB card of compute capability 8.9: `woof run`
with PyTorch, `woof.ad.torch` and the adapter loaded against the released 3.0.6 as `pip install
"recast-woof[gpu-cu13]"` installs it: 0 bytes in 435 variables on both. The front's check passes there too
(`python -m woof.ad.torch.check --steps 1` against the released wheel as installed, sm_120: G1 0 bytes, parity
0 bytes). This is an option for those who need the released bytes; the documented line does not do it.

The front records which NVRTC built the kernels: `EngineModel.compiler`, `compiler` in the check's receipt
and in the example's `--json`, and the first line both print.

woof's prebuilt kernel pack was made with NVRTC 13.2.51, so with another NVRTC the kernels compile on first
use (woof says so in one line), and the adjoint's float64 kernels compile at the first backward pass: about 5
to 6 minutes on the first call in a fresh environment, then from CuPy's disk cache.

## Try it

```
python -m woof.ad.torch.example                      # a learned term trained through the engine
python -m woof.ad.torch.check --steps 1,6 --json r.json --reference-python PY
```

`PY` is the interpreter of an environment holding the released woof wheel with the same NVRTC as this one
(the reference for the forward and for finite differences); without it this installation run in a separate process, with nothing of the
adjoint or of PyTorch imported, is the reference. Use a wheel of the same version: one before 3.0.16 runs WRF's Thompson
limiter, so its forward differs on every Thompson case.

**Which forecast the front runs.** On `arwen-regional`, the physics a plain `woof run` runs in fast numerics, its
defect fixes included (Thompson's closed limiter among them); no variable has to be set. The five fast parts of
docs/regional-fast.md run their ordinary kernels, the ones the adjoint has derivatives for, so the forward is byte for
byte the forecast of `WOOF_FAST_DEFAULTS=0 woof run` and differs from the default one by those parts' rounding. The
check's reference process runs with that setting. `WOOF_THOMPSON_CLOSED=0` gives WRF's limiter in both.

In Python:

```python
import torch
from woof.ad.torch import EngineModel

model = EngineModel.from_case("arwen-regional", "storm32-radstep", inputs=("thp",), outputs=("thp",), steps=3)
x = model.initial(requires_grad=True)             # {"thp": tensor on the card, float64}
y = model(x)                                      # the engine's 3 steps
loss = ((y["thp"] - target) ** 2).mean()
loss.backward()                                   # the native adjoint: x["thp"].grad
```

- `EngineModel(engine, state, cfg, inputs=..., outputs=..., steps=N, slots=S)` takes any state and
  configuration the engine's adjoint accepts; `from_case` builds one of its built-in cases. The module keeps
  its own copy of the base state: the fields not given as inputs, and every array that is not a prognostic
  field (soil, boundaries, clock), come from that copy at every call.
- `slots=S` runs the backward pass through the checkpoint schedule with S stored states (less memory, more
  forward steps); the gradient bytes are the same as recording the whole window.
- Tensors are all `float32` or all `float64`. The regional engine runs in `float32`: a `float64` input is
  rounded to it, and its gradient is the adjoint's `float64` gradient at the rounded start. A `float32` input
  gets that gradient rounded to `float32` on the card; the cast flushes float32 subnormals (below about
  1.2e-38) to zero, as CuPy's own cast does. Returned tensors are copies made on the card, in the inputs' type.
- `model.last` holds the time of the last forward and backward pass.

## The worked example

`python -m woof.ad.torch.example` learns a vertical profile of potential-temperature offsets (one number per
model level, added to the whole domain at the start of the window) with `torch.optim.LBFGS` (`--optimizer
adam` for Adam). A hidden profile makes the target: the engine's state after 1 step (`--steps N` for more)
from the base state plus that profile. The loss is
the mean square difference of the end potential temperature, back-propagated through the engine. On the
built-in `storm32` case it shows the mechanics: the loss falls and the learned profile approaches the hidden
one. It is an idealised case with no observed data, and the example is not a forecast-skill result. The same
profile put on the start 20 engine steps later, which the training never saw, cuts the loss there from 3.24e-2 to
2.7e-10 K² (32 GB card of compute capability 12.0, defaults).

Measured on a 96 GB card of compute capability 12.0 (one card, shared with other jobs), woof built from this branch,
PyTorch 2.14.1+cu130, CuPy 14.2.0, defaults (1 step, L-BFGS, at most 20 evaluations): the loss fell from
3.23e-2 to 1.84e-12 K² and the profile error (relative, 2-norm) from 1 to 6.1e-5 in 15 evaluations (largest
level error 2.5e-5 K against a 0.497 K bump). With Adam at a fixed step of 0.05 (`--optimizer adam`) the
profile error fell to 0.20 by the 11th evaluation and wandered between 0.20 and 0.27 after it: a fixed Adam
step does not settle on this problem; the gradient is the same.

## The worked examples, engine by engine

Each (hex excepted, below) is a small parameter learned through the model by back-propagation, with the loss
reported on a start the training never saw. Each target is made by the engine itself (a planted value), so each shows that the
gradient trains a parameter through the real model and that it carries to another start; none is a
forecast-skill result.

| Engine | Command | Case | What it shows |
|---|---|---|---|
| WOOF-NAM | `python -m namgpu.ad.torch_example` | the 48 x 48 x 60 test state (the adjoint's YSU column stops with an illegal address on a real 87 x 101 x 60 nest, so no real-case gradient yet) | A planted 0.5 K low-level warm offset is learned in 13 L-BFGS evaluations: loss 3.04e-2 to 1.03e-8 K²; on the start 3 steps later, not trained on, 3.04e-2 to 6.5e-9 K². |
| WOOF-ArWen regional | `python -m woof.ad.torch.example` | `storm32` (idealised 3 km box; the regional adjoint has no real-data case yet) | A planted 0.5 K potential-temperature profile is learned in 18 L-BFGS evaluations: loss 3.23e-2 to 2.8e-10 K²; on the start 20 steps later, not trained on, 3.24e-2 to 2.7e-10 K² (32 GB card of compute capability 12.0). |
| ArWen Global | `python -m arwen_global.ad.torch_example` | the shipped analytic planet at T42 and T127 L40 | A planted +0.5 K soil-temperature offset is learned in 5 L-BFGS evaluations (+0.49993 K at T42, +0.49996 K at T127); on a start 3 steps later the loss falls from 4.2e-3 to 5.1e-10 K² (T42) and 4.3e-3 to 2.5e-9 K² (T127). |
| hex | none through the front | | hex's gradient is of a recorded window from its recorded start, so nothing upstream of the start can be trained through the front. A correction trained through the model is `woof.hex.torch_bridge`'s (its external-tendency slot and trainer, hex's README 11.7), which stays as it is. |

## The four engines

One front, one entry point: `EngineModel(engine, ...)` for every engine; each engine joins the table from its own
package, through one adapter file that calls that package's released adjoint. Install the engine's package
beside `recast-woof[gpu-cu13,regional-torch]` (CUDA 13) or `recast-woof[gpu-cu12,regional-torch-cu12]` (CUDA 12).

| Engine | Name | Install (CUDA 13) | Adjoint it calls | Refused by name |
|---|---|---|---|---|
| WOOF-ArWen regional | `arwen-regional` | `pip install "recast-woof[gpu-cu13,regional-torch]"` | `woof.ad.regional.Adjoint` | options outside its one suite, sea ice, `GPUWM_WRF_EXACT=1` |
| WOOF-NAM | `woof-nam` | `pip install "recast-woof[gpu-cu13,regional-torch]" recast-woof-nam` | `namgpu.ad.Adjoint` | a run outside `namgpu.ad.suite.CONFIG_SET`, a coupled nest, several cards, the digital filter, the small-card memory path |
| ArWen Global | `arwen-global` | `pip install "recast-woof[gpu-cu13,regional-torch]" "gpuwm-global[gpu-cu13]"` | `arwen_global.ad.Adjoint` | options outside its one suite, a start not yet through an engine step, a start with frozen (sea-ice or land-ice) columns, so no real-Earth start yet; `slots=` (its window is recorded whole); a loss on an atmospheric output other than log surface pressure (its own finite-difference check does not show those first-order yet) |
| hex | `hex` | released `woof hex[ad]` in a Python 3.14 environment, a woof that carries `woof.ad.torch`, and PyTorch installed **without its CUDA libraries** (hex's docs/differentiable/PYTORCH.md: torch's `cuda-toolkit` pin would replace the CUDA 13.4 libraries hex's recorded plans replay, and the doors then refuse the row); CUDA 13 only | hex's shipped reverse (the `sensitivity` door's runner window, `woof.hex.ad`) | everything its doors refuse (card family, Python, a missing `[ad]` extra, `--physics-mode correct`, a row or plan outside the pinned assets, the row's held schemes and species); a start other than the plan's recorded start (a different trajectory: record it first); another window length |

On CUDA 12 replace `recast-woof[gpu-cu13,regional-torch]` with `recast-woof[gpu-cu12,regional-torch-cu12]` (and `[gpu-cu13]` with `[gpu-cu12]`
on the engine's package).

Everything an engine's adjoint refuses, the front refuses when the model is made, with the adjoint's own message:
the front adds no way around it. The scope of each gradient is that engine adjoint's (its docs/adjoint.md).

```python
from woof.ad.torch import EngineModel
from namgpu.ad.torch_adapter import from_restart          # a real WOOF-NAM forecast's restart set
state, cfg = from_restart("my-nest")                     # run with NAMGPU_CONFIG_SET=<namgpu.ad.suite.CONFIG_SET>
model = EngineModel("woof-nam", state, cfg, inputs=("T",), outputs=("T",), steps=6)
```

The regional adjoint attaches to the engine once per process, before its first step: make the model (or call
`woof.ad.torch.get_engine("arwen-regional").prepare()`) before anything else in the process runs the engine.

## Checked at working size

`python -m woof.ad.torch.check` (each engine's package runs its own forward check against its released wheel).
96 GB card of compute capability 12.0 unless named; the front with NVRTC 13.4.92 (the released wheels' own), released
wheels in their own processes.

| Engine | Shape | Forward with the front loaded vs released | `x.grad` vs the native adjoint |
|---|---|---|---|
| WOOF-ArWen regional | real 3 km Iowa storm, 400 x 400 x 49 (HRRR 2024-05-21 18Z + 1 h, Lambert, map factors), one plain step, on the regional adjoint for real domains | 0 bytes in 17 fields (in one process) | 0 bytes in 17 fields in float64; in float32 0 bytes against the adjoint's gradient cast on the card (CuPy's cast, which flushes float32 subnormals: 971 values of `ni` and `nr` here); repeat 0 bytes, zero seed 0, linear 1.1e-15; card memory 41,636 MiB for the gradient alone, 31,193 MiB through the front's call (graupel left out: the adjoint refuses it by name) |
| WOOF-ArWen regional | real 3 km case, 151 x 151 x 50, 1 h | 0 bytes, both history files | refused by name by the regional adjoint: this run's configuration carries `ra_lw_physics=-1` (its own radiation driver), outside the adjoint's one suite |
| WOOF-ArWen regional | storm64 (64 x 64 x 35), 1 and 6 steps; storm32 on a 24 GB card of compute capability 8.9 | 0 bytes | 0 bytes (whole and through the checkpoint schedule) |
| WOOF-NAM | real 3 km nest, 87 x 101 x 60 (GFS 2025-03-14 18Z, the covered suite, `nprecip 1`) | 0 bytes in 15 fields over 6 steps | 0 bytes in 15 fields over 1 step (with recast-woof-nam's tape-table repair); repeat 0, zero 0, linear 3.8e-14; card memory 46,273 MiB alone, 46,698 MiB through the front |
| WOOF-NAM | real 12 km CONUS parent, 954 x 835 x 60 | the released 0.2.2 forward ran; through the front it needs more than 70 GB of card (the adapter keeps whole saved copies of the run), so it has not run | not run (see the 3 km nest above) |
| ArWen Global | T127 L40, 1 step; T42 L40, 1 and 6 steps (also sm_89) | 0 bytes in 22 fields | 0 bytes in 22 fields |
| hex | the 12 km storm cut (2,890 cells, 15 steps; a smoke shape) | the window end replays the recording at all 15 boundaries | 0 bytes in 14 stored fields against the `sensitivity` door run with no PyTorch; the 3 km storm box (38,278 cells) is hex's docs/differentiable/PYTORCH.md's to record |

## Zero copy, and in-place writes

Tensors cross between PyTorch and the engines through DLPack on the card: an input tensor is read where it lies,
at the same card address as the CuPy array the engine's adapter receives, and an output tensor lies at the same
address as the CuPy array it is made from. The check measures both on every engine (`pointer`).

What crosses is never the engine's own state. An input's values are written into the engine's buffers, and an
output is a new array, so a PyTorch in-place write (`x.add_()`, `y.mul_()`) after a call cannot reach the engine's
state, the module's base state or the next call; a write into an input between the forward and `backward()` is
refused by PyTorch by name ("one of the variables needed for gradient computation has been modified by an inplace
operation"), so a gradient is always of the forward's own values. The check measures this too (`in_place`).

## Adding an engine

The front knows no engine. An engine with a native adjoint gives an `EngineAdapter`
(`woof.ad.torch.registry`): its prognostic field names and nine callables (attach, check a configuration,
copy a state, read a field, write a field, advance N steps, the native gradient for given seeds, and,
optionally, build a built-in case). Register it in Python:

```python
from woof.ad.torch.registry import register
register("my-engine", "my_package.ad.torch_adapter:adapter")
```

or from the engine's own package, with no import at install time:

```
[project.entry-points."woof.ad.torch_engines"]
my-engine = "my_package.ad.torch_adapter:adapter"
```

`EngineModel("my-engine", state, cfg)` then drives it, and `python -m woof.ad.torch.check` shows the checks
an engine's adapter must pass (they are written for the regional cases; an engine's own package runs the
same checks on its cases).

## What the checks show

`python -m woof.ad.torch.check --case storm32-radstep --steps 1,6 --slots 3 --reference-python PY`: storm32
(32 x 32 x 35, 3 km, 15 s, the window after 40 engine steps); the reference is gpuwm 3.0.6 from PyPI in its own
environment (3,710 installed files checked against the wheel's RECORD, 0 changed), and the same NVRTC
(13.0.88) in both; 96 GB card of compute capability 12.0; PyTorch 2.14.1+cu130; CuPy 14.2.0. Verdict PASS, 285 s.

| Check | 1 step | 6 steps |
|---|---|---|
| G1: the front's forward (PyTorch, the front and the recorder loaded) against the engine alone in a clean process | 0 bytes differing, against this install and against the released wheel (18 fields) | 0 bytes, both |
| Parity: `x.grad` through the front against `woof.ad.regional.Adjoint` for the same seeds (float64) | 0 bytes | 0 bytes recorded whole; 0 bytes through the checkpoint schedule (3 slots), which is also 0 bytes from the whole recording |
| Linear: B(0.7 w1 - 1.3 w2) against 0.7 B(w1) - 1.3 B(w2) | 6.2e-16 relative | 1.1e-15 |
| G4: two backward passes; a zero seed | 0 bytes; 0 non-zero words | 0 bytes; 0 non-zero words |
| G3: finite differences of the released engine (clean process) against <x.grad, dx> from the front, 9 sizes 1 to 1e-4 | white noise on the dynamics: first-order agreement at 5 consecutive sizes (0.316 to 0.00316); ratios 0.979, 0.986, 0.995, 0.992, 1.002, 0.998, 1.015, 1.078, 0.882 | smooth pattern on the dynamics: first-order agreement at 4 consecutive sizes (1 to 0.0316); ratios 0.999, 0.996, 0.992, 1.009, 0.877, 0.667, 2.31, 1.32, -8.28 |

Times on that card while it was shared with other jobs (not a speed figure): the forward 0.12 s (1 step) and
0.29 s (6 steps); the backward through the front 1.28 s (1 step), against 0.93 s for the native adjoint alone;
the difference is the state copy and the second recording of the window the front makes.

WOOF-NAM through the same front (`python -m woof.ad.torch.check --engine woof-nam --case synthetic --steps
1,6 --slots 0`: the 32 x 32 x 60 analytic state of `namgpu.ad.cases.synthetic`, the woof-nam package built from its
source ahead of its release with the front): the front's forward against the engine's own steps from the same start in the same
process 0 bytes; parity with `namgpu.ad.Adjoint` 0 bytes; linear 2.8e-14 (1 step) and 1.4e-16 (6 steps);
repeat 0 bytes; zero seed 0 non-zero words; verdict PASS. Its forward against its released wheel, and its
finite-difference checks, are woof-nam's own (`woof-nam adjoint-test`).

The transpose test (dot test) is the native adjoint's, kernel by kernel, run by `woof adjoint-test CASE`
(docs/adjoint.md): the front adds no linear operator of its own. What it adds is checked by parity (it hands
the native adjoint the seeds and returns its gradient unchanged, to the byte) and by linearity.

## WeatherNext 2 frames

**Experimental, opt-in.** `woof.ad.torch.weathernext` maps a WeatherNext 2 frame onto a WOOF-ArWen regional domain's
start, and maps the engine's fields back onto the frame's grid. Both directions are PyTorch operations. A loss on
the engine's window therefore reaches the frame through the engine's native adjoint and the map, and from the frame
it goes on into the model that made it (Transformers' `WeatherNext2ForWeatherForecasting`).

```
pip install "recast-woof[gpu-cu13,weathernext2]"        # [torch] and transformers>=5.26
pip install "recast-woof[gpu-cu12,weathernext2-cu12]"   # CUDA 12
```

```python
from woof.ad.regional import session
from woof.ad.regional.cases import build_case, real_case
from woof.ad.torch import EngineModel
from woof.ad.torch.weathernext import ArwenGeometry, FrameLayout, WeatherNextMap

session.attach()                                               # before the engine's first step
state, cfg = build_case(real_case("storm192"))                 # a WRF-input folder
layout = FrameLayout.from_config(wn2.config)                   # the checkpoint's own layout
geometry = ArwenGeometry.from_case(state, cfg, "storm192/wrfinput_d01")
mapping = WeatherNextMap(layout, geometry, device="cpu")       # or the card
engine = EngineModel("arwen-regional", state, cfg, inputs=mapping.fields, steps=40, slots=3)
start = {k: v.cuda() for k, v in mapping.to_arwen(frame).items()}   # frame: the extractor's physical fields
loss(engine(start)).backward()                                 # gradients on the frame's tensors
back = mapping.from_arwen(engine(start), parent=frame)         # the window's end on the frame's grid
```

- **The frame.** It is the WeatherNext 2 feature extractor's physical field dictionary for one time. Fields have
  long names, `[B, L, Y, X]` on the 13 pressure levels and `[B, Y, X]` at the surface. Latitude runs south to north,
  longitude east from 0, in SI units. WOOF-RDA's `StateSchema` and hex's `woof.hex.torch_bridge.weather.WeatherGrid`
  describe the same layout. `FrameLayout.of` reads either one as it stands, without importing either package.
  `FrameLayout.from_config` reads the model's configuration.
- **`to_arwen(frame)`** returns `u v thp mup php qv` in the engine's shapes:
  - horizontal interpolation is bilinear;
  - surface pressure is read where the frame's geopotential profile meets the model terrain;
  - dry mass follows from that pressure and the vapour loading;
  - vertical interpolation is linear in log pressure;
  - winds are turned to the grid's axes with the domain's own rotation;
  - geopotential is integrated up from the terrain with the engine's hydrostatic relation (`hypsometric_opt` 1 or 2).

  `fraction=` blends the mapped fields with the engine's own start. Land, soil, vertical velocity and condensates
  come from the case.
- **`from_arwen(fields, parent=frame)`** returns, on the frame's levels:
  - temperature, geopotential and specific humidity;
  - east and north wind;
  - sea-level pressure.

  It writes the frame points inside the domain's interior (`mapping.support`, the lateral relaxation zone left
  out). Every other point, and every level above the model top, keeps `parent`.

Checked by `tests/test_ad_torch_weathernext.py` on the CPU in float64, on a 40 x 30 grid at 25 km turned against the
1 degree frame:
- In both directions the dot tests agree to 1e-12 relative.
- Taylor remainders fall by a factor of 3.9 to 4.1 per halving.
- A round trip returns the frame inside the domain to interpolation error. Outside it, the parent comes back to
  the bit.
- `import woof.ad.torch` loads neither this module, PyTorch nor Transformers.

At working size `tools/ad/torch/weathernext_proof.py` ran on the storm192 domain: 192 x 192 x 50 at 3 km, HRRR
18Z 21 May 2024. The frame was a WeatherNext 2 0.25 degree forecast valid 18Z, from ERA5 at 06Z and 12Z, run with
the full checkpoint. 526 frame points lie inside the domain's interior, on 12 of the 13 levels.
- `to_arwen`'s dot test at those shapes: under 1e-15 relative, on the CPU and on the card.
- The case's own surface pressure, rebuilt from its dry mass and vapour, matches its `PSFC` to 2.2 Pa mean and
  16.6 Pa at most.
- The case's geopotential satisfies the same integration to 0.19 m mean. The largest departure is 20.6 m in a few
  columns, and the case's own pressure field gives the same departure there.
- The HRRR start, mapped to the frame grid by `from_arwen`, agrees with the WeatherNext 2 frame on those points:
  correlation 0.994 for 500 hPa geopotential, 0.93 for 850 hPa temperature (1.1 K RMS), 0.93 for 250 hPa east
  wind, 0.89 for 500 hPa north wind.

The run's window and backward pass need a card that holds the regional adjoint on this domain. That is about 22 GB
in single precision and 31 GB in double ('At the real size' in docs/adjoint.md).

## Not in it

- No whole-step tangent-linear (forward-mode) through the front: the regional adjoint has none.
- No second derivative: the backward pass is not itself differentiable (`once_differentiable`).
- One context per model: a state copy per call, one card. Batches of cases are separate models.
- Speed: the backward pass records the window again and runs the adjoint, in float32 on a card that is slow in double
  and in float64 on any other (docs/adjoint.md, "Single-precision derivative"); see the times above.

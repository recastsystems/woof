# Physics parameter sets

Registered constants can be selected for a forecast without changing its
prepared inputs. With no set, kernel source, parameter tables and public
configuration retain their default bytes. No parameter identity or output
attribute is added. No tuned set is a new default.

A set file contains:

```toml
[physics_params]
name = "parameter-member"
values = { "mynn.prandtl" = 0.8, "ruc.z0.short" = 0.6 }
```

An experiment may carry the same table, or reference a relative set file
with `[physics_params] set = "member.toml"`. Unknown constants, invalid
values, conflicting set sources and constants whose schemes run on no
domain refuse before the forecast. Ranges and exact CUDA source sites live
in `woof/physics_params_registry_v1.json`. The KIAPS SAS (`sas.*`,
cu_physics 14) and BouLac (`boulac.*`, bl_pbl_physics 8) rows carry each
constant's physical limits rather than a band around its default: signs
and non-zero values where the scheme divides by or takes a power of the
constant, fractions within their range, temperatures in kelvin, and the
pairs the scheme needs ordered (`sas.tf < sas.tcr`, `sas.dx1km < sas.dx5km`,
checked with the set's values and the defaults of the constants it leaves
out). A refusal quotes what breaks past the limit. `sas.c0` stops at
2.0776e-3 m-1 because the scheme itself takes `min(c0, 2.0776e-3)`
everywhere it reads it. BouLac's 1/3 (the w* exponent) and 0.61
(Rv/Rd - 1 in the virtual temperature) are not tunable and are not rows.
CASE(1) mixing-length parameters
do not change CASE(2). Roughness rows exclude seasonal crops whose roughness
receives a subtractive seasonal adjustment.

For members sharing a preparation, keep the experiment file and prepared
root unchanged. Launch each forecast in its own process with
`WOOF_PHYSICS_PARAMS` naming the absolute set-file path. Set this variable
only for the member forecast, after preparation. An absent variable selects
the ordinary default member. Parsing resolves the file through
`woof.physics_params.environment_set()`; programmatic validation uses
`parse_table()` or `make_set()`. Values are canonical float32 values, and
`document()` supplies the name, values, registry digest and set digest.

Direct Python `run_experiment()` and model construction bind the validated
set before preparation. Execution of an already-built tree retains its
original set and refuses a first selection or a switch after construction.

Future ensemble recipe support needs an optional member set-file reference.
The recipe resolves the path relative to its own file, validates the set,
checks its schemes against the member experiment, and records `document()`
in the member receipt. It passes the absolute path through the child
process environment. This member option does not enter the preparation
cache key: all registered edits are forecast-time constants. The launch
must sanitize an inherited `WOOF_PHYSICS_PARAMS` for default members and
must not compile kernels in a shared parent process before setting a
member's environment. Members use separate output and checkpoint roots.

The set digest binds the experiment identity used by checkpoints. Outputs
carry `WOOF_PHYSICS_PARAMS` and `GPUWM_PHYSICS_PARAMS_SHA256`; edited RUC
bundles retain pinned input-table hashes and record each changed cell.
For the regional family, fixed scalar names and float32 dtypes determine CUDA
source and compilation; values bind once to per-module device constant memory.
Changing values while retaining those names reuses the executable cache.
The setup copy precedes every forecast stream; no per-step copy, lookup or
synchronization is added. An inactive family preserves the original CUDA bytes.
RUC table arithmetic runs on the GPU after pinned-table validation. One
process cannot switch to a different set after compiling kernels or
issuing tables; a new member requires a new process.


The regional fractional interface is also available from a stock WRF case:

```sh
WOOF_PHYSICS_PARAMS=/absolute/path/coefficients.toml woof go \
  --wrfinput /absolute/path/wrf-case --outdir /absolute/path/forecast
```

For example, `coefficients.toml` may contain:

```toml
[physics_params.knobs]
"physics.mynn.b1" = 0.01
"physics.thompson.auto_amplitude" = 0.01
```

The native namelist still selects the schemes and required pairings. MYNN
EDMF and GF shallow convection cannot both be enabled, as in native WRF.
The seven `mynn.length2` controls select the `gsd_41` generation with
mixing length 2; they are refused on `wrf_461`, whose equations differ.
Rain and graupel fall-speed controls remain held until their native
initialization and collision tables can be regenerated together.

One process uses the same immutable coefficients for every participating
domain and ensemble member. Distinct member wind perturbations work with
an imported native case through `--ensemble-request`; an unperturbed
request that would produce duplicate members still refuses. Independent
per-member coefficient sets use separate forecast processes. Per-domain
and per-cell coefficient fields are not implemented by this interface.

The 2026-11-01 lane evidence includes a three-hour native-input forecast,
both nest feedback modes, checkpoint continuation, two distinct ensemble
members, and an all-zero run whose four hourly history files are
byte-identical to the unselected baseline. Component replay coverage and
its limits are recorded in `docs/public/PHYSICS.md`; this does not qualify
all 33 controls or establish forecast skill.

## Experimental: `thompson.ice_entry_blend` (off by default, a departure from WRF)

WRF's Thompson gives cloud ice that arrives with mass but no number
(`ni*rho <= R2 = 1e-6 m^-3`) 5-micron crystals (v4.6.1 `module_mp_thompson.F`
:1855-1858; 25 microns in the WRF 3.9 NOAA fork, :1814-1817), and ice with any
number above R2 the 300-micron clamp (:1865-1869). Advection leaves the ice number
as a rounding residue (0 or 1e-6 to 1e-2 per kg), so any change to the state, one
flipped bit included, decides in some cells which side of R2 they land on, and the
crystal count, the rain frozen by collecting ice and the graupel made from it jump
by a fixed amount. On the 21 May 2024 Iowa 3 km case the response of the forecast
to a perturbation stops shrinking below a relative size of about 1e-4 because of it.

```toml
[physics_params]
name = "thompson-smooth-ice-entry"
values = { "thompson.ice_entry_blend" = 1.0 }
```

makes the entry number continuous in the tracked number: linear from the scheme's
own no-number value at no number to the 300-micron number at that number, WRF's
above it. Values between 0 and 1 mix the two (and keep that part of the jump). It
is a source transformation applied only while the set is active (registry kind
`kernel-transform`); with no set every kernel source is today's, byte for byte. It
covers the default kernels of mp_physics 8 and 28 (both generations of 28).
Strict mode, the WRF 4.4 classic column generation and mp_physics 38 refuse it.
Test: `tests/test_thompson_ice_entry_blend.py`.

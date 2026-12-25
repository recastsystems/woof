# The WOOF models

WOOF is two weather models that run on NVIDIA GPUs. Each has a product name,
a package of its own, a command, and a version number of its own. This page
says which is which, which installs can share a Python environment, and
which projects are separate.

| Model | What it is | Status |
| --- | --- | --- |
| WOOF-ArWen | The WRF engine: WRF-ARW on GPUs for user-drawn regions, with nests and storm-following runs. Fast numerics by default; an exact mode is checked against native WRF 4.8.0 on the cases its verification page names. | Production |
| WOOF-HEX-A (hexagonal mesh; A for Atmosphere, as in MPAS-A) | The MPAS engine: MPAS-Atmosphere v8.4.2 and NOAA's hrrrv5 (RRFS v2) configuration on GPUs, on hexagonal meshes: whole globes, zoom globes, limited-area and storm-following regions, with an opt-in tangent-linear and adjoint of its exact-mode hrrrv5 forecast for sensitivity work. Experimental: GFS v17 physics (`gfs_v17`), the UFS develop GFS v17 suite with TEMPO and RRTMGP, which `woof hex global` runs by default and every other command only when it is named. | Preview |

WRF and MPAS are developed at NCAR; WOOF is not affiliated with or endorsed
by NCAR or UCAR.

## Packages, commands and versions

| Model | In `recast-woof` 1.2.13 | Its own package | Command | Python import |
| --- | --- | --- | --- | --- |
| WOOF-ArWen | yes, carries gpuwm 3.1.0 | [`gpuwm`](https://pypi.org/project/gpuwm/) | `woof` in `recast-woof`; `gpuwm` in its own package | `woof`; `gpuwm` |
| WOOF-HEX-A | yes, carries gpuwm-hex 0.8.0 | [`gpuwm-hex`](https://pypi.org/project/gpuwm-hex/) | `woof hex` in `recast-woof`; `gpuwm-hex` in its own package | `woof.hex`; `hexcore` |

The names are what people read. The package, command and import names do not
change with them, so scripts, installs and saved configurations keep working.
The engines keep their own version numbers: WOOF 1.2.13 is the version of
`recast-woof` and `recast-woof-rda`, and it lists the engine versions it
carries. Its physics tables, `recast-woof-data`, are those of 1.2.12.

On the WOOF site's API the two models keep their values:

| API `model` value | Model |
| --- | --- |
| `regional`, `cyclone` (and `kind: arwen` in run lists) | WOOF-ArWen |
| `hex` | WOOF-HEX-A |

## Which installs can share an environment

- **`recast-woof`** carries WOOF-ArWen and WOOF-HEX-A together.
- **`gpuwm` and `gpuwm-hex`** are the same two engines under their own names.
  gpuwm-hex 0.8.0 needs `gpuwm>=3.1.0,<4`.
- **Not `recast-woof` beside `gpuwm`.** Both install the same top-level
  packages (`tools`, `tilestream`, `configs`, `docs`, `mpas_cycle_bridge`)
  and the same `rw-wps` command, so the second install overwrites the
  first's files. Use one or the other.

The WOOF-HEX-A derivative commands (`woof hex tangent`, `adjoint-test`,
`sensitivity`, `param-grad`) need `recast-woof[ad]` in a Python 3.14
environment of its own; WOOF-ArWen's (`woof adjoint-test`, `woof
sensitivity`) run in the ordinary install. The [README](README.md) gives the
commands.

## Separate projects

ArWen Global, woof-nam and recast-woof-ocean are separate projects with
their own names and versions, not part of `recast-woof` and not extras of
it: they need the engine's own `gpuwm` package, which cannot share an
environment with `recast-woof` (above), so each installs in an environment of
its own.

| Project | Package | Needs |
| --- | --- | --- |
| ArWen Global | [`gpuwm-global`](https://pypi.org/project/gpuwm-global/) 0.5.3 | Python 3.11 or newer; its `ocean` extra brings `recast-woof-ocean` |
| woof-nam | [`recast-woof-nam`](https://pypi.org/project/recast-woof-nam/) 0.3.3 | Python 3.12 or newer and a CUDA 13 driver |
| recast-woof-ocean | [`recast-woof-ocean`](https://pypi.org/project/recast-woof-ocean/) 0.1.2 | Python 3.11 or newer |

For woof-nam, `python3` must be 3.12 or newer. ArWen Global's line already
brings recast-woof-ocean; install it on its own only for the ocean and
sea-ice model by itself.

```bash
python3 -m venv ~/gpuwm-global && ~/gpuwm-global/bin/python -m pip install 'gpuwm-global[gpu-cu13,ocean]'
python3 -m venv ~/woof-nam && ~/woof-nam/bin/python -m pip install recast-woof-nam
python3 -m venv ~/woof-ocean && ~/woof-ocean/bin/python -m pip install 'recast-woof-ocean[gpu-cu13]'
```

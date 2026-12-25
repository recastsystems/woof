# Appendix: each stage by hand

`woof hex global` and `woof hex regional` ([quickstart](02-quickstart.md)) run every stage for you. This page runs
the same stages one at a time, for a mesh, a static file or an analysis of your own. It uses NCAR's published 120 km
mesh `x1.40962` and its published static file.

## A.1 The files

1. **A mesh and its static file.** The published pair, unpacked into `assets/`:

   ```sh
   mkdir -p assets
   wget -q -P assets https://www2.mmm.ucar.edu/projects/mpas/atmosphere_meshes/x1.40962.tar.gz
   wget -q -P assets https://www2.mmm.ucar.edu/projects/mpas/atmosphere_meshes/x1.40962_static.tar.gz
   tar xzf assets/x1.40962.tar.gz -C assets && tar xzf assets/x1.40962_static.tar.gz -C assets
   ```

   Another mesh comes from the MPAS project's downloads, from `woof hex mesh-plan` or from `woof mesh` (chapter 4).
   Grid and static file must be of the same mesh; the commands check both and refuse a mismatched pair by name.
2. **A vertical grid**, `tc55-v1.json`, the 55 levels every example here uses. It is in the package:

   ```sh
   HEX_DATA=$(python -c "import woof.hex, pathlib; print(pathlib.Path(woof.hex.__file__).parent / 'data')")
   ls "$HEX_DATA/countries/tc55-v1.json"
   ```

3. **An analysis** as a WPS intermediate file valid at your start time, from `ungrib` or from `woof hex init-source`,
   which fetches and decodes one:

   ```sh
   woof hex init-source --source gfs --cycle 2026-08-12T06 --out-dir work/met --grid assets/x1.40962.grid.nc --static assets/x1.40962.static.nc --vertical-spec "$HEX_DATA/countries/tc55-v1.json" --stop-after decode
   ```

   That writes `work/met/MET:2026-08-12_06`. `woof hex init-source --list` names every source it can fetch. Without
   `--stop-after decode` the same command goes on to the start file, and A.2 is not needed.

For 1 and 2, on this mesh, the public download and the registered row are the
same bytes: verified 2026-08-24 by fetching both archives fresh and hashing
what came out:

| file | from | bytes | SHA-256 |
| --- | --- | --- | --- |
| `x1.40962.grid.nc` | `x1.40962.tar.gz` | 56,039,332 | `9a9e1909a755dac209462ceb0bfffd77ac1b37503169568b7f296707ee612bb9` |
| `x1.40962.static.nc` | `x1.40962_static.tar.gz` | 94,766,584 | `cf1a47d4168327f06a8403555d6ed8b2fe1aff7f8b916bb7f6a754c34a10ac82` |

Both match `src/hexcore/drivers/mpas_mesh_binding.py` exactly, so the forecast door's byte
check passes on what the published downloads give you.

Sanity-check the mesh pair before anything expensive touches it:

```sh
woof hex mesh-check --grid assets/x1.40962.grid.nc --static assets/x1.40962.static.nc
```

```json
{
  "connectivity_indexing": "zero-based with -1 padding",
  "dimensions": { "maxEdges": 10, "nCells": 40962, "nEdges": 122880, "nVertices": 81920 },
  "grid": ".../assets/x1.40962.grid.nc",
  "grid_sha256": "9a9e1909a755dac209462ceb0bfffd77ac1b37503169568b7f296707ee612bb9",
  "passed": true,
  "static": ".../assets/x1.40962.static.nc",
  "static_sha256": "cf1a47d4168327f06a8403555d6ed8b2fe1aff7f8b916bb7f6a754c34a10ac82"
}
```

## A.2 The start

Build an init from your WPS intermediate file (here the one A.1 wrote). Every physics switch is
required and has no default, each one changes the numbers in a file that
would open cleanly either way, so a default would be a silent wrong answer.
Each refusal prints the native namelist key it corresponds to (chapter 5
maps them all).

```sh
woof hex init \
  --met     work/met/MET:2026-08-12_06 \
  --grid    assets/x1.40962.grid.nc \
  --static  assets/x1.40962.static.nc \
  --vertical-spec "$HEX_DATA/countries/tc55-v1.json" \
  --out     work/x1.40962.init.nc \
  --start-time 2026-08-12_06:00:00 \
  --nfglevels 34 --nfgsoillevels 4 \
  --extrap-airtemp lapse-rate --use-spechumd no \
  --theta-adv-order 3 --coef-3rd-order 0.25 \
  --virtual-factor reproduce-fortran \
  --deep-soil-moisture reproduce-fortran \
  --landuse-table MODIFIED_IGBP_MODIS_NOAH \
  --frac-seaice yes --tsk-seaice-threshold 100.0 \
  --oned-underflow preserve
```

This is the native-free mint: `--vertical-spec` names a versioned JSON
vertical declaration and no native artifact appears anywhere in the
lineage (the receipt records `native_runtime_dependency: false`). The
compatibility mode passes `--capsule` + `--reference` naming a
native-minted init-class file instead; chapter 5.1 has both modes and
their receipts. `--nfglevels` must cover the levels actually in your met
file; declare too few and the door refuses with the real count (the
GFS intermediate of this example carries 34). The run above
wrote a 385 MB `x1.40962.init.nc` plus
`x1.40962.init.nc.provenance.json`: the SHA-256 of every input, the
engine binary, the argv, the engine's own receipt, and the output. The
engine step takes about 2 s; the first mint for a mesh spends minutes in
the door's geometry solve, and the keyed cache brings a re-mint down to
about a minute.

## A.3 Ask the card, then run

```sh
woof hex forecast --preflight \
  --mesh    x1.40962 \
  --grid    assets/x1.40962.grid.nc \
  --static  assets/x1.40962.static.nc \
  --init    work/x1.40962.init.nc \
  --init-source "GFS 2026-08-12 06Z" \
  --hours 1.0 --history-every-minutes 30 \
  --out work/fc-01-preflight
```

It binds the mesh, checks the installed sources and the card's free memory, and stops: exit 0 when the run would start,
exit 1 with the memory it needs and the meshes that fit when it would not. Chapter 6.2 explains the price. Give it a
folder of its own: the forecast refuses a folder another run owns. The forecast is the same command without
`--preflight`:

```sh
woof hex forecast \
  --mesh    x1.40962 \
  --grid    assets/x1.40962.grid.nc \
  --static  assets/x1.40962.static.nc \
  --init    work/x1.40962.init.nc \
  --init-source "GFS 2026-08-12 06Z" \
  --start-time 2026-08-12_06:00:00 \
  --hours 1.0 --history-every-minutes 30 \
  --out work/fc-01 \
  --case-label by-hand
```

`woof hex forecast` runs MPAS's own physics unless `--physics-suite` names another suite; `woof hex global` from the
GFS runs `gfs_v17`. When it finishes, `--out` holds three history files, `history.2026-08-12_06.00.00.nc`,
`history.2026-08-12_06.30.00.nc` and `history.2026-08-12_07.00.00.nc`, a `diag.*.nc` file beside each, and
`native-physics-receipt.json`, the run's receipt. It then starts the standard products in the background:

```
PRODUCTS detached pid=<pid> log=<out>/products.log out=<out>/products
PRODUCTS $ woof hex products --forecast <out> --mesh <grid> --init <init> --out <out>/products --simulation-start <start>
The maps are still being drawn, by process <pid>, on the CPU; it uses no card and ends by itself. --no-products-detached draws them before the command returns.
```

`<out>/products.log` ends with a `PRODUCTS done maps=<n> ...` line when the maps are there. The WOOF-ArWen suites
(`--physics-suite arwen_mpas_column`) write `cuda-history.*.nc` files and the receipts chapter 6.3 lists.

Beside the maps the run keeps its store, `<out>/products/<case>/store/`, kept hour by hour while the forecast
ran (`<out>/store.log`). `woof hex redraw <out> --list` shows what it holds (chapter 7.7).

## A.4 Draw one frame

`render` needs no GPU:

```sh
woof hex render \
  --history work/fc-01/history.2026-08-12_07.00.00.nc \
  --mesh    assets/x1.40962.grid.nc \
  --out     work/png \
  --simulation-start 2026-08-12_06:00:00 \
  --window  focus \
  --products all
```

The pictures are under `work/png/<view>/<product>/<valid-day>/`, with a `render-manifest.json` that carries the
result of each frame. The last line counts them: `DOOR rendered=<n> skipped=0 failed=0 out=work/png`.

## A.5 The Rust programs

The wheel carries them. To run a program you built yourself from a `woof` source checkout, at `tools/rustwx`:

```sh
cd <gpuwm-checkout>/tools/rustwx
cargo build --release --offline --locked -p rw-mpas       # rw_mpas_init, rw_mpas_convert, rw_mpas_mesh, rw_mpas_static
cargo build --release --offline --locked -p rw-wrfbatch   # rw_wrfbatch
export WOOF_HEX_RW_MPAS_INIT=<gpuwm-checkout>/tools/rustwx/target/release/rw_mpas_init
export WOOF_HEX_RW_MPAS_CONVERT=<gpuwm-checkout>/tools/rustwx/target/release/rw_mpas_convert
export WOOF_HEX_RW_WRFBATCH=<gpuwm-checkout>/tools/rustwx/target/release/rw_wrfbatch
```

A flag or variable naming a missing file is an error, never a silent step to the next place a program is looked for
(chapter 9 has the order).

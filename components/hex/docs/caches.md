# Where woof hex keeps its caches

Every cache folder woof hex writes sits under one root, chosen in this order:

1. `WOOF_HEX_CACHE_ROOT`, when it is set;
2. else `$XDG_CACHE_HOME/gpuwm-hex`, when `XDG_CACHE_HOME` is set and not empty;
3. else `~/.cache/gpuwm-hex`.

Pointing `XDG_CACHE_HOME` (or `WOOF_HEX_CACHE_ROOT`) at a larger disk moves all of them. A 15 km init's vertical
artifact alone is about 25 GB.

| Folder under the root | What it holds | Its own override |
|---|---|---|
| `vertical/` | constructed vertical artifacts, one per mesh and vertical declaration, reused by every init on the mesh | `--vertical-cache DIR`, `WOOF_HEX_VERTICAL_CACHE` (`off` builds one beside the init) |
| `static/` | static files built once per mesh and geography | `WOOF_HEX_STATIC_CACHE` |
| `mesh/` | a region's generated mesh (`mesh-plan --generate`: parent grid, cull, static, vertical and their receipts), one per plan, every file sha256-checked when a run reuses it; about 0.5 GB for a 3 km region of 30,000 cells | `WOOF_HEX_MESH_CACHE` (`off` generates every time) |
| `global/` | the global door's meshes and statics | `WOOF_HEX_GLOBAL_CACHE`, `--cache-dir` |
| `physics-resources/` | the physics tables and packets `woof hex physics-resources` installs | `--cache` |
| `samehost-layouts/` | the partition of a mesh for a same-host multi-card run | |
| `waves-inputs/` | wave inputs every run reads alike | `WOOF_HEX_WAVES_INPUT_CACHE` |
| `kim-gwd/` | KIM gravity-wave-drag statics | `WOOF_HEX_KIM_GWD_DIR` names a built copy kept elsewhere |
| `gfs-fix/`, `gfs-sfcanl/`, `era5-invariant/`, `gfs-v17-start-cache/` | gfs_v17 start inputs: NOAA fix files, surface analyses, ERA5 invariants, kept start fields | |
| `assets/`, `ad/` | pinned downloaded assets and differentiable-run records, when the preparation cache is off (`WOOF_HEX_PREP_CACHE=off`); otherwise under `prep/` below | `--cache` on `woof hex assets` |

Some caches are per user and do not move with `WOOF_HEX_CACHE_ROOT` (an ensemble gives each member its own
`WOOF_HEX_CACHE_ROOT`, and these are shared by every member). They take `$XDG_CACHE_HOME/gpuwm-hex`, else
`~/.cache/gpuwm-hex`, except where the table says otherwise:

| Folder | What it holds | Its own override |
|---|---|---|
| `cuda/`, `hip/` | compiled GPU kernels; these two stay under `~/.cache/gpuwm-hex` whatever `XDG_CACHE_HOME` says | `CUPY_CACHE_DIR` (or `MPAS_PORT_CUDA_CACHE_DIR` for CUDA) |
| `prep/` | the preparation cache, kernel packs, pinned assets and differentiable-run records | `WOOF_HEX_PREP_CACHE`; kernel packs also `WOOF_HEX_KERNEL_CACHE_ROOT` or `WOOF_HEX_CACHE_ROOT` |
| `digests/` | sha256 digests of large inputs, reused while the file is unchanged | `WOOF_HEX_DIGEST_CACHE` (`off` turns reuse off) |
| `native/` | CPU helper libraries built from source | `WOOF_HEX_NATIVE_CPU_CACHE` |
| `mynn-fast/`, `mynnsfc-fast/`, `ruc-fast/`, `rrfs-nvrtc-cache/`, `strict-phys-cache/`, `hoist-lpt-cache.json` | compiled RRFS physics kernels and launch plans | |

A compiled kernel is kept under the text the compiler was given, the compiler's build, the card family, the options and the
headers it includes. A new woof that changes a kernel, or a new CUDA compiler, therefore compiles it again and leaves the old
file behind; the folders can be deleted at any time.

The engine (woof) keeps its own caches under `~/.cache/gpuwm`; see its documentation.

# Installing precompiled kernels

### Kernel packs

Kernel packs are pinned assets, one for CUDA 12 (built with NVRTC 12.9) and one for CUDA 13 (built with NVRTC 13.4), of
release `kernel-packs-v0.8.0`; kernels outside a pack's inventory, among them the compiled reverse's
(`--reverse compiled`, experimental), compile on first use.
The `gpu-cu13` extra installs woof's own `gpu-cu13` toolchain with it, so the pair resolves one CUDA stack (NVRTC 13.4.92 today, the one this release was gated on), and a fresh install loads a prebuilt pack.
A pack holds finished machine code, so the compiler you have installed does not have to be the one that made it: any
NVRTC of a CUDA major takes that major's pack, one newer than the pack included, and a CUDA major newer than every pack
takes the newest. A kernel is served when its source text, its options and the card's architecture are those of the
image. Until 0.7.13 a pack served only the NVRTC build and the CuPy release it was made with, and an install with any
other compiled every kernel in its first run.
The packs were built under CuPy 14.2.0 and serve CuPy 14.3 as well. Some kernels, most of them small ones that CuPy
writes itself, read headers CuPy bundles. Under another CuPy release these are served only where the image was proven to
run the same instructions on the same constants, and the pack holds a second image, made with the newest CuPy's own
headers, of each of the others. Under a CuPy release newer than this package those kernels compile on first use.
A pack is pinned whole and as one file for each kind of card. An install downloads the file of its own card once, in
the first forecast: 111 to 139 MB in 0.8.0, 86 to 87 MB for compute capability 7.5, 8.0 and 8.6 (the whole pack of a CUDA
major is 500 MB). `woof hex fetch-assets`
fetches it ahead: the kernels of the installed CUDA major, for the cards of the machine. A line every few seconds says
how far it is, and a download that was cut off goes on where it stopped.

`woof hex fetch-assets --list` lists the packs and what is on the machine. `--only NAME` fetches a named one, `--all`
every pack whole, for an offline copy or a machine image, and `--from DIR` takes the files from a folder. Each
file is checked and kept for itself: one that cannot be had leaves the others in the cache.
Each pack also names the published one it succeeds. Where this release's own pack cannot be had, that one is used, and
only the kernels that changed since compile on first use.
`WOOF_HEX_ASSETS_FROM=DIR` selects an offline source directory for first use;
`WOOF_HEX_ASSETS_URL` selects a release-asset mirror.
`WOOF_HEX_ASSETS_FIRST_USE=off` disables first-use downloads.
`--cache DIR` chooses a cache and `--only NAME` selects an asset.
Each fetch checks the pinned size and SHA-256 and writes a receipt.
`woof hex doctor` reports staged and on-demand assets without fetching, and warns when
the installed CUDA major has no pack. A run without a matching pack compiles its kernels through
NVRTC.

A card of compute capability 7.5, 8.0 or 8.6 (`nvidia-smi --query-gpu=name,compute_cap --format=csv` prints it) has a
file of its own for each CUDA major, and downloads only that one. It holds the kernels of default runs; a run with
`--numerics strict` compiles its kernels on first use there, and a first default run still compiles one or two small
kernels of CuPy's own. These files are built and checked for completeness; no
hex forecast has run from them on a card of those families yet. A card of any other family without a file compiles its
kernels in its first run, and `woof hex doctor` says so with the wait to expect.

Before a pack ships, `tools/build_kernel_packs.py` reads the machine code of every kernel in it with NVIDIA's `nvdisasm`
(`--nvdisasm PATH`) and stops at one that shares an address between columns that can part at a loop's exit
(`tools/kernel_lane_exits.py`; compute capability 7.5 to 9.0). A search in a kernel therefore ends by its loop's own test,
not by a `break` or a `goto` from inside a condition (`woof/hex/mpasphys/one_way_out.py`).

That first compile runs on every core, in worker processes, within a limit on host memory: half of what the
machine has free when the run starts, and for a gfs_v17 derivative window at most what is free past the window's own
price, which the door prints. Each kernel counts at its measured size, so the few that take several GB take turns, each
in a process that ends with it. A
kernel larger than the whole limit is left until the run needs it. `WOOF_KERNEL_PLAN_MEMORY_MIB=N` lowers the limit, for
a job that was given a fixed amount of memory; `WOOF_KERNEL_PLAN_WORKERS=N` sets the number of workers.

### The import namespace

The distribution is `woof hex`, every command you type is `woof hex`, and the
**import namespace is `woof.hex`**: `import woof.hex`, not `import gpuwm_hex`.

It was `mpas_port` through 0.1.1 and the rename landed in 0.2.0. `woof.hex`
names what the package is built around, the hexagonal Voronoi mesh and its
core, and it matches the distribution name. **This was a breaking change for
code that imported the package directly.** There is no `mpas_port` alias shim:
rewrite `import mpas_port` as `import woof.hex`; every module path underneath it
is unchanged.

*(The `hex` in the name is the hexagonal Voronoi mesh the model runs on.)*


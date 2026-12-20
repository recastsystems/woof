# Installing precompiled kernels

### Kernel packs

Kernel packs are pinned assets for NVRTC 12.9, 13.0, 13.2, 13.4 (13.4.59 and 13.4.92) and 13.5 (release
`kernel-packs-v0.7.12`); kernels outside a pack's inventory, among them the compiled reverse's
(`--reverse compiled`, experimental), compile on first use.
The `gpu-cu13` extra installs woof's own `gpu-cu13` toolchain with it, so the pair resolves one CUDA stack (NVRTC 13.4.92 today, the one this release was gated on), and a fresh install loads a prebuilt pack.
`woof hex fetch-assets --list` lists them. Run
`woof hex fetch-assets` to stage them in the cache, or
`woof hex fetch-assets --from DIR` to verify and stage an offline copy.
`WOOF_HEX_ASSETS_FROM=DIR` selects an offline source directory for first use;
`WOOF_HEX_ASSETS_URL` selects a release-asset mirror.
`WOOF_HEX_ASSETS_FIRST_USE=off` disables first-use downloads.
`--cache DIR` chooses a cache and `--only NAME` selects an asset.
Each fetch checks the pinned size and SHA-256 and writes a receipt.
`woof hex doctor` reports staged and on-demand assets without fetching, and warns when the
loaded NVRTC matches no pinned pack. A run without a matching pack compiles its kernels through
NVRTC.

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


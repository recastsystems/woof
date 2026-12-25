# Compiler-family kernel packs

The normal kernel-plan startup also installs the prebuilt-image loader. It
selects `woof/data/kernel-pack-cuda12.json` or `kernel-pack-cuda13.json` from
the loaded NVRTC major version, with `kernel-pack.json` as the legacy fallback.
`WOOF_AOT_PACK` selects an explicit pack. The filename alone never establishes
compatibility: the loader checks the compiler packages, NVRTC library digest,
source, numerical options, target architecture, request metadata and image
digest. A miss uses the ordinary compiler.

The codec is the same `gpuwm.kernel-pack/v1` contract used by hex. Both CuPy's
cached module route, WOOF-ArWen's direct NVRTC route and the final NVRTC funnel use it. Template symbol
aliases are restored on load. Strict and fast recipes remain separate, even
when they are built in one pool whose environment defaults to fast.
`GPUWM_WRF_EXACT=1` also normalizes its arithmetic controls before direct-cache,
warm-plan and pack lookup. A fast image cannot satisfy that request. Packs or
catalogs recorded without those controls need separate exact-mode entries;
otherwise the loader falls back to compilation.

Final-funnel recipes use `raw-nvrtc`. Their options already contain CuPy's
additions: the builder preserves them and the exact program filename rather
than appending flags or recomputing a cache name. Ordered template names and
their lowered mappings are preserved. PTX, linking and memory-only requests
retain the ordinary compiler path. A retained plan from a different compiler
is an input seed; it must be reconstructed or captured for the target identity
and target filenames before it becomes that compiler's production catalog.

## Bound to the NVRTC build, not the CuPy release

Since 3.0.18 a shipped pack is bound to the compiler that made its images, `woof.kernel_pack.binding`: the NVRTC
package, version and library digest, and CuPy's PTX, precompiled-header and debug switches. The CuPy release and its
header key are not part of it. Pack files, the first-run release assets and their pins are named by the binding's
digest, so a CuPy 14.2 and a CuPy 14.3 install of one NVRTC read the same files. What CuPy adds to a request is in
each row (source digest, options with their include folders, request metadata, the header trees the compile can
open), and the loader checks all of it, so a row serves only the requests that compile exactly as it did.

CuPy 14.3 adds its bundled and toolkit header folders inside `_compile_with_cache_cuda`, after the request woof's
cached-route bridge sees, and keys its cache by the header groups a source includes. On 14.3 that bridge passes the
request on, and its images are served and recorded at the final NVRTC request (`raw-nvrtc`), which carries the
folders and the program name NVRTC is given. The compiler identity reads CuPy's header key where each release keeps
it (`woof.kernel_aot.cupy_cache_key`); `woof doctor` names an install where it cannot (`kernel compiler identity`).

Most of woof's own kernels compile to the same bytes under both releases. A row may then name its image by digest
alone (`cubin_shared`): the bytes are those of a row in a pack always loaded beside it for the same compiler (the
compiler or family pack, or another unit pack), and they are checked against the row's own digest.
`tools/build_firstrun_pack.py` writes such rows for images a shipped pack already holds; within one grouped file an
image is stored once anyway. A CuPy 14.2 and a 14.3 environment each list their door requests
(`--write-door-requests`), and the share and the door manifest are cut from both (`--door-requests`).

## Images in groups

A `gpuwm.kernel-pack/v1` row carries its own image, compressed alone. The first-run packs use `gpuwm.kernel-pack/v2`
since 3.0.16: the images of one card architecture are compressed together, kernels of one unit side by side, in groups
of about 8 MB before compression, which takes about half the bytes. A row names its group, and its image's offset and
length in it. Reading an image unpacks its group and keeps it for the next image, up to 96 MB of groups. Every image is
still checked against its own SHA-256 after unpacking, and a group against the SHA-256 of its compressed bytes. A group
that is damaged, cut short or missing is named once on standard error, and the kernels it held compile instead.
Engines before 3.0.16 refuse a v2 file by its schema name and compile; they ask for the companion wheels of their own
version exactly, so `pip` does not give them one. `tools/build_firstrun_pack.py --grouped` writes the form and
`--regroup` converts a finished v1 pack.

## Build and stage

Record the actual selected forecast or `warm-kernels` requests in each pinned
compiler environment. Use a data-disk scratch directory for every output,
including `TMPDIR`, `CUPY_CACHE_DIR` and `WOOF_KERNEL_PLAN_DIR`. A `{pid}`
filename template gives parallel workers separate catalogs. For example,
with `$scratch` and a valid `$PROFILE` already selected:

```sh
WOOF_AOT_RECORD="$scratch/strict-{pid}.json" GPUWM_NUMERICS=strict \
  python -m woof warm-kernels --profile "$PROFILE" --json
WOOF_AOT_RECORD="$scratch/fast-{pid}.json" GPUWM_NUMERICS=fast \
  python -m woof warm-kernels --profile "$PROFILE" --json
python tools/build_kernel_aot.py \
  --recipes "$scratch"/strict-*.json "$scratch"/fast-*.json \
  --output "$scratch/kernel-pack-cuda12.json"
```

Repeat with the CUDA 13 environment and a separate scratch directory to build
`kernel-pack-cuda13.json`. Catalogs are compiler-bound; a CUDA 13 catalog is
not a CUDA 12 build recipe. The CPU-only builder uses spawned NVRTC processes,
defaults to all available CPUs, and builds sm_89/90/100/120. `--workers` caps
build concurrency; `--base-pack` reuses matching verified images. Stage the
two completed family packs beside each other in package data for the release
build. Broad generated packs and catalogs stay outside the source checkout.
The Thompson startup packs are versioned package data so a fresh source
or wheel install also has the large first-use units. Rebuild them with
`tools/build_thompson_startup_pack.py` in each compiler family; it captures the
production loaders in strict and fast modes and uses the same parallel builder
for sm_89/90/100/120. Pass real first-step catalogs with `--recipes` to include
their small startup requests. The shipped entries bind complete include trees
with the retained-image cache's existing verifier, including conditional CCCL
headers. Compiler, source, option and header mismatches retain normal fallback.

A row holds the digest of its source, so a kernel edit leaves rows behind that no
run can use: the kernel compiles at first use and nothing names the row.
`tests/test_kernel_pack_sources.py` fails on such a row in a shipped pack, and on
a row whose image no pack loaded beside it holds. Drop the rows, or rebuild them
and name the new sources' calls in `tools/kernel_pack_sources.json`:

```sh
python tools/kernel_pack_sources.py --check
python tools/kernel_pack_sources.py --prune [--pack WHOLE_FIRST_RUN_PACK...]
python tools/kernel_pack_sources.py --write [--recordings "$scratch"/fast-*.json]
```

Every pack passes this check before it ships. It names a kernel whose columns can part
at the exit of a loop and then share an address (`tools/kernel_lane_exits.py` says why):

```sh
python tools/kernel_lane_exits.py --nvdisasm NVDISASM PACK_OR_WHEEL_OR_FOLDER...
```

## Warm plan and receipts

Supported cubin requests, including first-start static captures, compile in
CPU-only processes. GPU module loads stay in the parent thread pool. Every
process compiles the parent's final options and exact program name. The pool
honors `WOOF_KERNEL_PLAN_WORKERS`. The compiles stay inside a host-memory budget, half of the memory free at the start:
each kernel counts at its measured size (`woof/compile_memory.json`), small ones use every core and large ones take
turns, each in a process that ends with it. A kernel whose compile process dies is compiled once more in a new process,
and if that one dies too the run compiles it itself.
`WOOF_KERNEL_PLAN_MEMORY_MIB` lowers the budget, for a scheduler that granted the run a fixed amount.
Rebinding a configuration drains its old
jobs before replacing the state used by their callbacks.

Core CUDA handle factories install the same prebuilt-image loader, so direct
library callers use shipped images without a forecast supervisor or a process
pool. The forecast's parallel pool stays open for requests discovered during
execution; interpreter exit stops its workers.
Recorded requests register the process cancellation proxy directly in the
single-flight table, leaving GPU warm-up threads available while CPU compilers
run. A foreground request cancels a queued job only when the process job itself
can be cancelled; otherwise it joins that job's image and symbol mapping.

Pack-covered recorded requests and static captures are skipped before scheduling. This is only a
scheduling hint: the actual loader still verifies the complete pack contract.
`kernel_plan.receipt()` reports `pool_skipped_aot`, `static_skipped_aot`, worker CPU seconds and
per-process work; `kernel_aot.receipt()` reports image hits and JIT misses.
These records describe startup and add no work to a warm simulation step.

Build coverage is the recorded request inventory. Before release, verify the
intended configuration loads its images without JIT misses, replay its strict
outputs, and capture a separate device timeline to check step launch counts.

## Automatic warm images and compiler metadata

The ordinary compile plan retains successful cubins under
`WOOF_KERNEL_CACHE/images/<binding digest>/index.json`. The binding includes
the full loaded NVRTC library digest, CuPy package/cache identity and target
SM. Each request includes the source digest, compiler program name, ordered
final options, header contents and symbol aliases; run tags do not partition images. Blobs and index rows carry digests. First use
uses the existing parallel compiler; background image writes retain its
actual results. Missing or corrupt entries warn and use that same compiler.
Concurrent publishers merge index entries under a process lock.

An unknown shape reads only its own plan filename. It does not enumerate
other shapes' plans. Grid dimensions and floating configuration values are
part of the tag. Composed Noah-MP and legacy radiation units use their
runtime factories during static warming.

CuPy's empty-source NVRTC preprocessing and the device-probe compiler banner
also have persistent metadata. These records contain measured output, not
inferred version strings. Exact options/target/compiler bytes bind empty
preprocessing; loaded compiler bytes bind the banner. The bare subprocess
loads stdlib-only helpers by path. If a standalone preparation package lacks
those helpers, its original measurement path remains available.

These caches are enabled with the existing compile-plan defaults. A cache
hit changes neither a kernel's source nor its arithmetic flags. Component
zero-NVRTC checks do not establish full CLI startup or forecast-word parity;
those require the corresponding forecast receipts.

A shape first encountered with an existing CuPy disk cache can have a partial
automatic image index: requests served before the NVRTC funnel produce no new
compiler result to retain. Removing that CuPy cache can therefore trigger
compilation of those missing requests. Their successful results populate the
index. The missing-image fallback must not be counted as a zero-NVRTC warm
run. Both caches contribute to ordinary warm startup.

External-header invalidation: automatic images now bind complete explicit
include trees by relative filename and file digest, covering macro-selected
and conditional includes. Forced includes and dependencies outside those
trees still warn and use ordinary compilation. The older shipped AOT format
has no external-header binding and declines such requests. Historical AC
measurements above predate this persistent-image change; they do not establish
the new format's complete forecast coverage.

## Persistent images and box provisioning

`WOOF_KERNEL_CACHE` selects the stable cache root (default
`$XDG_CACHE_HOME/woof/kernels`, or `~/.cache/woof/kernels`). Images are shared
across run tags, cycles and shapes. A request retains its source digest,
ordered final compiler options/defines, symbol names, compiler identity and SM.
Dimensions embedded in the source or compiler defines still distinguish images.
The NVRTC library digest and version distinguish compiler builds; cubins need
no driver-version key because no driver JIT produced them. PTX/linking routes
keep their existing compiler path.

CuPy's generated program filename originally included installation paths through
its cache hash. The compile funnel now gives NVRTC a source-derived basename,
so the actual compiler input agrees across installations. Explicit program names
are preserved. Include roots are represented by ordered content snapshots, with
relative filenames, including extensionless C++ headers. This covers guarded
inlined includes, conditional discovery and CCCL/Thrust macro dispatch. Header
roots are immutable during a compiler session, as are its loaded libraries;
restart a process after changing an installed toolkit/header tree. External
computed dependencies that escape those roots fall back with a warning.

To prepare a box kit, warm the intended configuration on each compiler/SM pair,
then export its actual images:

```sh
woof kernels pack /work/kit/kernels-sm120.tar.gz --arch sm_120
# On an Ada box with the intended compiler:
woof kernels pack /work/kit/kernels-sm89.tar.gz --arch sm_89
```

Copy each archive **and its `.sha256` file** with the private box kit. During
bring-up, after installing the pinned compiler environment, run:

```sh
woof kernels seed /work/kit/kernels-sm120.tar.gz
# Or pass a separately retained expected hash:
woof kernels seed /work/kit/kernels-sm89.tar.gz --sha256 EXPECTED_SHA256
```

Pack/seed need no GPU. A pack may contain multiple SMs; `--arch` is repeatable
and omitting it exports every recorded SM. Seeding verifies the archive,
manifest, binding, row and image digests before publishing any entry, then merges
with existing local images under the publisher's process lock. A compiler/SM
mismatch cannot satisfy a runtime request. Damaged runtime images warn and
recompile; damaged packs are refused explicitly, leaving ordinary compilation
available. Compiler metadata is packed too, avoiding empty NVRTC probes on a
new box. `WOOF_KERNEL_PLAN_DIR` can still relocate replay plans independently;
it no longer partitions images or compiler metadata.

The parallel pre-warm inventory includes selected physics generations and both
the declared domain and synthetic-column addressing shapes. Independent CuPy
validator reductions warm concurrently at the column's vertical, surface and
volume sizes. An automatic tile layout can introduce additional addressing
shapes; its actual first run must populate those entries before exporting a
pack qualified for that layout.

Pre-warm publishes completed images before returning its receipt. The receipt
reports image hits, misses, stored, invalid and unbound counts, plus distinct
unbound reasons. A real-size forecast is still needed to demonstrate that the
pre-warm inventory covers every shape-dependent first-step kernel.

The kit can call `tools/kernels/seed-box.sh /work/kit/kernels-*.tar.gz`
after installing its pinned environment. `WOOF_PYTHON` selects that environment's
interpreter; seeding does not acquire a card. Include both sm_120 and sm_89 packs
when the same kit serves Blackwell RTX and Ada boxes.

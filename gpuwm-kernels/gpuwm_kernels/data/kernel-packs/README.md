# GFDL and MSKF prebuilt kernels

These supplements use the existing `gpuwm.kernel-pack/v1` format and contain
unchanged production GFDL CUDA units. They remove the large GFDL NVRTC compile
from cold forecast steps. WRF source and table provenance and the public-domain
notice are in `../gfdleta/PROVENANCE.json` and `../gfdleta/WRF-NOTICE.txt`.
CUDA and math-header notices remain beside the kernel source.

Each filename contains the SHA256 of the compiler binding (`woof.kernel_pack.binding`) of the identity
measured by `woof.kernel_aot.compiler_identity()`: the loaded NVRTC library's SHA256, its package and version, and
CuPy's compile modes. The CuPy release is not part of it since 3.0.18, so a CuPy 14.2 and a 14.3 install of one NVRTC
read the same files; each row binds what CuPy adds to a request. The loader
also verifies the recipe envelope, CUDA source, final arithmetic options, header trees,
architecture, direct-NVRTC filename, and decoded ELF image SHA256. An incompatible
compiler or changed source uses the ordinary compiler path. Explicit
`WOOF_AOT_PACK` selection and `WOOF_AOT=off` keep their existing meaning.

Included compiler environments use NVRTC 12.9.86 and 13.4.92 (recorded with CuPy 14.2.0)
(13.2.51 and 13.4.59 were retired in 3.0.8 for the first-run images below: no
supported extra resolves them on a fresh install). Each supplement holds fast and WRF-exact recipes for these
units:

- `gfdleta_column`
- `gfdleta_co2_init`
- `gfdleta_table_runtime`
- `gfdleta_tables`
- `gfdleta_init`

WRF-exact recipes are held for both referee glibc generations: the published
glibc 2.39 binding (the default) and `GPUWM_WRF_GLIBC=2.43` (any 2.41+), the
pinned native referees the ra99 paper packets were captured on. The generation
changes the `gfdleta_column` and `gfdleta_co2_init` sources only; the other
units are held once. This opt-in does not change fast arithmetic.

Targets are sm_89, sm_90, sm_100 and sm_120: 48 verified images per compiler.
Every image is bound to the exact unit source, including the shared headers,
so any edit to a GFDL unit or a header it includes (comments too) needs the
packs rebuilt in the same change. `tests/test_kernel_aot.py` fails on a stale
pack.
The supplement extends a matching general family pack. It remains usable when
the general pack was built with another compiler patch. It never substitutes
one compiler's image for another's.

To rebuild, run in each exact pinned CuPy/NVRTC environment from the repository
root:

```
python tools/build_gfdleta_pack.py --work /path/to/owned-build --workers 4
```

The build uses independent CPU compiler processes without a CUDA context.
Its work directory retains compiler-bound source catalogs and `build.json`.
No physics arithmetic or runtime launch operands are changed by this pack.

## Exact compiler-profile startup pack

Retired in 3.0.8 (see above):
`compiler-388c55c2867d88c18634940c29e5552d09a1d14339d66f2fe6e2dc382d7fffae.json.xz`
added the generated startup requests for the CuPy 14.2.0 / NVRTC 13.4.59
environment. It contains 808 images: 192 final raw requests and 10 direct
requests, each for sm_89/sm_90/sm_100/sm_120. Its compressed size is 11,961,792
bytes and SHA256 is
`74ce6b190f4aeb5077678145338f38274ddede1ebdbf5683cbbaa477cc108b41`.
The matching GFDL supplement contributes another 40 rows. Other compiler
profiles retain their family pack and GFDL supplement selection.

Default selection prefers the exact compiler-profile pack before the older
family pack. The process compiler funnel checks final raw requests against it
before submitting work. Include-tree hashes bind generated CuPy/CCCL headers;
escaped linker pragma strings are not mistaken for absolute include paths.
Successful and refused tree snapshots are memoized for the compiler session,
keyed by the complete ordered set of include roots. A new process checks header
bytes again. No unbound image is served or retained. CuPy MIT and CCCL notices
are in the repository's `NOTICE` and `licenses/` directory.

The build catalog comes from the stock Jan00 30 km 99/99 configuration's
preparation and synthetic-column startup inventory. Offline builds use eight
CPU workers without a CUDA context. Only exact final raw and direct requests
are retained: all 192 sm_120 raw images and their name mappings match ordinary
compilation byte for byte. The lane evidence retains `inventory-recipes.json.xz`,
`build_profile.py`, `publish_profile.py`, `profile-build.json`, and
`profile-audit.json` under `evidence/port-ra99-gfdl/skeptic2/cold-fix/`.

A single whole installed-wheel forecast with empty private CuPy, driver and
kernel-plan caches completed 60 real Jan00 steps. With two workers, the cold
first step took 3.056 s (previously 318.542 s), and the whole CLI benchmark took
24.390 s. The three final Rust map PNGs match the prior run byte for byte.
This pack changes compiler scheduling and image delivery only.

# First-run images for each extra's fresh resolve

`firstrun-<compiler binding digest>.json.xz` holds, for one NVRTC build and the CuPy 14.2 and 14.3 installs of it,
the images the documented first runs request that the identity's other
shipped packs do not serve, recorded in a fresh install of each compiler: the
PyTorch check (`--steps 1,6`, PyTorch installs), `woof sensitivity` on
storm32-radstep (6 steps exact, held switches with host checkpoints, the
derivative-only options), on a real 3 km start (`--wrfinput`, exact and held)
and on the LES case, `woof run` on a real 3 km start (default suite and
SA-TKE-EDMF with GFS SAS), and `woof go` on 3 km domains with the
`woof domain` default suite, TEMPO and the HRRR suite. It
rides the unit-family route above, with the same checks. The 13.4.92 and 12.9.86 files, the 13.4.92 compiler pack and
the GFDL and MSKF packs are in this folder; the 13.2.86 and 12.8.93 files are in gpuwm-kernels-startup (the loader looks
for each compiler-bound file in both companions), so each wheel stays under PyPI's 100,000,000 byte file limit. Since 3.0.18 each file is bound to its NVRTC build, not the CuPy release, and
holds the requests of a CuPy 14.2 and a CuPy 14.3 install of it: 14.3 adds its header folders after its cached route, so
its requests are rows of their own at the final NVRTC request, and an image both releases compile alike is stored once
(or, where a shipped pack loaded beside it holds it, named by digest). These files, the whole packs and the 13.4.92
compiler pack hold their images in groups (`gpuwm.kernel-pack/v2`, docs/kernel_packs.md), about half the bytes of images
compressed one by one. A wheel file holds a share of its whole pack: every request of the default doors first (`--first`, their recordings
under the CuPy release a fresh install resolves, 14.3; what CuPy 14.2 asks for is in the whole packs, the release files; `tools/firstrun_doors.json` lists them and
`tests/test_kernel_pack_fresh_resolve.py` checks the shipped packs hold them alone), then the PyTorch check's requests
by build compile seconds per byte, up to `--max-bytes`; the whole pack, which a first run fetches from the
release's assets, holds them all:

| NVRTC | bytes | default doors held whole |
|---|---|---|
| 13.4.92 | 33,889,860 | woof go: 12 and 9 km from GFS, 4, 3 and 1 km from HRRR, a 3-1 km nest, a restart, the README quickstart |
| 13.2.86 | 45,189,376 | woof go: 12 km from GFS, 3 km from HRRR |
| 12.9.86 | 34,820,540 | woof go: 12 and 9 km from GFS, 4, 3 and 1 km from HRRR, a 3-1 km nest, a restart, the README quickstart |
| 12.8.93 | 46,995,728 | woof go: 12 km from GFS, 3 km from HRRR |

`woof go` runs what `woof domain` writes for that spacing and source, nothing else set; from HRRR it starts with
HRRR's own vertical motion and particle numbers. `woof run --wrfinput` is a real 3 km case. The woof recordings were
made in fresh installs on a card of 96 GB, with CuPy 14.2.0 and 14.3.0, and include what the pre-warm process and the
helper processes ask for. `tools/release/cut/first_use_doors.json` names the first runs a release replays on its own
wheels, and `tools/release/cut/door_compiles.py` refuses the release when one of them compiles a kernel that file does
not allow. The MYNN boundary layer, the acoustic step, the advection and the boundary relaxation are compiled for the
number of columns a card takes at once, so a domain of another size still compiles those few kernels at its first run.
Rows whose source nothing in the tree composes any more leave every pack: `tools/kernel_pack_sources.py --prune`, below.
The manifest names the kernel unit of each
request whose source is a unit's plain source, and the same test fails when the tree's source of a door unit no
longer makes the listed request: re-record the doors and rebuild every pack that holds the unit (in 3.0.8 the
HAILCAST column workspace changed `hail.cu`, whose images sat in the 13.4.92 compiler-profile pack, the CUDA 12
family pack, the shares and the whole packs). Only the whole packs hold the TEMPO driver
(its headers include `../glibc_flt64.cuh`, bound by bytes since 3.0.8); add
requests to a whole pack with `--base-pack` (its images are kept, only what it
lacks compiles).

The whole pack of each identity is a release asset beside the bridges bundle,
`gpuwm-kernel-images-v<version>-<first 16 of the compiler binding digest>.json.xz`,
pinned by size and SHA-256 in `kernel-image-pins.json` here. `woof.kernel_images`
fetches it on first use into `<CuPy kernel cache>/gpuwm-kernel-images/` from the
release's download URL, or from `WOOF_BRIDGE_ASSET_URL_BASE` (another URL, or a
local folder or `file://` URL holding the file, read in place), and it then
stands in for the trimmed file with the same checks. Missing, offline or not
matching its pin, one line says so and the trimmed file serves. Build the whole
packs with `tools/build_firstrun_pack.py` without `--max-bytes`, then name and
pin them with `python tools/build_kernel_image_bundles.py --out DIR PACK...`;
DIR's files are uploaded with the release's other assets.

PyTorch pins its own NVRTC, so the extras with PyTorch never resolve the
compiler the general packs were built with, and a pin on woof's side would
make the pair unresolvable or break the pytorch.org route. A fresh resolve on
Linux x86_64 from PyPI gave (`tests/test_kernel_pack_fresh_resolve.py` holds
the measured identities):

| extras | NVRTC | other packs for it |
|---|---|---|
| `gpu-cu13` | 13.4.92 | startup profile, GFDL, MSKF |
| `gpu-cu13,torch` (torch 2.15.0) | 13.2.86 | none |
| `gpu-cu12` | 12.9.86 | `kernel-pack-cuda12.json`, GFDL, MSKF |
| `gpu-cu12,torch-cu12` (torch 2.10.0+cu128) | 12.8.93 | none |

A row holds the digest of its source, not the source. `tools/kernel_pack_sources.json` names, for each digest the
shipped packs hold, the call in this tree that composes that source, and `tests/test_kernel_pack_sources.py` runs the
calls and fails on a row none of them makes, and on a row whose image no pack loaded beside it holds. After a kernel
source edit, drop the rows it left behind; after a rebuild, name the new sources' calls. Name
a release's whole packs too (`--pack`): they lose the same sources and take over any image only a dropped row held:

```
python tools/kernel_pack_sources.py --prune [--pack WHOLE_PACK...]
python tools/kernel_pack_sources.py --write [--recordings rec-*.json]
```

Requests whose headers the loader cannot bind, or routes the pack does not
serve, compile at first use as before. Rebuild in each environment after a
kernel source edit, from the repository root:

```
WOOF_AOT_RECORD=$PWD/rec-{pid}.json python -m woof.ad.torch.check --case storm32-radstep --steps 1
WOOF_AOT_RECORD=$PWD/rec-{pid}.json woof run --wrfinput DIR --run-seconds 3600 --outdir out
python tools/build_firstrun_pack.py --recordings rec-*.json --workers 8
```

# MSKF prebuilt kernels

`mskf-<compiler digest>.json.xz` holds the production MSKF cumulus unit
(`cu_physics = 11`, woof/core/mskf.py) as the forecast requests it: with
aerosol and without (`GPUWM_MSKF_NO_AEROSOL` for `aercu_opt = 0`), each in fast
numerics with and without the closed heat budget, and in strict numerics, on
sm_89, sm_90, sm_100 and sm_120. That is 24 images per compiler, for NVRTC
12.9.86 and 13.4.92; the requests are direct ones, the same for CuPy 14.2 and
14.3. Without it the unit compiled on one core inside the first forecast step.

Rebuild in each pinned CuPy/NVRTC environment from the repository root:

```
python tools/build_gfdleta_pack.py --family mskf --work /path/to/owned-build --workers 8
```

The loader reads every family listed in `woof.kernel_aot.UNIT_PACK_FAMILIES`
with the same identity, source, option and image checks as the GFDL pack.

## WRF 4.7.1 shallow kernels

`compiler-d23cf3f6249b07d9f6b5b535bce7c23aa0a4205ee59aa9150e2262aaf8972ec8.json.xz`
contains the production GRIMS, NSCV and Deng requests for CuPy 14.2.0 /
NVRTC 13.4.92. Six fast/strict recipes give 24 images for sm_89, sm_90,
sm_100 and sm_120. The production loader records the actual source and
final options before checking its persistent image cache:

```
python tools/shallow_wrf471_frames.py frames-fast.json --recipes requests-fast.json
GPUWM_WRF_EXACT=1 python tools/shallow_wrf471_frames.py frames-strict.json --recipes requests-strict.json
python tools/build_kernel_aot.py --recipes requests-fast.json requests-strict.json --output gpuwm-kernels/gpuwm_kernels/data/kernel-packs/compiler-d23cf3f6249b07d9f6b5b535bce7c23aa0a4205ee59aa9150e2262aaf8972ec8.json.xz --workers 4
python tools/shallow_wrf471_aot_check.py
GPUWM_WRF_EXACT=1 python tools/shallow_wrf471_aot_check.py
```

The last two commands load each image into the CUDA driver with an empty
private CuPy cache and refuse any kernel JIT fallback. Other compiler
builds keep the normal parallel prewarm path. Compiler identity, source,
options and image digests are checked by the common pack loader.

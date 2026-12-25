"""Build RCON's lookup tables from WRF's own source on this machine.

``mp_physics = 29`` reads one stream, ``rcon-wrf471-tables.bin``: the 32 tables
WRF v4.7.1's ``rcon_init`` leaves in memory.  WRF has no file of them to
download, so the tables are computed where they are needed: the public WRF
source by size and SHA-256, a small Fortran program that calls ``rcon_init`` and
writes what it filled, and the pinned scalar math library that makes the result
the same on every machine.  The stream is held to the pin
:data:`woof.core.rcon.TABLE_SHA256` before it is installed; other bytes are
refused.

WRF splits the three long loops over its MPI ranks.  The build runs one process
per share instead, and joins them: an element outside a process's share is zero
in that process's file, so the shares combine with a bitwise or.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from woof.core.rcon import TABLE_BYTES, TABLE_FILENAME, TABLE_SHA256, table_root
from woof.core.thompson_contract import TableAsset, validate_table_assets
from woof.table_assets import TableAssetError, classify_assets, fetch_asset_from_url, hold_tables

RCON_TABLE_ASSET = TableAsset(TABLE_FILENAME, TABLE_BYTES, TABLE_SHA256)
WRF_SOURCE = "https://raw.githubusercontent.com/wrf-model/WRF/v4.7.1/"
#: Each file by its address: the WRF source and the static table it reads, then
#: Ubuntu 24.04's math and Fortran libraries from the archive that keeps every
#: published version.  glibc 2.43's exp and pow give other last bits.
SOURCES = (
    (WRF_SOURCE + "phys/", TableAsset("module_mp_rcon.F", 238940,
     "8687d09ae75fdb1302cc545e6b171294d24f88c029790aa1396892635f98eb5f")),
    (WRF_SOURCE + "phys/", TableAsset("module_mp_radar.F", 25163,
     "ca069a12cc149313456fa8ee08a827e0f542768b66ff6c1ece95a40ab208fb88")),
    (WRF_SOURCE + "run/", TableAsset("CCN_ACTIVATE.BIN", 35288,
     "f2b8d3916560f9046f89f8ac5f32c5292a1800498fd75301e422f147c82a3dbd")),
    ("https://launchpadlibrarian.net/887572799/", TableAsset(
        "libc6_2.39-0ubuntu8.13_amd64.deb", 3265412,
        "e6fe66bfd5bbb40043020611458689937464965f928832128bb952deb6c4e37f")),
    ("https://launchpadlibrarian.net/843554445/", TableAsset(
        "libgfortran5_14.2.0-4ubuntu2~24.04.1_amd64.deb", 916316,
        "2b05896c477275ad3473bb63a5ac5a5b8a7e4a6ad6ed7cb23c442ccd1abc28f5")),
    ("https://launchpadlibrarian.net/843554458/", TableAsset(
        "libquadmath0_14.2.0-4ubuntu2~24.04.1_amd64.deb", 153316,
        "dc8f0ca542e09d662f29370c8393c016440dd4bc5c996c5fcc19f632b63ce3b0")),
    ("https://launchpadlibrarian.net/843554443/", TableAsset(
        "libgcc-s1_14.2.0-4ubuntu2~24.04.1_amd64.deb", 78392,
        "aa7fadbe33b78bcf99885318040601c550c208929565b179891d9a3cc2aa68cd")),
)
#: At most this many shares: each holds the whole 381 MB set in memory and on disk.
MAX_SHARES = 8

BUILD_SCRIPT = r'''#!/usr/bin/env bash
set -euo pipefail
cd "$1"
shares=$2
export OMP_NUM_THREADS=1
mkdir runtime libs
for package in sources/*.deb; do dpkg-deb -x "$package" runtime; done
for name in libm.so.6 libc.so.6 libgfortran.so.5 libquadmath.so.0 libgcc_s.so.1 ld-linux-x86-64.so.2; do
  ln -s "$(find "$PWD/runtime" -name "$name" | head -1)" "libs/$name"
done
ln -s libm.so.6 libs/libm.so
ln -s libgfortran.so.5 libs/libgfortran.so
ln -s libquadmath.so.0 libs/libquadmath.so
flags=(-O2 -w -fno-tree-vectorize -fallow-argument-mismatch -ffree-form -ffree-line-length-none -fconvert=big-endian)
gfortran -c "${flags[@]}" stub_wrf.F90
gfortran -c "${flags[@]}" sources/module_mp_radar.F -o module_mp_radar.o
gfortran -c "${flags[@]}" -cpp -DDM_PARALLEL sources/module_mp_rcon.F -o module_mp_rcon.o
gfortran -c "${flags[@]}" generate_rcon_tables.F90
gfortran "${flags[@]}" -Llibs -o generate ./*.o
pids=()
for ((share = 0; share < shares; share++)); do
  mkdir "share-$share"
  ln -s ../sources/CCN_ACTIVATE.BIN "share-$share/CCN_ACTIVATE.BIN"
  ( cd "share-$share" && RCON_TABLE_SLICE=$share RCON_TABLE_SLICES=$shares \
      nice -n 10 ../libs/ld-linux-x86-64.so.2 --library-path ../libs ../generate ) &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
'''


def why_not_here() -> str | None:
    """What this machine lacks to build the tables, or None."""
    from woof.thompson_density_tables import linux_build_gap
    return linux_build_gap()


def join_shares(files: list[Path]) -> np.ndarray:
    """The shares' streams as one: each element is zero in all files but its own."""
    joined = np.fromfile(files[0], np.uint64)
    for path in files[1:]:
        share = np.fromfile(path, np.uint64)
        if share.size != joined.size:
            raise TableAssetError(f"{path} has {share.nbytes} bytes, {files[0]} has {joined.nbytes}")
        np.bitwise_or(joined, share, out=joined)
    return joined


def build_rcon_tables(work: Path, log_path: Path) -> Path:
    """Compute the stream in ``work``, a new folder this call owns."""
    from woof.thompson_density_tables import linux_build_command
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=False)
    script = work / "build.sh"
    script.write_text(BUILD_SCRIPT, encoding="utf-8", newline="\n")
    shares = max(1, min(os.cpu_count() or 1, MAX_SHARES))
    command = linux_build_command(script, work, shares, "The RCON table build")
    for base, asset in SOURCES:
        fetch_asset_from_url(work / "sources", asset, base + asset.filename)
    for harness in (Path(__file__).parent / "data/rcon/table-build").glob("*.F90"):
        (work / harness.name).write_bytes(harness.read_bytes().replace(b"\r\n", b"\n"))
    print(f"woof: building RCON's lookup tables from WRF's source on {shares} processors; "
          "this happens once and takes a few minutes", file=sys.stderr, flush=True)
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=7200)
    except (OSError, subprocess.SubprocessError) as error:
        raise TableAssetError(f"the RCON table build failed: {error}") from error
    log_path.write_text(done.stdout + done.stderr, encoding="utf-8")
    if done.returncode:
        raise TableAssetError(f"the RCON table build stopped with code {done.returncode}; see {log_path}")
    joined = join_shares([work / f"share-{share}" / TABLE_FILENAME for share in range(shares)])
    joined.tofile(work / TABLE_FILENAME)
    validate_table_assets(work, (RCON_TABLE_ASSET,))
    return work / TABLE_FILENAME


def ensure_rcon_tables(root=None) -> Path:
    """The folder with the verified stream, built there when it is missing."""
    root = Path(root or table_root())
    with hold_tables(root):
        _valid, invalid, absent = classify_assets(root, (RCON_TABLE_ASSET,))
        if invalid:
            raise TableAssetError("the RCON table folder holds other bytes, kept as they are: "
                                  + "; ".join(invalid))
        if absent:
            root.mkdir(parents=True, exist_ok=True)
            work = root / f".rcon-build-{os.getpid()}"
            try:
                os.replace(build_rcon_tables(work, root / "rcon-build.log"), root / TABLE_FILENAME)
            finally:
                shutil.rmtree(work, ignore_errors=True)
    return root

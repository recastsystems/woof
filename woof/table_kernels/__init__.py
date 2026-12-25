"""The Thompson lookup tables, made on the card to the exact bytes WRF writes.

WRF's ``thompson_init`` integrates its rain, snow, graupel and freezing tables the first time it runs,
on one processor core, and writes them to files.  WOOF-ArWen holds those files to size and SHA-256 pins, so
until 3.0.20 a machine without them downloaded them (the HRRR set, 346 MB) or compiled WRF's Fortran
and integrated for up to three quarters of an hour (the hail-aware set of ``mp_physics = 38``, 980 MB).

``thompson_tables.cuh`` is that integration, statement for statement, with glibc's own ``exp``, ``log``
and ``pow`` (``glibc_libm64.cuh``), so the card's files are the pinned files, bit for bit.  Whoever asks
for them still checks the pins and falls back to the older ways when a byte differs or no card answers.
"""
from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

FOLDER = Path(__file__).parent
#: Without fused products every sum is the Fortran's; the library functions fuse explicitly.  The marker
#: keeps that in fast numerics too (woof.numerics): these are input files, not a forecast's arithmetic.
OPTIONS = ("-std=c++17", "--fmad=false", "-DGPUWM_PREPARATION_IDENTITY=1")
#: set name -> the compile switch and the snow and graupel axis lengths
SETS = {"wrf_39_noaa": ("TT_FORK", 28, 1), "wrf_461_hail": ("TT_HAIL", 37, 9),
        # neither switch: v4.6.1's mp_physics 8 and 28 set, held to its own pins
        # (woof.core.thompson_contract.CARD_TABLE_ASSETS), not to WRF's
        "wrf_461": ("TT_CLASSIC", 37, 1)}


#: The rain-snow table built with the snow moment the scheme steps with: snow axis -> the compile switch, and the
#: SHA-256 of its twelve records one after the other (little-endian binary64, first index fastest).
SNOW_MOMENT_SETS = {37: ("TT_CLASSIC", "51ce357821eff46148ae015c23c503678a988f44ca12fff9d0d8377876dc8aa9"),
                    28: ("TT_FORK", "bcb8cb8a9aeb4e72b94290dd3d67c018d23965cbeee3a9bf09b84d4f5ecf6d4c")}


def rain_snow(axis: int):
    """The twelve rain-snow arrays (Fortran order, on the current card) for a snow axis of 37 or 28 contents.

    THE BREAKAGE THIS PREVENTS: WRF's qr_acr_qs takes snow's second moment from its mass through a fit meant for
    another mass law, while every step takes it straight. Rain and snow then collect each other 14 per cent too fast
    between 0 and -2.5 C, 5 per cent at -10 C, and make 24 and 7 per cent too much graupel. NCAR/TEMPO v3.3.0 ships
    the table with the moment put right, and MPAS-A 8.4.2 has WRF's lines.
    There is no file: a table in a user's folder is always WRF's own.
    """
    import cupy as cp

    switch, digest = SNOW_MOMENT_SETS[axis]
    code, options = source(), (*OPTIONS, f"-D{switch}=1", "-DTT_SNOW_MOMENT=1")
    module = cp.RawModule(code=code, options=options)
    from woof.certify.kernel_manifest import record_module
    record_module(f"woof.table_kernels:rain_snow_{axis}", source=code, options=options, module=module)

    def run(kernel, threads, *args):
        module.get_function(kernel)(((threads + 63) // 64,), (64,), args)
        cp.cuda.get_current_stream().synchronize()

    size = cp.zeros(1, cp.int64)
    run("tt_constant_bytes", 1, size)
    constants = cp.zeros(int(size[0]), cp.uint8)
    run("tt_constants", 1, constants)
    rain, snow = cp.empty(100 * 1369, cp.float64), cp.empty(100 * 9 * axis, cp.float64)
    run("tt_rain_bins", 1369, constants, rain)
    run("tt_snow_bins", 9 * axis, constants, snow)
    cells, at_once = 9 * axis, 128
    table = cp.empty((12, 1369, cells), cp.float64)
    out = cp.empty(12 * cells * at_once, cp.float64)
    for first in range(0, 1369, at_once):
        count = min(at_once, 1369 - first)
        run("tt_rain_snow", cells * count, constants, snow, rain, np.int64(first), np.int64(count), out)
        table[:, first:first + count] = out[:12 * cells * count].reshape(12, count, cells)
    import hashlib
    made = hashlib.sha256(table.get()).hexdigest()
    if made != digest:
        raise RuntimeError(f"the rain-snow table this card made is not the known one ({made}, expected {digest})")
    return tuple(record.ravel().reshape((axis, 9, 37, 37), order="F") for record in table)


def source() -> str:
    text = (FOLDER / "thompson.cu").read_text(encoding="utf-8")
    for name in ("glibc_libm64.cuh", "thompson_tables.cuh"):
        text = text.replace(f'#include "{name}"\n', (FOLDER / name).read_text(encoding="utf-8"))
    return text


class _File:
    """One WRF sequential file, written a slice at a time: (bytes, values, bytes) for each record."""

    def __init__(self, path: Path, records):
        self.path, self.starts, at = path, [], 0
        self.count = [record.values for record in records]
        with path.open("wb") as stream:
            for count in self.count:
                marker = struct.pack("<i", 8 * count)
                stream.seek(at)
                stream.write(marker)
                stream.seek(at + 4 + 8 * count)
                stream.write(marker)
                self.starts.append(at + 4)
                at += 8 + 8 * count
        self.stream = path.open("r+b")

    def put(self, first_record, offset, block):
        """``block[q]`` goes to record ``first_record + q`` from value ``offset`` on."""
        for q, values in enumerate(block):
            self.stream.seek(self.starts[first_record + q] + 8 * offset)
            self.stream.write(np.ascontiguousarray(values))

    def close(self):
        self.stream.close()


def build(name: str, folder) -> tuple[Path, ...]:
    """Write the complete ``name`` set into ``folder`` on the current card; the caller checks the pins."""
    import cupy as cp

    from woof.core.thompson_contract import AUXILIARY_TABLE_FILE, AUXILIARY_TABLE_RECORDS, TABLE_SETS_BY_VERSION

    switch, axis, densities = SETS[name]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    code, options = source(), (*OPTIONS, f"-D{switch}=1")
    module = cp.RawModule(code=code, options=options)
    # the kernel manifest names every module a process compiled, with the source and options it was given
    from woof.certify.kernel_manifest import record_module
    record_module(f"woof.table_kernels:{name}", source=code, options=options, module=module)

    def run(kernel, threads, *args):
        module.get_function(kernel)(((threads + 63) // 64,), (64,), args)
        # one launch at a time, so a card that also draws a screen is never held for long
        cp.cuda.get_current_stream().synchronize()

    size = cp.zeros(1, cp.int64)
    run("tt_constant_bytes", 1, size)
    constants = cp.zeros(int(size[0]), cp.uint8)
    run("tt_constants", 1, constants)

    def bins(kernel, cells):
        out = cp.empty(100 * cells, cp.float64)
        run(kernel, cells, constants, out)
        return out

    rain, snow = bins("tt_rain_bins", 1369), bins("tt_snow_bins", 9 * axis)
    graupel, cloud = bins("tt_graupel_bins", densities * axis * axis), bins("tt_cloud_bins", 3700)
    warm, cold = cp.empty(100 * 2475, cp.float64), cp.empty(100 * 2475, cp.float64)
    run("tt_freeze_chance", 2475, constants, warm, cold)

    def sweep(target, first_record, kernel, records, cells, steps, at_once, *arrays):
        out = cp.empty(records * cells * min(at_once, steps), cp.float64)
        for first in range(0, steps, at_once):
            count = min(at_once, steps - first)
            run(kernel, cells * count, constants, *arrays, np.int64(first), np.int64(count), out)
            block = out[:records * cells * count].reshape(records, -1).get()
            target.put(first_record, first * cells, block)

    written = []
    for filename, records in TABLE_SETS_BY_VERSION[name][0].items():
        target = _File(folder / filename, records)
        if filename.startswith("qr_acr_qg"):
            sweep(target, 0, "tt_rain_graupel", len(records), densities * axis * axis, 1369,
                  16 if densities > 1 else 128, graupel, rain)
        elif filename.startswith("qr_acr_qs"):
            sweep(target, 0, "tt_rain_snow", 12, 9 * axis, 1369, 128, snow, rain)
        else:
            sweep(target, 0, "tt_freeze_rain_cells", 4, 1369, 2475, 495, rain, warm)
            sweep(target, 4, "tt_freeze_cloud_cells", 2, 3700, 2475, 495, cloud, cold)
        target.close()
        written.append(target.path)
    target = _File(folder / AUXILIARY_TABLE_FILE, AUXILIARY_TABLE_RECORDS)
    for first, kernel, records, cells, arrays in (
            (0, "tt_ice_cells", 3, 3520, ()), (3, "tt_capture_cells", 2, 10000, ()),
            (5, "tt_drop_cells", 2, 370000, (cloud,))):
        out = cp.empty(records * cells, cp.float64)
        run(kernel, min(cells, 10000), constants, *arrays, out)
        target.put(first, 0, out.reshape(records, -1).get())
    target.close()
    return (*written, target.path)


def build_in_child(name: str, folder, *, timeout: float = 900.0) -> str | None:
    """:func:`build` in a process of its own, so the caller keeps no card memory; None, or why it failed."""
    from woof.local_gpu import no_local_gpu

    if no_local_gpu():
        return "this machine has no card to use"
    try:
        done = subprocess.run([sys.executable, "-m", "woof.table_kernels", name, str(folder)],
                              capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as error:
        return f"{type(error).__name__}: {error}"
    if done.returncode == 0:
        return None
    lines = [line for line in (done.stderr or done.stdout).splitlines() if line.strip()]
    return lines[-1] if lines else f"exit {done.returncode}"


__all__ = ["OPTIONS", "SETS", "SNOW_MOMENT_SETS", "build", "build_in_child", "rain_snow", "source"]

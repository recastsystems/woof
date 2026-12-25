"""A moving fine region on the MPAS suite route: the move hooks of ``runtime_v842``.

The WOOF-ArWen route's moving hooks live in its one-card class executor
(``woof.hex.drivers.fullstep_lts_forecast_v841``).  This module gives the MPAS-A v8.4.2 suite route
(``--physics-backend mpasphys``, and the RRFS fork's suite through the same route) the same five
hooks, driven by the same ``WOOF_HEX_MOVING_*`` switches the moving controller sets
(``woof.hex.moving_run``), so ``woof hex moving run`` and ``moving fixed`` work unchanged:

* **stop request** -- at every history frame (``--history-every-minutes`` of model time from the case
  start) the forecast writes a tracker frame, tells the controller (``woof.hex.moving_control``) and
  leaves its step loop when asked to stop there;
* **carrier export** -- the dycore state and the native pools' physics state, persistent scheme state
  included, are sealed in one carrier (``WOOF_HEX_MOVING_CHECKPOINT_OUT``, and recovery seals);
* **remapped resume** -- the next member continues from the carrier: the atmosphere through the same
  conservative, balanced remap as the WOOF-ArWen route (``woof.hex.moving_state.remap_atmosphere``), every
  carried physics field through the same overlap operator (atmospheric fields in physical height,
  surface and soil state from one coherent donor column of the same land/water/ice role);
* **clock offset** -- a resumed segment is a native MPAS restart at the carrier's valid time
  (``config_start_time``, ``config_do_restart``), so its physics initialises as MPAS restarts it and a
  move does not reset convection, PBL or land memory;
* **post-move shock series** -- max |dpsfc/dt| and max |w| after every step (``WOOF_HEX_MOVING_SHOCK``).

Which fields are carried is read from the Registry, never listed by scheme: every cell field of a
physics pool that is in the restart stream (what MPAS itself needs to continue), plus the single-level
time-dependent diagnostics (so output across a move stays continuous), less the lower-boundary
geography each member brings from its own static and init.  With no ``WOOF_HEX_MOVING_*`` switch set
nothing here is imported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

SCHEMA = "gpuwm-hex.moving-boundary-mpas/v1"
TIME_FORMAT = "%Y-%m-%d_%H:%M:%S"
STATE_FIELDS = ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
SAVED_FIELDS = ("theta_m", "exner", "density_perturbation", "rho_theta_perturbation",
                "pressure_perturbation", "normal_velocity", "vertical_velocity")

#: Pools the dycore owns (state, its diagnostics and tendencies) or that hold geometry: never carried as
#: physics.  The dycore's own state crosses a move through the atmospheric remap.
DYCORE_POOLS = frozenset(("mesh", "state", "diag", "tend", "lbc", "halo_scratch"))
#: Dycore-pool fields that are physics memory: the lagged microphysics heating (restart state,
#: mpas_atm_time_integration.F:4436-4437).
CARRIED_DYCORE_FIELDS = frozenset({("tend", "rt_diabatic_tend")})
#: Lower-boundary data each member brings from its own static and init (Registry.xml sfc_input): the
#: geography of the new mesh, never the old mesh's.
GEOGRAPHY = frozenset((
    "isltyp", "ivgtyp", "lu_index", "landmask", "soilcat_top", "soilcat_bot", "shdmin", "shdmax", "snoalb",
    "ter", "albedo12m", "greenfrac", "dzs", "sfc_albbck", "sst", "tmn", "vegfra", "seaice", "xice", "xland",
    "var2d", "con", "oa1", "oa2", "oa3", "oa4", "ol1", "ol2", "ol3", "ol4", "isice_lu", "iswater_lu",
    "mminlu", "lakemask"))
#: Vertical axes remapped in physical height; any other leading axis (soil, ozone, lags) is horizontal.
LAYER_AXIS, INTERFACE_AXIS = "nVertLevels", "nVertLevelsP1"
#: Zonal/meridional pairs carried as one earth-Cartesian vector (moving_physics.carry_horizontal_vector).
VECTOR_PAIRS = (("rucuten", "rvcuten"), ("rublten", "rvblten"), ("rubldiff", "rvbldiff"),
                ("dtaux3d", "dtauy3d"), ("tend_uzonal", "tend_umerid"))
#: Run totals of what crossed a surface per unit area: a move conserves them, so a new cell holds the area mean of
#: the old cells it covers.  Each row names its bucket counter and the bucket size it counts (None: no bucket).
#: THE BREAKAGE THIS PREVENTS (a 3 km region moved 2 degrees over 24 h of MRMS rain, 27 Sep 2024): with one donor cell's
#: total copied, a coarse cell took the total of one 3 km cell inside it.  The rain of the run so far changed by 0.30 %
#: at the move, and single cells took totals up to 148 mm off.
ACCUMULATED = {"rainnc": ("i_rainnc", "config_bucket_rainnc"), "rainc": ("i_rainc", "config_bucket_rainc"),
               "snownc": None, "graupelnc": None, "frainnc": None,
               **{f"ac{band}{way}{where}{sky}": (f"i_ac{band}{way}{where}{sky}", "config_bucket_radt")
                  for band in ("sw", "lw") for way in ("dn", "up") for where in ("t", "b") for sky in ("", "c")}}
#: The skin and mixed-layer temperatures of open water, all measured from the cell's own SST.
WATER_SKIN = (("sfc_input", "skintemp"), ("diag_physics", "sstsk"), ("diag_physics", "t_oml"),
              ("diag_physics", "t_oml_initial"), ("diag_physics", "t_oml_200m_initial"))
#: Words a part-ice cell stores as the mean of its ice and its open water, and the value the seaice drivers give the
#: water.  The next step takes the mean apart with the cell's ice share (RRFS-MPAS mpas_atmphys_driver_seaice.F:436-442).
ICE_MEANS = (("sfc_albedo", 0.08), ("sfc_emiss", 0.98))
#: The land or sea-ice column of a cell in sfc_input: skin, soil or ice, and snow (start_ground).
GROUND = ("skintemp", "tslb", "smois", "sh2o", "snow", "snowh", "snowc")
#: Surface roles a coherent donor column keeps (moving_physics.LAND_CATEGORIES on MPAS's names).
CATEGORY_FIELDS = ("xland", "xice", "isltyp", "ivgtyp")


# --------------------------------------------------------------------------- the carried field set

def _has_time(layout, row) -> bool:
    element = layout.root.find(f"./var_struct[@name='{row['pool']}']/*[@name='{row['name']}']")
    return element is not None and "Time" in element.get("dimensions", "").split()


def stream_members(layout, name: str) -> set[str]:
    """Registry names a stream reads or writes, packages and nested streams expanded (Registry.xml:498-1351)."""
    definitions = {s.get("name"): s for s in layout.root.findall("./streams/stream")}
    members: set[str] = set()

    def include(stream, seen):
        for item in stream:
            if not layout.enabled(item):
                continue
            if item.tag in ("var", "var_array"):
                members.add(item.get("name"))
            elif item.tag == "var_struct":
                members.update(f["name"] for f in layout.fields if f["pool"] == item.get("name"))
            elif item.tag == "stream" and item.get("name") not in seen:
                include(definitions[item.get("name")], seen | {item.get("name")})

    if name in definitions:
        include(definitions[name], {name})
    return members


def carried_rows(layout) -> list[dict[str, Any]]:
    """The physics fields a move carries, from the Registry (see the module docstring)."""
    restart = stream_members(layout, "restart")
    rows = []
    for row in layout.fields:
        dims = row["dimensions"]
        if (not dims or dims[-1] != "nCells" or row["kind"] == "character" or row.get("components")
                or any(n == 0 for n in row["shape"])):
            continue
        if (row["pool"], row["name"]) in CARRIED_DYCORE_FIELDS:
            rows.append(row)
            continue
        if row["pool"] in DYCORE_POOLS or row["name"] in GEOGRAPHY:
            continue
        if row["name"] in restart or (len(dims) == 1 and _has_time(layout, row)):
            rows.append(row)
    return rows


def _key(row, level: int) -> str:
    return f"{row['pool']}.{row['name']}.{level}"


# --------------------------------------------------------------------------- carrier I/O

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


#: The block the seal digests on its own besides the whole file (receipt ``block_bytes`` / ``block_sha256``).
SEAL_BLOCK_BYTES = 64 << 20


def parallel_read_on() -> bool:
    """``WOOF_HEX_CARRIER_PARALLEL_READ=0``: read a sealed carrier front to back on one thread, as before."""
    return os.environ.get("WOOF_HEX_CARRIER_PARALLEL_READ", "1").strip().lower() not in ("0", "off", "false", "no")


def _read_workers(blocks: int) -> int:
    return max(1, min(8, (os.cpu_count() or 1) - 1, blocks))


def _pread_into(fd: int, chunk, offset: int, mismatch: str) -> None:
    """Fill ``chunk`` from ``fd`` at ``offset``; a file that ends first does not match its receipt."""
    filled = 0
    while filled < len(chunk):
        got = os.preadv(fd, [chunk[filled:]], offset + filled)
        if not got:
            raise ValueError(mismatch)
        filled += got


def _read_parallel(path: Path, size: int, block_bytes: int, mismatch: str, on_block):
    """The file's ``size`` bytes, each ``block_bytes`` block read by its own pool task (``os.preadv``).

    ``on_block(start, chunk)`` runs on the pool thread that read the block and returns that block's result; the
    results come back in block order.  The file must end at ``size``.  THE COST THIS REMOVES (3 h hrrrv5 warm
    restart carrier, 4.57 GB, a shared home node, its NVMe disk busy and the file not in the page cache, 17 Dec 2026): read front to back
    the carrier took 44-56 s; eight block reads in flight took 6.6-7.9 s (hexfwd/tools/read_bench.py).
    """
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    data = np.empty(size, dtype=np.uint8)
    view = memoryview(data)
    starts = list(range(0, size, block_bytes))
    fd = os.open(path, os.O_RDONLY)
    try:
        def one(start):
            chunk = view[start:start + block_bytes]
            _pread_into(fd, chunk, start, mismatch)
            return on_block(start, chunk)

        with ThreadPoolExecutor(max_workers=_read_workers(len(starts))) as pool:
            futures = [pool.submit(one, start) for start in starts]
            results = [future.result() for future in futures]
        if os.pread(fd, 1, size):
            raise ValueError(mismatch)
    finally:
        os.close(fd)
    return data, results


def out_of_band_on() -> bool:
    """``WOOF_HEX_CARRIER_OUT_OF_BAND=0``: seal checkpoint carriers with every array inside the pickle stream, as
    before.  A reader follows the receipt either way."""
    return os.environ.get("WOOF_HEX_CARRIER_OUT_OF_BAND", "1").strip().lower() not in ("0", "off", "false", "no")


#: Arrays at least this large go out of band; each starts on a page boundary of the file (and so of the read buffer).
OUT_OF_BAND_MIN_BYTES = 1 << 16
OUT_OF_BAND_ALIGN = 4096


def block_digests_on() -> bool:
    """``WOOF_HEX_CARRIER_BLOCK_DIGESTS=0``: seal without block digests and verify by the whole-file SHA256 only."""
    return os.environ.get("WOOF_HEX_CARRIER_BLOCK_DIGESTS", "1").strip().lower() not in ("0", "off", "false", "no")


class _BlockDigests:
    """SHA256 of each ``block_bytes`` block of a byte stream, in order (the last block may be short)."""

    def __init__(self, block_bytes: int = SEAL_BLOCK_BYTES):
        self.block_bytes = int(block_bytes)
        self.digests: list[str] = []
        self._current = hashlib.sha256()
        self._filled = 0

    def update(self, data) -> None:
        view = memoryview(data).cast("B")
        while len(view):
            take = min(len(view), self.block_bytes - self._filled)
            self._current.update(view[:take])
            self._filled += take
            view = view[take:]
            if self._filled == self.block_bytes:
                self.digests.append(self._current.hexdigest())
                self._current, self._filled = hashlib.sha256(), 0

    def finish(self) -> list[str]:
        if self._filled:
            self.digests.append(self._current.hexdigest())
            self._current, self._filled = hashlib.sha256(), 0
        return self.digests


def _read_verified(path: Path, size: int, sha256: str, what: str = "moving carrier", *,
                   block_bytes: int | None = None, block_sha256: list[str] | None = None):
    """The file's bytes in memory after their SHA256 matches ``sha256`` (one read; the hash on a second thread).

    Returns the uint8 buffer; the caller unpickles from it.  THE COST THIS REMOVES: a full hash pass and then a full
    pickle read of the ~3 GB carrier, one after the other, on one core at the start of every resumed segment
    (a two-card cloud machine, 2026-10-24).

    A receipt that also seals each block (``block_bytes``, ``block_sha256``: :func:`_write_sealed`) is verified block
    by block on a thread pool as the blocks arrive, every byte against the receipt before the caller unpickles.
    THE COST THIS REMOVES (3 h hrrrv5 warm restart, 4.57 GB carrier, a rented 96 GB card's host, 17 Dec 2026): one
    SHA256 stream runs at 1.86 GB/s there, so the read waited about 2.5 s on its single hashing thread.
    """
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    mismatch = f"{what} does not match its sealed receipt"
    if path.stat().st_size != size:
        raise ValueError(mismatch)
    if block_sha256 is not None and block_digests_on():
        return _read_verified_blocks(path, size, int(block_bytes), list(block_sha256), mismatch)
    if parallel_read_on() and size:
        # Blocks read in parallel; the one SHA256 stream takes each block in file order as soon as it has arrived.
        from concurrent.futures import ThreadPoolExecutor as _Hasher
        digest = hashlib.sha256()
        block = 64 << 20
        hashed = [0]
        import threading
        arrived: dict[int, Any] = {}
        ready = threading.Condition()

        def keep(start, chunk):
            with ready:
                arrived[start] = chunk
                ready.notify_all()

        def hash_in_order():
            for start in range(0, size, block):
                with ready:
                    while start not in arrived:
                        ready.wait()
                    chunk = arrived.pop(start)
                digest.update(chunk)
                hashed[0] += len(chunk)

        with _Hasher(max_workers=1) as hasher:
            pending = hasher.submit(hash_in_order)
            try:
                data, _ = _read_parallel(path, size, block, mismatch, keep)
            except BaseException:
                with ready:
                    for start in range(0, size, block):
                        arrived.setdefault(start, memoryview(b""))
                    ready.notify_all()
                raise
            pending.result()
        if hashed[0] != size or digest.hexdigest() != sha256:
            raise ValueError(mismatch)
        return data
    data = np.empty(size, dtype=np.uint8)
    view = memoryview(data)
    digest = hashlib.sha256()
    block = 64 << 20
    with path.open("rb", buffering=0) as stream, ThreadPoolExecutor(max_workers=1) as hasher:
        pending = None
        for start in range(0, len(data), block):
            chunk = view[start:start + block]
            filled = 0
            while filled < len(chunk):
                got = stream.readinto(chunk[filled:])
                if not got:
                    raise ValueError(mismatch)
                filled += got
            if pending is not None:
                pending.result()
            pending = hasher.submit(digest.update, chunk)
        if pending is not None:
            pending.result()
        if stream.read(1):
            raise ValueError(mismatch)
    if digest.hexdigest() != sha256:
        raise ValueError(mismatch)
    return data


def _read_verified_blocks(path: Path, size: int, block_bytes: int, expected: list[str], mismatch: str):
    """One sequential read; each block's SHA256 on a pool thread, compared with the receipt's list in order."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    if block_bytes <= 0 or len(expected) != -(-size // block_bytes):
        raise ValueError(mismatch)
    if parallel_read_on() and size:
        # Each pool task reads its block and hashes it.
        data, got = _read_parallel(path, size, block_bytes, mismatch,
                                   lambda start, chunk: hashlib.sha256(chunk).hexdigest())
        if got != expected:
            raise ValueError(mismatch)
        return data
    data = np.empty(size, dtype=np.uint8)
    view = memoryview(data)
    workers = max(1, min(8, (os.cpu_count() or 1) - 1, len(expected)))

    def digest(start: int) -> str:
        return hashlib.sha256(view[start:start + block_bytes]).hexdigest()

    with path.open("rb", buffering=0) as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        for start in range(0, size, block_bytes):
            chunk = view[start:start + block_bytes]
            filled = 0
            while filled < len(chunk):
                got = stream.readinto(chunk[filled:])
                if not got:
                    raise ValueError(mismatch)
                filled += got
            pending.append(pool.submit(digest, start))
        if stream.read(1):
            raise ValueError(mismatch)
        if [future.result() for future in pending] != expected:
            raise ValueError(mismatch)
    return data


def load_carrier(path) -> dict[str, Any]:
    """Read this route's own carrier after its sealed receipt matches (never an untrusted download).

    A carrier sealed on same-host ranks is a manifest plus one shard per rank (checkpoint_shards_v842): the shards
    are read and verified in parallel and assembled into the payload one card seals, so a reader never sees the
    difference.
    """
    path = Path(path)
    from . import moving_resident_v842 as resident
    carried = resident.take_carrier(path)
    if carried is not None:
        # Handed over in memory by the previous segment of this resident process (its file was never written).
        return carried
    receipt = json.loads(path.with_suffix(path.suffix + ".json").read_text())
    if receipt.get('resident') and (receipt.get('bytes') is None or not path.is_file()):
        raise RuntimeError('resident move carrier belongs to an exited forecast process; '
                           'resume from a durable recovery seal')
    data = _read_verified(path, int(receipt["bytes"]), receipt["sha256"],
                          block_bytes=receipt.get("block_bytes"), block_sha256=receipt.get("block_sha256"))
    if receipt.get("out_of_band") is None:
        payload = pickle.loads(memoryview(data))
    else:
        # The sealed arrays are views of the verified read buffer itself: no unpickle copy of their bytes.
        stream, buffers = _out_of_band_views(data, receipt["out_of_band"], path)
        payload = pickle.loads(stream, buffers=buffers)
        del stream, buffers
    del data
    from . import checkpoint_shards_v842 as shards
    if payload.get("schema") == shards.SCHEMA:
        # The assembled payload, or for a same-host resume on the ranks that sealed it (WOOF_HEX_DIRECT_SHARD_RESTORE,
        # checkpoint_shards_v842.direct_restore_for) the manifest's direct carrier.
        payload = shards.restore_sharded(path, payload)
    if payload.get("schema") != SCHEMA:
        raise ValueError("this moving carrier was sealed on the WOOF-ArWen route; a moving run keeps one physics "
                         "route from its first segment to its last (the case's physics_args select it)")
    return payload


def _out_of_band_views(data, sealed: dict[str, Any], path: Path):
    """``(stream, buffers)`` for ``pickle.loads`` from a verified carrier read whose receipt sealed its arrays
    out of band: the pickle stream, then each array's bytes at its sealed offset."""
    view = memoryview(data)
    size = len(view)
    stream = int(sealed["stream_bytes"])
    buffers = []
    end = stream
    for offset, nbytes in sealed["buffers"]:
        offset, nbytes = int(offset), int(nbytes)
        if offset < end or nbytes < 0 or offset + nbytes > size:
            raise ValueError(f"the carrier {path} seals out-of-band arrays outside its bytes")
        buffers.append(view[offset:offset + nbytes])
        end = offset + nbytes
    if not 0 < stream <= size:
        raise ValueError(f"the carrier {path} seals out-of-band arrays outside its bytes")
    return view[:stream], buffers


def _write_sealed(path: Path, payload: dict[str, Any], summary: dict[str, Any], *,
                  publish_receipt: bool = True, out_of_band: bool = False) -> dict[str, Any]:
    """Seal ``payload`` at ``path`` (pickle protocol 5) with its SHA256 (and block digests) in the receipt.

    ``out_of_band``: arrays of at least OUT_OF_BAND_MIN_BYTES are written after the pickle stream, each on a
    page boundary, and the receipt says where (``load_carrier`` hands them to the unpickler as views of the read
    buffer).  For carriers only ``load_carrier`` reads.  THE COST THIS REMOVES (3 h hrrrv5 warm restart, 4.57 GB
    carrier, 640 arrays, 17 Dec 2026): the in-band unpickle copied 4.19 GB of array bytes on the forecast thread,
    1.45-1.8 s on a shared home node (hexfwd/tools/carrier_proto.py), with the read buffer and the copies both held.
    """
    began = time.perf_counter()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    digest = hashlib.sha256()
    # The same bytes sealed block by block as well (the reader verifies those on a pool: _read_verified).
    blocks = _BlockDigests() if block_digests_on() else None

    class HashingWriter:
        # The receipt hash comes from the bytes as pickle writes them, in order: no second full read of
        # the ~3 GB carrier on one core after writing it (a two-card cloud machine, 2026-10-24).
        def __init__(self, stream):
            self.stream = stream

        def write(self, data):
            digest.update(data)
            if blocks is not None:
                blocks.update(data)
            return self.stream.write(data)
    sealed_out_of_band = {}
    with temporary.open("wb") as stream:
        writer = HashingWriter(stream)
        if not out_of_band:
            pickle.dump(payload, writer, protocol=5)
        else:
            kept = []

            def keep(buffer):
                raw = buffer.raw()
                if raw.nbytes < OUT_OF_BAND_MIN_BYTES:
                    return True  # small arrays stay in the stream
                kept.append(raw)
                return False

            pickle.dump(payload, writer, protocol=5, buffer_callback=keep)
            stream_bytes = stream.tell()
            where, at = [], stream_bytes
            for raw in kept:
                pad = -at % OUT_OF_BAND_ALIGN
                if pad:
                    writer.write(bytes(pad))
                    at += pad
                writer.write(raw)
                where.append([at, raw.nbytes])
                at += raw.nbytes
            sealed_out_of_band = dict(out_of_band=dict(stream_bytes=stream_bytes, align=OUT_OF_BAND_ALIGN,
                                                       buffers=where))
            if payload.get("origin_time") is not None:
                # A reader that unpickles the file alone cannot (WOOF-RDA's runner's origin probe): it is here.
                sealed_out_of_band["origin_time"] = payload["origin_time"]
    temporary.replace(path)
    sealed_blocks = {} if blocks is None else dict(block_bytes=blocks.block_bytes, block_sha256=blocks.finish())
    receipt = dict(schema=SCHEMA, path=str(path), bytes=path.stat().st_size, sha256=digest.hexdigest(),
                   **sealed_blocks, **sealed_out_of_band,
                   time_seconds=payload["time_seconds"], valid_time=payload["valid_time"], registers_empty=True,
                   **summary, wall_seconds=time.perf_counter() - began)
    # The receipt is written last: its presence means the carrier is complete (moving_control.wait_for_carrier).
    if publish_receipt:
        path.with_suffix(path.suffix + ".json").write_text(json.dumps(receipt, indent=2, default=str) + "\n")
    return receipt


# --------------------------------------------------------------------------- physics field remap

def largest_donors(weights) -> np.ndarray:
    """Each target cell's largest-overlap donor (first on ties): the vectorized, cached moving_physics one."""
    from ..moving_physics import largest_donors as donors
    return donors(weights)


def _roles(categories: dict[str, np.ndarray], threshold: float, ice_class: int) -> np.ndarray:
    """(water, ice, soil class, vegetation class, glacier) per cell."""
    water = np.asarray(categories["xland"], dtype=float) >= 1.5
    ice = np.asarray(categories["xice"], dtype=float) >= threshold
    soil = np.asarray(categories["isltyp"]).astype(np.int64)
    vegetation = np.asarray(categories["ivgtyp"]).astype(np.int64)
    return np.column_stack((water, ice, soil, vegetation, vegetation == ice_class)).astype(np.int64)


def coherent_donors(weights, source_roles, target_roles, source_xyz, target_xyz):
    """One donor column per target cell with the same surface role (moving_physics.land_state_donors).

    The largest-overlap source cell is kept when its role (land or water, sea ice, soil and vegetation
    class, glacier) matches; else the largest overlapping cell of a matching role, relaxing soil and then
    vegetation class; else the nearest cell anywhere with the same land/water, ice and glacier role.
    """
    from scipy.spatial import cKDTree
    matrix = weights.overlap.tocsr()
    donors = largest_donors(weights)
    mismatch = np.flatnonzero(np.any(source_roles[donors] != target_roles, axis=1))
    labels = None
    if (getattr(weights, 'backend', 'cpu') == 'cuda'
            and os.environ.get('WOOF_HEX_MOVING_SURFACE_GPU','1') != '0'
            and np.isfinite(matrix.data).all()):
        from ..moving_surface_cuda import overlap_donors
        donors, labels = overlap_donors(weights, source_roles, target_roles, donors)
    relaxed: dict[str, int] = {}
    nearest, nearest_km = 0, 0.0
    trees: dict[tuple, Any] = {}
    for cell in mismatch:
        if labels is not None and labels[cell] >= 0:
            tier = ((0,1,2,3,4),(0,1,2,4),(0,1,3,4),(0,1,4))[int(labels[cell])]
            if len(tier) < 5:
                name = "+".join(("water", "ice", "soil", "vegetation", "glacier")[i] for i in tier)
                relaxed[name] = relaxed.get(name, 0) + 1
            continue
        start, stop = matrix.indptr[cell], matrix.indptr[cell + 1]
        candidates, areas = matrix.indices[start:stop], matrix.data[start:stop]
        found = False
        for tier in (() if labels is not None else ((0, 1, 2, 3, 4), (0, 1, 2, 4), (0, 1, 3, 4), (0, 1, 4))):
            match = np.all(source_roles[candidates][:, tier] == target_roles[cell, tier], axis=1)
            if match.any():
                picks = np.flatnonzero(match)
                donors[cell] = candidates[picks[int(np.argmax(areas[picks]))]]
                if len(tier) < 5:
                    name = "+".join(("water", "ice", "soil", "vegetation", "glacier")[i] for i in tier)
                    relaxed[name] = relaxed.get(name, 0) + 1
                found = True
                break
        if found:
            continue
        role = tuple(target_roles[cell, (0, 1, 4)])
        if role not in trees:
            pool = np.flatnonzero(np.all(source_roles[:, (0, 1, 4)] == role, axis=1))
            if not len(pool):
                raise ValueError(f"no carried column has the new cell's land/ice/glacier role {role}")
            trees[role] = (pool, cKDTree(source_xyz[pool]))
        pool, tree = trees[role]
        chord, index = tree.query(target_xyz[cell])
        donors[cell] = pool[index]
        nearest += 1
        nearest_km = max(nearest_km, float(2 * np.arcsin(min(chord / 2, 1.0)) * 6371.229))
    return donors, dict(target_cells=int(len(target_roles)), role_mismatch_cells=int(len(mismatch)),
                        relaxed_overlap_donors=relaxed, nearest_role_donors=nearest,
                        nearest_role_donor_distance_max_km=nearest_km)


def _unit_xyz(mesh) -> np.ndarray:
    xyz = np.stack([np.asarray(mesh.arrays[k], dtype=np.float64) for k in ("xCell", "yCell", "zCell")], axis=-1)
    return xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)


def build_weights(*, source_mesh, source_vertical, operator, source_grid, target_grid, mesh, vertical):
    """The move's remap map from the carrier's mesh (``source_mesh``, ``source_vertical``) onto this member's.

    Reads only geometry (the two members' grids, the overlap operator, both meshes' areas and heights), never the
    carried state, so a resident process builds it while the previous segment steps (moving_resident_v842).
    """
    from ..moving_remap import ConservativeMap, SphericalCells
    source, target = SphericalCells.read(source_grid), SphericalCells.read(target_grid)
    radius = float(mesh.attrs["sphere_radius"])
    if float(source_mesh.attrs["sphere_radius"]) != radius:
        raise ValueError("moving forecast earth radii differ")
    scale = (radius / source.radius_m) ** 2
    if (radius / target.radius_m) ** 2 != scale:
        raise ValueError("source and target operator spheres use different area units")
    if len(source.area) != len(source_mesh.arrays["areaCell"]) or len(target.area) != len(mesh.arrays["areaCell"]):
        raise ValueError("the move's grids do not have the carrier's and this member's cell counts")
    # The generator geometry binds the operator; the carrier's coordinates were read single precision
    # (runtime_v842.load_native_dynamics_inputs), so they identify the source grid to FP32.
    if not np.allclose(_unit_xyz(source_mesh), source.centers, rtol=0, atol=2e-6):
        raise ValueError("source grid does not identify the stored moving carrier")
    weights = ConservativeMap.load(operator, source=source, target=target)
    weights = ConservativeMap(weights.overlap * scale, weights.source_area * scale, weights.target_area * scale,
                              dict(weights.receipt, effective_area_radius_m=radius, generator_area_scale=scale))
    # RKIND prepared areas are admitted through the generator geometry, as moving_checkpoint and analysis_remap do
    # (G03 moved member refused, 2026-11-02).
    weights = weights.with_physical_areas(source_mesh.arrays["areaCell"], mesh.arrays["areaCell"],
                                          generator_areas=(source.area, target.area), generator_area_scale=scale)
    height = os.environ.get("WOOF_HEX_MOVING_HEIGHT_REMAP")
    if height in ("1", "absolute"):
        from ..moving_vertical import HeightConservativeMap
        weights = HeightConservativeMap(weights, source_vertical.zgrid, vertical.zgrid,
                                        source_vertical.dzw, vertical.dzw,
                                        endpoint_alignment=height != "absolute")
    return weights


def map_field(values, dims, weights, *, donors=None):
    """One carried field (leading axes, then cells) onto the target cells."""
    values = np.asarray(values)
    if donors is not None:
        return values[..., donors]
    if dims[0] == LAYER_AXIS and len(dims) == 2:
        layer = getattr(weights, "layer_intensive", None)
        return layer(values) if layer is not None else weights.intensive(values)
    if dims[0] == INTERFACE_AXIS and len(dims) == 2:
        interface = getattr(weights, "interface_intensive", None)
        return interface(values) if interface is not None else weights.intensive(values)
    return weights.intensive(values)


def carry_totals(pools, rows, weights, configs) -> dict[str, np.ndarray]:
    """The accumulated fields (:data:`ACCUMULATED`) of a move, as area means of the whole totals.

    A bucketed total is ``count * bucket + remainder``: the two words are joined before the mean and split after it.
    """
    n = len(weights.source_area)
    keys = {row["name"]: _key(row, 1) for row in rows if len(row["dimensions"]) == 1}
    out: dict[str, np.ndarray] = {}
    for name, bucket in ACCUMULATED.items():
        if name not in keys:
            continue
        words = np.asarray(pools[keys[name]])[..., :n]
        if not np.all(np.isfinite(words)):
            continue
        total, size, counter = words.astype(np.float64), 0.0, None
        if bucket is not None and bucket[0] in keys:
            counter, size = keys[bucket[0]], float(configs.get(bucket[1]) or 0.0)
            counts = np.asarray(pools[counter])[..., :n]
            size = size if size > 0.0 and np.any(counts) else 0.0
            total = total + size * counts
        mean = weights.intensive(total)
        if size > 0.0:
            whole = np.floor(mean / size)
            out[counter] = whole.astype(counts.dtype)
            mean = mean - whole * size
        elif counter is not None:
            out[counter] = np.zeros(len(weights.target_area), dtype=np.asarray(pools[counter]).dtype)
        out[keys[name]] = mean.astype(words.dtype)
    return out


def period_total_state(session):
    """The rain and snow of the output period a frame stands in (``period_total_state`` of the run's output diagnostics:
    the RRFS suites' prec_acc_c, prec_acc_nc and snow_acc_nc), or what a snapshot assembled from every rank or class."""
    assembled = getattr(session, "period_totals", None)
    if assembled is not None:
        return assembled
    state = getattr(getattr(getattr(session, "output_streams", None), "diagnostics", None), "period_total_state", None)
    return state() if callable(state) else None


def carry_period_totals(totals, weights, n_target):
    """The carried period sums on this member's cells: area means on a new mesh, the words themselves on the same one.

    THE BREAKAGE THIS PREVENTS (hrrrv5 and the RRFS suites, any move): these sums live with the output diagnostics, not
    in a pool the move carries, so the new mesh began each one again at zero.  Its frame at the move's own time held one
    step's rain where the old mesh's frame of the same time held the period's, and a period the move fell into lost
    the rain before it.
    """
    n = len(weights.source_area) if weights is not None else n_target
    carried = {}
    for name, (words, closed) in (totals or {}).items():
        cells = np.asarray(words).reshape(-1)[:n]
        if np.all(np.isfinite(cells)):
            carried[name] = (np.array(cells, copy=True) if weights is None
                             else weights.intensive(cells.astype(np.float64)).astype(cells.dtype)), closed
    return carried


def hand_on_period_totals(totals, diagnostics) -> list[str]:
    """Give carried period sums to a segment's output diagnostics; the names it took (none without such sums)."""
    if not totals or not callable(getattr(diagnostics, "resume_period_totals", None)):
        return []
    diagnostics.resume_period_totals(totals)
    return sorted(totals)


def carry_water_skin(pools, rows, donors, water, target_sst) -> dict[str, np.ndarray]:
    """Open water's skin (:data:`WATER_SKIN`): the new cell's own SST plus the donor's departure from its SST.

    THE BREAKAGE THIS PREVENTS (12 km region in a 60 km globe off Cape Hatteras, GFS 15 Dec 2026 00Z, one move): the
    member's SST is its own analysis, but the skin the surface layer reads came from a donor cell, so 783 water cells
    ran more than 1 K off their SST for the rest of the forecast (5.4 K in the region; 44 K on a lake whose nearest
    water donor was 982 km away).  An unmoved run keeps the skin at the SST; a mixed layer's cooling is the departure.
    """
    n = len(donors)
    keys = {(row["pool"], row["name"]): _key(row, 1) for row in rows if len(row["dimensions"]) == 1}
    own = np.asarray(target_sst, dtype=np.float64).reshape(-1)[:n]
    old = pools.get("sfc_input.sst.1")
    skin = keys.get(("sfc_input", "skintemp"))
    reference = pools[skin] if old is None and skin is not None else old   # a carrier sealed without the SST
    if reference is None:
        return {}
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)[donors]
    mixed = keys.get(("diag_physics", "t_oml_initial"))
    if mixed is not None:
        # MPAS's mixed layer writes its temperature into the SST every step (mpas_atmphys_driver_oml.F:138), so the SST a
        # column started from is its t_oml_initial: against the written one the cooling of the run would read as zero.
        started = np.asarray(pools[mixed], dtype=np.float64).reshape(-1)[donors]
        reference = np.where(started > 100.0, started, reference)
    out = {}
    for item in WATER_SKIN:
        if item not in keys:
            continue
        words = np.asarray(pools[keys[item]])
        carried = words.reshape(-1)[donors]
        # a zero word is a scheme that is off or has not run
        out[keys[item]] = np.where(water & (carried > 100.0) & (own > 100.0), own + (carried - reference),
                                   carried).astype(words.dtype)
    return out


def carry_ice_means(pools, rows, donors, ice, old_share, new_share) -> dict[str, np.ndarray]:
    """The albedo and emissivity of part-ice cells (:data:`ICE_MEANS`): the donor's ice under the new cell's ice share.

    The ice share is the member's own; the donor's mean was formed with the donor's.  Its departure from the water's
    value goes with the share, the rule MPAS applies when a cell's ice changes (mpas_atmphys_update_surface.F:196-313).
    That rule compares the share with the last one it saw, xicem, so xicem takes the new share here.
    THE BREAKAGE THIS PREVENTS (hrrrv5, 60 km region in a 240 km globe, 21 May 2024 12Z): the first step after a move
    took the donor's mean apart with the new share.  39 of 472 ice cells got an ice albedo above 1, up to 19.7; at
    1.003 the sun on the ice came out at -36,322 W m-2 and RUC ended the run.  The other suites ran on with it.
    """
    n = len(donors)
    old = np.asarray(old_share, dtype=np.float64).reshape(-1)[donors]
    new = np.asarray(new_share, dtype=np.float64).reshape(-1)[:n]
    keys = {row["name"]: _key(row, 1) for row in rows if row["pool"] == "diag_physics" and len(row["dimensions"]) == 1}
    out = {}
    for name, water in ICE_MEANS:
        if name in keys:
            words = np.asarray(pools[keys[name]])
            carried = words.reshape(-1)[donors].astype(np.float64)
            out[keys[name]] = np.where(ice, water + (carried - water) * new / np.where(ice, old, 1.0),
                                       carried).astype(words.dtype)
    if "xicem" in keys:
        words = np.asarray(pools[keys["xicem"]])
        out[keys["xicem"]] = np.where(ice, new, words.reshape(-1)[donors]).astype(words.dtype)
    return out


def ice_skin_is_a_mean_with_the_sst(config) -> bool:
    """Whether a part-ice cell's skin temperature is its ice's and max(SST, 271.4 K) by share.

    RUC's ice step always stores that (driver_rrfs tsk_sea), the Noah one with correction RP3.  Without RP3 it takes the
    water from the last mean (mpas_atmphys_lsm_shared.F:42-52), so the ice cannot be had back from it.
    """
    return ("RP3" in (getattr(config, "corrections", None) or ())
            or (getattr(config, "selectors", None) or {}).get("land_surface") == "sf_ruc")


def carry_ice_skin(skin, donors, ice, old_share, new_share, old_sst, new_sst) -> np.ndarray:
    """The skin temperature of part-ice cells: the donor's ice under the new cell's share, over the new cell's water.

    The ice's own is taken out of the donor's mean as RP3 does it (seaice_v842.CORRECT_MODE_SOURCE), its floors included.
    THE BREAKAGE THIS PREVENTS (60 km region in a 240 km globe, 21 May 2024 12Z): the donor's mean, taken apart with the
    new share and SST, gave ice up to 49 K too cold and ice at 296 K; 5 to 6 K rms over 474 cells.
    """
    at = lambda words: np.asarray(words, dtype=np.float64).reshape(-1)
    n, words = len(donors), np.asarray(skin)
    mean, old, new = at(skin)[donors], at(old_share)[donors], at(new_share)[:n]
    share = np.where(ice, old, 1.0)
    own = np.maximum((mean - (1.0 - share) * np.maximum(at(old_sst)[donors], 271.4)) / share, 221.4)
    own = np.where((share < 0.2) & (mean < 253.15), 253.15, own)
    own = np.where((share < 0.1) & (mean < 263.15), 263.15, own)
    own = np.where(share >= 1.0, mean, own)
    return np.where(ice, new * own + (1.0 - new) * np.maximum(at(new_sst)[:n], 271.4), mean).astype(words.dtype)


def start_ground(rows, cells, ice, start, *, share=None, sst=None) -> dict[str, np.ndarray]:
    """The ground (:data:`GROUND`) of the cells ``cells`` (``ice``: sea ice, not land) from the member's own start.

    ``start(name)`` reads a sfc_input field of the start, as its file holds it: this runs before the member's physics
    init, and that is a restart's.  Two things a cold start forms are formed here.  The liquid part of the soil water:
    all of it in a layer above freezing (module_sf_noahlsm LSMINIT), the start's own in a frozen one, 0.02 at the least,
    and none in ice.  RUC's snow temperatures (module_sf_ruclsm, first step), from the skin; ``share`` and ``sst`` take the water
    out of a part-ice cell's mean first (:func:`carry_ice_skin`), without them the skin is the ice's.
    THE BREAKAGE THIS PREVENTS (hrrrv5, 60 km region in a 240 km globe, GFS 15 Jan 2026 00Z): a new cell of land or ice
    with no old one of its kind under it (59 and 47 cells at two moves) took soil, snow and ice temperatures from the
    nearest one of the old mesh, up to 3,349 km away.  A coast cell off Iceland got a metre of Greenland's snow, and
    ice off Alaska 67 mm of snow water at 254 K; their starts have none.
    """
    keys, ice = {(row["pool"], row["name"]): _key(row, 1) for row in rows}, np.asarray(ice)[cells]
    own = {name: np.asarray(start(name))[..., cells] for name in GROUND if ("sfc_input", name) in keys}
    if "sh2o" in own:
        water, held = own["smois"], own["sh2o"]
        liquid = np.where(own["tslb"] >= 273.149, water, np.minimum(np.maximum(held, 0.02), water))
        own["sh2o"] = np.where(ice, 0, liquid).astype(held.dtype)
    out = {keys["sfc_input", name]: words for name, words in own.items()}
    for name, words in (("smfr3d", np.where(ice, 1.0, 0.0)), ("keepfr3d", 0.0)):     # RUC's, before its first step
        if ("diag_physics", name) in keys:
            out[keys["diag_physics", name]] = words
    if ("diag_physics", "soilt1") in keys:
        skin, top = np.asarray(start("skintemp")).reshape(-1), own["tslb"][0]
        if share is not None:
            share = np.asarray(share).reshape(-1)
            skin = carry_ice_skin(skin, np.arange(skin.size), share > 0, share, np.ones(skin.size), sst, sst)
        middle = 0.5 * (skin[cells] + top)
        out[keys["diag_physics", "soilt1"]] = np.where(own["snowc"] > 0, middle, top)
        if ("diag_physics", "tsnav") in keys:
            out[keys["diag_physics", "tsnav"]] = middle - 273.15
    return out


# --------------------------------------------------------------------------- the route object

@dataclass
class MovingRoute:
    """Everything the MPAS route needs to move; built from the WOOF_HEX_MOVING_* switches."""

    carrier: dict[str, Any] | None = None
    carrier_path: str | None = None
    operator: str | None = None
    source_grid: str | None = None
    export_path: str | None = None
    shock: bool = False
    control: Any = None
    frame_seconds: float = 3600.0
    origin_time: str | None = None
    offset_seconds: float = 0.0
    shock_rows: list = field(default_factory=list)
    remap_receipt: dict | None = None
    export_receipt: dict | None = None
    frames: list = field(default_factory=list)
    _pressure: Any = None
    #: The active schemes' declared persistent words (checkpoint_v842.persistent_names), bound by resolve_route:
    #: every carrier holds them, so a same-mesh resume of any carrier continues them.
    persistent: frozenset = frozenset()
    #: The output period's sums on this member's cells (carry_period_totals), until restore_period_totals hands them on.
    period_totals: dict | None = None

    # ----------------------------------------------------------------- construction
    @classmethod
    def from_environ(cls, arguments, environ=os.environ) -> "MovingRoute":
        if any(environ.get(name) for name in
               ("GPUWM_HEX_MOVING_ANALYSIS", "GPUWM_HEX_MOVING_BACKGROUND")):
            from ..fullstep_lts_admission import MOVING_ROUTE_REFUSAL
            raise ValueError(f"{MOVING_ROUTE_REFUSAL}, but moving analysis insertion and background "
                             "export require the single-card active-LTS WOOF-ArWen route")
        if environ.get("WOOF_HEX_MOVING_ZONE"):
            # THE BREAKAGE THIS PREVENTS: the frozen-far-field zone transfer (woof.hex.moving_zone_state) maps the
            # atmosphere only; on this route every carried physics field would be left on the old member's
            # cell order.  The sentence starts with the door's moving refusal so the controller stops at once.
            from ..fullstep_lts_admission import MOVING_ROUTE_REFUSAL
            raise ValueError(f"{MOVING_ROUTE_REFUSAL}, but zone carry (a corridor case, or moving run --zone-carry) "
                             "is a named gap on the MPAS suite route: the frozen-far-field transfer carries no "
                             "physics state yet. Run the case without a corridor; its moves take the overlap remap")
        # Absolute paths: the native step loop runs inside the output folder (native_working_directory).
        def absolute(name):
            value = environ.get(name)
            return str(Path(value).expanduser().absolute()) if value else None

        route = cls(operator=absolute("WOOF_HEX_MOVING_OPERATOR"), source_grid=absolute("WOOF_HEX_MOVING_SOURCE_GRID"),
                    export_path=absolute("WOOF_HEX_MOVING_CHECKPOINT_OUT"),
                    shock=environ.get("WOOF_HEX_MOVING_SHOCK") == "1")
        minutes = getattr(arguments, "history_every_minutes", None)
        route.frame_seconds = float(minutes) * 60.0 if minutes else 3600.0
        carrier = absolute("WOOF_HEX_MOVING_CHECKPOINT_IN")
        if carrier:
            from .checkpoint_shards_v842 import joined_carrier
            carrier = joined_carrier(carrier)
            if environ.get("WOOF_HEX_MOVING_CHECKPOINT_WAIT"):
                from ..moving_control import wait_for_carrier
                wait_for_carrier(carrier, float(environ["WOOF_HEX_MOVING_CHECKPOINT_WAIT"]))
            route.carrier_path = carrier
            from .checkpoint_shards_v842 import direct_restore_for
            with direct_restore_for(arguments, route):
                route.carrier = load_carrier(carrier)
            route.origin_time = route.carrier["origin_time"]
            route.offset_seconds = float(route.carrier["time_seconds"])
            if route.operator and not route.source_grid:
                raise ValueError("a remapped move names its operator but not the source member's grid "
                                 "(WOOF_HEX_MOVING_SOURCE_GRID)")
        if environ.get("WOOF_HEX_MOVING_CONTROL"):
            from ..moving_control import MovingControl, SEAL_ENV
            route.control = MovingControl(Path(absolute("WOOF_HEX_MOVING_CONTROL")),
                                          float(environ.get(SEAL_ENV, "0") or 0))
        return route

    def resume_namelist(self, text: str) -> str:
        """A resumed segment starts at the carrier's valid time (its restart flag: ``mark_restart``)."""
        from .forecast_v842 import namelist_option, set_namelist_options
        if self.carrier is None:
            return text
        named = namelist_option(text, "nhyd_model", "config_start_time")
        if named is not None and str(named).strip() != self.origin_time:
            raise ValueError(f"the moving carrier belongs to a run that started {self.origin_time}; this case "
                             f"starts {named}")
        return set_namelist_options(text, {"nhyd_model": {"config_start_time": self.carrier["valid_time"]}})

    def mark_restart(self, layout) -> None:
        """A resumed segment initialises its physics as a native restart (mpas_atm_core.F:109-150).

        Set after the pools are read from the member's init, never in the namelist the pool reader sees.
        THE BREAKAGE THAT ORDER PREVENTS: with config_do_restart in the request, the reader also takes the
        restart stream's fields from the init, and an init's soil-depth ``zs`` (nSoilLevels) is not the
        Registry's diag_physics ``zs`` ("physics pool: zs: dimension rank differs").  The carrier, not the
        init, supplies every restart-stream field (``restore_physics``).
        """
        if self.carrier is not None:
            layout.configs["config_do_restart"] = True

    def begin(self, start: str) -> None:
        if self.origin_time is None:
            self.origin_time = start
        if self.offset_seconds % self.frame_seconds:
            raise ValueError("a moving carrier must lie on a history frame")

    # ----------------------------------------------------------------- remapped resume (dycore)
    def _weights(self, mesh, vertical):
        carrier = self.carrier
        build = lambda: build_weights(source_mesh=carrier["mesh"], source_vertical=carrier["vertical"],
                                      operator=self.operator, source_grid=self.source_grid,
                                      target_grid=self.target_grid, mesh=mesh, vertical=vertical)
        # A resident moving process prepared this map beside the previous segment (moving_resident_v842).
        from . import moving_resident_v842 as resident
        return resident.weights(self, mesh, vertical, build)

    def move_weights(self, *, mesh, grid, target_grid):
        """This move's remap map before the atmosphere is remapped (None on the same mesh), so the physics
        restore can run beside the atmosphere remap (moving_mpi_v842.prepare_moving)."""
        if self.carrier is None or not self.operator:
            return None
        self.target_grid = target_grid
        return self._weights(mesh, grid.vertical_grid)

    def resume_dycore(self, *, mesh, grid, reference, state, saved, names, target_grid, weights=None):
        """The carrier's atmosphere on this member: (state, saved, weights or None for the same mesh).

        ``weights``: this move's map when the caller already built it (``move_weights``)."""
        from ..driver import DrySavedDiagnostics
        from ..state import PrognosticState
        carrier = self.carrier
        if tuple(carrier["scalar_names"]) != tuple(names):
            raise ValueError("moving carrier species differ from this run's MPAS suite: "
                             f"{carrier['scalar_names']} against {list(names)}")
        values = carrier["state"]
        if not self.operator:
            source = carrier["mesh"].arrays
            for name in ("areaCell", "cellsOnEdge", "edgesOnCell"):
                if not np.array_equal(source[name], mesh.arrays[name]):
                    raise ValueError(f"same-mesh moving resume on another mesh: {name} differs")
            state = PrognosticState(*(np.ascontiguousarray(values[n]) for n in STATE_FIELDS),
                                    time_seconds=float(carrier["time_seconds"]))
            saved = DrySavedDiagnostics(**{n: np.ascontiguousarray(values[n]) for n in SAVED_FIELDS})
            self.remap_receipt = dict(kind="same mesh", time_seconds=carrier["time_seconds"])
            return state, saved, None
        began = time.perf_counter()
        self.target_grid = target_grid
        if weights is None:
            weights = self._weights(mesh, grid.vertical_grid)
        from ..moving_state import remap_atmosphere
        prepared = SimpleNamespace(mesh=mesh, vertical=grid.vertical_grid, reference=reference,
                                   terrain_metrics=grid.terrain_metrics)
        payload = dict(state=values, vertical=carrier["vertical"], mesh=carrier["mesh"],
                       scalar_names=list(names), time_seconds=float(carrier["time_seconds"]))
        state, saved, receipt = remap_atmosphere(payload, weights, source_mesh=carrier["mesh"],
                                                 target_prepared=prepared, config=None)
        # The CUDA upload takes C-ordered words only (the remap's edge projection is an einsum result).
        state = PrognosticState(*(np.ascontiguousarray(getattr(state, n)) for n in STATE_FIELDS),
                                time_seconds=float(carrier["time_seconds"]))
        saved = DrySavedDiagnostics(**{n: np.ascontiguousarray(getattr(saved, n)) for n in SAVED_FIELDS})
        receipt.update(kind="remap", operator=weights.receipt if hasattr(weights, "receipt") else None,
                       time_seconds=carrier["time_seconds"], atmosphere_remap_seconds=time.perf_counter() - began)
        receipt["conservation"] = conservation(receipt)
        self.remap_receipt = receipt
        return state, saved, weights

    # ----------------------------------------------------------------- remapped resume (physics)
    def restore_physics(self, session, layout, weights, mesh) -> dict[str, Any]:
        """Carried physics state into this member's native pools, before the (restart) physics init.

        A remapped move (an operator) restores the move set: the new member keeps its own geography, SST and ice.
        A same-mesh resume (a checkpoint, or a moving segment resumed on its own member: crash recovery, a stay)
        restores every word of ``carried_rows`` the carrier holds, as the uninterrupted run holds them.
        """
        self._restoring, self._restoring_moving = True, bool(self.operator)
        self.period_totals = carry_period_totals(self.carrier["physics"].get("period_totals"), weights,
                                                 layout.dimensions["nCells"])
        try:
            return self._restore_physics(session, layout, weights, mesh)
        finally:
            self._restoring = self._restoring_moving = False

    def _restore_physics(self, session, layout, weights, mesh) -> dict[str, Any]:
        began = time.perf_counter()
        carrier, native = self.carrier, session.native
        physics = carrier["physics"]
        rows = self.carried_rows(layout)
        absent = sorted(f"{r['pool']}.{r['name']}" for r in rows if f"{r['pool']}.{r['name']}" not in physics["fields"])
        if absent:
            raise ValueError("this member's physics needs state the moving carrier does not hold (the case's "
                             "physics selection changed between segments): " + ", ".join(absent[:12]))
        if carrier["physics"]["suite"] != getattr(session.config, "suite", None):
            raise ValueError(f"the moving carrier ran suite {carrier['physics']['suite']}, this member "
                             f"{getattr(session.config, 'suite', None)}")
        n_target = layout.dimensions["nCells"]
        receipt = dict(fields=0, methods={})
        stages = {}
        stage_began = time.perf_counter()
        donors = surface = None
        if weights is not None:
            threshold = 0.02 if layout.configs.get("config_frac_seaice") else 0.5
            target_categories = {name: self._pool_cells(native, layout, "sfc_input", name) for name in CATEGORY_FIELDS}
            ice_class = int(np.asarray(native.get_field("sfc_input", self._pool_name(layout, "sfc_input", "isice_lu")))
                            .reshape(-1)[0])
            source_roles = _roles(physics["categories"], threshold, physics["isice"])
            target_roles = _roles(target_categories, threshold, ice_class)
            donors, surface = coherent_donors(weights, source_roles, target_roles,
                                              _unit_xyz(carrier["mesh"]), _unit_xyz(mesh))
            receipt["surface_donors"] = surface
        stages['surface_donors'] = time.perf_counter()-stage_began
        mapped_vectors = {}
        computed = {}
        if weights is not None:
            from ..moving_physics import (LAND_SKIN, carry_horizontal_vector, donors_from_elsewhere, dry_land_kind,
                                          mean_over_like)
            from ..host_parallel import run_tasks
            names = {r["name"]: r for r in rows}
            vector_tasks = []
            for u_name, v_name in VECTOR_PAIRS:
                if u_name in names and v_name in names and names[u_name]["dimensions"][0] == LAYER_AXIS:
                    for level in range(1, names[u_name]["nlevels"] + 1):
                        vector_tasks.append((_key(names[u_name], level), _key(names[v_name], level)))

            def carry_vector(u_key, v_key):
                u = physics["pools"][u_key][..., :len(weights.source_area)]
                v = physics["pools"][v_key][..., :len(weights.source_area)]
                return carry_horizontal_vector(u, v, weights, carrier["mesh"], mesh, atmospheric=True)

            def map_one(key, dims):
                # Exactly the per-field branch the sequential loop ran; only the pool write stays below.
                cells = physics["pools"][key][..., :len(weights.source_area)]
                surface_field = len(dims) == 1 or dims[0] not in (LAYER_AXIS, INTERFACE_AXIS)
                finite = bool(np.all(np.isfinite(cells))) if cells.dtype.kind == "f" else True
                if not finite:
                    # A word the scheme has not written yet (never a carried state): keep its pattern.
                    return finite, cells[..., largest_donors(weights)], "largest-overlap donor (unset words)"
                if key in mapped_vectors:
                    return finite, mapped_vectors[key], "earth-Cartesian vector, physical height"
                if np.issubdtype(cells.dtype, np.integer) and not surface_field:
                    return finite, cells[..., largest_donors(weights)], "largest-overlap donor"
                if surface_field and (len(dims) == 1 or dims[0] == "nSoilLevels"):
                    return finite, map_field(cells, dims, weights, donors=donors), "coherent surface donor"
                mapped = map_field(cells, dims, weights)
                method = ("physical-height layers" if dims[0] == LAYER_AXIS and hasattr(weights, "layer_intensive")
                          else "physical-height interfaces" if dims[0] == INTERFACE_AXIS
                          and hasattr(weights, "interface_intensive") else "conservative overlap")
                return finite, mapped, method

            # THE COST THIS REMOVES: every carried physics field (vectors first) was mapped one after another on
            # one thread, 7.9 s of a resumed MPAS-route storm-following segment (a two-card cloud machine, 2026-10-24, sampled).
            # The maps are independent calls; they run on all cores, and the native pool writes stay in order.
            largest_donors(weights)  # cached on the map before any task needs it
            jobs = [(_key(row, level), row['dimensions']) for row in rows for level in range(1, row['nlevels']+1)]
            if (getattr(weights, 'backend', 'cpu') == 'cuda'
                    and hasattr(weights, 'source_dzw')
                    and os.environ.get('WOOF_HEX_MOVING_PHYSICS_BATCH','1') != '0'):
                from .moving_rates_batch_v842 import remap
                stage_began = time.perf_counter()
                scalar_keys = [key for key, dims in jobs if len(dims) == 2 and dims[0] == LAYER_AXIS]
                batched, detail = remap(weights, physics['pools'], scalar_keys, vector_tasks,
                                        carrier['mesh'], mesh)
                computed.update(batched)
                vector_tasks = [pair for pair in vector_tasks if pair[0] not in computed]
                receipt['rate_batches'] = detail
                stages['rate_batches'] = time.perf_counter()-stage_began
            stage_began = time.perf_counter()
            if vector_tasks:
                first, rest = vector_tasks[0], vector_tasks[1:]
                results = [carry_vector(*first)]  # builds the map's device geometry once
                results += run_tasks([lambda pair=pair: carry_vector(*pair) for pair in rest])
                for (u_key, v_key), (mu, mv) in zip(vector_tasks, results):
                    mapped_vectors[u_key] = mu
                    mapped_vectors[v_key] = mv
            totals = carry_totals(physics['pools'], rows, weights, layout.configs)
            computed.update({key: (True, value, "conservative overlap (run total)") for key, value in totals.items()})
            if physics.get('ocean_pwp') is None and physics.get('ocean_coupled') is None:
                # An ocean column (PWP, coupled) is carried from the same donor and publishes its own top.
                water = (target_roles[:, 0] == 1) & (target_roles[:, 1] == 0)
                skin = carry_water_skin(physics['pools'], rows, donors, water,
                                        self._pool_cells(native, layout, 'sfc_input', 'sst')
                                        if any(r['pool'] == 'sfc_input' and r['name'] == 'sst' for r in layout.fields)
                                        else np.zeros(n_target))
                computed.update({key: (True, value, "coherent surface donor, open water on its own SST")
                                 for key, value in skin.items()})
            snow = physics["pools"].get("sfc_input.snow.1")
            if snow is not None:
                kind = dry_land_kind((source_roles[:, 0] == 0) & (source_roles[:, 1] == 0),
                                     np.asarray(snow).reshape(-1)[:len(source_roles)], source_roles[:, 4] == 1)
                dry = (target_roles[:, 0] == 0) & (target_roles[:, 1] == 0)
                mean = mean_over_like(weights.overlap.tocsr(), kind, np.where(dry, kind[donors], 0))
                for key in (_key(row, 1) for row in rows if row["name"] in LAND_SKIN and len(row["dimensions"]) == 1):
                    old = np.asarray(physics["pools"][key]).reshape(-1)[:len(source_roles)]
                    if not np.isfinite(old).all():
                        continue
                    words = computed[key][1] if key in computed else old[donors]
                    computed[key] = (True, mean(old, words).astype(old.dtype), (computed[key][2] if key in computed else
                                     "coherent surface donor") + "; dry land: area mean over the old cells of its kind")
            if layout.configs.get("config_frac_seaice"):
                ice = (target_roles[:, 1] == 1) & (source_roles[donors, 1] == 1)
                means = carry_ice_means(physics['pools'], rows, donors, ice, physics["categories"]["xice"],
                                        target_categories["xice"])
                key, old_sst = "sfc_input.skintemp.1", physics["pools"].get("sfc_input.sst.1")
                if key in physics["pools"] and old_sst is not None and ice_skin_is_a_mean_with_the_sst(session.config):
                    skin = carry_ice_skin(physics["pools"][key], donors, ice, physics["categories"]["xice"],
                                          target_categories["xice"], old_sst,
                                          self._pool_cells(native, layout, "sfc_input", "sst"))
                    # Open water keeps what carry_water_skin gave it.
                    means[key] = np.where(ice, skin, computed[key][1] if key in computed else skin).astype(skin.dtype)
                computed.update({key: (True, value, "coherent surface donor, its ice under the new cell's share")
                                 for key, value in means.items()})
            jobs = [(key, dims) for key, dims in jobs if key not in computed]
            for (key, _), result in zip(jobs, run_tasks([lambda key=key, dims=dims: map_one(key, dims)
                                                         for key, dims in jobs])):
                computed[key] = result
            ice = target_roles[:, 1] == 1
            alone = ((target_roles[:, 0] == 0) | ice) & donors_from_elsewhere(weights, donors)
            surface["cells_from_the_start"] = dict(ice=int((alone & ice).sum()), land=int((alone & ~ice).sum()))
            if alone.any():
                here = lambda name: self._pool_cells(native, layout, "sfc_input", name)
                mean = layout.configs.get("config_frac_seaice") and ice_skin_is_a_mean_with_the_sst(session.config)
                own = start_ground(rows, alone, ice, here, **(dict(share=np.where(ice, target_categories["xice"], 0),
                                                                   sst=here("sst")) if mean else {}))
                for key, words in own.items():
                    finite, mapped, method = computed[key]
                    mapped = np.array(mapped)
                    mapped[..., alone] = words
                    computed[key] = finite, mapped, method + "; nothing of its kind under it: the member's own start"
            stages['remaining_maps'] = time.perf_counter()-stage_began
        stage_began = time.perf_counter()
        install = getattr(native, 'restore_mapped_fields', None) if weights is not None else None
        if install is not None:
            jobs = []
            for row in rows:
                for level in range(1, row['nlevels']+1):
                    key = _key(row, level)
                    finite, mapped, method = computed.pop(key)
                    jobs.append((row, level, finite, mapped))
                    receipt['fields'] += 1
                    receipt['methods'].setdefault(method, []).append(key)
            install(jobs, n_target)
        for row in rows:
            if install is not None:
                break
            dims = row["dimensions"]
            for level in range(1, row["nlevels"] + 1):
                key = _key(row, level)
                source = physics["pools"][key]
                buffer = native.get_field(row["pool"], row["pool_name"], level=level)
                if weights is None:
                    if source.shape != buffer.shape or source.dtype != buffer.dtype:
                        raise ValueError(f"same-mesh moving resume: {key} layout differs")
                    mapped, method = source, "same mesh"
                else:
                    finite, mapped, method = computed.pop(key)
                    if finite and not np.all(np.isfinite(mapped)):
                        raise ValueError(f"moving physics remap produced a non-finite value in {key}")
                    buffer[..., :n_target] = np.asarray(mapped).astype(buffer.dtype)
                    mapped = buffer
                native.put_field(row["pool"], row["pool_name"], mapped, level=level, nlevels=row["nlevels"])
                receipt["fields"] += 1
                receipt["methods"].setdefault(method, []).append(key)
        stages['pool_writes'] = time.perf_counter()-stage_began
        stage_began = time.perf_counter()
        self._restore_windows(session, weights, donors)
        stages['windows'] = time.perf_counter()-stage_began
        receipt['stages_seconds'] = stages
        receipt["seconds"] = time.perf_counter() - began
        if self.remap_receipt is not None:
            self.remap_receipt["physics"] = receipt
        return receipt

    def restore_alarm_phase(self, session, config) -> dict[str, Any] | None:
        """Continue the carried physics alarms' phase on this segment's clock (correct mode).

        MPAS-A v8.4.2 starts every recurring physics alarm again at a restart's start time
        (mpas_atmphys_manager.F:385-766), so a checkpoint between two radiation calls (a 10-minute frame
        under a 30-minute radiation interval) calls radiation at the restart and the restart leaves the
        straight run.  THE BREAKAGE THIS FIXES: such a restart differed from the straight run in every
        cell's glw at its first frame (HEX-PHYSICS-PARITY run group 6 #21, a 12:10 restart).  Exact mode keeps
        MPAS's own reset (bit for bit native, restart included); correct mode, the door default, carries the
        phase, so a restart from any checkpoint frame is the straight run.
        """
        carried = self.carrier["physics"].get("manager")
        manager = getattr(getattr(session, "driver", None), "manager", None)
        if carried is None or manager is None or getattr(config, "mode", "exact") == "exact":
            return None
        elapsed = Fraction(self.carrier["physics"]["manager_elapsed"])
        # The alarms' phase is in model seconds, so a resume under another timestep keeps it: an
        # alarm rings at the first step at or past its next ring, as on any step grid.
        if set(carried["alarms"]) != set(manager.alarms):
            raise ValueError("the checkpoint's physics alarms differ from this run's suite")
        for name, item in carried["alarms"].items():
            alarm = manager.alarms[name]
            if Fraction(item["period"]) != alarm.period:
                raise ValueError(f"the checkpoint's {name} alarm interval differs from this run's")
            alarm.next_ring = Fraction(item["next_ring"]) - elapsed
        return {name: str(alarm.next_ring) for name, alarm in manager.alarms.items()}

    def _restore_windows(self, session, weights, donors):
        physics = self.carrier["physics"]
        window = getattr(session, "precipitation_window", None)
        if (window is None) != (physics.get("window") is None):
            raise ValueError("the moving carrier and this member differ in the surface precipitation window (RP6)")
        if window is not None:
            state = dict(physics["window"])
            if weights is not None:
                for key, value in state.items():
                    cells = np.asarray(value)[..., :len(weights.source_area)]
                    state[key] = (cells[donors] if np.issubdtype(cells.dtype, np.integer)
                                  else weights.intensive(cells).astype(cells.dtype))
            window.restore(state)
        service = getattr(session, "surface_service", None)
        if service is not None and physics.get("surface_service") is not None:
            service.restore_restart_state(physics["surface_service"])
        ocean = getattr(session, "ocean_pwp", None)
        if ocean is None and physics.get("ocean_pwp") is not None:
            # THE BREAKAGE THIS PREVENTS: the carried ocean columns would be dropped and the SST would jump
            # back to the member's initial field.
            raise ValueError("the moving carrier ran the PWP ocean; this member does not select --ocean-mode pwp")
        if ocean is not None:
            ocean.restore_state(physics.get("ocean_pwp"), donors if weights is not None else None)
        cpl = getattr(session, "ocean_coupled", None)
        if cpl is None and physics.get("ocean_coupled") is not None:
            raise ValueError("the checkpoint ran the coupled ocean; this run does not select --ocean-mode coupled")
        if cpl is not None:
            cpl.restore_state(physics.get("ocean_coupled"), donors if weights is not None else None)

    @staticmethod
    def _pool_name(layout, pool, name):
        return next(r["pool_name"] for r in layout.fields if r["pool"] == pool and r["name"] == name)

    def _pool_cells(self, native, layout, pool, name):
        return np.asarray(native.get_field(pool, self._pool_name(layout, pool, name)))[..., :layout.dimensions["nCells"]]

    # ----------------------------------------------------------------- export
    def carried_rows(self, layout):
        """The physics rows a carrier seals and a resume restores.

        The move set (``carried_rows``), plus every sfc_input cell field (a same-mesh resume keeps evolving SST/ice
        and surface roles) and every word an active scheme reads back on its next call (``persistent``), the ones
        the restart stream omits too.  A remapped move restores the move set and those words of the schemes that are
        not the new member's own geography (``restore_physics``).  A resume restores the extra words its carrier holds:
        a carrier sealed before they were carried resumes as it did.
        THE BREAKAGES THIS FIXES: RUC's frozen-soil flag keepfr3d is not in the RRFS fork's restart stream, so a
        restart began it again from the init (hrrrv5 x1.2562); and a moving segment's carrier held neither these
        words nor the continuation, so a same-mesh resume of a moving run (crash recovery, a stay on the carrier
        member) was not the uninterrupted run (x-build-moving-mpasphys, "NOT bit for bit"; fix0414/resume).  A move
        left keepfr3d and the held cloud fraction at the new member's zeroes (hrrrv5 region, 21 May 2024 12Z).
        """
        selected = carried_rows(layout)
        moving = getattr(self, '_restoring_moving', False)
        seen = {(row['pool'], row['name']) for row in selected}
        cells = lambda row: (row['kind'] != 'character'
                             and row['dimensions'] and row['dimensions'][-1] == 'nCells'
                             and not any(size == 0 for size in row['shape']))
        surface = [row for row in layout.fields
                   if row['pool'] == 'sfc_input' and cells(row) and (row['pool'], row['name']) not in seen]
        seen.update((row['pool'], row['name']) for row in surface)
        persistent = [row for row in layout.fields
                      if row['pool'] not in DYCORE_POOLS and cells(row) and not row.get('components')
                      and (row['pool'], row['name']) not in seen
                      and ((row['pool'], row['name']) in self.persistent or (None, row['name']) in self.persistent)]
        extra = [row for row in persistent if row['name'] not in GEOGRAPHY] if moving else surface + persistent
        if getattr(self, '_restoring', False) and self.carrier is not None:
            held = self.carrier['physics']['fields']
            extra = [row for row in extra if f"{row['pool']}.{row['name']}" in held]
        return selected + extra

    def continuation_state(self, session) -> dict[str, Any]:
        """The start-of-run state a continuation resumes: scheme SAVE flags, the running accumulators and the
        physics clock's start hour.

        A native run starts every scheme's first-call SAVE flags and the diagnostics accumulators again, and takes
        its physics start hour (gmt) from its own start; the uninterrupted run is past both and keeps its start
        hour.  Sealed in every carrier (a checkpoint, a moving seal); read only by a same-mesh continuation
        (``CheckpointRoute.resume_continues``).  Same-host ranks seal the words their snapshot assembled from every
        rank (``session.continuation``, moving_mpi_v842.DistributedMoving._snapshot).
        """
        from .checkpoint_v842 import rank_continuation
        assembled = getattr(session, 'continuation', None)
        return dict(continuation=rank_continuation(session) if assembled is None else assembled)

    def restore_period_totals(self, diagnostics) -> list[str]:
        """Hand the carried period sums to this segment's output diagnostics, which take them up at its first frame."""
        totals, self.period_totals = self.period_totals, None
        return hand_on_period_totals(totals, diagnostics)

    def physics_clock_offset(self, dt):
        """(steps, seconds) the physics clock starts at: a move starts its own clock (``CheckpointRoute``)."""
        return 0, 0.0

    def export(self, path, *, session, dycore, mesh, vertical, names, layout, step, dt, handoff=None) -> dict[str, Any]:
        """Seal the dycore state and the carried native physics state at this step."""
        payload, summary = self.carrier_payload(session=session, dycore=dycore, mesh=mesh, vertical=vertical,
                                                names=names, layout=layout, step=step, dt=dt)
        if handoff is not None:
            # A move whose next segment runs in this resident process: the carrier stays in memory.
            from . import moving_resident_v842 as resident
            return resident.store_carrier(Path(path), payload, summary, handoff)
        return _write_sealed(Path(path), payload, summary, out_of_band=out_of_band_on())

    def carrier_payload(self, *, session, dycore, mesh, vertical, names, layout, step, dt):
        """The carrier ``export`` seals, and its receipt summary.

        Same-host ranks seal each rank's words in its own shard (checkpoint_shards_v842); ``load_carrier``
        assembles the shards and builds this same payload from them, so every reader gets the words one card's
        carrier holds.
        """
        # The pools as the step's publication leaves them, read without writing the host pools (SealedPools).
        native, cp = SealedPools(session), dycore.cp
        atmosphere = dycore.atmosphere
        model_seconds = self.offset_seconds + step * dt
        state = {name: cp.asnumpy(getattr(atmosphere.state, name)) for name in STATE_FIELDS}
        state.update({name: cp.asnumpy(getattr(atmosphere.saved, name)) for name in SAVED_FIELDS})
        if getattr(dycore, "regional_v841", None) is not None:
            # A limited-area dycore holds native's garbage element as the last cell/edge of every state array
            # (cuda_regional_forecast_v841._PaddedState/_PaddedSaved); the carrier holds the solve extent, the
            # shape the regional dycore pads again when it opens on a resume.  THE BREAKAGE THIS FIXES
            # (fix/hex-lam-da-v842): a limited-area checkpoint resumed with the garbage element padded twice.
            n_cells, n_edges = int(mesh.dimensions["nCells"]), int(mesh.dimensions["nEdges"])
            extent = {name: n_edges if name in ("rho_u", "normal_velocity") else n_cells
                      for name in (*STATE_FIELDS, *SAVED_FIELDS)}
            for name, value in state.items():
                if value.shape[-1] != extent[name] + 1:
                    raise ValueError(f"limited-area carrier: {name} is not the padded solve extent "
                                     f"({value.shape[-1]} against {extent[name]} + 1)")
                state[name] = np.ascontiguousarray(value[..., :extent[name]])
        rows = self.carried_rows(layout)
        pools = {_key(row, level): native.get_field(row["pool"], row["pool_name"], level=level)
                 for row in rows for level in range(1, row["nlevels"] + 1)}
        window = getattr(session, "precipitation_window", None)
        service = getattr(session, "surface_service", None)
        physics = dict(suite=getattr(session.config, "suite", None), pools=pools,
                       fields={f"{r['pool']}.{r['name']}": dict(dimensions=r["dimensions"], nlevels=r["nlevels"],
                                                                 kind=r["kind"]) for r in rows},
                       categories={name: self._pool_cells(native, layout, "sfc_input", name) for name in CATEGORY_FIELDS},
                       isice=int(np.asarray(native.get_field(
                           "sfc_input", self._pool_name(layout, "sfc_input", "isice_lu"))).reshape(-1)[0]),
                       window=None if window is None else window.snapshot(),
                       surface_service=None if service is None else service.restart_state(),
                       # The physics alarms' phase (radiation, convection, buckets) on this segment's elapsed
                       # clock, and that clock at the seal (restore_alarm_phase rebases it).  A checkpoint
                       # continuation's clock starts at its offset (CheckpointRoute.physics_clock_offset).
                       manager=_manager_state(session),
                       manager_elapsed=str(Fraction(str(self.physics_clock_offset(dt)[1]))
                                           + Fraction(str(step)) * Fraction(str(dt))))
        physics['ocean_pwp'] = (None if getattr(session, 'ocean_pwp', None) is None
                                else session.ocean_pwp.restart_state())
        if getattr(session, 'ocean_coupled', None) is not None:
            physics['ocean_coupled'] = session.ocean_coupled.restart_state()
        physics.update(self.continuation_state(session))
        totals = period_total_state(session)
        if totals:
            physics['period_totals'] = totals
        valid = (datetime.strptime(self.origin_time, TIME_FORMAT) + timedelta(seconds=model_seconds)).strftime(TIME_FORMAT)
        payload = dict(schema=SCHEMA, route="mpas-suite", time_seconds=float(model_seconds),
                       origin_time=self.origin_time, valid_time=valid, state=state, mesh=mesh, vertical=vertical,
                       scalar_names=list(names), physics=physics,
                       stochastic=(None if getattr(dycore, 'stochastic', None) is None else
                                   dycore.stochastic.process.snapshot()),
                       chemistry=(None if getattr(dycore, 'chemistry', None) is None else
                                  dycore.chemistry.restart_state()),
                       waves=(None if getattr(session, 'wave_binding', None) is None else
                              session.wave_binding.service.snapshot()))
        return payload, dict(
            physics_fields=len(rows), physics_words=int(sum(np.asarray(v).size for v in pools.values())),
            state={k: list(v.shape) for k, v in state.items()})

    # ----------------------------------------------------------------- per step: shock series, frames, stop
    def host_publication_required(self, step, *, steps, dt) -> bool:
        """Only tracker frames and the final carrier consume host pool mirrors.

        Shock diagnostics read resident columns directly. Stream capture also
        reads device buffers; neither needs the full compatibility publication.
        Keep the same exact frame predicate as after_step, including restarts.
        """
        if step >= steps:
            return True
        seconds = self.offset_seconds + step * dt
        return (self.control is not None and seconds % self.frame_seconds == 0
                and not (step == 0 and self.carrier is not None))

    def after_step(self, step, *, steps, dt, columns, session, dycore, mesh, vertical, names, layout, out) -> bool:
        """Shock series, tracker frame and the controller's verdict after a completed step; True stops."""
        model_seconds = self.offset_seconds + step * dt
        cp = dycore.cp
        n = layout.dimensions["nCells"]
        if self.shock:
            pressure = cp.asnumpy(columns.psfc_p).reshape(-1)[:n].astype(np.float64)
            row = dict(model_seconds=model_seconds, surface_pressure_tendency_abs_max_pa_s=None,
                       vertical_velocity_abs_max=float(cp.abs(dycore.atmosphere.saved.vertical_velocity).max()))
            if self._pressure is not None:
                difference = (pressure - self._pressure) / dt
                peak = int(np.argmax(abs(difference)))
                area = np.asarray(mesh.arrays["areaCell"], dtype=np.float64)[:n]
                row.update(surface_pressure_tendency_abs_max_pa_s=float(abs(difference[peak])),
                           surface_pressure_tendency_area_rms_pa_s=float(np.sqrt(np.dot(difference ** 2, area) / area.sum())),
                           surface_pressure_tendency_peak_latitude_deg=float(np.degrees(mesh.arrays["latCell"][peak])),
                           surface_pressure_tendency_peak_longitude_deg=float(np.degrees(mesh.arrays["lonCell"][peak])))
            self._pressure = pressure
            self.shock_rows.append(row)
        if self.control is None or model_seconds % self.frame_seconds or (step == 0 and self.carrier is not None):
            return False
        final = step >= steps
        path = Path(out) / f"tracker-frame.{int(model_seconds):08d}.nc"
        write_tracker_frame(path, mesh=mesh, native=session.native, layout=layout, columns=columns,
                            vertical=vertical, cp=cp)
        self.frames.append(str(path))
        self.control.frame_written(model_seconds=model_seconds, history_path=str(path), final=final)
        if step == 0:
            # As on the ArWen route, the start frame is only reported: a stop, a verdict or a seal is taken
            # after a completed step, never before the first (a move at the start has nothing to carry).
            return False
        def seal(target):
            publish_after_output(session)
            return self.export(target, session=session, dycore=dycore, mesh=mesh, vertical=vertical,
                               names=names, layout=layout, step=step, dt=dt)
        return bool(self.control.at_frame(model_seconds=model_seconds, final=final, seal=seal))

    def finish(self, *, step, session, dycore, mesh, vertical, names, layout, dt) -> None:
        if self.export_path:
            publish_after_output(session)
            # A move whose next segment runs in this resident process hands the carrier over in memory
            # (moving_resident_v842); every other stop seals it to its file as before.
            from . import moving_resident_v842 as resident
            self.export_receipt = self.export(self.export_path, session=session, dycore=dycore, mesh=mesh,
                                              vertical=vertical, names=names, layout=layout, step=step, dt=dt,
                                              handoff=resident.hands_off(self.control))

    def receipt(self) -> dict[str, Any]:
        return {"moving_boundary_export": self.export_receipt, "moving_remap": self.remap_receipt,
                "moving_control": None if self.control is None else self.control.receipt(),
                "clock_offset_seconds": self.offset_seconds, "remap_shock_series": self.shock_rows,
                "moving_origin_time": self.origin_time, "tracker_frames": self.frames}


def publish_after_output(session) -> None:
    """Publish the device words to the host pools before a seal reads them.

    The step's publication ran before its output event, whose resets (refl10cm_1km_max, the hail maxima:
    mpas_atm_core.F:877-890,968-990) changed the device words since; a seal holds what the next step reads, as
    CheckpointRoute.after_step does.  THE BREAKAGE THIS FIXES: a same-mesh moving resume carried the last frame's
    1 km reflectivity maximum into the next frame (x1.2562 convection_permitting, 18 diag words at the first frame
    after the resume; fix0414/resume).
    """
    publish = getattr(session, 'publish', None)
    if callable(publish):
        publish()


class SealedPools:
    """``get_field`` for a checkpoint seal: each pool field as the step's publication would leave it in the host
    pools, taken into a fresh host array the seal owns and lets go of once it is written.

    A field the card holds (the device views' resident buffers) is the host storage outside the card's extent with
    the card's words inside it, downloaded as ``NativeDevicePoolViews.publish`` downloads them (4-byte words through
    a uint32 view, Fortran order), so the words are the ones publish + ``get_field`` gave.  Every other field is
    ``native.get_field`` (the host is its authority).  The host pools themselves are not written.

    THE COST THIS REMOVES (seal-mem, 21 Nov 2026): a seal published every resident pool into the host pools first.
    Those pages are zero pages the run never touches otherwise (frames read the card), so the first seal made them
    resident for the rest of the run, and every seal held the pools twice (the mirror and the shard's copy).  On two
    hosts of the 43,324-cell 3 km disc the lead rank kept 0.55 GiB after the 1 h seal; four ranks of the 337,297-cell
    disc on one box kept 13.6 GiB, and the 2 h seal over the last frame peaked at 80.7 GiB.
    """

    def __init__(self, session):
        self.native = getattr(session, 'native', None)     # a snapshot with no pool words never asks
        views = getattr(session, 'device_pools', None)
        self.resident = ({} if views is None or not getattr(views, 'resident', False)
                         else getattr(views, 'resident_buffers', {}))

    def get_field(self, pool, name, *, level=1):
        entry = self.resident.get((pool, name, level))
        # publish() never downloads a 'prepared' (scheme scratch) field, so its host words are the authority there.
        if entry is None or pool == 'prepared':
            return self.native.get_field(pool, name, level=level)
        host, packed, selection = entry
        words = np.array(host, order='F', copy=True)
        words[selection] = _download(packed)
        return words


def _download(packed):
    """A device field's words on the host, as NativeDevicePoolViews.publish downloads them."""
    if not hasattr(packed, 'get'):
        return np.asarray(packed)
    if packed.dtype in (np.float32, np.int32):
        return packed.view(np.uint32).get(order='F').view(packed.dtype)
    return packed.get()


def _manager_state(session):
    manager = getattr(getattr(session, "driver", None), "manager", None)
    return None if manager is None else manager.restart_state()


def conservation(receipt: dict[str, Any]) -> dict[str, float]:
    """Largest relative change of dry mass, theta mass and each tracer across the move."""
    def relative(item):
        before = float(item["before"])
        return abs(float(item["absolute_error"]) / before) if before else abs(float(item["absolute_error"]))
    tracers = {name: relative(item) for name, item in receipt["tracer_totals_kg"].items()}
    return dict(mass=relative(receipt["mass_total_kg"]), theta_mass=relative(receipt["theta_mass_total_kg_kelvin"]),
                tracer=max(tracers.values(), default=0.0), tracers=tracers)


def write_tracker_frame(path, *, mesh, native, layout, columns, vertical, cp) -> None:
    """The fields the moving controller's tracker reads (moving_run.history_fields), for one frame."""
    import netCDF4
    n = layout.dimensions["nCells"]
    rows = {(r["pool"], r["name"]): r["pool_name"] for r in layout.fields}

    def column(pool, name):
        key = (pool, rows.get((pool, name)))
        if key[1] is None or key not in native._fields:
            return None
        return np.asarray(native.get_field(*key))[..., :n]

    levels = int(layout.dimensions["nVertLevels"])
    zeros = np.zeros(n, np.float32)
    path = Path(path)
    temporary = path.with_suffix(".partial.nc")
    from ..netcdf_lock import NETCDF
    # netCDF-C and HDF5 are not thread-safe, and a resident process prepares the next member (its grid, init and
    # operator files) on its own thread while this frame is written: both hold the process-wide netCDF lock.
    # THE BREAKAGE THIS PREVENTS (E4 6 h moving case, 17 Dec 2026): segment 0 died with "segfault ... in
    # libhdf5" 3 s after the resident preparation of a move began, at the 0.5 h frame (moving_resident_v842.prepare).
    with NETCDF, netCDF4.Dataset(temporary, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", n)
        d.createDimension("nVertLevels", levels)
        for name in ("latCell", "lonCell"):
            d.createVariable(name, "f8", ("nCells",))[:] = np.asarray(mesh.arrays[name], dtype=np.float64)[:n]
        d.createVariable("ter", "f4", ("nCells",))[:] = np.asarray(vertical.zgrid)[0, :n]
        d.createVariable("surface_pressure", "f4", ("Time", "nCells"))[0] = cp.asnumpy(columns.psfc_p).reshape(-1)[:n]
        for target, (pool, name) in (("pressure", ("diag", "pressure")), ("theta", ("diag", "theta")),
                                     ("u_zonal", ("diag", "uReconstructZonal")),
                                     ("v_meridional", ("diag", "uReconstructMeridional"))):
            d.createVariable(target, "f4", ("Time", "nCells", "nVertLevels"))[0] = column(pool, name).T
        for target in ("u10", "v10"):
            value = column("diag_physics", target)
            d.createVariable(target, "f4", ("Time", "nCells"))[0] = zeros if value is None else value
        # The setup targets' fields (moving_run.history_fields): cape_shear reads qv columns and its storms
        # (refl10cm), boundary the 2 m fields. THE BREAKAGE THIS PREVENTS (a recorded run, CAPE x
        # shear 3 km on MPAS convection-permitting, 2026-10-24): the frame carried only the cyclone fields and the
        # controller stopped at the first frame with "IndexError: qv not found".
        qv = scalar_column(native, layout, "qv", n, levels)
        if qv is not None:
            d.createVariable("qv", "f4", ("Time", "nCells", "nVertLevels"))[0] = qv
        refl = column("diag_physics", "refl10cm_max")
        if refl is not None:
            d.createVariable("refl10cm", "f4", ("Time", "nCells"))[0] = np.asarray(refl).reshape(-1)[:n]
        for target, source in (("t2m", "t2m"), ("q2", "q2")):
            value = column("diag_physics", source)
            if value is not None:
                d.createVariable(target, "f4", ("Time", "nCells"))[0] = np.asarray(value).reshape(-1)[:n]
    temporary.replace(path)


def scalar_column(native, layout, name, n, levels):
    """One species of the native ``scalars`` var_array as (nCells, nVertLevels), or None when it is not active."""
    row = next((r for r in layout.fields if r["name"] == "scalars"), None)
    components = tuple((row or {}).get("components") or ())
    if row is None or name not in components or (row["pool"], row["pool_name"]) not in native._fields:
        return None
    value = np.asarray(native.get_field(row["pool"], row["pool_name"]))
    axis = next(a for a, size in enumerate(value.shape) if size == len(components))
    species = np.take(value, components.index(name), axis=axis)
    if species.ndim != 2:
        return None
    if species.shape[0] == levels and species.shape[1] != levels:
        species = species.T
    return np.ascontiguousarray(species[:n, :levels], dtype=np.float32)

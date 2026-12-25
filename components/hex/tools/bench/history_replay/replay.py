"""Replay a real history frame through the engine-column history writer, with no card.

The frame is read once into a raw-word cache (``frame_cache.py``). Each repeat then:

1. loads the words into owned arrays, as the rank downloads hand them over (not timed: that is the card's part);
2. with several ranks, cuts every field into the ranks' local slabs with the layouts the forecast builds for
   that mesh and rank count (``samehost_layouts_v841.build_assets``: the bundled METIS, 3 halo rings), and
   moves rank 1.. slabs to "rank 0" the way the forecast does: same-host ranks through ``rank_processes.Link``
   over AF_UNIX (memfd), and with ``--hosts 2`` the second half of the ranks over TCP (loopback here), each
   rank on its own connection (timed: ``transfer``);
3. hands the frame to the forecast's own ``_AsyncHistoryWriter`` (``drivers/samehost_forecast_v841``) with the
   forecast's own ``write_snapshot_netcdf`` and module constants bound for the mesh: its ``build`` runs the
   real ``assemble_owned_arrays``; the class hashes every array, spools the frame (``history_spool``) and runs
   the writer child (``history_deflate`` + ``history_writer.atomic_write``). The child is the class's own
   child script with timers around each step it already takes;
4. checks the file: the first repeat of each case value for value against the input words (every variable,
   ``refl10cm_max`` against the max of ``refl10cm``), later repeats by SHA-256 against the first.

Stage seconds go to a JSONL file, one row per repeat. Nothing is written outside ``--work``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_cache  # noqa: E402

MIB = 1 << 20


# ----------------------------------------------------------------------------------------------- module binding
def scalar_names(manifest: dict, default: tuple) -> tuple[str, ...]:
    """The species row the forecast had bound when it wrote the frame.

    The writer gives each species of ``SCALAR_NAMES`` its declared units and every other array the history units
    (empty for a number concentration), so the frame's own units say which row was bound: the longest registered
    row whose declared units every one of its species carries in the frame, else the module's own default.
    """
    from woof.hex import species_row
    variables = manifest["variables"]
    rows = [row.names() for row in species_row._ROWS.values()] + [tuple(k) for k in species_row._EXTENDED_ROWS]
    fits = sorted({names for names in rows if set(names) <= set(variables)}, key=len, reverse=True)
    for names in [*fits, tuple(default)]:
        try:
            row = species_row.species_row_for_names(names)
            if all(str(row.declaration(n).units) == str(variables[n]["attrs"].get("units", "")) for n in names):
                return tuple(names)
        except Exception:  # noqa: BLE001 - a row that cannot be bound is not the one
            continue
    return tuple(default)


def bind(manifest: dict, scalars=None):
    """Bind the writer module's mesh constants as the forecast does before its first frame."""
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    dims = manifest["dimensions"]
    proof.N_CELLS = int(dims["nCells"])
    proof.N_EDGES = int(dims["nEdges"])
    proof.N_LEVELS = int(dims["nVertLevels"])
    proof.N_INTERFACES = int(dims.get("nVertLevelsP1", proof.N_LEVELS + 1))
    proof.N_SOIL_LEVELS = int(dims.get("nSoilLevels", 0))
    proof.SCALAR_NAMES = tuple(scalars) if scalars else scalar_names(manifest, proof.SCALAR_NAMES)
    commit = manifest["global_attrs"].get("arwen_commit")
    if commit:
        proof.ARWEN_COMMIT = commit
    proof.CHEMISTRY_CONFIG = None
    return proof


# ----------------------------------------------------------------------------------------------- layouts
def layouts_for(grid: Path, ranks: int, work: Path):
    from woof.hex.drivers.samehost_layouts_v841 import build_assets
    from woof.hex.partition_assets_v841 import load_layouts_npz
    out = work / "parts" / f"{Path(grid).stem}-{ranks}"
    began = time.perf_counter()
    receipt = build_assets(Path(grid), ranks=ranks, output_dir=out)
    layouts = load_layouts_npz(receipt["layouts"], expect_mesh_sha256=receipt["grid_sha256"],
                               expect_part_sha256=receipt["part_sha256"], expect_halo_rings=receipt["halo_rings"],
                               expect_replicated_cells=tuple(receipt["replicated_cells"]))
    return layouts, receipt, time.perf_counter() - began


def slab(arrays: dict, layout) -> dict:
    """One rank's local words of every field (owned then halo, the layout's order), owned copies."""
    out = {}
    for name, array in arrays.items():
        index = layout.edge_l2g if name == "normal_u" else layout.cell_l2g
        out[name] = np.ascontiguousarray(np.take(array, np.asarray(index, dtype=np.int64), axis=-1))
    return out


# ----------------------------------------------------------------------------------------------- the ranks
def sender_main(argv) -> int:
    """A rank process (or a joined host's ranks): build slabs, connect, wait for go, send its slabs."""
    from woof.hex.rank_processes import Link
    from woof.hex.partition_assets_v841 import load_layouts_npz
    a = json.loads(argv[0])
    manifest = json.loads((Path(a["cache"]) / "manifest.json").read_text())
    layouts = load_layouts_npz(a["layouts"], expect_mesh_sha256=a["mesh_sha"], expect_part_sha256=a["part_sha"],
                               expect_halo_rings=a["halo"], expect_replicated_cells=())
    names = a.get("names") or [n for n in manifest["variables"] if n not in frame_cache.STATIC]
    mapped = {n: np.load(Path(a["cache"]) / f"{n}.npy", mmap_mode="r") for n in names}
    cut = {rank: 0.0 for rank in a["ranks"]}
    links = {}
    for rank in a["ranks"]:
        if a["family"] == "unix":
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(a["address"])
        else:
            host, port = a["address"]
            sock = socket.create_connection((host, port))
            from woof.hex.multihost import _tune
            _tune(sock)
        link = Link(sock, timeout=3600, name=f"bench-{rank}")
        link.send({"rank": rank})
        links[rank] = link

    def run(rank):
        # One message per field: a rank's whole frame is not held twice on a host that has room for it once.
        link = links[rank]
        layout = layouts[rank]
        assert link.recv() == "go"
        for name in names:
            s = time.perf_counter()
            index = layout.edge_l2g if name == "normal_u" else layout.cell_l2g
            block = np.ascontiguousarray(np.take(mapped[name], np.asarray(index, dtype=np.int64), axis=-1))
            cut[rank] += time.perf_counter() - s
            link.send({name: block})
            del block
        link.send({"__cut_seconds__": cut[rank]})
        link.recv()  # the receiver's ack, so the process outlives its data
    threads = [threading.Thread(target=run, args=(rank,)) for rank in a["ranks"]]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return 0


def gather(arrays: dict, layouts, receipt: dict, cache: Path, ranks: int, hosts: int, work: Path) -> tuple[list, dict]:
    """Slabs of every rank on 'rank 0': rank 0's own, same-host ranks over AF_UNIX, the second host's over TCP."""
    from woof.hex.rank_processes import Link
    from woof.hex.multihost import _tune
    per_host = ranks // hosts
    local = list(range(1, per_host))
    remote = list(range(per_host, ranks))
    unix_path = str(work / f".bench-{os.getpid()}.sock")
    servers, procs = [], []
    common = {"cache": str(cache), "layouts": receipt["layouts"], "mesh_sha": receipt["grid_sha256"],
              "part_sha": receipt["part_sha256"], "halo": receipt["halo_rings"], "names": sorted(arrays)}
    if local:
        unix = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        unix.bind(unix_path)
        unix.listen(len(local))
        servers.append((unix, len(local)))
        procs.append(subprocess.Popen([sys.executable, __file__, "--sender",
                                       json.dumps({**common, "ranks": local, "family": "unix", "address": unix_path})]))
    if remote:
        tcp = socket.create_server(("127.0.0.1", 0), backlog=len(remote))
        servers.append((tcp, len(remote)))
        procs.append(subprocess.Popen([sys.executable, __file__, "--sender",
                                       json.dumps({**common, "ranks": remote, "family": "tcp",
                                                   "address": ["127.0.0.1", tcp.getsockname()[1]]})]))
    own = slab(arrays, layouts[0])
    arrays.clear()
    links = {}
    for server, count in servers:
        server.settimeout(3600)
        for _ in range(count):
            sock, _ = server.accept()
            if sock.family != socket.AF_UNIX:
                _tune(sock)
            link = Link(sock, timeout=3600, name="bench-recv")
            links[link.recv()["rank"]] = link
    received = {0: own}
    began = time.perf_counter()
    for link in links.values():
        link.send("go")

    cut = {}

    def take(rank):
        got = {}
        while True:
            message = links[rank].recv()
            if "__cut_seconds__" in message:
                cut[rank] = message["__cut_seconds__"]
                break
            got.update(message)
        received[rank] = got
    threads = [threading.Thread(target=take, args=(rank,)) for rank in links]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    seconds = time.perf_counter() - began
    for link in links.values():
        link.send("ok")
    for proc in procs:
        if proc.wait() != 0:
            raise SystemExit(f"a sender failed rc={proc.returncode}")
    for server, _ in servers:
        server.close()
    Path(unix_path).unlink(missing_ok=True)
    moved_local = sum(v.nbytes for r in local for v in received[r].values())
    moved_remote = sum(v.nbytes for r in remote for v in received[r].values())
    return [received[r] for r in range(ranks)], {
        "transfer_seconds": round(seconds, 3), "transfer_unix_bytes": moved_local, "transfer_tcp_bytes": moved_remote,
        # Senders cut each field's slab just before sending it (inside transfer_seconds, overlapped across ranks).
        "transfer_sender_cut_seconds_max_rank": round(max(cut.values()), 3) if cut else 0.0}


# ----------------------------------------------------------------------------------------------- the writer child
CHILD_TIMED = (
    "import time\n"
    "_t = {'child_start': time.time()}\n"
    "_p0 = time.perf_counter()\n"
    "import importlib, json, sys\n"
    "from pathlib import Path\n"
    "from woof.hex.history_spool import load_payload\n"
    "payload = load_payload(Path(sys.argv[1]))\n"
    "_t['load_payload_seconds'] = time.perf_counter() - _p0; _p = time.perf_counter()\n"
    "module = importlib.import_module(payload['module'])\n"
    "for name, value in payload['constants'].items():\n"
    "    setattr(module, name, value)\n"
    "from pathlib import Path\n"
    "from woof.hex import history_deflate, history_writer\n"
    "history_deflate.prepare()\n"
    "_t['import_prepare_seconds'] = time.perf_counter() - _p\n"
    "target = module.write_snapshot_netcdf\n"
    "import functools\n"
    "@functools.wraps(target)\n"
    "def timed_write(*a, **k):\n"
    "    s = time.perf_counter()\n"
    "    try:\n"
    "        return target(*a, **k)\n"
    "    finally:\n"
    "        _t['netcdf_write_seconds'] = time.perf_counter() - s\n"
    "digest = target.__history_digest__\n"
    "def timed_digest(path):\n"
    "    s = time.perf_counter()\n"
    "    try:\n"
    "        return digest(path)\n"
    "    finally:\n"
    "        _t['digest_seconds'] = time.perf_counter() - s\n"
    "timed_write.__history_digest__ = timed_digest\n"
    "sync = history_writer._sync_file\n"
    "def timed_sync(path):\n"
    "    s = time.perf_counter()\n"
    "    try:\n"
    "        return sync(path)\n"
    "    finally:\n"
    "        _t['fsync_seconds'] = time.perf_counter() - s\n"
    "history_writer._sync_file = timed_sync\n"
    "args = (Path(payload['path']), payload['snapshot'], payload['static'])\n"
    "_p = time.perf_counter()\n"
    "with history_deflate.frame(timed_write, args) as stats:\n"
    "    _t['deflate_setup_seconds'] = time.perf_counter() - _p; _a = time.perf_counter()\n"
    "    record = history_writer.atomic_write(timed_write, *args)\n"
    "    _t['atomic_write_seconds'] = time.perf_counter() - _a\n"
    "_t['child_seconds'] = time.perf_counter() - _p0\n"
    "record['deflate'] = stats\n"
    "record['bench_child'] = _t\n"
    "open(sys.argv[2], 'w').write(json.dumps(record))\n"
)


def writer_class():
    from woof.hex.drivers.samehost_forecast_v841 import _AsyncHistoryWriter

    class TimedWriter(_AsyncHistoryWriter):
        """The forecast's writer with the timers the bench adds; the steps are the class's own."""
        _CHILD = CHILD_TIMED

        def _write_in_child(self, step, path, snapshot, static, *, before_launch=None):
            began = time.perf_counter()
            record = super()._write_in_child(step, path, snapshot, static, before_launch=before_launch)
            record["write_in_child_seconds"] = time.perf_counter() - began
            return record
    return TimedWriter


class Sampler:
    """Host memory of the output path while one frame is written: the writer process, the frame maps and this
    process (the bench's "rank 0"), every second; peaks returned. Page cache of the input words is not counted."""

    def __init__(self, writer) -> None:
        self.writer = writer
        self.peaks = {"writer_rss_bytes": 0, "map_bytes": 0, "rank0_rss_bytes": 0, "rank0_anon_bytes": 0}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @staticmethod
    def _anon(pid: int) -> int:
        try:
            with open(f"/proc/{pid}/status") as stream:
                for line in stream:
                    if line.startswith("RssAnon:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return 0

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            row = self.writer._pipeline.sample()
            for key in ("writer_rss_bytes", "map_bytes", "rank0_rss_bytes"):
                self.peaks[key] = max(self.peaks[key], int(row.get(key) or 0))
            self.peaks["rank0_anon_bytes"] = max(self.peaks["rank0_anon_bytes"], self._anon(os.getpid()))
            self.peaks["writer_anon_bytes"] = max(self.peaks.get("writer_anon_bytes", 0),
                                                  self._anon(self.writer._pipeline._child.pid))

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join()
        peaks = dict(self.peaks)
        # The output path's own memory: frame maps (tmpfs) + the writer's private pages + this process's private
        # pages. Shared file pages (the writer's maps of the frame map, cache words) are not counted twice.
        peaks["output_bytes_peak_sum"] = (peaks["map_bytes"] + peaks.get("writer_anon_bytes", 0)
                                          + peaks["rank0_anon_bytes"])
        peaks["output_gb_peak_sum"] = round(peaks["output_bytes_peak_sum"] / 1e9, 2)
        return peaks


# ----------------------------------------------------------------------------------------------- check
def _bits(array: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(array)
    return array.view(f"u{array.dtype.itemsize}") if array.dtype.kind in "fi" else array


def _check_vars(args):
    path, cache, names = args
    from netCDF4 import Dataset
    bad = []
    with Dataset(path) as dataset:
        dataset.set_auto_mask(False)
        for name in names:
            variable = dataset.variables[name]
            got = variable[...]
            if name == "refl10cm_max":
                want = np.max(np.load(Path(cache) / "refl10cm.npy"), axis=0)
            else:
                want = np.load(Path(cache) / f"{name}.npy")
            if variable.dimensions[:1] == ("Time",):
                got = got[0]
            if got.ndim == 2:
                got = got.T
            same = got.shape == want.shape and got.dtype == want.dtype and np.array_equal(_bits(got), _bits(want))
            del got, want
            if not same:
                bad.append(name)
    return bad


def check(path: Path, cache: Path, manifest: dict) -> dict:
    """Every variable of the written file against the input words, bit for bit (NaN payloads included)."""
    from netCDF4 import Dataset
    began = time.perf_counter()
    with Dataset(path) as dataset:
        names = [n for n in dataset.variables if n != "xtime"]
        xtime = b"".join(dataset.variables["xtime"][0].tolist()).decode().strip() if "xtime" in dataset.variables else None
    missing = sorted(set(manifest["variables"]) - set(names))
    groups = [names[i::6] for i in range(6)]
    # A process pool that says when a worker dies. THE BREAKAGE THIS PREVENTS (verify 2 of the second pass, 27 Nov
    # 2026): the out-of-memory killer took a multiprocessing.Pool worker twice and the repeat waited in a futex for
    # ever; ProcessPoolExecutor raises BrokenProcessPool instead, and the repeat fails by name.
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    context = multiprocessing.get_context("spawn")
    try:
        with ProcessPoolExecutor(min(6, len(names)), mp_context=context) as pool:
            bad = sorted(sum(pool.map(_check_vars, [(str(path), str(cache), g) for g in groups if g]), []))
    except BrokenProcessPool as error:
        raise SystemExit(f"refused: a comparer worker died ({error}); most likely the host's memory limit took it. "
                         f"This repeat's values were not checked") from error
    return {"variables_checked": len(names), "variables_differ": bad, "variables_missing": missing,
            "xtime_equal": xtime == manifest.get("xtime"), "values_identical": not bad and not missing,
            "check_seconds": round(time.perf_counter() - began, 1)}


def sha256(path: Path) -> str:
    from woof.hex.file_digest import sha256_file
    return sha256_file(path)


# ----------------------------------------------------------------------------------------------- one repeat
def mem_available() -> int:
    with open("/proc/meminfo") as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


def batched(args, manifest, layouts, receipt, rep: int) -> dict:
    """Ranks to rank 0 and the assembly for every field and every byte of the frame, a batch of fields at a time.

    For a host that cannot hold the frame twice: transfer and assembly are per field, so their seconds summed over
    the batches are the whole frame's. The writer is not run here: its input is the assembled frame, which is
    checked equal to the 1-rank input word for word, so the writer's stages are the 1-rank case's.
    """
    from woof.hex.drivers.samehost_identity_v841 import assemble_owned_arrays
    cache, work = Path(args.cache), Path(args.work)
    names = [n for n in manifest["variables"] if n not in frame_cache.STATIC]
    sizes = {n: int(np.prod(manifest["variables"][n]["shape"])) * np.dtype(manifest["variables"][n]["dtype"]).itemsize
             for n in names}
    limit = int(args.batch_gib * 2**30)
    batches, current, held = [], [], 0
    for name in sorted(names, key=lambda n: -sizes[n]):
        if current and held + sizes[name] > limit:
            batches.append(current)
            current, held = [], 0
        current.append(name)
        held += sizes[name]
    if current:
        batches.append(current)
    row = {"case": f"r{args.ranks}-h{args.hosts}", "repeat": rep, "ranks": args.ranks, "hosts": args.hosts,
           "cells": manifest["dimensions"]["nCells"], "levels": manifest["dimensions"]["nVertLevels"],
           "raw_bytes": manifest["raw_bytes"], "frame": manifest["frame"], "batches": len(batches),
           "batch_gib": args.batch_gib, "writer": "not run in batches: its input equals the 1-rank case's"}
    totals = {"transfer_seconds": 0.0, "transfer_unix_bytes": 0, "transfer_tcp_bytes": 0,
              "transfer_sender_cut_seconds_max_rank": 0.0, "assemble_seconds": 0.0}
    differ = []
    kinds_all = {name: "edge" if name == "normal_u" else "cell" for name in names}
    # assemble_owned_arrays plans the halo tables (build_all) on every call: once a frame in a forecast, once a
    # batch here. Its own seconds are measured so the extra batches can be taken off.
    from woof.hex.partition_samehost_tables_v841 import build_all
    began = time.perf_counter()
    build_all(layouts)
    tables = time.perf_counter() - began
    for batch in batches:
        mapped = {n: np.load(cache / f"{n}.npy", mmap_mode="r") for n in batch}
        blocks, moved = gather(mapped, layouts, receipt, cache, args.ranks, args.hosts, work)
        for key in ("transfer_seconds", "transfer_unix_bytes", "transfer_tcp_bytes",
                    "transfer_sender_cut_seconds_max_rank"):
            totals[key] += moved[key]
        began = time.perf_counter()
        assembled = assemble_owned_arrays(layouts, blocks, kinds={n: kinds_all[n] for n in batch}, consume=True)
        totals["assemble_seconds"] += time.perf_counter() - began
        del blocks
        for name in batch:
            want = np.load(cache / f"{name}.npy", mmap_mode="r")
            if not np.array_equal(_bits(assembled.pop(name)), _bits(want)):
                differ.append(name)
    totals["assemble_seconds_summed_batches"] = totals["assemble_seconds"]
    totals["halo_tables_seconds"] = tables
    totals["assemble_seconds"] = totals["assemble_seconds"] - (len(batches) - 1) * tables
    row.update({k: round(v, 3) if isinstance(v, float) else v for k, v in totals.items()})
    row["check"] = {"assembled_equals_input": not differ, "fields_differ": differ, "fields": len(names)}
    return row


def repeat(args, manifest, layouts, receipt, rep: int) -> dict:
    cache, work = Path(args.cache), Path(args.work)
    ranks, hosts = args.ranks, args.hosts
    spool_in_memory = os.environ.get("WOOF_HEX_HISTORY_SPOOL", "/dev/shm").startswith("/dev/shm")
    words = 0.0 if (args.mapped and ranks == 1) else (1.15 if ranks > 1 else 1.0)
    need = int(manifest["raw_bytes"] * (words + (1.0 if spool_in_memory else 0.0))) + (4 << 30)
    # The frame maps of a forecast side that died (a repeat killed by the host's memory limit) are RAM: give them
    # back first, as the writer pipeline does when it starts. THE BREAKAGE THIS PREVENTS (close 2, the RTX 5090 host, 27 Nov
    # 2026): one repeat killed at 15 km left its 35 GB map in /dev/shm, and this check then refused every later repeat
    # before any pipeline could sweep it.
    from woof.hex import history_pipeline
    from woof.hex.history_spool import sweep_dead_frames
    sweep_dead_frames(Path(os.environ.get(history_pipeline.ROOT_ENVIRONMENT, "/dev/shm")))
    if mem_available() < need:
        raise SystemExit(f"refused: this case needs about {need / 2**30:.1f} GiB of free host memory (the frame is "
                         f"{manifest['raw_bytes'] / 2**30:.1f} GiB of words{', held once more in the /dev/shm spool' if spool_in_memory else ''}"
                         f"{', plus rank halos' if ranks > 1 else ''}); {mem_available() / 2**30:.1f} GiB is available. "
                         "Set WOOF_HEX_HISTORY_SPOOL to a folder on the disk to spool there instead")
    row = {"case": f"r{ranks}-h{hosts}", "repeat": rep, "ranks": ranks, "hosts": hosts,
           "cells": manifest["dimensions"]["nCells"], "levels": manifest["dimensions"]["nVertLevels"],
           "raw_bytes": manifest["raw_bytes"], "frame": manifest["frame"]}
    began = time.perf_counter()
    if ranks > 1:
        # Rank 0's own slab is cut from the cache; the other ranks' slabs are cut by their senders.
        snapshot, static, _ = frame_cache.load(cache, names=frame_cache.STATIC)
        mapped = {n: np.load(cache / f"{n}.npy", mmap_mode="r") for n in manifest["variables"]
                  if n not in frame_cache.STATIC}
        row["load_seconds_not_writer"] = round(time.perf_counter() - began, 3)
        blocks, moved = gather(mapped, layouts, receipt, cache, ranks, hosts, work)
        row.update(moved)
    else:
        snapshot, static, _ = frame_cache.load(cache, mapped=args.mapped)
        row["words"] = "mapped from the cache" if args.mapped else "owned"
        row["load_seconds_not_writer"] = round(time.perf_counter() - began, 3)
        blocks = None
    proof = sys.modules["woof.hex.drivers.run_cuda_v841_full_physics_x4"]
    out = work / "out" / f"{row['case']}-rep{rep}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / Path(manifest["frame"].split()[-1] if manifest.get("frame_bytes") else "cuda-history.stand-in.nc").name
    if path.exists():
        path.unlink()
        (path.parent / (path.name + ".durable.json")).unlink(missing_ok=True)
    hash_marks = []
    lock = threading.Lock()

    def timed_sha(array):
        s = time.perf_counter()
        value = proof.array_sha256(array)
        with lock:
            hash_marks.append((s, time.perf_counter()))
        return value
    stages = {}

    hold = {"snapshot": snapshot, "blocks": blocks}
    del snapshot, blocks

    def build():
        s = time.perf_counter()
        snapshot, blocks = hold.pop("snapshot"), hold.pop("blocks")
        if blocks is None:
            snap = snapshot
        else:
            from woof.hex.drivers.samehost_identity_v841 import assemble_owned_arrays
            kinds = {name: "edge" if name == "normal_u" else "cell" for name in blocks[0]}
            snap = {"arrays": assemble_owned_arrays(layouts, blocks, kinds=kinds, consume=True),
                    "valid_time": snapshot["valid_time"], "receipt": snapshot["receipt"]}
        stages["assemble_seconds"] = time.perf_counter() - s
        return snap, static
    Writer = writer_class()
    records, hashes = {}, {}
    started = time.perf_counter()
    writer = Writer(proof.write_snapshot_netcdf, timed_sha, records, hashes, workers=args.frames_in_flight,
                    species=tuple(args.writer_species.split(",")) if args.writer_species else tuple(proof.SCALAR_NAMES))
    row["writer_start_seconds"] = round(time.perf_counter() - started, 3)
    pipelined = writer.receipt() is not None
    row["writer_path"] = "pipeline" if pipelined else "per-frame child"
    sampler = Sampler(writer) if pipelined else None
    began = time.perf_counter()
    future = writer.submit(0, path, build)
    record = future.result()
    row["writer_span_seconds"] = round(time.perf_counter() - began, 3)
    if sampler is not None:
        row["memory"] = sampler.stop()
    writer.close()
    if pipelined:
        row["pipeline_receipt"] = writer.receipt()
    row["assemble_seconds"] = round(stages["assemble_seconds"], 3)
    if pipelined:
        timings = record.get("pipeline") or {}
        for key in ("build_seconds", "map_copy_seconds", "map_copied_fields", "hash_wait_seconds",
                    "declare_wait_seconds", "deflate_setup_seconds", "write_seconds", "rolling_flushes",
                    "rolling_flush_seconds", "fsync_seconds", "publish_wait_seconds", "rename_seconds",
                    "marker_seconds", "durable_after_last_byte_seconds", "sha256_seconds", "writer_seconds",
                    "writer_cpu_seconds", "reserve_to_durable_seconds", "handover_to_durable_seconds",
                    "reserve_to_done_seconds", "map_bytes", "slot_wait_seconds",
                    # how the bytes reached the disk (woof.hex.history_direct)
                    "direct_route", "direct", "direct_refused", "behind", "image", "image_refused", "image_no_room"):
            if key in timings:
                row[key] = timings[key]
        row["netcdf_write_seconds"] = timings.get("write_seconds")
        row["digest_seconds"] = timings.get("sha256_seconds")
        row["hash_wall_seconds"] = (round(max(e for _, e in hash_marks) - min(s for s, _ in hash_marks), 3)
                                    if hash_marks else None)
        deflate = record.get("deflate") or {}
        row["deflate"] = {k: deflate.get(k) for k in deflate if k not in ("library", "hdf5")}
        row["file_bytes"] = record.get("bytes")
        row["sha256"] = record.get("sha256")
        row["species_binding"] = (writer.receipt() or {}).get("writer_process", {}).get("species")
        row["file_mb_per_s"] = (round(record["bytes"] / MIB / row["netcdf_write_seconds"], 1)
                                if row.get("netcdf_write_seconds") else None)
        row["raw_mb_per_s_span"] = round(manifest["raw_bytes"] / MIB / row["writer_span_seconds"], 1)
        return row, path
    if hash_marks:
        row["hash_wall_seconds"] = round(max(e for _, e in hash_marks) - min(s for s, _ in hash_marks), 3)
    hand = record.get("handoff", {})
    row["spool_seconds"] = round(hand.get("seconds", 0.0), 3)
    row["spool_bytes"] = hand.get("buffer_bytes")
    row["hash_wait_after_spool_seconds"] = round(hand.get("hash_wait_seconds", 0.0), 3)
    child = record.get("bench_child", {})
    for key in ("load_payload_seconds", "import_prepare_seconds", "deflate_setup_seconds", "netcdf_write_seconds",
                "digest_seconds", "fsync_seconds", "atomic_write_seconds", "child_seconds"):
        if key in child:
            row[key] = round(child[key], 3)
    if "atomic_write_seconds" in child:
        row["publish_seconds"] = round(child["atomic_write_seconds"] - child.get("netcdf_write_seconds", 0)
                                       - max(child.get("digest_seconds", 0), child.get("fsync_seconds", 0)), 3)
    row["child_process_wall_seconds"] = round(record.get("write_in_child_seconds", 0) - hand.get("seconds", 0)
                                              - hand.get("hash_wait_seconds", 0), 3)
    deflate = record.get("deflate") or {}
    row["deflate"] = {k: deflate.get(k) for k in deflate if k not in ("library", "hdf5")}
    row["file_bytes"] = record.get("bytes")
    row["sha256"] = record.get("sha256")
    row["file_mb_per_s"] = round(record["bytes"] / MIB / row["netcdf_write_seconds"], 1) if row.get("netcdf_write_seconds") else None
    row["raw_mb_per_s_span"] = round(manifest["raw_bytes"] / MIB / row["writer_span_seconds"], 1)
    return row, path


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--sender":
        return sender_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frame", type=Path, help="a cuda-history.*.nc frame (read once into --cache)")
    parser.add_argument("--cache", type=Path, required=True, help="raw-word cache folder of the frame")
    parser.add_argument("--stand-in-from", type=Path, help="build --cache as a stand-in from this other cache")
    parser.add_argument("--grid", type=Path, help="the frame's mesh grid file (needed for --ranks > 1 and stand-ins)")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--hosts", type=int, default=1, choices=(1, 2), help="2: the second half of the ranks over TCP")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--work", type=Path, required=True, help="output and scratch folder (on the disk to measure)")
    parser.add_argument("--results", type=Path, required=True, help="JSONL file to append one row per repeat to")
    parser.add_argument("--keep", action="store_true", help="keep the written frames (default: deleted after the check)")
    parser.add_argument("--mapped", action="store_true",
                        help="1 rank: hand the writer read-only maps of the cached words, not owned copies (a shared "
                             "host that cannot hold the frame as process memory)")
    parser.add_argument("--batch-gib", type=float,
                        help="several ranks: move and assemble the frame this many GiB of fields at a time, and do "
                             "not run the writer (a host that cannot hold the frame twice)")
    parser.add_argument("--max-load", type=float, default=0.0,
                        help="wait before each repeat until the 1-minute load average is at or below this (0: never)")
    parser.add_argument("--scalar-names", help="comma list; default: the registered row the frame's variables hold")
    parser.add_argument("--writer-species",
                        help="comma list: the run's species row the writer process binds (the forecast passes "
                             "host['scalar_names']); default: the module's SCALAR_NAMES as bound above")
    parser.add_argument("--frames-in-flight", type=int, default=1, help="the writer's frames in flight (F)")
    parser.add_argument("--history-direct", choices=("direct", "behind", "image", "off"),
                        help="how the file's bytes reach the disk (WOOF_HEX_HISTORY_DIRECT; default: the writer's "
                             "own, direct): direct (HDF5 through the gpuwm_direct driver, O_DIRECT), behind "
                             "(sync_file_range behind HDF5's buffered writes), image (experimental: a memory image "
                             "copied with O_DIRECT) or off (the rolling fdatasync of 6ef265d6c)")
    args = parser.parse_args()
    if args.history_direct:
        os.environ["WOOF_HEX_HISTORY_DIRECT"] = args.history_direct
    args.work.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WOOF_TIME_LEDGER", str(args.work / "timeline.jsonl"))
    if args.stand_in_from:
        manifest = frame_cache.stand_in(args.stand_in_from, args.grid, args.cache)
    elif args.frame:
        manifest = frame_cache.cache(args.frame, args.cache)
    else:
        manifest = json.loads((args.cache / "manifest.json").read_text())
    proof = bind(manifest, args.scalar_names.split(",") if args.scalar_names else None)
    layouts = receipt = None
    layout_seconds = None
    if args.ranks > 1:
        if args.ranks % args.hosts:
            raise SystemExit("--ranks must split evenly over --hosts")
        layouts, receipt, layout_seconds = layouts_for(args.grid, args.ranks, args.work)
    host = {"host": socket.gethostname(), "cores": len(os.sched_getaffinity(0)),
            "work_disk": subprocess.run(["df", "--output=source", str(args.work)], capture_output=True,
                                        text=True).stdout.split()[-1],
            "spool": os.environ.get("WOOF_HEX_HISTORY_SPOOL", "/dev/shm"),
            "history_direct_asked": os.environ.get("WOOF_HEX_HISTORY_DIRECT", "(writer default)"),
            "python": sys.version.split()[0], "scalar_names": list(proof.SCALAR_NAMES)}
    first_sha = None
    for rep in range(1, args.repeats + 1):
        waited = time.perf_counter()
        while args.max_load and os.getloadavg()[0] > args.max_load:
            time.sleep(10)   # a shared host: start a repeat only while the host is not saturated by others
        load_before = round(os.getloadavg()[0], 1)
        host["waited_for_load_seconds"] = round(time.perf_counter() - waited, 1)
        host["load_1min_before"] = load_before
        if args.batch_gib and args.ranks > 1:
            row = batched(args, manifest, layouts, receipt, rep)
            row.update(host)
            row["load_1min_after"] = round(os.getloadavg()[0], 1)
            if layout_seconds is not None:
                row["layouts_seconds_not_writer"] = round(layout_seconds, 3)
            with args.results.open("a") as stream:
                stream.write(json.dumps(row, default=str) + "\n")
            print(json.dumps({k: row[k] for k in row if k.endswith("seconds") or k in ("case", "repeat", "check")},
                             default=str), flush=True)
            continue
        row, path = repeat(args, manifest, layouts, receipt, rep)
        row.update(host)
        row["load_1min_after"] = round(os.getloadavg()[0], 1)
        if layout_seconds is not None:
            row["layouts_seconds_not_writer"] = round(layout_seconds, 3)
        if first_sha is None:
            row["check"] = check(path, args.cache, manifest)
            first_sha = row["sha256"]
            if manifest.get("frame_bytes"):
                row["check"]["sha256_equals_source_frame"] = row["sha256"] == sha256(Path(manifest["frame"]))
        else:
            row["check"] = {"sha256_equals_first_repeat": row["sha256"] == first_sha}
        with args.results.open("a") as stream:
            stream.write(json.dumps(row, default=str) + "\n")
        print(json.dumps({k: row[k] for k in row if k.endswith("seconds") or k in ("case", "repeat", "check")},
                         default=str), flush=True)
        if not args.keep:
            path.unlink(missing_ok=True)
            (path.parent / (path.name + ".durable.json")).unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

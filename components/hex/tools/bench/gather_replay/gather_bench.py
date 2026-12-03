"""Gather replay: a real history frame, cut into the forecast's rank layouts, moved to rank 0 and assembled, no card.

Modes (one JSON row per repeat on stdout and in ``--out``):

``prepare``  cut the frame cache (``tools/bench/history_replay/frame_cache.py``) into every rank's local words with the
             layouts the forecast builds (``samehost_layouts_v841.build_assets``: bundled METIS, 3 halo rings), one
             ``.npy`` per rank and field, and record each field's ``array_sha256`` (the identity reference).
``run``      rank 0 in this process, ranks 1..N-1 as processes.  Same-host ranks talk over AF_UNIX, the others over
             TCP (``--tcp-ranks``; loopback, or a second host started with ``sender`` over ssh).
             ``--path new``: the forecast's own ``ProcessRankGroup.call("capture", deferred=True)`` on these links
             (``woof.hex.frame_transport``), then ``assemble_owned_field`` per field in sorted order on many threads,
             as the history pipeline does; ``--path old``: whole-rank replies on the control link read one rank after
             another, then ``assemble_owned_arrays(consume=True)`` (the code before this branch), in field batches so
             a shared host can hold it.
``sender``   the ranks of a second host (``--connect HOST:PORT``).
``linkrate`` the raw parallel-TCP rate between two hosts (``linksink`` on rank 0's host, ``linksend`` on the other).

What a rank's "download" is here: its slab files read into its frame lease (page cache or NVMe), standing in for the
card's copy; its seconds are reported apart (``download_s``) so the forecast thread's own cost of the transport is
``forecast_thread_s`` minus the slowest download.  Every assembled field is checked against the frame's own
``array_sha256`` (``--verify``, default on the first repeat).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "history_replay"))
import frame_cache  # noqa: E402


def load_avg() -> float:
    return float(open("/proc/loadavg").read().split()[0])


def mem_available_gib() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return -1.0


def kind_of(name: str) -> str:
    return "edge" if name == "normal_u" else "cell"


# ------------------------------------------------------------------------------------------------------- prepare
def prepare(args) -> int:
    from woof.hex.drivers.samehost_layouts_v841 import build_assets
    from woof.hex.drivers.run_cuda_v841_full_physics_x4 import array_sha256
    work = Path(args.work)
    cache = Path(args.cache)
    manifest = json.loads((cache / "manifest.json").read_text())
    names = [n for n in manifest["variables"] if n not in frame_cache.STATIC]
    if args.names:
        names = [n for n in names if n in args.names.split(",")]
    out = work / f"slabs-{Path(args.grid).stem}-r{args.ranks}"
    out.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    receipt = build_assets(Path(args.grid), ranks=args.ranks, output_dir=out / "parts")
    layouts = _layouts(receipt)
    for rank in range(args.ranks):
        (out / f"r{rank}").mkdir(exist_ok=True)
    refs = {}

    def cut(name):
        whole = np.load(cache / f"{name}.npy", mmap_mode="r")
        whole = np.ascontiguousarray(whole)
        refs[name] = {"sha256": array_sha256(whole), "shape": list(whole.shape), "dtype": whole.dtype.str}
        for rank, layout in enumerate(layouts):
            index = np.asarray(layout.edge_l2g if name == "normal_u" else layout.cell_l2g, dtype=np.int64)
            np.save(out / f"r{rank}" / f"{name}.npy", np.ascontiguousarray(np.take(whole, index, axis=-1)))
        return name
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        list(pool.map(cut, names))
    meta = {"schema": "hexhist-bench.gather-slabs/v1", "cache": str(cache), "frame": manifest.get("frame"),
            "frame_bytes": manifest.get("frame_bytes"), "grid": str(args.grid), "ranks": args.ranks,
            "names": names, "refs": refs, "receipt": receipt, "seconds": round(time.perf_counter() - began, 1)}
    (out / "slabs.json").write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({"prepared": str(out), "fields": len(names), "seconds": meta["seconds"]}))
    return 0


def _layouts(receipt):
    from woof.hex.partition_assets_v841 import load_layouts_npz
    return load_layouts_npz(receipt["layouts"], expect_mesh_sha256=receipt["grid_sha256"],
                            expect_part_sha256=receipt["part_sha256"], expect_halo_rings=receipt["halo_rings"],
                            expect_replicated_cells=tuple(receipt["replicated_cells"]))


# ------------------------------------------------------------------------------------------------------- the ranks
def _read_into(path: Path, target: np.ndarray) -> None:
    source = np.load(path, mmap_mode="r")
    np.copyto(target, source)
    del source


def sender(args) -> int:
    """Ranks of one host: each a thread with its own control and data links (one process per rank in ``run``)."""
    from woof.hex.rank_processes import Link
    from woof.hex import frame_transport as ft
    slabs = Path(args.slabs)
    meta = json.loads((slabs / "slabs.json").read_text())
    names = [n for n in meta["names"] if not args.names or n in args.names.split(",")]
    ranks = [int(r) for r in args.ranks.split(",")]
    family = args.family

    def connect():
        if family == "unix":
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(args.connect)
            return sock
        host, port = args.connect.rsplit(":", 1)
        sock = socket.create_connection((host, int(port)))
        from woof.hex.multihost import _tune
        _tune(sock)
        sock.settimeout(None)
        return sock

    def serve(rank):
        control = connect()
        Link(control, timeout=3600, name=f"bench-{rank}").send({"rank": rank, "kind": "control"})
        data = connect()
        Link(data, timeout=3600, name=f"bench-data-{rank}").send({"rank": rank, "kind": "data"})
        link = Link(control, timeout=24 * 3600, name=f"step-{rank}-0")
        data.settimeout(None)
        out = ft.DataSender(data, rank=rank, shared=family == "unix")
        while True:
            message = link.recv()
            if message[0] == "close":
                out.close()
                link.send(("closed", out.receipt()))
                return
            _, op, kwargs = message
            began = time.perf_counter()
            if op == "capture":
                kwargs.pop("_frame_stream", None)
                lease = out.pool.lease("capture")
                arrays = {}
                for name in names:
                    path = slabs / f"r{rank}" / f"{name}.npy"
                    head = np.load(path, mmap_mode="r")
                    arrays[name] = lease.array(head.shape, head.dtype)
                    del head
                    _read_into(path, arrays[name])
                download = time.perf_counter() - began
                ack = out.publish("capture", arrays, lease)
                ack.header = {"download_s": round(download, 3)}
                arrays = None
                link.send(("ok", ack, (download, 1)))
            elif op == "old":
                arrays = {name: np.load(slabs / f"r{rank}" / f"{name}.npy") for name in kwargs["names"]}
                download = time.perf_counter() - began
                link.send(("ok", arrays, (download, 1)))
                arrays = None
    threads = [threading.Thread(target=serve, args=(rank,)) for rank in ranks]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return 0


# ------------------------------------------------------------------------------------------------------- rank 0
class Bench:
    def __init__(self, args):
        from woof.hex.drivers import samehost_rank_group_v841 as group_module
        self.args = args
        self.slabs = Path(args.slabs)
        self.meta = json.loads((self.slabs / "slabs.json").read_text())
        self.names = [n for n in self.meta["names"] if not args.names or n in args.names.split(",")]
        self.layouts = _layouts(self.meta["receipt"])
        self.size = len(self.layouts)
        tcp = int(args.tcp_ranks)
        self.tcp_ranks = list(range(self.size - tcp, self.size)) if tcp else []
        self.unix_ranks = [r for r in range(1, self.size) if r not in self.tcp_ranks]
        self.group = group_module.ProcessRankGroup.__new__(group_module.ProcessRankGroup)
        g = self.group
        g.size, g.failed, g.failure = self.size, False, None
        g.sync_seconds, g.sync_calls = [0.0] * self.size, [0] * self.size
        self.procs = []
        self._listen()

    def _listen(self):
        from types import SimpleNamespace
        from woof.hex.rank_processes import Link
        from woof.hex import frame_transport as ft
        args = self.args
        work = Path(args.work)
        work.mkdir(parents=True, exist_ok=True)
        listeners = []
        if self.unix_ranks:
            path = str(work / f".gather-{os.getpid()}.sock")
            unix = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            unix.bind(path)
            unix.listen(64)
            listeners.append((unix, 2 * len(self.unix_ranks)))
            for rank in self.unix_ranks:
                self.procs.append(subprocess.Popen([sys.executable, __file__, "sender", "--slabs", args.slabs,
                                                    "--ranks", str(rank), "--family", "unix", "--connect", path]
                                                   + (["--names", args.names] if args.names else [])))
        if self.tcp_ranks:
            tcp = socket.create_server((args.bind, int(args.port)), backlog=64)
            listeners.append((tcp, 2 * len(self.tcp_ranks)))
            print(json.dumps({"tcp_listening": [args.bind, tcp.getsockname()[1]], "ranks": self.tcp_ranks}),
                  flush=True)
            if not args.external:
                for rank in self.tcp_ranks:
                    self.procs.append(subprocess.Popen(
                        [sys.executable, __file__, "sender", "--slabs", args.slabs, "--ranks", str(rank),
                         "--family", "tcp", "--connect", f"127.0.0.1:{tcp.getsockname()[1]}"]
                        + (["--names", args.names] if args.names else [])))
        controls, datas = {}, {}
        for server, count in listeners:
            server.settimeout(3600)
            for _ in range(count):
                sock, _ = server.accept()
                if sock.family != socket.AF_UNIX:
                    from woof.hex.multihost import _tune
                    _tune(sock)
                hello = Link(sock, timeout=3600, name="hello").recv()
                (controls if hello["kind"] == "control" else datas)[int(hello["rank"])] = sock
        step_links = {rank: Link(sock, timeout=24 * 3600, name=f"step-0-{rank}") for rank, sock in controls.items()}
        self.group.group = SimpleNamespace(step_links=step_links,
                                           data_sockets={r: datas[r] for r in self.unix_ranks})
        self.group._open_frame_links(None)
        budget = ft.StagingGroup(len(self.tcp_ranks)) if self.tcp_ranks else None
        for rank in self.tcp_ranks:
            datas[rank].settimeout(None)
            self.group.receivers[rank] = ft.DataReceiver(datas[rank], rank=rank, shared=False,
                                                         on_failure=self.group._data_failed, budget_group=budget)
        self.budget = budget
        own = {name: np.load(self.slabs / "r0" / f"{name}.npy") for name in self.names}
        self.own = own
        self.targets = {}

    def _local(self, name, kwargs, after=None):
        from woof.hex.drivers.samehost_rank_group_v841 import _Ready
        return _Ready(dict(self.own))

    def new(self, verify: bool, threads: int) -> dict:
        from woof.hex.drivers.samehost_identity_v841 import assemble_owned_field
        from woof.hex.drivers.run_cuda_v841_full_physics_x4 import array_sha256
        g = self.group
        g._local = self._local
        load0 = load_avg()
        began = time.perf_counter()
        frames = g.call("capture", step=0, deferred=True)
        handover = time.perf_counter()
        downloads = [frame.ack.header["download_s"] for frame in frames[1:]]
        done, mismatched = {}, []
        targets = self.targets if self.args.reuse_targets else {}

        def frame_map(name, shape, dtype):
            # --reuse-targets: a frame map whose files are kept from frame to frame (pages already faulted in).
            target = targets.get(name)
            if target is None or target.shape != tuple(shape):
                target = np.empty(shape, dtype=dtype)
                if self.args.reuse_targets:
                    targets[name] = target
            return target

        def one(name):
            target = assemble_owned_field(self.layouts, frames, name, kind_of(name), out=frame_map)
            done[name] = time.perf_counter() - handover
            if verify and array_sha256(target) != self.meta["refs"][name]["sha256"]:
                mismatched.append(name)
            return target.nbytes
        with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="assemble") as pool:
            nbytes = sum(pool.map(one, sorted(self.names)))
        last = max(done.values())
        frames = None
        rows = [receiver.receipt() for _, receiver in sorted(g.receivers.items())]
        tcp_rows = [r["frames"][-1] for r in rows if r["transport"] == "tcp" and r["frames"]]
        return {"path": "new", "ranks": self.size, "tcp_ranks": len(self.tcp_ranks),
                "forecast_thread_s": round(handover - began, 3),
                "slowest_download_s": max(downloads) if downloads else 0.0,
                "transport_on_forecast_thread_s": round(handover - began - (max(downloads) if downloads else 0), 3),
                "last_field_assembled_after_handover_s": round(last, 3),
                "assembled_bytes": nbytes, "verified": verify, "mismatched": mismatched,
                "tcp_raw_bytes": sum(r["raw_bytes"] for r in tcp_rows),
                "tcp_wire_bytes": sum(r["wire_bytes"] for r in tcp_rows),
                "tcp_rank_seconds": [r["seconds"] for r in tcp_rows],
                "tcp_codec": sorted({c for r in tcp_rows for c in r["codec"]}),
                "staging_peak_bytes": None if self.budget is None else self.budget.peak,
                "staging_reused": None if self.budget is None else self.budget.reused,
                "reuse_targets": bool(self.args.reuse_targets),
                "load_before": load0, "load_after": load_avg(), "mem_available_gib": round(mem_available_gib(), 1)}

    def old(self, verify: bool, batch_gib: float) -> dict:
        from woof.hex.drivers.samehost_identity_v841 import assemble_owned_arrays
        from woof.hex.drivers.run_cuda_v841_full_physics_x4 import array_sha256
        g = self.group
        links = g.group.step_links
        sizes = {n: int(np.prod(self.meta["refs"][n]["shape"])) * np.dtype(self.meta["refs"][n]["dtype"]).itemsize
                 for n in self.names}
        batches, current, total = [], [], 0
        for name in sorted(self.names):
            if current and total + sizes[name] > batch_gib * 2**30:
                batches.append(current)
                current, total = [], 0
            current.append(name)
            total += sizes[name]
        batches.append(current)
        load0 = load_avg()
        transfer = assemble = 0.0
        mismatched = []
        for batch in batches:
            began = time.perf_counter()
            for rank in range(1, self.size):
                links[rank].send(("call", "old", {"names": batch}))
            replies = {rank: links[rank].recv() for rank in range(1, self.size)}   # one rank after another
            received = time.perf_counter()
            mappings = [{n: self.own[n] for n in batch}] + [replies[r][1] for r in range(1, self.size)]
            replies = None
            assembled = assemble_owned_arrays(self.layouts, mappings, kinds={n: kind_of(n) for n in batch},
                                              consume=True)
            finished = time.perf_counter()
            transfer += received - began
            assemble += finished - received
            if verify:
                mismatched += [n for n, a in assembled.items() if array_sha256(a) != self.meta["refs"][n]["sha256"]]
            assembled = mappings = None
        return {"path": "old", "ranks": self.size, "tcp_ranks": len(self.tcp_ranks), "batches": len(batches),
                "transfer_s": round(transfer, 3), "assemble_s": round(assemble, 3),
                "forecast_thread_s": round(transfer, 3),
                "last_field_assembled_after_handover_s": round(transfer + assemble, 3),
                "verified": verify, "mismatched": mismatched, "load_before": load0, "load_after": load_avg()}

    def close(self):
        out = []
        for rank, link in sorted(self.group.group.step_links.items()):
            try:
                link.send(("close",))
                out.append(link.recv()[1])
            except Exception as error:   # noqa: BLE001
                out.append({"rank": rank, "error": str(error)})
        for proc in self.procs:
            proc.wait(120)
        for receiver in self.group.receivers.values():
            receiver.close()
        return out


def run(args) -> int:
    bench = Bench(args)
    rows = []
    out = Path(args.out) if args.out else None
    try:
        for repeat in range(args.repeats):
            verify = args.verify == "all" or (args.verify == "first" and repeat == 0)
            row = bench.new(verify, args.threads) if args.path == "new" else bench.old(verify, args.batch_gib)
            row.update(repeat=repeat + 1, label=args.label, host=socket.gethostname())
            rows.append(row)
            print(json.dumps(row), flush=True)
            if out:
                with out.open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
    finally:
        closing = bench.close()
        if args.path == "new":
            summary = {"senders": [{k: c.get(k) for k in ("rank", "transport", "pool", "wire")} for c in closing
                                   if isinstance(c, dict)]}
            print(json.dumps(summary, default=str), flush=True)
            if out:
                with out.open("a") as stream:
                    stream.write(json.dumps({"label": args.label, **summary}, default=str) + "\n")
    return 0 if all(not r["mismatched"] for r in rows) else 1


# ------------------------------------------------------------------------------------------------------- link rate
def linksink(args) -> int:
    server = socket.create_server((args.bind, int(args.port)), backlog=64)
    print(json.dumps({"listening": server.getsockname()[1]}), flush=True)
    socks = []
    for _ in range(args.streams):
        sock, _ = server.accept()
        socks.append(sock)
    totals = [0] * len(socks)

    def drain(index):
        buffer = bytearray(8 << 20)
        view = memoryview(buffer)
        while True:
            count = socks[index].recv_into(view)
            if not count:
                return
            totals[index] += count
    began = time.perf_counter()
    threads = [threading.Thread(target=drain, args=(i,)) for i in range(len(socks))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    seconds = time.perf_counter() - began
    print(json.dumps({"linkrate_streams": len(socks), "bytes": sum(totals), "seconds": round(seconds, 3),
                      "mb_s": round(sum(totals) / seconds / 1e6, 1)}), flush=True)
    return 0


def linksend(args) -> int:
    host, port = args.connect.rsplit(":", 1)
    payload = memoryview(np.random.default_rng(0).integers(0, 255, 8 << 20, dtype=np.uint8).tobytes())

    def send():
        from woof.hex.multihost import _tune
        sock = socket.create_connection((host, int(port)))
        _tune(sock)
        sent = 0
        while sent < args.bytes:
            sock.sendall(payload)
            sent += len(payload)
        sock.close()
    threads = [threading.Thread(target=send) for _ in range(args.streams)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=("prepare", "run", "sender", "linksink", "linksend"))
    parser.add_argument("--cache")
    parser.add_argument("--grid")
    parser.add_argument("--ranks")
    parser.add_argument("--work", default=".")
    parser.add_argument("--slabs")
    parser.add_argument("--names", default="")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--tcp-ranks", default="0")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", default="0")
    parser.add_argument("--external", action="store_true", help="TCP senders are started on another host")
    parser.add_argument("--path", choices=("new", "old"), default="new")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--verify", choices=("first", "all", "none"), default="first")
    parser.add_argument("--batch-gib", type=float, default=4.0)
    parser.add_argument("--label", default="")
    parser.add_argument("--reuse-targets", action="store_true", help="keep each field's target between repeats")
    parser.add_argument("--out")
    parser.add_argument("--family", default="tcp")
    parser.add_argument("--connect")
    parser.add_argument("--streams", type=int, default=8)
    parser.add_argument("--bytes", type=int, default=1 << 30)
    args = parser.parse_args()
    if args.mode == "prepare":
        args.ranks = int(args.ranks)
        return prepare(args)
    return {"run": run, "sender": sender, "linksink": linksink, "linksend": linksend}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())

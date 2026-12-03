"""Boundary fingerprint replay with no card: the 16-card run's own boundary (every array's name, dtype and shape from
its ``boundary-fingerprints.jsonl``) on a bench mesh and rank layout, filled with real frame words tiled, then
``reconstruct_boundary`` timed on the whole-array path (``WOOF_HEX_BOUNDARY_STREAMED=0``, the code before this
branch) and the streamed path, from reply-form collections (``collect_owned``) and from streamed same-host frames
(``collect_owned_deferred``: views of each rank's host copy).  The records must be equal byte for byte.

Run: ``python boundary_bench.py --record boundary-fingerprints.jsonl --slabs <gather slabs dir> --cache <frame cache>``
(the slabs dir gives the mesh layouts; ``--fraction`` keeps that share of the backend arrays for a host that cannot
hold the whole boundary).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gather_bench import _layouts, load_avg, mem_available_gib  # noqa: E402

SOURCE = {"cell": 2621442, "edge": 7864320, "vertex": 5242880}
_ATMO = (("rho", "state", "cell"), ("rho_theta", "state", "cell"), ("rho_u", "state", "edge"),
         ("rho_w", "state", "cell"), ("scalars", "state", "cell"), ("theta_m", "saved", "cell"),
         ("exner", "saved", "cell"), ("density_perturbation", "saved", "cell"),
         ("rho_theta_perturbation", "saved", "cell"), ("pressure_perturbation", "saved", "cell"),
         ("normal_velocity", "saved", "edge"), ("vertical_velocity", "saved", "cell"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", required=True)
    parser.add_argument("--slabs", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    from woof.hex.drivers import samehost_identity_v841 as identity
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as proof
    record = json.loads(open(args.record).readline())
    meta = json.loads((Path(args.slabs) / "slabs.json").read_text())
    layouts = _layouts(meta["receipt"])
    counts = {k: int(getattr(layouts[0], f"_global_{p}")) for k, p in
              (("cell", "cells"), ("edge", "edges"), ("vertex", "vertices"))}
    words = np.load(Path(args.cache) / "theta.npy", mmap_mode="r").reshape(-1)[: 1 << 26].astype(np.float32)

    def filled(shape, dtype):
        n = int(math.prod(shape))
        values = np.resize(words, n).astype(dtype, copy=False) if np.dtype(dtype).kind == "f" else \
            np.resize(np.arange(97), n).astype(dtype)
        return values.reshape(shape)

    def scaled(shape):
        out, axis = [], None
        for index, extent in enumerate(shape):
            kind = next((k for k, v in SOURCE.items() if v == extent), None)
            if kind is not None:
                out.append(counts[kind])
                axis = (index, kind)
            else:
                out.append(extent)
        return out, axis

    atmosphere = {}
    for name, owner, kind in _ATMO:
        group = record["atmosphere"]["state" if owner == "state" else "saved_diagnostics"]["fields"][name]
        shape, _ = scaled(group["shape"])
        atmosphere[(owner, name)] = filled(shape, group["dtype"])
    backend = {}
    arrays = sorted(record["backend"]["arrays"].items())
    keep = arrays[:: max(1, round(1 / args.fraction))] if args.fraction < 1 else arrays
    for path, field in keep:
        shape, axis = scaled(field["shape"])
        backend[path] = (filled(shape, field["dtype"]), axis)
    scalars = dict(record["backend"]["scalars"])
    total = sum(a.nbytes for a in atmosphere.values()) + sum(a.nbytes for a, _ in backend.values())

    stacks = []
    for rank, layout in enumerate(layouts):
        state, saved = SimpleNamespace(time_seconds=float(record["atmosphere"]["model_time_seconds"])), SimpleNamespace()
        for (owner, name), value in atmosphere.items():
            index = layout.edge_l2g if dict((n, k) for n, _, k in _ATMO)[name] == "edge" else layout.cell_l2g
            setattr(state if owner == "state" else saved, name, np.take(value, np.asarray(index), axis=-1))
        payload = {}
        for path, (value, axis) in backend.items():
            if axis is None:
                payload[path] = value
            else:
                index = getattr(layout, f"{axis[1]}_l2g")
                payload[path] = np.take(value, np.asarray(index), axis=axis[0])
        payload.update(scalars)
        stacks.append({"driver": SimpleNamespace(atmosphere=SimpleNamespace(state=state, saved=saved)),
                       "backend": SimpleNamespace(restart_state=lambda payload=payload: payload)})
    atmosphere = backend = None

    class Frame:
        def __init__(self, header, hosts):
            self.header, self.hosts = header, hosts

        def field(self, name):
            from concurrent.futures import Future
            future = Future()
            future.set_result(self.hosts[name])
            return future

    rows = []
    for repeat in range(args.repeats):
        row = {"label": args.label, "repeat": repeat + 1, "ranks": len(layouts), "boundary_bytes": total,
               "arrays": 12 + len(keep), "load_before": load_avg()}
        collected = [identity.collect_owned(layouts, rank, stack) for rank, stack in enumerate(stacks)]
        os.environ["WOOF_HEX_BOUNDARY_STREAMED"] = "0"
        began = time.perf_counter()
        whole = identity.reconstruct_boundary(layouts, collected, proof=proof)
        row["whole_array_s"] = round(time.perf_counter() - began, 3)
        os.environ["WOOF_HEX_BOUNDARY_STREAMED"] = "1"
        began = time.perf_counter()
        streamed = identity.reconstruct_boundary(layouts, collected, proof=proof)
        row["streamed_from_replies_s"] = round(time.perf_counter() - began, 3)
        collected = None
        frames = []
        for rank, stack in enumerate(stacks):
            header, hosts = identity.collect_owned_deferred(layouts, rank, stack, lambda value: value)
            header["form"] = "local"
            frames.append(Frame(header, hosts))
        began = time.perf_counter()
        from_frames = identity.reconstruct_boundary(layouts, frames, proof=proof)
        row["streamed_from_shared_frames_s"] = round(time.perf_counter() - began, 3)
        dump = lambda r: json.dumps(r, sort_keys=True, separators=(",", ":"))   # noqa: E731
        row["records_equal"] = dump(whole) == dump(streamed) == dump(from_frames)
        row["load_after"] = load_avg()
        row["mem_available_gib"] = round(mem_available_gib(), 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
        if args.out:
            with open(args.out, "a") as stream:
                stream.write(json.dumps(row) + "\n")
        whole = streamed = from_frames = frames = None
    return 0 if all(r["records_equal"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

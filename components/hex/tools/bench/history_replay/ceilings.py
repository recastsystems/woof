"""What the disk and the codec can do with one frame's bytes, apart from the writer.

``write``: the frame's raw words (every variable, as the forecast holds them) written once, sequentially, in
64 MiB blocks to one file on ``--work``'s disk, then fsync'd; also the same for as many bytes as the written
history file holds. Seconds include the fsync. The file is deleted.

``codec``: the history file's own filter on the frame's own chunks: each variable cut into the chunks netCDF-C
gives it (read from a throwaway file defined the way the writer defines it, ``history_deflate._layout``), each
chunk byte-shuffled (HDF5's shuffle on 4-byte words) and deflated at level 1 with zlib's ``compress``, on
1, 8 and every core (one process per core, each reading the cached words through a map). Compressed bytes are
summed so they can be held against the written file.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import time
import zlib

import numpy as np

MIB = 1 << 20


def _variables(manifest: dict) -> list[tuple[str, tuple, tuple]]:
    """(name, memory shape, file dims without Time) of every deflated variable, as the writer writes them."""
    rows = []
    for name, row in manifest["variables"].items():
        dims = tuple(row["file_dims"])
        if name in ("indexToCellID", "latCell", "lonCell", "ter", "indexToEdgeID", "latEdge", "lonEdge"):
            continue
        rows.append((name, tuple(row["shape"]), dims))
    if "refl10cm" in manifest["variables"]:
        rows.append(("refl10cm_max", (manifest["dimensions"]["nCells"],), ("nCells",)))
    return rows


def chunk_tasks(manifest: dict) -> list[tuple[str, int, int, int, int]]:
    from woof.hex import history_deflate
    variables = _variables(manifest)
    dims_list = sorted({("Time", *dims) for _, _, dims in variables})
    lengths = {k: int(v) for k, v in manifest["dimensions"].items() if k not in ("StrLen",)}
    lengths["Time"] = 1
    layout = history_deflate._layout(lengths, dims_list)
    tasks = []
    for name, shape, dims in variables:
        chunks = layout[("Time", *dims)]["chunks"]
        if len(dims) == 2:
            cells, levels = shape[1], shape[0]
            cc, cl = chunks[1], chunks[2]
            for c in range(0, cells, cc):
                for l in range(0, levels, cl):
                    tasks.append((name, c, min(c + cc, cells), l, min(l + cl, levels)))
        else:
            cc = chunks[1]
            for c in range(0, shape[0], cc):
                tasks.append((name, c, min(c + cc, shape[0]), 0, 0))
    return tasks, {"/".join(k): v["chunks"] for k, v in layout.items()}


def _codec_worker(args):
    cache, tasks, barrier_at = args
    arrays = {}
    in_bytes = out_bytes = 0
    while time.time() < barrier_at:
        time.sleep(0.001)
    start = time.time()
    for name, c0, c1, l0, l1 in tasks:
        if name not in arrays:
            if name == "refl10cm_max":
                arrays[name] = np.max(np.load(Path(cache) / "refl10cm.npy", mmap_mode="r"), axis=0)
            else:
                arrays[name] = np.load(Path(cache) / f"{name}.npy", mmap_mode="r")
        array = arrays[name]
        if l1:
            chunk = np.ascontiguousarray(array[l0:l1, c0:c1].T)   # file order (cells, levels)
        else:
            chunk = np.ascontiguousarray(array[c0:c1])
        shuffled = chunk.view(np.uint8).reshape(-1, chunk.dtype.itemsize).T.tobytes()
        in_bytes += len(shuffled)
        out_bytes += len(zlib.compress(shuffled, 1))
    return start, time.time(), in_bytes, out_bytes


def codec(cache: Path, manifest: dict, workers: int) -> dict:
    tasks, chunking = chunk_tasks(manifest)
    # Interleave by variable so every worker gets a share of each field.
    shares = [tasks[i::workers] for i in range(workers)]
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers) as pool:
        barrier = time.time() + 3.0 + workers * 0.05
        results = pool.map(_codec_worker, [(str(cache), share, barrier) for share in shares], chunksize=1)
    wall = max(r[1] for r in results) - min(r[0] for r in results)
    raw = sum(r[2] for r in results)
    packed = sum(r[3] for r in results)
    return {"what": "codec", "workers": workers, "seconds": round(wall, 2), "input_bytes": raw,
            "output_bytes": packed, "input_mb_per_s": round(raw / MIB / wall, 1),
            "chunks": len(tasks), "chunking": chunking, "zlib": zlib.ZLIB_RUNTIME_VERSION}


def write(cache: Path, manifest: dict, work: Path, limit: int | None) -> dict:
    target = work / f".ceiling-write-{os.getpid()}.raw"
    block = 64 * MIB
    total = 0
    began = time.perf_counter()
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        for name, row in manifest["variables"].items():
            words = np.load(cache / f"{name}.npy", mmap_mode="r")
            view = memoryview(np.ascontiguousarray(words).reshape(-1).view(np.uint8))
            for start in range(0, len(view), block):
                piece = view[start:start + block]
                if limit is not None and total + len(piece) > limit:
                    piece = piece[:limit - total]
                done = 0
                while done < len(piece):
                    done += os.write(fd, piece[done:])
                total += len(piece)
                if limit is not None and total >= limit:
                    break
            if limit is not None and total >= limit:
                break
        written = time.perf_counter()
        os.fsync(fd)
    finally:
        os.close(fd)
    seconds = time.perf_counter() - began
    target.unlink()
    return {"what": "sequential write" + (" (history-file bytes)" if limit else " (raw words)"),
            "bytes": total, "seconds": round(seconds, 2), "fsync_seconds": round(seconds - (written - began), 2),
            "mb_per_s": round(total / MIB / seconds, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--file-bytes", type=int, help="the written history file's size, for the second write")
    parser.add_argument("--workers", default="1,8,all")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", choices=("write", "codec"))
    args = parser.parse_args()
    manifest = json.loads((args.cache / "manifest.json").read_text())
    args.work.mkdir(parents=True, exist_ok=True)
    cores = len(os.sched_getaffinity(0))
    base = {"host": socket.gethostname(), "cores": cores, "cells": manifest["dimensions"]["nCells"],
            "levels": manifest["dimensions"]["nVertLevels"], "raw_bytes": manifest["raw_bytes"],
            "frame": manifest["frame"]}
    rows = []
    if args.only in (None, "write"):
        for rep in range(1, args.repeats + 1):
            rows.append({**base, "repeat": rep, **write(args.cache, manifest, args.work, None)})
            if args.file_bytes:
                rows.append({**base, "repeat": rep, **write(args.cache, manifest, args.work, args.file_bytes)})
    if args.only in (None, "codec"):
        for text in args.workers.split(","):
            workers = cores if text == "all" else int(text)
            reps = 1 if workers == 1 else args.repeats
            for rep in range(1, reps + 1):
                rows.append({**base, "repeat": rep, **codec(args.cache, manifest, workers)})
                print(json.dumps({k: v for k, v in rows[-1].items() if k != "chunking"}), flush=True)
    with args.results.open("a") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    for row in rows:
        print(json.dumps({k: v for k, v in row.items() if k != "chunking"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

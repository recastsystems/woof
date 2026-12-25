#!/usr/bin/env python3
"""Compile recorded kernel requests with this machine's NVRTC and compare them with the images a pack holds.

Run it on Windows before adding a row to woof.kernel_pack.SAME_COMPILER or SAME_HEADERS: the packs are built on Linux,
and a Windows install loads them only where the two compilers were compared.

    python tools/compare_windows_compiler.py --arch sm_89 --recordings REC [REC ...] --packs PACK [PACK ...]

For each request it says whether the pack serves it here, and whether this compiler's image is the pack's byte for byte,
holds the same instructions and constants (symbol names can differ: ``size_t`` is mangled another way), or differs in
code.  It prints the digests a row needs.  No card is used.
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
import os
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def code(blob):
    """The instructions and constants of a cubin's kernels: its ``.text.*``, ``.nv.constant2.*`` and ``.nv.constant0.*``."""
    offset, = struct.unpack_from("<Q", blob, 40)
    size, count, names = struct.unpack_from("<HHH", blob, 58)
    heads = [struct.unpack_from("<IIQQQQIIQQ", blob, offset + index * size) for index in range(count)]
    strings = blob[heads[names][4]:heads[names][4] + heads[names][5]]
    held = {}
    for head in heads:
        name = strings[head[0]:strings.index(b"\0", head[0])].decode()
        if name.startswith((".text.", ".nv.constant2", ".nv.constant0")) and head[1] != 8:
            held[name] = blob[head[4]:head[4] + head[5]]
    return held


def compared(job):
    """(module key, one of ``same bytes``, ``same code``, ``other code``)."""
    from woof.kernel_aot_build import compile_entry
    from woof.kernel_pack import image
    row, arch, digest, theirs = job
    made = compile_entry(row, arch)
    return row["module_key"], ("same bytes" if made["cubin_sha256"] == digest else "image not in these packs"
                               if theirs is None else "same code" if code(image(made)) == code(theirs)
                               else "other code")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", default="sm_89")
    parser.add_argument("--recordings", nargs="+", required=True)
    parser.add_argument("--packs", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    from woof import kernel_aot as aot
    from woof.kernel_dependencies import include_roots, include_tree_dependencies
    from tools.build_older_card_packs import requests
    identity = aot.compiler_identity()
    packs = [aot.Pack(path, identity=identity) for path in args.packs]
    for path, pack in zip(args.packs, packs):
        if pack.reason:
            raise SystemExit(f"{path}: {pack.reason}: {getattr(pack, 'detail', '')}")
    refused, jobs, seen, trees, snapshots = collections.Counter(), [], set(), collections.Counter(), {}
    for entry in requests(args.recordings, identity):
        try:
            row = aot.recipe(entry)
        except ValueError:
            refused["no pack holds this route"] += 1
            continue
        key = (row["module_key"], tuple(row["options"]), json.dumps(row.get("compile_request"), sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        options = aot.local_options(row["options"])
        for folder, tree in zip([o for o in row["options"] if o.startswith("-I")],
                                include_tree_dependencies(options, snapshots, source=row["source"])
                                if include_roots(options) else ()):
            trees[folder[2:], tree["tree_sha256"]] += 1
        why = "module_missing"
        for pack in packs:
            found, reason = pack.select(row["module_key"], row["source"], options, args.arch,
                                        metadata=row.get("compile_request"))
            if found is not None:
                # A row can name an image another file of the same release holds.
                held = next(filter(None, (other.image(found) for other in (pack, *packs))), None)
                jobs.append((row, args.arch, found["cubin_sha256"], held))
                why = None
                break
            why = why if reason == "module_missing" else reason
        if why:
            refused[why] += 1
    print(json.dumps({"compiler": identity["nvrtc_package"], "library_sha256": identity["nvrtc_library_sha256"],
                      "header_folders": sorted(map(list, trees))}, indent=1))
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(compared, jobs, chunksize=1)
    print(json.dumps({"requests": len(seen), "served": len(jobs), "refused": dict(refused),
                      **collections.Counter(result for _key, result in results)}))
    for key, result in results:
        if not result.startswith("same"):
            print(result + ":", key)


if __name__ == "__main__":
    main()

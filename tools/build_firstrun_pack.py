#!/usr/bin/env python3
"""Build the ``firstrun`` unit pack for this environment's compiler from real front-door recordings.

A fresh ``pip install recast-woof[EXTRA]`` gets the NVRTC its extras resolve to, and
PyTorch pins its own (torch 2.15.0: 13.2.86; torch 2.10.0+cu128: 12.8.93), so
the extras with PyTorch never resolve the compiler the general packs were
built with.  This pack holds, for one exact compiler identity, the images the
front doors' first runs request that the identity's other shipped packs do
not already serve.  It rides the existing unit-family route
(``woof.kernel_aot.UNIT_PACK_FAMILIES``): same identity, source, option,
header-tree and image checks; it never substitutes another compiler's image.

Record in the exact environment a fresh install gets (CPU builds, no CUDA
context here; the recordings need a card), e.g.::

    WOOF_AOT_RECORD=$PWD/rec-{pid}.json python -m woof.ad.torch.check --case storm32-radstep --steps 1
    WOOF_AOT_RECORD=$PWD/rec-{pid}.json woof run --wrfinput <real 3 km case> --run-seconds 1800 --outdir out
    python tools/build_firstrun_pack.py --recordings rec-*.json --workers 8

A wheel file holds a trimmed share (``--max-bytes``, from the whole pack with ``--from-pack``): the default doors'
requests first (``--first`` their recordings; ``--door-manifest`` lists them for the test that the share serves a
cold default run alone), then the rest by build compile seconds per byte.

Without ``--output`` it writes ``firstrun-<compiler digest>.json.xz`` beside
the other unit packs in the gpuwm-kernels companion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile


def shipped_without_firstrun(identity):
    """Every pack this identity's default selection reads, except the one being rebuilt."""
    from woof import kernel_aot as aot
    packs = []
    profile = aot.compiler_pack_path(identity)
    family = aot.DEFAULT_PACK.with_name(f"kernel-pack-cuda{int(identity['nvrtc'][0])}.json")
    for path in (profile if profile.is_file() else family if family.is_file() else aot.DEFAULT_PACK,
                 *(aot.unit_pack_path(name, identity) for name in aot.UNIT_PACK_FAMILIES if name != "firstrun")):
        if path.is_file():
            selected = aot.Pack(path, identity=identity)
            if not selected.reason:
                packs.append(selected)
    return packs


def served(packs, row):
    """Whether a shipped pack already serves this request on every shipped architecture."""
    from woof.kernel_aot import ARCHITECTURES, local_options
    options = local_options(row["options"])  # as the run asks: its header trees are read under these roots
    for arch in ARCHITECTURES:
        if not any(pack.select(row["module_key"], row["source"], options, arch,
                               metadata=row.get("compile_request"))[0] is not None for pack in packs):
            return False
    return True


def unbindable(row, snapshots):
    """A request whose headers the loader cannot bind is never served from a pack (it compiles at first use as
    before): e.g. CUB naming ``nvToolsExt.h``, a header outside its include roots."""
    from woof.kernel_aot import local_options
    from woof.kernel_dependencies import include_roots, include_tree_dependencies
    options = local_options(row["options"])
    if not include_roots(options):
        return False
    try:
        include_tree_dependencies(options, snapshots, source=row["source"])
    except (OSError, ValueError):
        return True
    return False


def request_key(row):
    return (row["module_key"], tuple(row["options"]), json.dumps(row.get("compile_request"), sort_keys=True))


def trimmed(rows, max_bytes, first=frozenset()):
    """The rows of the requests that save the most first-run compile seconds per shipped byte, within ``max_bytes``.

    A request's images for every architecture, and a CuPy-route row and the raw row that share its image, are kept
    or dropped together; a dropped request compiles at first use, as before.  Seconds are the build's own compile
    seconds (``compile_seconds``), bytes the compressed images (the pack file is about their sum).

    ``first``: request keys (:func:`request_key`) of the default doors, kept before any other whatever their seconds
    per byte.  Ranked by seconds per byte alone, the default ``woof run --wrfinput`` start's Noah soil
    initialisation image (5.9 MB, low seconds per byte) fell out of the wheel share once the adjoint, LES, TEMPO and
    HRRR doors were recorded, and a fresh install without the whole pack compiled it at its first default run for
    about 33 s (3.0.8).  Refused when the default doors alone do not fit.
    """
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for key in (("image", row["cubin_sha256"]),
                    ("request", *request_key(row))):
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(find(i), []).append(row)
    scored = []
    for members in groups.values():
        images = {row["cubin_sha256"]: row for row in members}
        size = sum(len(row["cubin_xz_base64"]) * 3 // 4 for row in images.values())
        seconds = sum(float(row.get("compile_seconds") or 0.0) for row in images.values())
        door = any(request_key(row) in first for row in members)
        scored.append((door, seconds / max(size, 1), size, members))
    scored.sort(key=lambda item: (not item[0], -item[1]))
    doors = sum(size for door, _rate, size, _members in scored if door)
    if doors > max_bytes:
        raise SystemExit(f"the default doors' images alone are {doors:,} B, over --max-bytes {max_bytes:,}")
    kept, total = [], 0
    for _door, _rate, size, members in scored:
        if total + size <= max_bytes:
            kept.extend(members)
            total += size
    return kept


def unit_sources():
    """{source sha256: unit} for every kernel unit whose plain assembled source (woof.core.kernels.module_source)
    a request can carry, so the door manifest can name the unit and a test can find a request the tree's source no
    longer makes.  A unit that does not assemble on its own (fragments, generated tiers) is left out."""
    from woof.core import kernels
    from woof.kernel_aot import source_hash
    found = {}
    for path in sorted(kernels._KDIR.glob("*.cu")):
        try:
            text = kernels.module_source(path.stem)
        except (OSError, ValueError, KeyError, ImportError):
            continue
        found.setdefault(source_hash(text), path.stem)
    return found


def door_requests(recordings, identity):
    """Every request the default doors' recordings make that a pack can serve, as the door manifest lists it
    (portable options); a route no pack serves, or headers the loader cannot bind, compile at first use anyway.
    A request whose source is a kernel unit's plain source names it (``unit``)."""
    from woof import kernel_aot as aot
    from woof.kernel_pack import read
    requests, snapshots = {}, {}
    units = unit_sources()
    for catalog in recordings:
        for entry in read(catalog, identity):
            try:
                row = aot.recipe(entry)
            except ValueError:
                continue
            if unbindable(row, snapshots):
                continue
            request = {"module_key": row["module_key"], "options": list(row["options"]),
                       "compile_request": row.get("compile_request")}
            if row["source_sha256"] in units:
                request["unit"] = units[row["source_sha256"]]
            requests[request_key(row)] = request
    return [requests[key] for key in sorted(requests)]


def write_door_manifest(path, identity, requests, doors):
    """Put this compiler's default-door requests into the manifest (tests/test_kernel_images.py reads it)."""
    from woof.kernel_pack import digest
    document = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {
        "schema": DOOR_MANIFEST_SCHEMA, "compilers": {}}
    document["compilers"][digest(identity)] = {"compiler": identity, "doors": list(doors), "requests": requests}
    document["compilers"] = dict(sorted(document["compilers"].items()))
    path.write_text(json.dumps(document, indent=1, sort_keys=True) + chr(10), encoding="utf-8")


DOOR_MANIFEST_SCHEMA = "gpuwm-firstrun-doors-v1"
#: The requests a cold default door makes, per compiler (``--first ... --door-manifest``).
DOOR_MANIFEST = Path(__file__).resolve().parent / "firstrun_doors.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=Path, nargs="+", required=True,
                        help="WOOF_AOT_RECORD catalogs written in this environment")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-bytes", type=int,
                        help="keep the requests with the most compile seconds per byte within this many image bytes")
    parser.add_argument("--from-pack", type=Path,
                        help="take the images from an earlier build for this compiler instead of compiling")
    parser.add_argument("--base-pack", type=Path,
                        help="an earlier build for this compiler whose images are kept; only requests it lacks compile")
    parser.add_argument("--first", type=Path, nargs="+", default=[],
                        help="the default doors' recordings (also read as --recordings): every request of theirs is "
                             "kept before the rest within --max-bytes")
    parser.add_argument("--door-manifest", type=Path, nargs="?", const=DOOR_MANIFEST,
                        help="write the --first requests into the door manifest (default tools/firstrun_doors.json)")
    parser.add_argument("--doors", nargs="*", default=[],
                        help="the commands the --first recordings ran, as the manifest names them")
    args = parser.parse_args()
    args.recordings = [*args.recordings, *(path for path in args.first if path not in args.recordings)]
    from woof import kernel_aot as aot
    from woof.kernel_aot_build import build
    from woof.kernel_pack import read, write
    identity = aot.compiler_identity()
    packs = shipped_without_firstrun(identity)
    entries, skipped, snapshots = {}, {"served": 0, "unsupported_route": 0, "unbound_headers": 0}, {}
    for catalog in args.recordings:
        for entry in read(catalog, identity):
            try:
                row = aot.recipe(entry)
            except ValueError:
                skipped["unsupported_route"] += 1
                continue
            if unbindable(row, snapshots):
                skipped["unbound_headers"] += 1
                continue
            if served(packs, row):
                skipped["served"] += 1
                continue
            entries[json.dumps(entry, sort_keys=True)] = entry
    if not entries:
        raise SystemExit("every recorded request is already served by the shipped packs")
    output = args.output or aot.unit_pack_path("firstrun", identity)
    if args.from_pack:
        wanted = {request_key(aot.recipe(entry)) for entry in entries.values()}
        rows = [row for row in read(args.from_pack, identity) if request_key(row) in wanted]
        result = {"modules": len(wanted), "reused_from": str(args.from_pack), "entries": len(rows)}
    else:
        with tempfile.TemporaryDirectory() as work:
            catalog = Path(work) / "catalog.json"
            write(catalog, identity, list(entries.values()))
            result = build(output, [catalog], workers=args.workers, base_pack=args.base_pack)
        rows = read(output, identity)
    first = {request_key(request) for request in door_requests(args.first, identity)}
    if args.max_bytes:
        built = len(rows)
        rows = trimmed(rows, args.max_bytes, first)
        result.update(trimmed_from=built, entries=len(rows),
                      door_rows=sum(request_key(row) in first for row in rows))
    if args.door_manifest:
        write_door_manifest(args.door_manifest, identity, door_requests(args.first, identity), args.doors)
    # Image inputs already carry portable options; the diagnostic copy must not
    # carry the build host's install path either.
    for row in rows:
        row["effective_compile"]["options"] = aot.portable_options(row["effective_compile"]["options"])
    write(output, identity, rows)
    print(json.dumps(dict(result, output=str(output), skipped=skipped, compiler=identity), sort_keys=True))


if __name__ == "__main__":
    main()

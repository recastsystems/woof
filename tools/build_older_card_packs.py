#!/usr/bin/env python3
"""Build the ready-made first-run kernels of the older cards, as release files beside the whole first-run packs.

Turing cards (compute capability 7.5), Ampere data-centre cards (8.0) and Ampere cards (8.6) each get one file for each
compiler a fresh install resolves (woof.kernel_aot.OLDER_ARCHITECTURES, woof.kernel_images.card_bundle_path).  The wheels and the four whole first-run
packs hold nothing for them and are not touched.  Run it once, after tools/build_kernel_image_bundles.py has written the
pins of the whole packs: it adds the ``older_cards`` table to the same pin file.

    python tools/build_older_card_packs.py --out DIR --recordings REC [REC ...] \\
        --python VENV13/bin/python --python VENV12/bin/python [--python ...] [--workers N]
    the same command with --check    # builds nothing: exits 1 unless the files in DIR hold every recorded request

``--recordings`` are WOOF_AOT_RECORD catalogs (files, or folders of ``rec-*.json`` and ``rec-*.jsonl``) of the default doors' first runs.  Each
``--python`` is an environment holding one compiler; it takes the recordings made under the same CUDA major, whichever
environment and card they were recorded in, and compiles them for the three cards on the CPU.  It holds the CuPy release
the recordings were made under: a request with another release's headers, or with headers that cannot be bound, is left
out (counted in ``left_out``) and compiles at first use.  The last line printed is a JSON
list of the files: name, bytes, SHA-256, requests and seconds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "gpuwm-kernels" / "gpuwm_kernels" / "data" / "kernel-packs" / "kernel-image-pins.json"


def catalogs(paths):
    """The recording files named, and those of every folder named (searched to any depth)."""
    found = []
    for path in map(Path, paths):
        found += sorted([*path.rglob("rec-*.json"), *path.rglob("rec-*.jsonl")]) if path.is_dir() else [path]
    return found


def portable(entry):
    """A recorded request with the recording environment's site-packages folder replaced by the packs' token."""
    options = [re.sub(r"^-I.*?/site-packages/", "-I@SITE@/", str(option)) for option in entry.get("options") or ()]
    return {**entry, "options": options}


def requests(paths, identity):
    """The recorded requests this compiler can build: those recorded under its CUDA major, each once."""
    from woof.kernel_pack import compiler_of, read
    kept = {}
    for path in catalogs(paths):
        recorded = compiler_of(path)
        if list(recorded.get("nvrtc") or ())[:1] != list(identity["nvrtc"])[:1]:
            continue
        for entry in read(path, recorded):
            entry = portable(entry)
            kept[json.dumps(entry, sort_keys=True)] = entry
    return list(kept.values())


def other_cupy(row):
    """Whether the request carries the headers of a CuPy release this environment does not have."""
    from woof.kernel_aot import source_hash
    from woof.kernel_plan import _cupy_extra_sources
    wanted = (row.get("compile_request") or {}).get("extra_source")
    return wanted is not None and all(value is None or "sha256:" + source_hash(value) != wanted
                                      for value in _cupy_extra_sources())


def build_here(args):
    """In one compiler's environment: one grouped file for each older card."""
    from woof import kernel_aot as aot
    from woof.kernel_aot_build import build
    from woof.kernel_pack import binding, binding_digest, read, write
    from tools.build_firstrun_pack import unbindable
    identity = binding(aot.compiler_identity())
    entries, left_out, snapshots = [], 0, {}
    for entry in requests(args.recordings, identity):
        try:
            row = aot.recipe(entry)
        except ValueError:
            left_out += 1
            continue
        if unbindable(row, snapshots) or other_cupy(row):
            left_out += 1
        else:
            entries.append(entry)
    if not entries:
        raise SystemExit(f"no recording made under CUDA {identity['nvrtc'][0]} holds a request this compiler can build")
    version = (ROOT / "gpuwm-kernels" / "gpuwm_kernels" / "VERSION").read_text(encoding="utf-8").strip()
    key, built = binding_digest(identity), []
    with tempfile.TemporaryDirectory() as work:
        catalog = Path(work) / "catalog.json"
        write(catalog, identity, entries)
        for card in aot.OLDER_ARCHITECTURES:
            started = time.perf_counter()
            single = Path(work) / f"{card}.json"
            result = build(single, [catalog], architectures=(card,), workers=args.workers)
            name = f"gpuwm-kernel-images-v{version}-{key[:16]}-{card}.json.xz"
            write(args.out / name, identity, read(single, identity), grouped=True)
            data = (args.out / name).read_bytes()
            built.append({"identity_sha256": key, "architecture": card, "filename": name, "bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest(), "entries": result["entries"],
                          "nvrtc_package": identity.get("nvrtc_package"), "left_out": left_out,
                          "seconds": round(time.perf_counter() - started, 1)})
    print(json.dumps(built))


def check_here(args):
    """In one compiler's environment: the recorded requests that a file in ``--out`` does not serve, for each card."""
    from woof import kernel_aot as aot
    from woof.kernel_pack import binding, binding_digest
    identity = aot.compiler_identity()
    key = binding_digest(binding(identity))
    recorded = requests(args.recordings, identity)
    result = {"nvrtc_package": identity.get("nvrtc_package"), "requests": len(recorded), "missing": 0, "absent": []}
    for card in aot.OLDER_ARCHITECTURES:
        files = sorted(args.out.glob(f"gpuwm-kernel-images-v*-{key[:16]}-{card}.json.xz"))
        pack = aot.Pack(files[0], identity=identity) if len(files) == 1 else None
        for entry in recorded:
            try:
                row = aot.recipe(entry)
                found = pack and pack.select(row["module_key"], row["source"], aot.local_options(row["options"]), card,
                                             metadata=row.get("compile_request"))[0]
            except ValueError:
                found = None
            if not found:
                result["missing"] += 1
                result["absent"].append(f"{card} {entry.get('module_key')}")
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recordings", nargs="+", required=True)
    parser.add_argument("--python", action="append", default=[], help="an environment's Python; once for each compiler")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--pins", type=Path, default=PINS)
    parser.add_argument("--check", action="store_true", help="build nothing; count the recorded requests no file serves")
    parser.add_argument("--here", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.here:
        sys.path.insert(0, str(ROOT))
        return (check_here if args.check else build_here)(args)
    if not args.python:
        parser.error("--python is required: one for each compiler")
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "-1"}
    rows = []
    for python in args.python:
        done = subprocess.run([python, __file__, "--here", "--out", str(args.out), "--workers", str(args.workers),
                               *(["--check"] if args.check else []), "--recordings", *args.recordings], env=environment, stdout=subprocess.PIPE, text=True)
        if done.returncode:
            raise SystemExit(f"{python}: the build stopped with exit {done.returncode}")
        answer = json.loads(done.stdout.strip().splitlines()[-1])
        rows += [answer] if args.check else answer
    if args.check:
        print(json.dumps(rows, indent=1))
        if sum(row["missing"] for row in rows) or not all(row["requests"] for row in rows):
            raise SystemExit("the files do not hold every recorded request")
        return
    document = json.loads(args.pins.read_text(encoding="utf-8"))
    pinned = ("identity_sha256", "architecture", "filename", "bytes", "sha256", "entries", "nvrtc_package")
    document["older_cards"] = sorted(({key: row[key] for key in pinned} for row in rows), key=lambda row: row["filename"])
    args.pins.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Name the whole first-run packs as release assets and pin them in the gpuwm-kernels companion.

Each input is a ``gpuwm.kernel-pack/v1`` file that tools/build_firstrun_pack.py
wrote without ``--max-bytes`` in one compiler's environment.  Each is copied
to ``OUT/gpuwm-kernel-images-v<version>-<first 16 of its compiler binding's digest>.json.xz`` (the NVRTC build,
woof.kernel_pack.binding: one asset serves CuPy 14.2 and 14.3 installs of that NVRTC)
(the asset uploaded beside the bridges bundle) and pinned, by size and
SHA-256, in ``gpuwm-kernels/gpuwm_kernels/data/kernel-packs/kernel-image-pins.json``
(woof.kernel_images fetches and checks it on first use).

    python tools/build_kernel_image_bundles.py --out DIR full-13.4.92.json.xz full-13.2.86.json.xz ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
COMPANION = ROOT / "gpuwm-kernels" / "gpuwm_kernels"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("packs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pins", type=Path, default=COMPANION / "data" / "kernel-packs" / "kernel-image-pins.json")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from woof.kernel_images import PINS_SCHEMA
    from woof.kernel_pack import binding, binding_digest, compiler_of, read
    version = (COMPANION / "VERSION").read_text(encoding="utf-8").strip()
    from tools.kernel_pack_sources import read_rows, shipped_packs, unheld_rows
    held = {path: read_rows(path)[1] for path in [*shipped_packs(), *args.packs]}
    for path, rows in unheld_rows(held, args.packs).items():
        if rows and path in args.packs:
            raise SystemExit(f"{path}: {len(rows)} rows name an image that no pack loaded beside them holds, so those "
                             "kernels would compile; build them again with tools/build_firstrun_pack.py")
    args.out.mkdir(parents=True, exist_ok=True)
    bundles = {}
    for path in args.packs:
        identity = compiler_of(path)
        if not identity:
            raise SystemExit(f"{path}: not a readable kernel pack")
        rows = read(path, identity)          # every entry's digest checked
        key = binding_digest(identity)
        identity = binding(identity)
        name = f"gpuwm-kernel-images-v{version}-{key[:16]}.json.xz"
        target = args.out / name
        shutil.copyfile(path, target)
        data = target.read_bytes()
        bundles[key] = {"identity_sha256": key, "filename": name, "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(), "entries": len(rows),
                        "nvrtc_package": identity.get("nvrtc_package")}
    document = {"schema": PINS_SCHEMA, "release": f"v{version}",
                "note": ("Size and SHA-256 of each compiler's whole first-run kernel pack, a release asset beside the "
                         "bridges bundle, fetched on first use by woof.kernel_images. Written by "
                         "tools/build_kernel_image_bundles.py from the uploaded bytes."),
                "bundles": [bundles[key] for key in sorted(bundles)]}
    args.pins.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(document["bundles"], indent=1))


if __name__ == "__main__":
    main()

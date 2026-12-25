# SPDX-License-Identifier: Apache-2.0
"""Repaired derivative images laid over a published kernel set.

The operator rows' kernel sets are downloads pinned by sha256 (``data/ad-assets.json``), so a repaired derivative kernel
reaches an installed package only with a new set. This module carries the repaired image inside the package instead: a
row's image folder is looked at once, and an image whose sha256 is listed in ``data/ad-kset-repairs/repairs.v1.json`` is
replaced by the repaired one. The rest of the folder is linked, unchanged; a set whose image is not listed is used as it is.

THE BREAKAGE THIS PREVENTS: every published set holds a ``fct_finish_v841`` derivative that gives cloud and rain no
derivative where there is none (the limiter's ``max(0, value)`` on its tie), and a region's sets a ``fct_copy_back_v841``
derivative that does the same one launch later, so an analysis could never add any.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "ad-kset-repairs"
TABLE = DATA / "repairs.v1.json"


class KsetRepairError(Exception):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table() -> dict:
    """{function: {sha256 of the published image: {"file", "sha256", "what"}}}"""
    return json.loads(TABLE.read_text(encoding="utf-8"))["images"]


def needed(cubins: Path) -> dict[str, dict]:
    """The images of ``cubins`` a repair replaces: file name -> its entry with the published sha256."""
    found = {}
    for function, images in table().items():
        image = Path(cubins) / f"{function}.fatbin"
        if image.is_file():
            old = _sha(image)
            if old in images:
                found[image.name] = {**images[old], "published_sha256": old}
    return found


def ensure(cubins: Path, cache: Path) -> dict[str, Path]:
    """``{"cubins": folder}`` with the repaired images in place of the listed ones, built once under
    ``cache/kset-repaired``; ``{}`` when the set holds none of them."""
    cubins = Path(cubins)
    swap = needed(cubins)
    if not swap:
        return {}
    key = hashlib.sha256(json.dumps([str(cubins.resolve()), sorted((n, e["sha256"]) for n, e in swap.items())],
                                    sort_keys=True).encode()).hexdigest()[:16]
    out = Path(cache) / "kset-repaired" / key
    if (out / ".complete.json").is_file():
        return {"cubins": out / "cubins"}
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "cubins").mkdir(parents=True)
    for f in os.listdir(cubins):
        if f not in swap:
            os.symlink(os.path.realpath(cubins / f), tmp / "cubins" / f)
    for name, entry in swap.items():
        source = DATA / entry["file"]
        if not source.is_file() or _sha(source) != entry["sha256"]:
            raise KsetRepairError(f"the repaired derivative image {source} is missing or not the listed one: "
                                  "install the package again")
        shutil.copyfile(source, tmp / "cubins" / name)
    # the runner reads the topology tables from the folder beside the images
    for f in os.listdir(cubins.parent):
        if f != cubins.name and not os.path.lexists(tmp / f):
            os.symlink(os.path.realpath(cubins.parent / f), tmp / f)
    (tmp / ".complete.json").write_text(json.dumps({"published": str(cubins), "replaced": swap}, indent=1) + "\n",
                                        encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    try:
        os.replace(tmp, out)
    except OSError:
        if not (out / ".complete.json").is_file():      # another command built the same one first
            raise
        shutil.rmtree(tmp)
    return {"cubins": out / "cubins"}

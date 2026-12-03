#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pack another card family's derivative images for the release and write their table entry.

    python tools/ad_arch_pack.py --arch sm_90 --from DIR --like SHIPPED_ROOT --out OUT --proof PROOF.json
                                 [--extra EXTRA.json] [--tag-version 1] [--write]

DIR holds ``<arch>/...``: the asset-root paths the rows name, built for that family (``sm_90/latest/kset/<set>/``,
``sm_90/latest/bundle/<b>/``, ``sm_90/latest/aux/...``, ``sm_90/latest/img/...``, ``sm_90/rows/<row>/...``) and the
plans recorded on such a card (``sm_90/plans/<plan>/``). PROOF.json is ``{row: {"card": ..., "doors": {door:
receipt}}}``, one receipt per door run on that family's card. The tool writes one pinned file for the images and one
per plan into OUT (members in sorted order, owner and times zeroed, so the bytes repeat), prints the pins and the
``arch_packs`` entry, and with ``--write`` adds them to data/ad-assets.json and data/ad-doors.v1.json.

PROOF.json may give, per row, ``steps_max`` (door -> the longest window proven) and ``steps_why`` (door -> what a
longer window read): with ``--write`` every proven door must name its ``steps_max``. EXTRA.json adds to the entry:
``paths`` (a row path -> another file of the pack than the one of the same name, as a route's kernel set or an image
the family names differently) and ``image_names`` (an image's name inside a scheme bundle -> its name in that family's
bundle). The tool reads the shipped table and writes ``pins``: for each image a row pins by sha256, and each parameter
bundle it pins by its SHA256SUMS, the sha256 of the pack's own file.

A row the proof does not name stays refused on that family (woof.hex.ad.rows.arch_row); a family with no proof gets no
entry, so its refusal stands.

``--like ROOT`` names the shipped asset root (the unpacked published row assets). Each family image stands in for its
shipped twin there (the same path, or the same path with the family's tag in the file name, sm_90 for sm_120). One
family file may stand in for several shipped images only when those are one file too: the tool refuses by name, and
packs nothing, when two paths hold the same family bytes but their shipped twins differ. THE BREAKAGE THIS PREVENTS:
the first 9.0 set held one MYNN-EDMF image set (p3/rel.0-2) in every bundle, while the shipped bundles hold two (the
A bundles' source and the B9 bundles' source); the 120 km row (bundle genB9-gfrz) then ran another source's images
under its own rows, and its reverse stopped at 'P3 mode 1 failure slots: overflow 9' and at 'oracle_ice_ruc_ice
adjoint refused (failure code 1)', the launch after the boundary-layer reverse.

EXTRA.json ``stand_ins`` names the paths where the family runs the build of ANOTHER shipped image on purpose:
``{family path: {"for": sha256 of the path's own shipped image, "is": sha256 of the shipped image that was built,
"twin": that image's path in the shipped root, "why": ...}}``. Such a path is compared as the image it is; the entry
keeps the list (``stand_ins``). A stand-in whose two shipped images are not the ones it names, or one for a path the
pack does not hold, is refused. THE BREAKAGE THIS PREVENTS: the 3 km kernel set ships rewritten reverse rows as
machine code for one family, with no PTX and no kept source, so no 9.0 code can be made from them; the set's record
names the base image each rewrite reproduces word for word, and its 9.0 build under the row's path was refused as
"another source's build" with no way to say that it is one, and which.
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
DATA = TREE / "src" / "hexcore" / "data"
# (WOOF) The package's data folder: src/hexcore/data in hex's checkout, woof/hex/data at the root of a tree that folds
# hex in (two levels above this component).  At the fixed src/hexcore path the tool stopped on FileNotFoundError
# reading ad-doors.v1.json in WOOF (tests/test_ad_arch_packs.py), and --write would have written beside no package.
if not DATA.is_dir():
    DATA = TREE.parents[1] / "woof" / "hex" / "data"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def pins_of(table: dict, paths: dict[str, str], src: Path) -> dict[str, str]:
    """sha256 a row pins -> sha256 of the pack's file at the mapped path (image items and parameter bundles)."""
    sys.path.insert(0, str(TREE / "src"))
    from woof.hex.ad import rows as _rows
    out: dict[str, str] = {}

    def put(old: str, new_file: Path, what: str) -> None:
        new = _sha256(new_file)
        if out.setdefault(old, new) != new:
            sys.exit(f"{what}: the pin {old} maps to two files of the pack ({out[old]} and {new})")

    def walk(node) -> None:
        if isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, dict):
            if isinstance(node.get("path"), str) and isinstance(node.get("sha256"), str):
                new = _rows._pack_path(paths, node["path"])
                if new is not None and (src / new).is_file():
                    put(node["sha256"], src / new, node["path"])
            for value in node.values():
                walk(value)

    for row in (table.get("rows") or {}).values():
        walk(row)
        bundle = (row.get("assets") or {}).get("bundle_params")
        pin = (row.get("param_bundle") or {}).get("sha256sums_sha256")
        new = _rows._pack_path(paths, bundle) if bundle else None
        if pin and new is not None and (src / new / "SHA256SUMS").is_file():
            put(pin, src / new / "SHA256SUMS", bundle)
    return dict(sorted(out.items()))


IMAGE_SUFFIXES = (".cubin", ".fatbin")


def shipped_twin(like: Path, rel: str, arch: str, shipped: tuple[str, ...]) -> Path | None:
    """The shipped image a family image stands in for: the same asset-root path, or that path with the family's tag
    in the file name swapped for a shipped family's (p6/p6_seaice_sm_90.cubin for p6/p6_seaice_sm_120.cubin)."""
    head, _, name = rel.rpartition("/")
    for n in [name] + [name.replace(arch, other) for other in shipped if arch in name]:
        path = like / (f"{head}/{n}" if head else n)
        if path.is_file():
            return path
    return None


def identity_check(top: Path, arch: str, like: Path, shipped: tuple[str, ...] = ("sm_120",),
                   stand_ins: dict | None = None) -> dict:
    """Family images that are one file stand in for shipped images that are one file, or the pack is refused. A path
    named in STAND_INS is compared as the shipped image it says it was built from, once both images are the named ones."""
    twins: dict[str, dict[str, list[str]]] = {}   # family sha256 -> shipped sha256 -> family paths
    checked, unpaired, named = 0, [], []
    left = dict(stand_ins or {})
    for path in sorted(p for p in top.rglob("*") if p.is_file() and p.suffix in IMAGE_SUFFIXES):
        rel = path.relative_to(top).as_posix()
        twin = shipped_twin(like, rel, arch, shipped)
        said = left.pop(f"{arch}/{rel}", None)
        if said is not None:
            other = like / str(said.get("twin") or "-")
            if not (twin is not None and _sha256(twin) == said.get("for") and other.is_file()
                    and _sha256(other) == said.get("is") and said.get("why")):
                sys.exit(f"refused, nothing packed: the stand-in named for {arch}/{rel} does not hold: it must give "
                         "'for' (the sha256 of that path's own shipped image), 'twin' and 'is' (the path and sha256 of "
                         "the shipped image that was built instead) and 'why'")
            named.append({"path": f"{arch}/{rel}", "for": said["for"], "is": said["is"], "twin": said["twin"],
                          "why": said["why"]})
            twin = other
        if twin is None:
            unpaired.append(rel)
            continue
        checked += 1
        twins.setdefault(_sha256(path), {}).setdefault(_sha256(twin), []).append(f"{arch}/{rel}")
    bad = []
    for mine, theirs in sorted(twins.items()):
        if len(theirs) > 1:
            bad.append(f"one file ({mine[:12]}) at " + "; ".join(
                f"{', '.join(paths)} (shipped {old[:12]})" for old, paths in sorted(theirs.items())))
    if bad:
        sys.exit("refused, nothing packed: one family file stands in for shipped images that differ, so at least one "
                 "of these paths holds another source's build (build each from its own shipped image's source):\n  "
                 + "\n  ".join(bad))
    if left:
        sys.exit("refused, nothing packed: stand-ins are named for paths the pack does not hold: "
                 + ", ".join(sorted(left)))
    out = {"checked": checked, "unpaired": unpaired}
    if named:
        out["stand_ins"] = named
    return out


def holds_of(top: Path, arch: str) -> list[str]:
    """The asset-root prefixes under ``arch/``: each kernel set, bundle and plan as a folder, each loose file as itself."""
    out = []
    for path in sorted(p for p in top.rglob("*")):
        rel = path.relative_to(top.parent).as_posix()
        parts = rel.split("/")
        if path.is_dir():
            if (len(parts) == 4 and parts[1] == "latest" and parts[2] in ("kset", "bundle")) or \
               (len(parts) == 3 and parts[1] == "plans") or (len(parts) == 4 and parts[1] == "rows"):
                out.append(rel + "/")
        elif not any(rel.startswith(h) for h in out):
            out.append(rel)
    return sorted(set(out))


def pack(members: list[Path], base: Path, target: Path) -> dict:
    """One .tar.gz of MEMBERS (relative to BASE), streamed: sorted members, owner and times zeroed."""
    with open(target, "wb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", mtime=0, filename="") as gz,             tarfile.open(fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        for path in members:
            for p in [path] + (sorted(path.rglob("*")) if path.is_dir() else []):
                info = tar.gettarinfo(str(p), arcname=p.relative_to(base).as_posix())
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mtime = 0
                if p.is_file():
                    with open(p, "rb") as stream:
                        tar.addfile(info, stream)
                else:
                    tar.addfile(info)
    digest = hashlib.sha256()
    with open(target, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return {"bytes": target.stat().st_size, "sha256": digest.hexdigest()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--from", dest="src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--proof", required=True, type=Path)
    ap.add_argument("--extra", type=Path)
    ap.add_argument("--like", required=True, type=Path,
                    help="the shipped asset root, whose images the family's images stand in for")
    ap.add_argument("--tag-version", default="1")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    top = a.src / a.arch
    if not top.is_dir():
        sys.exit(f"{top}: no {a.arch}/ folder")
    proof = json.loads(a.proof.read_text())
    if not proof or not all(isinstance(v, dict) and v.get("card") and v.get("doors") for v in proof.values()):
        sys.exit("the proof names no row, or a row without its card and door receipts: nothing is packed")
    if a.write and not all(set(v.get("steps_max") or {}) == set(v["doors"]) for v in proof.values()):
        sys.exit("a proven door without its steps_max (the longest window proven on that family): nothing is written")
    extra = json.loads(a.extra.read_text()) if a.extra else {}
    if not a.like.is_dir():
        sys.exit(f"{a.like}: not a folder (--like names the shipped asset root)")
    identity = identity_check(top, a.arch, a.like, stand_ins=extra.get("stand_ins"))
    a.out.mkdir(parents=True, exist_ok=True)
    holds = holds_of(top, a.arch)
    plans = [h for h in holds if h.startswith(f"{a.arch}/plans/")]
    images = [h for h in holds if h not in plans]
    pins = {}
    if images:
        name = f"ad-arch-{a.arch.replace('_', '')}-images-v{a.tag_version}.tar.gz"
        pins[name] = dict(pack([a.src / h.rstrip("/") for h in images], a.src, a.out / name), holds=images,
                          kind="ad-arch", what=f"the derivative images of the operator rows built for NVIDIA {a.arch} "
                                               "cards, at the paths the rows name under " + f"{a.arch}/")
    for plan in plans:
        stem = plan.rstrip("/").split("/")[-1]
        name = f"ad-arch-{a.arch.replace('_', '')}-plan-{stem}-v{a.tag_version}.tar.gz"
        pins[name] = dict(pack([a.src / plan.rstrip("/")], a.src, a.out / name), holds=[plan], kind="ad-arch",
                          what=f"the example plan {stem} recorded on an NVIDIA {a.arch} card")
    paths = {h[len(a.arch) + 1:]: h for h in holds}
    for old, new in sorted((extra.get("paths") or {}).items()):
        if not (a.src / new.rstrip("/")).exists():
            sys.exit(f"--extra paths: {old} -> {new}: the pack holds no {new}")
        paths[old] = new
    table = json.loads((DATA / "ad-doors.v1.json").read_text())
    entry = {"pinned_in": sorted(pins), "paths": dict(sorted(paths.items())), "proven": proof}
    if extra.get("image_names"):
        entry["image_names"] = dict(sorted(extra["image_names"].items()))
    if identity.get("stand_ins"):
        entry["stand_ins"] = identity["stand_ins"]
    file_pins = pins_of(table, paths, a.src)
    if file_pins:
        entry["pins"] = file_pins
    print(json.dumps({"pins": pins, "arch_packs": {a.arch: entry}, "identity": identity}, indent=1))
    if a.write:
        assets = json.loads((DATA / "ad-assets.json").read_text())
        assets["assets"].update(pins)
        (DATA / "ad-assets.json").write_text(json.dumps(assets, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        table.setdefault("arch_packs", {})[a.arch] = entry
        (DATA / "ad-doors.v1.json").write_text(json.dumps(table, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

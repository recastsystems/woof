"""The publish gate of a globe tile folder (``woof hex globe-check FOLDER``): what an uploader runs on the machine
that holds the folder before it sends anything, after it has sent the files, and after the manifest.

Before upload (``--stage before``, the default), from the folder alone:

* the manifest reads, and every hour it lists has its marker (``hours/NNN.json``, whole);
* the hours are whole: none missing between the first and the last at the run's step, none past the last the run
  says it has (``run.forecastHours`` of a complete run), and every hour ``--hours`` asks for is there;
* every plane-hour the manifest lists is on disk at the manifest's size and decodes as the page decodes it (every
  tile inflates to 256 x 256 16-bit codes, the six level-0 faces are there, the tiles end where the file ends);
* no plane is one code everywhere, and no listed fill is blank: a continuous fill has at least half its level-0
  texels off its most common code; a fill shaded only above a threshold (its style's ``maskBelow``: echoes, rain,
  CAPE) only has to hold a value somewhere;
* every listed product has its fill at every hour from its first (no hole in the page's time bar), and every plane
  it names exists; its style, its marks, the cell file and the default layer are there;
* with ``--profile NAME``: the folder lists exactly that profile's products and opens on its layer.

With ``--published LISTING`` (what the bucket holds under the run's prefix: a stand-in directory, or a JSON listing
of keys with their ETags and sizes) the same stage also refuses **a published key that would get new bytes**: a file
of the folder whose key is in the bucket with another MD5. Only the manifest and the hour markers may change; every
tile, mark, style and cell file is written once. THE BREAKAGE THIS PREVENTS: the site keeps a tile file's identity
forever and range-reads it with it, so a key that changed answers 503 until the server restarts (20 km globe demo,
27 Nov 2026). ``--plan FILE`` then writes the upload order: every file to send but the manifest, the hour markers
after the tiles, and the manifest alone last.

After the files (``--stage files``): every file of the folder but the manifest is in the bucket with the file's
MD5 (a single PUT's ETag). After the manifest (``--stage after``): the manifest too, and every key the bucket's
manifest names is there at its size. A run is shown only when its manifest is there, so the manifest goes last and
is checked last.

The decoder is the page's (rw-wxtiles ``codec.rs``, ``wx/decode.ts``), here in numpy and zlib: the installed
``rw_wxtiles`` packs and probes but has no whole-plane check, and this gate is orchestration around the folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import store_record as sr

CHECK_SCHEMA = "gpuwm-hex.globe-check/v1"
MANIFEST = "manifest.json"
TILE = 256
TEXELS = TILE * TILE
#: A continuous fill: at least this share of its level-0 texels differ from its most common code (a blank plane is one
#: code everywhere). The measured lowest share on the 20 km demo's published 16 layers is far above it.
CONTINUOUS_MIN = 0.5
#: A fill shaded only above a threshold (its style's maskBelow: echoes, rain, CAPE) only has to hold some value. The
#: empty hour-0 reflectivity plane of the 20 km demo decodes to one code, and is refused by both rules.
SPARSE_MIN = 1e-4
STAGES = ("before", "files", "after")
_MARKER = re.compile(r"^hours/\d{3}\.json$")
#: Index files rewritten whole as hours arrive, as the manifest is: the native levels' index and caption
#: (store_levels), which name the hours a page may read.
REWRITTEN = ("levels/index.json", "levels/caption.json")


class GlobeCheckError(sr.StoreError):
    """The check could not be made (no manifest, a listing that cannot be read); a refusal is a problem line."""


# ------------------------------------------------------------------------------------------------------- the decoder


def decode_plane(path: str, delta: str, *, level0_only: bool = False) -> dict:
    """One ``.wpk`` read as the page reads it: its MD5 and size, its tiles, the level-0 faces, and at level 0 the
    number of distinct codes and the share of texels off the most common one. Every failure is a row, not a raise.
    ``level0_only`` reads only the level-0 tiles (the tile writer's own look at a fill it has just packed)."""

    row: dict = {"path": path}
    try:
        body = Path(path).read_bytes()
        row["md5"], row["size"] = hashlib.md5(body).hexdigest(), len(body)
        if body[:4] != b"WPK1":
            raise ValueError("no WPK1 magic")
        head_len = int.from_bytes(body[4:8], "little")
        head = json.loads(body[8:8 + head_len])
        base = 8 + head_len
        tiles = head["tiles"]
        counts = np.zeros(65536, np.int64)
        faces = set()
        end = base
        for level, face, x, y, off, length in tiles:
            if base + off + length > len(body):
                raise ValueError(f"tile {level}/{face}/{x}/{y} runs past the end of the file")
            end = max(end, base + off + length)
            if level0_only and level != 0:
                continue
            raw = zlib.decompress(body[base + off:base + off + length])
            if len(raw) != 2 * TEXELS:
                raise ValueError(f"tile {level}/{face}/{x}/{y} inflates to {len(raw)} bytes, not {2 * TEXELS}")
            if level != 0:
                continue
            hi = np.frombuffer(raw[:TEXELS], np.uint8).reshape(TILE, TILE)
            lo = np.frombuffer(raw[TEXELS:], np.uint8).reshape(TILE, TILE)
            if delta == "bytes":
                # Two numbers a texel (wind): each byte summed along its row, wrapping.
                h = np.cumsum(hi, axis=1, dtype=np.uint8)
                l = np.cumsum(lo, axis=1, dtype=np.uint8)
                codes = (h.astype(np.uint16) << 8) | l.astype(np.uint16)
            else:
                # One 16-bit code: zigzag differences summed along the row, wrapping.
                z = (hi.astype(np.int64) << 8) | lo.astype(np.int64)
                d = (z >> 1) ^ -(z & 1)
                codes = (np.cumsum(d, axis=1) & 0xFFFF).astype(np.uint16)
            counts += np.bincount(codes.ravel(), minlength=65536)
            faces.add(int(face))
        if tiles and end != len(body):
            raise ValueError(f"the tiles end at byte {end}, the file is {len(body)} bytes")
        total = int(counts.sum())
        row.update(ok=True, tiles=len(tiles), faces0=sorted(faces), distinct0=int(np.count_nonzero(counts)),
                   other0=(1.0 - float(counts.max()) / total) if total else 0.0)
    except Exception as error:  # noqa: BLE001 -- every failure is a row, named
        row.update(ok=False, error=f"{type(error).__name__}: {error}"[:300])
    return row


def _decode_job(item: tuple[str, str]) -> dict:
    return decode_plane(*item)


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------------------------------------------- the files


def folder_files(root: Path) -> dict[str, int]:
    """What an uploader sends: every regular file under ``root`` (links not followed), no path with a component
    starting with "." (the writer's private ``.tiles/``), relative path -> size."""

    out: dict[str, int] = {}
    root = Path(root)
    for here, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(files):
            if name.startswith("."):
                continue
            full = Path(here) / name
            st = os.lstat(full)
            if stat.S_ISREG(st.st_mode):
                out[full.relative_to(root).as_posix()] = st.st_size
    return out


def read_listing(source: Path, prefix: str | None = None) -> dict[str, tuple[str, int]]:
    """What the bucket holds under the run's prefix, key (relative to the prefix) -> (MD5 or ETag, size).

    ``source`` is a directory (a stand-in bucket: its files' own MD5s) or a JSON listing: S3's ``Contents`` rows
    (``Key``, ``ETag``, ``Size``; a top-level ``prefix`` or ``--prefix`` is cut from each key), as a list or under
    ``objects``/``Contents``, or a map of key -> [etag, size]."""

    source = Path(source)
    if source.is_dir():
        out = {}
        for here, _dirs, files in os.walk(source, followlinks=False):
            for name in files:
                full = Path(here) / name
                if stat.S_ISREG(os.lstat(full).st_mode):
                    out[full.relative_to(source).as_posix()] = (md5_file(full), full.stat().st_size)
        return out
    try:
        doc = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GlobeCheckError(f"the bucket listing {source} cannot be read: {error}") from None
    if isinstance(doc, dict) and prefix is None:
        prefix = doc.get("prefix")
    rows = doc
    if isinstance(doc, dict):
        rows = doc.get("objects", doc.get("Contents", doc.get("files", doc)))
    out = {}
    if isinstance(rows, dict):
        for key, value in rows.items():
            if key == "prefix":
                continue
            etag, size = (value["etag"], value["size"]) if isinstance(value, dict) else value
            out[_cut(key, prefix)] = (str(etag).strip('"'), int(size))
        return out
    for row in rows or []:
        key = row.get("Key", row.get("key"))
        etag = row.get("ETag", row.get("etag"))
        size = row.get("Size", row.get("size"))
        if key is None or etag is None or size is None:
            raise GlobeCheckError(f"the bucket listing {source}: a row without Key, ETag and Size ({row})")
        out[_cut(key, prefix)] = (str(etag).strip('"'), int(size))
    return out


def _cut(key: str, prefix: str | None) -> str:
    return key[len(prefix):] if prefix and key.startswith(prefix) else key


def mutable(rel: str) -> bool:
    """Whether a published key may get new bytes: only the manifest (never cached; it names the hours), the hour
    markers (a product dropped from a run rewrites them) and the levels' index and caption (rewritten as hours
    arrive)."""

    return rel == MANIFEST or rel in REWRITTEN or bool(_MARKER.match(rel))


def upload_order(rels) -> list[str]:
    """Every file but the manifest, the tiles, marks, styles and cell file before the hour markers that name them."""

    rest = [r for r in rels if r != MANIFEST]
    late = [r for r in rest if _MARKER.match(r) or r in REWRITTEN]
    return sorted(r for r in rest if r not in late) + sorted(late)


# ------------------------------------------------------------------------------------------------------- the hours


def parse_hours(text: str | None, listed: list[int]) -> list[int]:
    if text in (None, "", "all"):
        return list(listed)
    hours: list[int] = []
    for part in str(text).split(","):
        part = part.strip().lower().lstrip("f")
        if not part:
            continue
        first, sep, last = part.partition("-")
        try:
            a, b = int(first), int(last.lstrip("f")) if sep else int(first)
        except ValueError:
            raise GlobeCheckError(f"--hours {text!r}: '{part}' is not an hour or a range (0-6, f006, all)") from None
        hours.extend(range(a, b + 1))
    return sorted(dict.fromkeys(hours))


def hour_holes(listed: list[int], run: dict) -> list[str]:
    """The hours a run's manifest should list and does not: between its first and last at its step, and after its
    last up to the forecast's end for a run that says it is complete."""

    problems = []
    if not listed:
        return ["the manifest lists no hour"]
    steps = [b - a for a, b in zip(listed, listed[1:])]
    step = math.gcd(*steps) if steps else 1
    gaps = sorted(set(range(listed[0], listed[-1] + 1, step)) - set(listed))
    if gaps:
        problems.append(f"hours missing: {sr._hours_text(gaps)} (the manifest lists {sr._hours_text(listed)})")
    last = run.get("forecastHours")
    if run.get("complete") and isinstance(last, int) and last > listed[-1]:
        after = list(range(listed[-1] + step, last + 1, step))
        problems.append(f"hours missing: {sr._hours_text(after)} (the run is complete to F{last:03d} and the "
                        f"manifest ends at F{listed[-1]:03d})")
    return problems


# ------------------------------------------------------------------------------------------------------- the check


def _style_sparse(folder: Path, style_rel: str | None) -> bool:
    if not style_rel:
        return False
    try:
        style = json.loads((folder / style_rel).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return style.get("maskBelow") is not None


def check_folder(folder: Path, *, hours: str | None = None, profile: str | None = None,
                 workers: int | None = None) -> tuple[list[str], dict]:
    """Every rule of the stage before upload on the folder alone: (problems, facts). ``facts`` holds the decoded
    plane rows by relative path (their MD5s too), the hours and the products."""

    folder = Path(folder)
    problems: list[str] = []
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except OSError:
        raise GlobeCheckError(f"{folder} holds no {MANIFEST}: nothing would make this run visible") from None
    except ValueError as error:
        raise GlobeCheckError(f"{folder / MANIFEST} is not JSON: {error}") from None
    run = manifest.get("run") or {}
    listed = sorted(int(h) for h in manifest.get("hours") or [])
    whole = manifest.get("hoursWhole")
    if whole is not None and sorted(int(h) for h in whole) != listed:
        problems.append(f"the manifest's hoursWhole {sr._hours_text(sorted(whole))} is not its hours "
                        f"{sr._hours_text(listed)}")
    problems += hour_holes(listed, run)
    asked = parse_hours(hours, listed)
    absent = [h for h in asked if h not in listed]
    if absent:
        problems.append(f"hours missing: {sr._hours_text(absent)} asked for and not in the manifest "
                        f"(it lists {sr._hours_text(listed)})")
    for h in listed:
        marker = folder / "hours" / f"{h:03d}.json"
        try:
            doc = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            problems.append(f"hours/{h:03d}.json: the hour's marker is missing or unreadable")
            continue
        if doc.get("whole") is not True or doc.get("hour") != h:
            problems.append(f"hours/{h:03d}.json: the marker does not say F{h:03d} is whole")
    planes = manifest.get("planes") or {}
    products = manifest.get("products") or []
    fills = {(p.get("planes") or {}).get("fill"): p.get("slug") for p in products}
    jobs: list[tuple[str, str]] = []
    sizes: dict[str, int] = {}
    for plane, row in sorted(planes.items()):
        style = row.get("style")
        if style and not (folder / style).is_file():
            problems.append(f"{style}: the style of {plane} is missing")
        for h, size in sorted((row.get("bytes") or {}).items(), key=lambda kv: int(kv[0])):
            h = int(h)
            if h not in asked:
                continue
            rel = f"planes/{plane}/{h:03d}.wpk"
            if not (folder / rel).is_file():
                problems.append(f"{rel}: missing (the manifest lists it at {size} bytes)")
                continue
            sizes[rel] = int(size)
            jobs.append((str(folder / rel), row.get("delta") or "word"))
            if row.get("marks"):
                for mark in (f"marks/{plane}/{h:03d}.json", f"marks/{plane}/{h:03d}.json.gz"):
                    if not (folder / mark).is_file():
                        problems.append(f"{mark}: the marks of {plane} at F{h:03d} are missing")
    if run.get("cells") and not (folder / str(run["cells"])).is_file():
        problems.append(f"{run['cells']}: the cell file the manifest names is missing")
    if manifest.get("levels") and not (folder / str(manifest["levels"])).is_file():
        problems.append(f"{manifest['levels']}: the levels index the manifest names is missing")
    slugs = [p.get("slug") for p in products]
    layer = run.get("defaultLayer")
    if layer and layer not in slugs:
        problems.append(f"run.defaultLayer {layer}: not a product the manifest lists")
    for p in products:
        named = p.get("planes") or {}
        fill = named.get("fill")
        for plane in [fill, *(named.get("contours") or []), named.get("wind")]:
            if plane and plane not in planes:
                problems.append(f"{p.get('slug')}: names plane {plane}, which the manifest does not list")
        if not fill or fill not in planes:
            continue
        have = sorted(int(h) for h in planes[fill].get("bytes") or {})
        if not have:
            problems.append(f"{p.get('slug')}: listed with no hour at all")
            continue
        hole = [h for h in listed if h >= have[0] and h not in have]
        if hole:
            problems.append(f"{p.get('slug')}: hours missing: no plane at {sr._hours_text(hole)} after its first "
                            f"hour F{have[0]:03d}")
    if profile:
        from .store_tiles import globe_profile

        row = globe_profile(profile)
        want, got = set(row["products"]), set(slugs)
        if want != got:
            problems.append(f"profile {profile}: the folder lists {len(got)} products, the profile {len(want)}"
                            + (f"; not in the folder: {', '.join(sorted(want - got))}" if want - got else "")
                            + (f"; not in the profile: {', '.join(sorted(got - want))}" if got - want else ""))
        if row.get("default_layer") and layer != row["default_layer"]:
            problems.append(f"profile {profile}: the run opens on {layer}, the profile on {row['default_layer']}")
    # Every plane-hour decoded, side by side over the cores.
    workers = max(1, min(int(workers or len(os.sched_getaffinity(0))), 32, len(jobs) or 1))
    if workers > 1 and len(jobs) > 8:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_decode_job, jobs, chunksize=4))
    else:
        rows = [decode_plane(*job) for job in jobs]
    decoded: dict[str, dict] = {}
    lowest: list[tuple[float, str]] = []
    for row in rows:
        rel = Path(row["path"]).relative_to(folder).as_posix()
        decoded[rel] = row
        if not row.get("ok"):
            problems.append(f"{rel}: does not decode ({row.get('error')})")
            continue
        if row["size"] != sizes[rel]:
            problems.append(f"{rel}: {row['size']} bytes, the manifest says {sizes[rel]}")
        if row["faces0"] != [0, 1, 2, 3, 4, 5]:
            problems.append(f"{rel}: level-0 faces {row['faces0']}, not all six")
        plane = rel.split("/")[1]
        if row["distinct0"] < 2:
            problems.append(f"{rel}: blank (one code over every level-0 texel)")
            continue
        if plane in fills:
            sparse = _style_sparse(folder, planes[plane].get("style"))
            need = SPARSE_MIN if sparse else CONTINUOUS_MIN
            if row["other0"] < need:
                problems.append(f"{rel}: blank ({row['distinct0']} codes, {row['other0']:.5f} of its level-0 texels "
                                f"off the most common code; a {'thresholded' if sparse else 'continuous'} fill "
                                f"needs {need})")
            lowest.append((row["other0"], rel))
    lowest.sort()
    facts = {"manifest": manifest, "hours": listed, "asked": asked, "products": sorted(s for s in slugs if s),
             "decoded": decoded, "plane_hours": len(jobs),
             "lowest_fill_share": [f"{share:.4f} {rel}" for share, rel in lowest[:4]]}
    return problems, facts


def check_published(folder: Path, listing: dict[str, tuple[str, int]], *, stage: str,
                    decoded: dict[str, dict] | None = None) -> tuple[list[str], dict]:
    """The rules against the bucket: before upload, no published key gets new bytes; after the files, every file but
    the manifest is there with its MD5; after the manifest, the manifest too, and every key it names."""

    folder = Path(folder)
    local = folder_files(folder)
    decoded = decoded or {}

    def md5(rel: str) -> str:
        row = decoded.get(rel)
        return row["md5"] if row and row.get("md5") else md5_file(folder / rel)

    problems: list[str] = []
    same, changed, new = [], [], []
    for rel in sorted(local):
        held = listing.get(rel)
        if held is None:
            new.append(rel)
            continue
        etag, size = held
        if "-" in etag:
            problems.append(f"{rel}: the bucket's ETag {etag} is not an MD5 (a multipart upload); its bytes cannot be "
                            "compared")
            continue
        if etag == md5(rel) and size == local[rel]:
            same.append(rel)
        else:
            changed.append(rel)
    if stage == "before":
        for rel in changed:
            if not mutable(rel):
                problems.append(f"{rel}: a changed key: published with other bytes ({listing[rel][1]} bytes, MD5 "
                                f"{listing[rel][0]}; the folder's {local[rel]} bytes, MD5 {md5(rel)}); a published "
                                "tile, mark, style or cell file never gets new bytes")
    else:
        sent = [r for r in local if stage == "after" or r != MANIFEST]
        for rel in sorted(sent):
            if rel in new:
                problems.append(f"{rel}: not in the bucket")
            elif rel in changed:
                problems.append(f"{rel}: checksum mismatch: the bucket holds {listing[rel][1]} bytes, MD5 "
                                f"{listing[rel][0]}; the folder's file is {local[rel]} bytes, MD5 {md5(rel)}")
        if stage == "after" and MANIFEST in local:
            manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
            for plane, row in (manifest.get("planes") or {}).items():
                for h, size in (row.get("bytes") or {}).items():
                    rel = f"planes/{plane}/{int(h):03d}.wpk"
                    if rel not in listing:
                        problems.append(f"{rel}: named by the bucket's manifest and not in the bucket")
                    elif listing[rel][1] != int(size):
                        problems.append(f"{rel}: {listing[rel][1]} bytes in the bucket, the manifest says {size}")
            named = [*(str(row["style"]) for row in (manifest.get("planes") or {}).values() if row.get("style")),
                     *(str(x) for x in ((manifest.get("run") or {}).get("cells"), manifest.get("levels")) if x)]
            for rel in sorted(set(named)):
                if rel not in listing:
                    problems.append(f"{rel}: named by the bucket's manifest and not in the bucket")
            for h in manifest.get("hours") or []:
                if f"hours/{int(h):03d}.json" not in listing:
                    problems.append(f"hours/{int(h):03d}.json: named by the bucket's manifest and not in the bucket")
    plan = {"send": upload_order(new + [r for r in changed if mutable(r)]), "then": [MANIFEST],
            "same": len(same), "new": len(new), "changed_mutable": sorted(r for r in changed if mutable(r))}
    facts = {"local_files": len(local), "local_bytes": sum(local.values()), "bucket_files": len(listing),
             "bucket_bytes": sum(size for _e, size in listing.values()), "same": len(same), "new": len(new),
             "changed": len(changed), "plan": plan}
    return problems, facts


def run_globe_check(args) -> int:
    folder = Path(args.folder)
    stage = args.stage
    if stage != "before" and not args.published:
        raise GlobeCheckError(f"--stage {stage} checks the bucket: name its listing with --published")
    problems: list[str] = []
    facts: dict = {}
    decoded = None
    if stage == "before":
        problems, facts = check_folder(folder, hours=args.hours, profile=args.profile, workers=args.workers)
        decoded = facts.pop("decoded")
        facts.pop("manifest", None)
    plan = None
    if args.published:
        listing = read_listing(Path(args.published), args.prefix)
        more, bucket = check_published(folder, listing, stage=stage, decoded=decoded)
        problems += more
        plan = bucket.pop("plan")
        facts.update(bucket)
    for line in problems:
        print(f"GLOBE-CHECK refused: {line}", flush=True)
    if args.plan:
        if problems:
            Path(args.plan).unlink(missing_ok=True)
        else:
            if plan is None:
                plan = {"send": upload_order(folder_files(folder)), "then": [MANIFEST], "same": 0,
                        "new": len(folder_files(folder)) - 1, "changed_mutable": []}
            sr._write_json(Path(args.plan), dict(plan, schema=CHECK_SCHEMA, folder=str(folder)))
    summary = {"schema": CHECK_SCHEMA, "ok": not problems, "stage": stage, "folder": str(folder),
               **{k: v for k, v in facts.items() if k not in ("asked",)},
               "problems": len(problems)}
    if "hours" in summary:
        summary["hours"] = sr._hours_text(summary["hours"])
    print("GLOBE-CHECK " + json.dumps(summary), flush=True)
    return 0 if not problems else 1


def add_globe_check_parser(commands) -> None:
    parser = commands.add_parser(
        "globe-check",
        help="the publish gate of a globe tile folder: decode every plane as the page does and refuse blank fills "
             "and missing hours before upload; with the bucket's listing, refuse a published key that would get new "
             "bytes, and after upload a file whose checksum differs or a key the manifest names that is not there")
    parser.add_argument("folder", metavar="FOLDER", help="the tile folder (manifest.json, planes/, hours/, ...)")
    parser.add_argument("--stage", choices=STAGES, default="before",
                        help="before (default): the folder, and with --published no changed key; files: after the "
                             "files are sent, every one but the manifest is in the bucket with its MD5; after: after "
                             "the manifest, the manifest too and every key it names")
    parser.add_argument("--published", default=None, metavar="LISTING",
                        help="what the bucket holds under the run's prefix: a stand-in directory, or a JSON listing "
                             "(S3 Contents rows with Key, ETag and Size, or key -> [etag, size])")
    parser.add_argument("--prefix", default=None, help="cut from each key of a JSON listing (default: its 'prefix')")
    parser.add_argument("--hours", default=None, help="hours that must be in the folder: all (default: the "
                                                      "manifest's), 6, 0-24, f006,f012")
    parser.add_argument("--profile", default=None, metavar="NAME",
                        help="the folder must list exactly this globe profile's products and open on its layer")
    parser.add_argument("--plan", default=None, metavar="FILE",
                        help="when the check passes, write the upload order here: the files to send, the manifest "
                             "last (removed when it refuses)")
    parser.add_argument("--workers", type=int, default=None, help="decoding processes (default: every core)")
    parser.set_defaults(handler=sr._guarded(run_globe_check))

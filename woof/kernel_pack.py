"""Compiler-bound pack codec shared with hex (gpuwm.kernel-pack/v1), and its grouped form (v2).

A v1 row carries its own image, compressed alone (``cubin_xz_base64``, or ``cubin_base64``).  The images of one
kernel unit are nearly the same from one define tier to the next, and compressed alone they cost that twice over:
the 3.0.16 default doors need 26.1 MB of images for one compiler that way and 13.7 MB in groups, and the two
companion wheels have no room for the first.  A v2 pack holds the images in ``groups``: the images of one card
architecture, kernels of one unit side by side, about :data:`GROUP_RAW_BYTES` before compression, each group
compressed as one.  A row then names its group, and the offset and length of its image in it (``cubin_group``).

Every row keeps its image's own SHA-256, checked after unpacking (``woof.kernel_aot.Pack``); a group also carries
the SHA-256 of its compressed bytes.  :func:`image` unpacks one group to read one image and raises ValueError naming
a group that is missing, damaged or short.  Engines before 3.0.16 refuse a v2 pack by its schema and compile.

A pack is bound to the compiler that made its images, :func:`binding`: the NVRTC library and CuPy's compile
switches, not the CuPy release.  THE BREAKAGE THIS PREVENTS (17 Dec 2026): CuPy 14.3.0 reached PyPI with the same
NVRTC builds as 14.2.0, and every shipped pack, named and checked by the whole identity (CuPy's version and header
key included), served none of a fresh install's requests; holding both CuPy releases' images in separate files
needed more room than the two companion wheels have.  What CuPy adds to a request (its options, include folders,
program name) is in each row (source digest, options, header trees, request metadata), so one file holds the rows of
both releases and an image the two compile alike is stored once.  A row may also name its image by digest alone
(:data:`SHARED_IMAGE`): the bytes are those of another row of the packs loaded beside it for the same compiler
(``woof.kernel_aot.Pack``), still checked against the row's own SHA-256.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import tempfile
import threading

SCHEMA = "gpuwm.kernel-pack/v1"
GROUPED_SCHEMA = "gpuwm.kernel-pack/v2"
MAX_ENTRIES = 16000
#: Bytes of images in one group before compression: what reading one image may unpack.  A larger image is a group alone.
GROUP_RAW_BYTES = 8_000_000
#: Bytes of unpacked groups kept for the next image: a first run reads the images of one unit one after another.
GROUP_CACHE_BYTES = 96_000_000

_GROUPS: dict = {}                      # group digest -> its compressed bytes, base64, as the pack file holds them
_UNPACKED: "OrderedDict[str, bytes]" = OrderedDict()
_GROUP_LOCK = threading.Lock()
_GROUP_LOCKS: dict = {}


def digest(arguments) -> str:
    return hashlib.sha256(json.dumps(arguments, sort_keys=True).encode("utf-8")).hexdigest()


#: The parts of a CUDA compiler identity (``woof.kernel_aot.compiler_identity``) that decide an image: the NVRTC
#: library that compiles it and CuPy's switches that change what NVRTC is asked (PTX instead of cubin, precompiled
#: headers, debug info).  CuPy's release and its header key are left out: rows bind what CuPy adds.  The CuPy wheel's
#: name stays in (``cupy_wheel``: cupy-cuda12x or cupy-cuda13x, each with its own toolkit header layout), so a box that
#: pairs one with the other's NVRTC is still told no pack serves it (woof.kernel_aot.pack_status; the storm-scale box
#: of 10 Dec 2026).
BINDING_KEYS = ("nvrtc", "nvrtc_package", "nvrtc_library_sha256", "use_ptx", "use_pch", "debug")
#: The Windows library of an NVRTC release -> the Linux library of the same release, which made the packs' images.
#: THE BREAKAGE THIS ENDS (3.0.19): no pack ever served a Windows install, because its NVRTC is another file; every first
#: run there compiled every kernel.  Compared for a default forecast on 20 Dec 2026 (tools/compare_windows_compiler.py,
#: sm_89): of 282 requests under 13.4.92 and 283 under 12.9.86, 253 give the pack's image byte for byte, 28 the same
#: instructions and constants under other symbol names, and the Kain-Fritsch unit (kf.cu) other instructions; there a
#: Windows install now runs the pack's image, as Linux does.  Add a row only after that comparison.
SAME_COMPILER = {
    # nvidia-cuda-nvrtc==13.4.92
    "c92027e5eae58b6f272cafb438bf59b55deb02bd326b183956e84e0a180dbd14":
        "d8f82e7019fe990bcd9efe4c5c444c036ddf2d5df95090d3965ae62be2009a2c",
    # nvidia-cuda-nvrtc-cu12==12.9.86
    "0cc63349fedffeec1660b30955e8028b6e4e4c26cf1e41c56dc4569fd5eca82c":
        "7c67c6b51ea0e0279634cebd676ff7efda1674806444520c84430ad5c35fe625",
}
#: The Windows wheel's CUDA header folder -> the Linux wheel's of the same release (their digests in a row's
#: ``include_trees``).  The two hold the same headers with other line ends, beside Direct3D headers on Windows and EGL
#: and VDPAU ones on Linux that no kernel names.
SAME_HEADERS = {
    # nvidia-cuda-runtime==13.4.92
    "4bf36d82b55e60b826a49d4b3e7f05ea6e2d434af8d7028c04856498f79f78ad":
        "ed9895439bb2ac53363e59651e45f774d1e8cce29b6371c556e70f1d4b06f76f",
    # nvidia-cuda-runtime-cu12==12.9.79
    "fbe065b3f7d7830d33d1e1c20c010c9e0b11f5192950fa0b4ef7c98d35c6ab39":
        "92aea19439acc0640a395abc37d94a535e1fcc838f34949087f54cb531ff6149",
}


def same_headers(asked, built) -> bool:
    """Whether the header folders of a request are the ones a row was built with, or their Windows edition."""
    named = [{**tree, "tree_sha256": SAME_HEADERS.get(tree.get("tree_sha256"), tree.get("tree_sha256"))} for tree in asked]
    return asked == built or named == built
#: A row holding no image of its own, only its digest (``cubin_sha256``): another row of the same compiler's loaded
#: packs holds those bytes.
SHARED_IMAGE = "cubin_shared"
_IMAGE_FIELDS = ("cubin_group", "cubin_xz_base64", "cubin_base64")


def binding(identity):
    """The part of a compiler identity a pack is bound to (:data:`BINDING_KEYS`).

    An identity that names no NVRTC library (the ROCm backend's binding, a catalog of requests with none) is
    returned whole: only a measured NVRTC build lets two CuPy releases share images."""
    if not isinstance(identity, dict) or not identity.get("nvrtc_library_sha256"):
        return identity
    bound = {key: identity[key] for key in BINDING_KEYS if key in identity}
    bound["nvrtc_library_sha256"] = SAME_COMPILER.get(bound["nvrtc_library_sha256"], bound["nvrtc_library_sha256"])
    wheel = identity.get("cupy_wheel") or str(identity.get("cupy_package") or "").partition("==")[0]
    if wheel:
        bound["cupy_wheel"] = wheel
    return bound


def binding_digest(identity) -> str:
    """The digest pack files and release assets are named by: of :func:`binding`."""
    return digest(binding(identity))


#: The NVRTC build of each CUDA major whose images serve every other build of that major (:func:`serving`): the ones the
#: ``gpu-cu12`` and ``gpu-cu13`` extras install.
STANDARD_BUILDS = {
    12: {"nvrtc": [12, 9], "nvrtc_package": "nvidia-cuda-nvrtc-cu12==12.9.86", "cupy_wheel": "cupy-cuda12x",
         "nvrtc_library_sha256": "7c67c6b51ea0e0279634cebd676ff7efda1674806444520c84430ad5c35fe625"},
    13: {"nvrtc": [13, 4], "nvrtc_package": "nvidia-cuda-nvrtc==13.4.92", "cupy_wheel": "cupy-cuda13x",
         "nvrtc_library_sha256": "d8f82e7019fe990bcd9efe4c5c444c036ddf2d5df95090d3965ae62be2009a2c"},
}
#: The builds with packs of their own: the two above and the ones PyTorch pins (13.2.86 and 12.8.93).
BUILT_LIBRARIES = frozenset({row["nvrtc_library_sha256"] for row in STANDARD_BUILDS.values()} | {
    "3d646504d4595919a17884c4beaa9949a8ff12085387d8b4de2baa504d7fc023",
    "43731e24cd89e3749826304f304e8aa11fbecf1188715271b1f5018d6212b5e6"})


def serving(identity):
    """The compiler whose packs serve an install with compiler ``identity``: its own where packs were built with it,
    else the :data:`STANDARD_BUILDS` one of its CUDA major (of the newest major for a newer one), with
    ``served_install`` naming what the install has.

    An image is finished machine code, so the NVRTC an install holds does not decide whether it runs; the card's
    architecture, the kernel's text and options, CuPy's switches and CuPy's own headers do, and each is still matched.
    THE BREAKAGE (3.0.19): ``pip install recast-woof "cupy-cuda13x[ctk]"`` took NVRTC 13.5.79 (PyPI, 7 Dec 2026), no pack is
    built for it, and every kernel compiled at first use.  A CuPy wheel of the other CUDA major keeps its own identity:
    that pair is a broken install, and woof.kernel_aot.pack_status names the repair."""
    if not isinstance(identity, dict) or not identity.get("nvrtc_library_sha256"):
        return identity
    if binding(identity)["nvrtc_library_sha256"] in BUILT_LIBRARIES:
        return identity
    version = identity.get("nvrtc")
    major = int(version[0]) if isinstance(version, (list, tuple)) and version else 0
    wheel = str(identity.get("cupy_wheel") or identity.get("cupy_package") or "").partition("==")[0]
    standard = STANDARD_BUILDS.get(min(major, max(STANDARD_BUILDS)))
    if standard is None or wheel not in ("cupy", f"cupy-cuda{major}x"):
        return identity
    served = {key: value for key, value in identity.items() if key not in ("cupy_package", "cupy", "cache_key")}
    return {**served, **standard, "served_install": {key: identity.get(key) for key in (
        "cupy_package", "nvrtc_package", "nvrtc", "nvrtc_library_sha256")}}


def holds_image(row) -> bool:
    """Whether ``row`` carries its image's bytes (else it names them by digest, :data:`SHARED_IMAGE`)."""
    return any(field in row for field in _IMAGE_FIELDS)


#: Each .xz pack's decoded JSON, kept once per pack file under CuPy's kernel cache, so every engine process that
#: reads the pack (the kernel pre-warm, the preparation, the forecast runner) reads plain JSON instead of
#: decompressing it again. THE BREAKAGE (an ArWen 3 km 2 h Morrison run on an RTX 4090, 9 Dec 2026): gpuwm 3.0.13
#: decompressed its four packs, 150 MB of xz, in each of those processes: 4.2 s of the 5.7 s kernel_aot.Pack() took
#: on one core, three times a run, before the forecast's first step. A copy is named by the pack's path, size, mtime
#: and inode, written whole under a temporary name and renamed, and read() still checks every entry's recorded
#: digest; a copy that does not read as its pack is dropped and the pack decoded again.
DECODED_SUBDIR = "gpuwm-kernel-packs-decoded"


def _decoded_directory() -> Path:
    override = os.environ.get("CUPY_CACHE_DIR", "").strip()
    return (Path(override) if override else Path.home() / ".cupy" / "kernel_cache") / DECODED_SUBDIR


def _decoded_path(path: Path, st) -> Path:
    name = hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:16]
    stamp = hashlib.sha256(f"{st.st_size}:{st.st_mtime_ns}:{st.st_ino}".encode("utf-8")).hexdigest()[:16]
    return _decoded_directory() / f"{name}-{stamp}.json"


def _decoded_write(path: Path, st, data: bytes) -> None:
    """Keep `data`, the pack's decoded bytes, when the pack is still the file `st` describes. Never raises."""
    try:
        now = Path(path).stat()
        if (now.st_size, now.st_mtime_ns, now.st_ino) != (st.st_size, st.st_mtime_ns, st.st_ino):
            return
        target = _decoded_path(path, st)
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".decoded.", dir=target.parent)
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(data)
            os.chmod(temporary, 0o644)
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        for older in target.parent.glob(target.name.split("-")[0] + "-*.json"):
            if older != target:
                older.unlink(missing_ok=True)
    except OSError:
        pass


def _drop_decoded(path: Path) -> bool:
    """Remove the decoded copy of the pack at `path`; True when there was one."""
    try:
        _decoded_path(path, Path(path).stat()).unlink()
        return True
    except OSError:
        return False


def _journal(path: Path):
    """A recorder's journal (``<catalog>.jsonl``: the compiler, then one request a line) as a catalog document."""
    lines = path.read_text(encoding="utf-8").split("\n")
    rows = [json.loads(line) for line in lines[:-1]]  # the text after the last newline is a line cut off by a stop
    return {"schema": SCHEMA, "compiler": rows[0]["compiler"],
            "entries": [{"arguments": row, "sha256": digest(row)} for row in rows[1:]]}


def _load(path: Path):
    path = Path(path)
    if path.suffix == ".jsonl":
        return _journal(path)
    if not str(path).endswith(".xz"):
        return json.loads(path.read_bytes().decode("utf-8"))
    st = path.stat()
    try:
        return json.loads(_decoded_path(path, st).read_bytes().decode("utf-8"))
    except (OSError, ValueError):
        pass  # no decoded copy yet, or one that does not read: decode the pack
    data = lzma.decompress(path.read_bytes())
    _decoded_write(path, st, data)
    return json.loads(data.decode("utf-8"))


def compiler_of(path) -> dict | None:
    """The identity a pack was built under, or None when the file is unreadable."""
    try:
        document = _load(Path(path))
    except (OSError, ValueError, lzma.LZMAError):
        return None
    compiler = document.get("compiler") if isinstance(document, dict) else None
    return compiler if isinstance(compiler, dict) else None


def read(path, compiler) -> list[dict]:
    try:
        return _read(path, _load(Path(path)), compiler)
    except ValueError:
        # A decoded copy that does not hold its pack's entries: drop it and read the pack itself.
        if not _drop_decoded(Path(path)):
            raise
        return _read(path, _load(Path(path)), compiler)


def _read(path, document, compiler) -> list[dict]:
    if not isinstance(document, dict) or document.get("schema") not in (SCHEMA, GROUPED_SCHEMA):
        raise ValueError(f"{path}: not a {SCHEMA} or {GROUPED_SCHEMA} document")
    if binding(document.get("compiler")) != binding(compiler):
        raise ValueError(f"{path}: built for compiler {document.get('compiler')!r}, "
                         f"this process has {compiler!r}")
    records = document.get("entries")
    if not isinstance(records, list) or len(records) > MAX_ENTRIES:
        raise ValueError(f"{path}: entries missing or over {MAX_ENTRIES}")
    rows = []
    for record in records:
        arguments = record.get("arguments") if isinstance(record, dict) else None
        if not isinstance(arguments, dict) or record.get("sha256") != digest(arguments):
            raise ValueError(f"{path}: an entry does not match its recorded digest")
        rows.append(arguments)
    if document["schema"] == GROUPED_SCHEMA:
        groups = document.get("groups")
        if not isinstance(groups, dict) or not all(isinstance(text, str) for text in groups.values()):
            raise ValueError(f"{path}: its image groups are missing")
        with _GROUP_LOCK:
            _GROUPS.update(groups)
    return rows


def _unpacked(name) -> bytes:
    """Group ``name``'s images, unpacked once while they are kept.  ValueError when it is missing or damaged."""
    with _GROUP_LOCK:
        held = _UNPACKED.get(name)
        if held is not None:
            _UNPACKED.move_to_end(name)
            return held
        text, lock = _GROUPS.get(name), _GROUP_LOCKS.setdefault(name, threading.Lock())
    if text is None:
        raise ValueError(f"kernel image group {str(name)[:16]} is not in its pack")
    with lock:                          # two threads never unpack one group twice; other groups unpack beside it
        with _GROUP_LOCK:
            held = _UNPACKED.get(name)
        if held is not None:
            return held
        try:
            packed = base64.b64decode(text, validate=True)
        except ValueError as error:
            raise ValueError(f"kernel image group {name[:16]} is damaged: {error}") from None
        if hashlib.sha256(packed).hexdigest() != name:
            raise ValueError(f"kernel image group {name[:16]} is damaged: its bytes do not match its SHA-256")
        try:
            held = lzma.decompress(packed)
        except lzma.LZMAError as error:
            raise ValueError(f"kernel image group {name[:16]} is damaged: {error}") from None
        with _GROUP_LOCK:
            _UNPACKED[name] = held
            while len(_UNPACKED) > 1 and sum(map(len, _UNPACKED.values())) > GROUP_CACHE_BYTES:
                _UNPACKED.popitem(last=False)
        return held


def image(row) -> bytes:
    """One row's image, unpacked, in whichever form its pack holds it.  ValueError names what is wrong with it; the
    caller still checks the bytes against the row's ``cubin_sha256``."""
    where = row.get("cubin_group")
    if where is not None:
        try:
            name, offset, length = where["sha256"], int(where["offset"]), int(where["bytes"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("a kernel image's place in its group is unreadable") from None
        group = _unpacked(name)
        if offset < 0 or length <= 0 or offset + length > len(group):
            raise ValueError(f"kernel image group {name[:16]} is short: it ends before an image its pack lists")
        return group[offset:offset + length]
    if not holds_image(row):
        raise ValueError("the row names its image by digest only; another pack loaded beside it holds the bytes"
                         if row.get(SHARED_IMAGE) else "the row holds no kernel image")
    try:
        if "cubin_xz_base64" in row:
            return lzma.decompress(base64.b64decode(row["cubin_xz_base64"], validate=True))
        return base64.b64decode(row["cubin_base64"], validate=True)
    except KeyError:
        raise ValueError("the row holds no kernel image") from None
    except lzma.LZMAError as error:
        raise ValueError(f"a kernel image does not unpack: {error}") from None


def alone(row) -> dict:
    """``row`` with its image compressed alone (v1), whatever pack it came from: what the build tools work on."""
    if "cubin_group" not in row:
        return row
    blob = image(row)
    if hashlib.sha256(blob).hexdigest() != row.get("cubin_sha256"):
        raise ValueError(f"{row.get('module_key')}: its image failed its digest")
    return {**{key: value for key, value in row.items() if key != "cubin_group"},
            "cubin_xz_base64": base64.b64encode(lzma.compress(blob)).decode("ascii")}


def _grouped(rows, first):
    """``rows`` naming their images' places, and the groups: one architecture a group, the rows of ``first`` before
    the others, then by kernel name, so a run unpacks its own card's images and few others."""
    images, order = {}, {}
    for row in rows:
        name = row["cubin_sha256"]
        if not holds_image(row):
            continue                    # a shared image (SHARED_IMAGE): its bytes are in another pack
        if name not in images:
            images[name] = image(row)
            if hashlib.sha256(images[name]).hexdigest() != name:
                raise ValueError(f"{row.get('module_key')}: its image failed its digest")
            kernels = re.findall(rb"\.text\.(\w+)", images[name])
            order[name] = [str(row.get("arch")), True, min(kernels, default=b""), len(images[name]), name]
        if first is not None and first(row):
            order[name][1] = False
    groups, places, members, size = {}, {}, [], 0

    def close():
        nonlocal members, size
        if members:
            packed = lzma.compress(b"".join(images[name] for name in members), format=lzma.FORMAT_XZ, filters=[
                {"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "dict_size": 64 << 20}])
            key, offset = hashlib.sha256(packed).hexdigest(), 0
            groups[key] = base64.b64encode(packed).decode("ascii")
            for name in members:
                places[name] = {"sha256": key, "offset": offset, "bytes": len(images[name])}
                offset += len(images[name])
        members, size = [], 0

    last = None
    for name in sorted(images, key=order.get):
        part = order[name][:2]
        if members and (part != last or size + len(images[name]) > GROUP_RAW_BYTES):
            close()
        members.append(name)
        size += len(images[name])
        last = part
    close()
    return [{**{key: value for key, value in row.items() if key not in _IMAGE_FIELDS},
             "cubin_group": places[row["cubin_sha256"]]} if holds_image(row) else row for row in rows], groups


def write(path, compiler, entries, *, grouped=False, first=None) -> None:
    """Write a pack: v1, every image alone, or with ``grouped`` v2 (``first``: which rows' groups come first)."""
    path = Path(path)
    entries = list(entries)
    if len(entries) > MAX_ENTRIES:
        raise ValueError(f"{len(entries)} entries exceed the {MAX_ENTRIES} cap")
    if grouped:
        entries, groups = _grouped(entries, first)
        document = {"schema": GROUPED_SCHEMA, "compiler": compiler, "groups": groups}
    else:
        entries = [alone(row) for row in entries]       # catalogs of requests hold no image and pass as they are
        document = {"schema": SCHEMA, "compiler": compiler}
    document["entries"] = [{"sha256": digest(row), "arguments": row} for row in entries]
    data = (json.dumps(document, sort_keys=True) + "\n").encode("utf-8")
    if str(path).endswith(".xz"):
        data = lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".kernel-pack.", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        # mkstemp creates 0600; a pack is package data every user must read.
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

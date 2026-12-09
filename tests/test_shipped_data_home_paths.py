"""No data file a wheel carries names a home directory.

THE BREAKAGE THIS PREVENTS.  The 3.0.8 candidate wheel shipped four data
files whose provenance fields pointed into a person's home directory
(``woof/data/udm/identity.json``, ``woof/data/fog_kfeta/verification.json``,
``woof/data/mynn471/qualification.json`` and its README), and the generated
physics registry carried three more through ``docs/public/receipts/
misc-wrf471.json``.  The snapshot builder's machine-path scan reads absolute
per-user paths (``/home/<user>``, ``C:\\Users\\<user>`` and the like) but not
the ``~/`` spelling, which is what these used; the seal scan of the round-3
wheel found them.  A kept evidence tree is named by its dataset id
(``datasets/paper/...``), which names no machine and no person.

The 3.0.12 candidate (6 Dec 2026): the gate's seal scan found the integration
build venv's absolute path, under a home directory, in 80 nvcc include options of
the startup companion's compiler kernel pack (``effective_compile``, the
diagnostic copy of each image's final options, written raw by
``woof.kernel_aot_build.compile_entry``).  This test skipped the pack: it is
xz-compressed, so its first bytes hold a NUL.  A compressed data file is now
read through its compression.

Every non-code file a wheel carries (``tools.release_exclusions.ships_as_wheel_data``),
minus what RELEASE-EXCLUDE.txt keeps out of the public tree, is read as text when
it is text (no NUL byte in its first 8 KiB, after .xz or .gz decompression) and
refused if it holds a home path.
"""
from __future__ import annotations

import gzip
import json
import lzma
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

HOME_PATH = re.compile(
    r"(?<![A-Za-z0-9_$])~/[A-Za-z_]"            # ~/somewhere
    r"|/home/[a-z_][a-z0-9_.-]*/"                # /home/<user>/
    r"|/Users/[A-Za-z][A-Za-z0-9_.-]*/"          # /Users/<user>/
    r"|[A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/)")  # a Windows profile, JSON-escaped or with slashes

#: The exact texts that look like a home path and name nobody, by file.
#: WRF's own Registry default for the CAM-chem output folder, carried verbatim
#: in the namelist registry tables; the installer screen's example folder and the
#: machines form's placeholder, which name nobody.
ALLOWED = {
    "woof/data/wrf_namelist/registry_v4.7.1.json": {'"\\"~/WRFV3/\\""'},
    "woof/data/wrf_namelist/registry_v4.8.0.json": {'"\\"~/WRFV3/\\""'},
    "woof/gui/copy/screens.json": {'"~/wheels"'},
    "woof/gui/static/js/machines.js": {'"~/gpuwm-machine"'},
}


def _tracked() -> list[str]:
    if not (REPO / ".git").exists():
        pytest.skip("reads the tracked file set of a checkout")
    return subprocess.run(["git", "-C", str(REPO), "ls-files"], check=True,
                          capture_output=True, text=True).stdout.splitlines()


def _shipped_data() -> list[str]:
    import sys
    sys.path.insert(0, str(REPO))
    try:
        from tools import release_exclusions as rx
    finally:
        sys.path.pop(0)
    # A public snapshot has no RELEASE-EXCLUDE.txt: the export already left out
    # what it names, so everything tracked there ships and nothing is excluded.
    rules = rx.read_exclusions(REPO) if (REPO / "RELEASE-EXCLUDE.txt").is_file() else []
    out = []
    for rel in _tracked():
        if not rx.ships_as_wheel_data(rel):
            continue
        parts = rel.split("/")
        if any(rx.matches("/".join(parts[:i]), rules) for i in range(1, len(parts) + 1)):
            continue
        out.append(rel)
    return out


def _uncompressed(rel: str) -> bytes:
    """The file's bytes, through its .xz or .gz compression when it has one."""
    raw = (REPO / rel).read_bytes()
    try:
        if rel.endswith(".xz"):
            return lzma.decompress(raw)
        if rel.endswith(".gz"):
            return gzip.decompress(raw)
    except (lzma.LZMAError, OSError, EOFError):
        return raw
    return raw


def _hits(rel: str, text: str) -> list[str]:
    found = []
    allowed = ALLOWED.get(rel, set())
    for number, line in enumerate(text.splitlines(), 1):
        for match in HOME_PATH.finditer(line):
            if any(a in line and line.find(a) <= match.start() < line.find(a) + len(a) for a in allowed):
                continue
            found.append(f"{rel}:{number}: ...{line[max(0, match.start() - 30):match.end() + 40]}...")
    return found


def test_the_pattern_sees_every_home_spelling_and_no_ordinary_path():
    # Built at run time, so this file carries none of the shapes it refuses.
    bs, user = chr(92), "some" + "one"
    for text in ("x: ~" + "/weather/data", "/ho" + "me/" + user + "/a", "/Us" + "ers/" + user + "/b",
                 "C:" + bs + "Users" + bs + user, '"C:' + bs * 2 + "Users" + bs * 2 + user + '"',
                 "C:/" + "Users/" + user):
        assert HOME_PATH.search(text), text
    for text in ("/usr/local/share/x", "$HOME/WRF", "datasets/paper/wrf-ports/x",
                 "a~/b", "/var/cache/arwen", "/tmp/oracle"):
        assert not HOME_PATH.search(text), text


def test_no_shipped_data_file_names_a_home_directory():
    files = _shipped_data()
    assert len(files) > 1000, len(files)  # the scan reaches the data, not an empty set
    hits = []
    for rel in files:
        raw = _uncompressed(rel)
        if b"\0" in raw[:8192]:
            continue
        hits += _hits(rel, raw.decode("utf-8", errors="replace"))
    assert not hits, "shipped data names a home directory (name a kept tree by its dataset id):\n" + "\n".join(hits[:40])


def test_every_allowance_still_matches_its_file():
    for rel, texts in ALLOWED.items():
        body = (REPO / rel).read_text(encoding="utf-8")
        for text in texts:
            assert text in body, (rel, text)


def test_a_compressed_data_file_is_read_through_its_compression(tmp_path, monkeypatch):
    # The shape the 3.0.12 candidate shipped: a home path inside an xz-compressed JSON pack.
    user = "some" + "one"
    text = json.dumps({"options": ["-I/ho" + "me/" + user + "/venv/lib/python3.12/site-packages/cupy"]})
    (tmp_path / "pack.json.xz").write_bytes(lzma.compress(text.encode()))
    (tmp_path / "pack.json.gz").write_bytes(gzip.compress(text.encode()))
    monkeypatch.setitem(globals(), "REPO", tmp_path)
    for rel in ("pack.json.xz", "pack.json.gz"):
        raw = _uncompressed(rel)
        assert b"\0" not in raw[:8192]
        assert _hits(rel, raw.decode()), rel


def _shipped_kernel_packs() -> list[str]:
    return [rel for rel in _shipped_data() if "/kernel-packs/" in rel and rel.endswith(".json.xz")]


def test_no_shipped_kernel_pack_names_an_install_root():
    # Every option a pack ships, the image inputs and their diagnostic copy alike, names the
    # site-packages root by the token (woof.kernel_aot.portable_options), never a build venv's path.
    packs = _shipped_kernel_packs()
    assert len(packs) >= 3, packs
    absolute = re.compile(r"^-I(?!@SITE@)\S*/site-packages/")
    found = []
    for rel in packs:
        document = json.loads(_uncompressed(rel))
        for number, entry in enumerate(document["entries"]):
            arguments = entry["arguments"]
            for field in (arguments.get("options") or [],
                          (arguments.get("effective_compile") or {}).get("options") or []):
                found += [f"{rel} entry {number}: {option[:80]}" for option in field
                          if absolute.match(str(option))]
    assert not found, f"{len(found)} pack options name an install root:\n" + "\n".join(found[:20])


def test_the_pack_builder_records_portable_diagnostic_options(monkeypatch):
    # The cause: compile_entry wrote effective_compile with the build host's local options.
    pytest.importorskip("cupy.cuda.compiler")
    import woof.certify.compile_platform as platform
    import woof.kernel_aot as aot
    import woof.kernel_aot_build as build
    import woof.kernel_compile_worker as worker
    import woof.kernel_dependencies as dependencies

    root = "/ho" + "me/" + "some" + "one" + "/venv/lib/python3.12/site-packages"
    monkeypatch.setattr(aot, "_site_roots", lambda: (root,))
    monkeypatch.setattr(worker, "compile_request",
                        lambda arguments, target, identity: ((b"\x7fELF-stand-in", {}), {"seconds": 0.0}))
    monkeypatch.setattr(platform, "nvrtc_banner", lambda: "stand-in")
    monkeypatch.setattr(build, "compiler_identity", lambda: {"compiler": "stand-in"})
    monkeypatch.setattr(dependencies, "include_roots", lambda options: [])
    row = {"module_key": "k", "source": 'extern "C" __global__ void k() {}',
           "options": ["-I@SITE@/cupy/_core/include", "--std=c++17"], "arch": "sm_120",
           "compiler_route": "direct-nvrtc", "compile_request": {"filename": "k.cu"}}
    entry = build.compile_entry(row, "sm_120")
    options = entry["effective_compile"]["options"]
    assert "-I@SITE@/cupy/_core/include" in options, options
    assert not any(root in str(option) for option in options), options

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

Every non-code file a wheel carries (``tools.release_exclusions.ships_as_wheel_data``),
minus what RELEASE-EXCLUDE.txt keeps out of the public tree, is read as text when
it is text (no NUL byte in its first 8 KiB) and refused if it holds a home path.
"""
from __future__ import annotations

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
    rules = rx.read_exclusions(REPO)
    out = []
    for rel in _tracked():
        if not rx.ships_as_wheel_data(rel):
            continue
        parts = rel.split("/")
        if any(rx.matches("/".join(parts[:i]), rules) for i in range(1, len(parts) + 1)):
            continue
        out.append(rel)
    return out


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
        raw = (REPO / rel).read_bytes()
        if b"\0" in raw[:8192]:
            continue
        hits += _hits(rel, raw.decode("utf-8", errors="replace"))
    assert not hits, "shipped data names a home directory (name a kept tree by its dataset id):\n" + "\n".join(hits[:40])


def test_every_allowance_still_matches_its_file():
    for rel, texts in ALLOWED.items():
        body = (REPO / rel).read_text(encoding="utf-8")
        for text in texts:
            assert text in body, (rel, text)

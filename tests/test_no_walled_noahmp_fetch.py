"""No tool or product file fetches NCAR/noahmp at a commit outside the v4.x line.

THE BREAKAGE THIS PREVENTS
--------------------------
NCAR/noahmp 5da0b241e48e (the gitlink WRF v4.8.0 pins at phys/noahmp) is the
refactored Noah-MP v5 line and carries the UCAR LICENSE.txt; licences.md says
v5 is never read and never shipped.  Up to 3.0.14 three development oracle
tools fetched it anyway:

    tools/urban_wrf480_oracle/build_wrappers.py   urlopen raw.githubusercontent.com/NCAR/noahmp/<v5 pin>,
                                                  then gfortran on three of its files
    tools/urban_wrf480_oracle/build.py            fetch() shallow-fetched the v4.8.0 gitlink and wrote
                                                  NoahmpUrbanDriverMainMod.F90; SUBMODULES pinned v5
    tools/urban_water_balance_oracle/fetch.py     pinned v5 and wrote its urban driver as
                                                  noahmp-urban-wrapper.F90

Each was red here before the 3.0.15 fix.

WHAT IS ALLOWED
---------------
The v4.x commits WRF v4.6.1 and v4.7.x pin, which carry no licence file:
848f54ad3d28 (the parameter tables in woof/data/noahmp) and e5c085987440
(the snow-age oracle's v4.7 pin).  Any other NCAR/noahmp commit is refused:
named in a tool only beside its refusal (a line saying "UCAR" or "walled").
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import runpy
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
SCOPES = ("tools", "woof", "tests")

# NCAR/noahmp commits a tool may fetch (v4.x, no licence file).
ALLOWED = ("848f54ad3d28c4303151fe5ad83724e232694422",
           "e5c0859874407859936739e8be8741f9aed369ee")
# Walled: WRF v4.8.0's phys/noahmp gitlink, Noah-MP v5 under the UCAR licence.
WALLED = ("5da0b241e48ecfd9a2a1bd667ed554765856d589",)

HEX = re.compile(r"\b[0-9a-f]{7,40}\b")
URL = re.compile(r"(?:raw\.githubusercontent\.com/NCAR/noahmp"
                 r"|codeload\.github\.com/NCAR/noahmp/(?:zip|tar\.gz|legacy\.zip|legacy\.tar\.gz)"
                 r"|github\.com/NCAR/noahmp/(?:blob|tree|raw|archive|commit))/([^/\s'\"`)]+)", re.I)
PINNED = re.compile(r"NCAR/noahmp\b.{0,24}?\b([0-9a-f]{7,40})\b")
REFUSAL = re.compile(r"UCAR|walled", re.I)


def _allowed(token: str) -> bool:
    token = re.sub(r"\.(zip|tar\.gz)$", "", token.lower())
    return len(token) >= 7 and any(pin.startswith(token) for pin in ALLOWED)


def _walled(token: str) -> bool:
    return any(pin.startswith(token.lower()) for pin in WALLED)


def _files():
    try:
        listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--", *SCOPES],
                                capture_output=True, check=True).stdout.split(b"\0")
        paths = [ROOT / p.decode() for p in listed if p]
    except (OSError, subprocess.CalledProcessError):
        paths = [p for s in SCOPES for p in (ROOT / s).rglob("*") if p.is_file()]
    for path in paths:
        if path.resolve() == SELF or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        if b"noahmp" in data.lower() or any(p[:7].encode() in data for p in WALLED):
            yield path, data.decode("utf-8", "replace")


def violations(files=None):
    """Return (path, line number, reason, line) for every walled fetch or pin."""
    found = []
    for path, text in (files if files is not None else _files()):
        rel = path.relative_to(ROOT).as_posix() if path.is_absolute() else str(path)
        for n, line in enumerate(text.splitlines(), 1):
            refused = bool(REFUSAL.search(line))
            for seg in URL.findall(line):
                if not _allowed(seg):
                    found.append((rel, n, f"NCAR/noahmp URL at {seg!r}, not a v4.x pin", line.strip()))
            for tok in HEX.findall(line):
                if _walled(tok) and not refused:
                    found.append((rel, n, f"walled NCAR/noahmp commit {tok} named outside a refusal",
                                  line.strip()))
            # A commit written right after the repository name ("NCAR/noahmp commit X",
            # ("https://github.com/NCAR/noahmp", "X")) is the commit a tool takes from it.
            for tok in PINNED.findall(line):
                if re.search(r"[0-9]", tok) and not _allowed(tok) and not _walled(tok) and not refused:
                    found.append((rel, n, f"NCAR/noahmp named at {tok}, not a v4.x pin", line.strip()))
        if ("phys/noahmp" in text and "ls-tree" in text and re.search(r"\bfetch\b", text)
                and not all(pin in text for pin in ALLOWED)):
            found.append((rel, 0, "resolves and fetches WRF's phys/noahmp gitlink without the v4.x allowlist",
                          ""))
    return found


def test_no_tool_or_product_file_fetches_walled_noahmp():
    bad = violations()
    assert not bad, "\n".join(f"{p}:{n}: {why}: {line[:160]}" for p, n, why, line in bad)


def test_scanner_names_each_shape_the_three_tools_had():
    """The scanner itself: each pre-fix shape is caught; the allowed shapes are not."""
    walled = WALLED[0]
    shapes = {
        "url": f"raw=urlopen(f'https://raw.githubusercontent.com/NCAR/noahmp/{{NOAHMP_PIN}}/{{rel}}')",
        "pin": f"NOAHMP_PIN='{walled}'",
        "table": f'    "noahmp": ("https://github.com/NCAR/noahmp", "{walled}"),',
        "dict": f'"fire_behavior":"eb7758055a5d436f022a634cae780f5512c42bb5", "noahmp":"{walled}",',
        "gitlink": 'link = git(repo, "ls-tree", tag, "phys/noahmp")\ngit(noahmp, "fetch", "origin", link)',
        "unvetted": 'PIN = ("https://github.com/NCAR/noahmp", "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c")',
    }
    for name, text in shapes.items():
        assert violations([(Path(f"tools/{name}.py"), text)]), name
    clean = [
        f'REFUSAL = "phys/noahmp (NCAR/noahmp {walled[:8]}) is UCAR-licensed Noah-MP v5; not fetched"',
        f"Noah-MP (NCAR/noahmp commit {ALLOWED[0]}, the",
        f"https://raw.githubusercontent.com/NCAR/noahmp/{ALLOWED[1]}/parameters/MPTABLE.TBL",
        f'ls-tree phys/noahmp; fetch only {ALLOWED[0]} {ALLOWED[1]}',
        "`f52c197ed39d12e087d02c50f412d90d418f6186`) with `phys/noahmp` at NCAR/noahmp",
    ]
    for text in clean:
        assert not violations([(Path("tools/clean.py"), text)]), text


class _FakeGit:
    """Answers the git calls the urban water-balance fetch makes, without a network."""

    GITLINKS = {"v4.6.1": ALLOWED[0], "v4.7.0": ALLOWED[1], "v4.7.1": ALLOWED[1], "v4.8.0": WALLED[0]}
    GITMODULES = (b'[submodule "phys/noahmp"]\n\tpath = phys/noahmp\n\turl = https://github.com/NCAR/noahmp\n'
                  b'[submodule "phys/physics_mmm"]\n\tpath = phys/physics_mmm\n'
                  b'\turl = https://github.com/NCAR/MMM-physics\n')

    def __init__(self):
        self.calls, self.last = [], ""

    def __call__(self, cmd, *args, **kwargs):
        cmd = [str(c) for c in cmd]
        self.calls.append(cmd)
        sub = cmd[3:] if cmd[1] == "-C" else cmd[1:]
        op = sub[0]
        if op in ("init", "remote"):
            return b""
        if op == "fetch":
            self.last = sub[-1]
            return b""
        if op == "rev-parse":
            ref = sub[1]
            if ref.endswith("^{commit}") and ref.startswith("v4"):
                return b"0" * 40 + b"\n"
            return self.last.encode() + b"\n"
        if op == "show":
            return self.GITMODULES if sub[1].endswith(":.gitmodules") else b"! stub\n"
        if op == "ls-tree" and sub[1] == "-r":
            ref = sub[-1]
            if ref in self.GITLINKS.values():
                return (b"drivers/wrf/NoahmpUrbanDriverMainMod.F90\n" if ref in WALLED
                        else b"drivers/wrf/module_sf_noahmpdrv.F\n")
            return b""
        if op == "ls-tree" and sub[2] == "phys/noahmp":
            return f"160000 commit {self.GITLINKS[sub[1]]}\tphys/noahmp\n".encode()
        raise AssertionError(f"unexpected git call {cmd}")


def test_urban_water_balance_fetch_never_asks_for_the_walled_commit(tmp_path, monkeypatch):
    fake = _FakeGit()
    monkeypatch.setattr(subprocess, "check_output", fake)
    monkeypatch.setattr("sys.argv", ["fetch.py", str(tmp_path)])
    runpy.run_path(str(ROOT / "tools/urban_water_balance_oracle/fetch.py"), run_name="__main__")
    asked = [c for c in fake.calls if any(_walled(a) for a in c if HEX.fullmatch(a))]
    assert not asked, asked
    receipt = json.loads((tmp_path / "source-pins.json").read_text())
    refused = receipt["v4.8.0"]["effective_noahmp_wrapper"]
    assert refused["gitlink"] == WALLED[0]
    assert "UCAR-licensed Noah-MP v5 and is not fetched" in refused["refused"]
    assert not (tmp_path / "v4.8.0" / "noahmp-urban-wrapper.F90").exists()
    assert "noahmp" not in receipt["submodules"]
    for tag in ("v4.6.1", "v4.7.0", "v4.7.1"):
        assert (tmp_path / tag / "noahmp-urban-wrapper.F90").exists()
        assert receipt[tag]["effective_noahmp_wrapper"]["gitlink"] in ALLOWED


def test_urban_wrapper_compile_refuses_noahmp_by_name(tmp_path, monkeypatch, capsys):
    import importlib.util
    import urllib.request

    def no_network(*a, **k):
        raise AssertionError("build_wrappers fetched before refusing")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    spec = importlib.util.spec_from_file_location("urban480_wrappers",
                                                  ROOT / "tools/urban_wrf480_oracle/build_wrappers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr("sys.argv", ["build_wrappers.py", str(tmp_path / "out"), "--noahmp-wrapper"])
    try:
        module.main()
    except SystemExit as stop:
        message = str(stop.code) + capsys.readouterr().err
    else:
        raise AssertionError("the Noah-MP wrapper compile was not refused")
    assert ("the WRF v4.8.0 phys/noahmp gitlink (NCAR/noahmp 5da0b241) is UCAR-licensed Noah-MP v5 "
            "and is not fetched; see licences.md") in message
    assert not hasattr(module, "NOAHMP_FILES")

"""Intermediate file names on Windows carry no ':' (woof.hex.met_names).

THE BREAKAGE THIS PREVENTS: Windows reads 'MET:2024-05-21_12' as the file 'MET' with an alternate data stream; the
HRRR intermediate stage wrote an empty 'MET' and the native writer's rename into the stream failed ("The parameter is
incorrect", os error 87), so `woof hex regional` stopped before its init on every Windows install.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

import woof.hex.met_names as met_names

ROOT = Path(__file__).resolve().parents[1] / ".." / ".." / "woof" / "hex"


def test_linux_names_are_unchanged():
    if os.name != "nt":
        assert met_names.met_name("MET", "2024-05-21_12") == "MET:2024-05-21_12"
        assert met_names.met_glob("MET") == "MET:*"


def test_windows_names_carry_no_colon_and_the_start_is_found(tmp_path, monkeypatch):
    from woof.hex import regional_door
    monkeypatch.setattr(met_names, "COLON", "\uf03a")
    name = met_names.met_name("MET", "2024-05-21_12:00:00")
    assert ":" not in name and name.startswith("MET\uf03a2024-05-21_12")
    met = tmp_path / "met"
    met.mkdir()
    files = [met / met_names.met_name("MET", stamp) for stamp in ("2024-05-21_12", "2024-05-21_13")]
    for path in files:
        path.write_bytes(b"x")
    assert sorted(met.glob(met_names.met_glob("MET"))) == files
    (met / "intermediate-receipt.json").write_text(json.dumps({"files": [{"path": str(p)} for p in files]}))
    found = regional_door._met_file({"paths": {"met": str(met)}, "start_time": "2024-05-21_12:00:00"})
    assert found == files[0]


def test_no_module_names_an_intermediate_with_a_literal_colon():
    pattern = re.compile(r"""(?:["']MET:|f["'](?:MET|EXTRA|O3CLIM|O3ERA5|GEFSRAW|O3MR-GEFS):\{|"""
                         r"""(?:/\s*|glob\()f["']\{(?:request\.|args\.)?prefix\}:)""")
    offenders = []
    for path in ROOT.rglob("*.py"):
        if path.name == "met_names.py" or "ad" in path.relative_to(ROOT).parts[:1]:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if pattern.search(code) and '"""' not in code and "``" not in code:
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)

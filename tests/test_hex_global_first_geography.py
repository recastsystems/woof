"""The first ``woof hex global`` on a computer without the land data fetches it and then builds the static from it.

THE BREAKAGE THIS PREVENTS (1.2.11): the static's command was put together before the fetch, so it named no folder, and the
run stopped on "no geography root" with the 2 GB it had just downloaded beside it. The second try worked."""
import json
import sys
from types import SimpleNamespace

import pytest

from woof.hex import engines, global_door


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in builder is a shell script")
@pytest.mark.parametrize("named", (False, True))
def test_the_builder_is_told_the_folder_fetched_after_the_plan(tmp_path, monkeypatch, named):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("GPUWM_WPS_GEOG", "GPUWM_CASE_DATA_ROOT"):
        monkeypatch.delenv(name, raising=False)
    static, receipt = tmp_path / "mesh.static.nc", tmp_path / "static-receipt.json"
    own = tmp_path / "own"
    own.mkdir()
    argv = ["--out", str(static), *engines.static_geog_argv(own if named else None)]     # the plan, before the fetch
    from woof.geog_assets import default_geog_root
    fetched = default_geog_root()
    fetched.mkdir(parents=True)
    builder = tmp_path / "rw_mpas_static"
    builder.write_text('#!/bin/sh\n[ "$1" = --help ] && exit 0\n'
                       f'for a in "$@"; do echo "$a"; done > "{tmp_path}/asked"\necho made > "{static}"\n')
    builder.chmod(0o755)
    monkeypatch.setattr(engines, "resolve", lambda *a, **k: builder)
    global_door._build_static(argv, static, receipt, "0" * 64, SimpleNamespace(note=lambda line: None))
    asked = (tmp_path / "asked").read_text().split("\n")
    assert asked.count("--geog") == 1
    assert asked[asked.index("--geog") + 1] == str((own if named else fetched).absolute())
    assert json.loads((tmp_path / "global-static.json").read_text())["argv"] == asked[:-1]

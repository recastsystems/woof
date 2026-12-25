"""Item 106: the observation scorers and the flood products have a command.

The ice, sea-surface, sea-ice and haze scorers and the NextGen flood
products shipped as ``python -m`` module calls only: `woof verify` knew
benchmark cases alone and `woof hydro` did not exist.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from woof import cli


@pytest.mark.parametrize("kind, module, lead", [
    ("ice", "woof.ensemble.ice_accretion", ["verify"]),
    ("sst", "woof.ocean.mixed_layer.verify", []),
    ("sea-ice", "woof.ocean.seaice.verify", []),
    ("haze", "woof.aeronet_verify", []),
])
def test_gpuwm_verify_kind_reaches_its_scorer(monkeypatch, kind, module, lead):
    seen = []
    monkeypatch.setattr(importlib.import_module(module), "main",
                        lambda argv=None: seen.append(argv) or 0)
    assert cli.main(["verify", kind, "a", "--b", "c"]) == 0
    assert seen == [[*lead, "a", "--b", "c"]]


@pytest.mark.parametrize("kind", ["ice", "sst", "sea-ice", "haze"])
def test_each_scorer_answers_help_under_its_command_name(capsys, kind):
    with pytest.raises(SystemExit) as stop:
        cli.main(["verify", kind, "--help"])
    assert stop.value.code == 0
    assert f"woof verify {kind}" in capsys.readouterr().out


def test_verify_help_lists_the_scorers():
    parser = cli.build_parser()
    text = parser._subparsers._group_actions[0].choices["verify"].format_help()
    for kind in ("ice", "sst", "sea-ice", "haze"):
        assert kind in text


def test_gpuwm_hydro_products_takes_a_request(monkeypatch, tmp_path):
    from woof import nextgen_products, provenance_gate
    # The door, not the install: a source tree beside another install's
    # metadata is refused by the version gate before any command runs.
    monkeypatch.setattr(provenance_gate, "require_consistent_version", lambda *a, **k: None)
    request = tmp_path / "PRODUCTS.json"
    seen = []
    monkeypatch.setattr(nextgen_products, "run_nextgen_products",
                        lambda path, **_: seen.append(path) or tmp_path / "receipt.json")
    assert cli.main(["hydro", "products", "--request", str(request)]) == 0
    assert seen == [request]


def test_a_run_folder_stands_for_its_histories(tmp_path):
    from woof.aeronet_verify import frames
    from woof.ocean.seaice.verify import _history
    run = tmp_path / "run"
    (run / "wrfout").mkdir(parents=True)
    (run / "ready").mkdir()
    for stamp in ("2026-12-01_00_00_00", "2026-12-01_06_00_00"):
        (run / "wrfout" / f"wrfout_d01_{stamp}").write_bytes(b"")
        (run / "ready" / f"wrfout_d01_{stamp}.json").write_text("{}")
    (run / "wrfout" / "wrfout_d02_2026-12-01_00:00:00").write_bytes(b"")
    loose = tmp_path / "one.nc"
    assert [p.name for p in frames([run, loose])] == [
        "wrfout_d01_2026-12-01_00_00_00", "wrfout_d01_2026-12-01_06_00_00", "one.nc"]
    assert _history(run, None).name == "wrfout_d01_2026-12-01_06_00_00"
    assert _history(run, "2026-12-01T00:00:00").name == "wrfout_d01_2026-12-01_00_00_00"
    assert _history(loose, None) == loose


def test_the_verification_page_names_every_scorer():
    page = (Path(__file__).resolve().parents[1] / "docs/public/VERIFICATION.md").read_text(encoding="utf-8")
    for kind in cli.OBSERVATION_VERIFIERS:
        assert f"`woof verify {kind}" in page, kind


def test_verify_sst_builds_its_request_from_a_run_folder(monkeypatch, tmp_path):
    import json
    from woof.ocean.mixed_layer import verify
    run = tmp_path / "run"
    (run / "wrfout").mkdir(parents=True)
    (run / "wrfout" / "wrfout_d01_2026-12-01_00:00:00").write_bytes(b"")
    (run / "wrfout" / "wrfout_d01_2026-12-01_00:00:00.json").write_text("{}")
    seen = {}

    class Door:
        def require(self):
            return "rw_ocean_verify"

        def probe(self, binary):
            return True, ""

        def run(self, verb, argv, **_):
            seen["request"] = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
            return {"output": "ok"}

    monkeypatch.setattr(verify, "DOOR", Door())
    monkeypatch.setattr(verify, "resolve_netcdf_bin", lambda: "rw_netcdf")
    verify.main([str(run), "--oisst", str(tmp_path / "oisst.nc"),
                 "--buoy", f"42001,25.9,-89.7,{tmp_path / '42001.txt'}"])
    request = seen["request"]
    assert [Path(p).name for p in request["forecast"]] == ["wrfout_d01_2026-12-01_00:00:00"]
    assert request["buoys"] == [{"id": "42001", "latitude": 25.9, "longitude": -89.7,
                                 "path": str((tmp_path / "42001.txt").resolve())}]
    assert request["output"] == str((run / "ocean-verification.json").resolve())

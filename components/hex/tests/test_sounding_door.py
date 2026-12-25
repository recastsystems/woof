"""``woof hex sounding RUN --point LAT,LON`` (woof.hex.sounding_door).

THE GAP THIS FILLS (0.7.13): every run stored the columns for a sounding anywhere, and no command read them.
"""
import json
from pathlib import Path

import pytest

from woof.hex.cli import main

soundings = pytest.importorskip("woof.soundings")


def _run(root: Path) -> Path:
    case = root / "fc" / "products" / "case"
    rows = [("north-america", "region:40,-97,7000,4600"), ("global", "global")]
    for name, _ in rows:
        folder = case / name / "columns" / "d01"
        folder.mkdir(parents=True)
        (folder / "20261216T120000Z.wcol").write_bytes(b"x")
    (case / "columns-index.json").write_text(json.dumps({"schema": "gpuwm-hex.columns-index/v1", "views": [
        {"view": name, "window": window, "folder": f"{name}/columns/d01"} for name, window in rows]}))
    return root


@pytest.mark.parametrize("word", ["sounding", "soundings"])
def test_a_sounding_anywhere_from_a_finished_runs_folder(tmp_path, monkeypatch, capsys, word):
    if not hasattr(soundings, "views"):
        pytest.skip("the installed woof reads no run of several grids")
    asked = {}

    def render_run(run, **request):
        asked.update(request, run=run)
        out = Path(request["out"])
        out.mkdir(parents=True)
        (out / "soundings-manifest.json").write_text(json.dumps({
            "pictures": [{"png": "global/soundings/2026-12-16/Sydney.png", "view": "global"}],
            "not_drawn": [{"point": "Home", "reason": "off"}]}))
        return out / "soundings-manifest.json"

    monkeypatch.setattr(soundings, "render_run", render_run)
    run = _run(tmp_path)
    assert main([word, str(run), "--point", "-33.9,151.2", "--point", "Home@40,-97", "--every-hours", "3"]) == 0
    assert asked["points"] == ["-33.9,151.2=-33.9,151.2", "Home=40.0,-97.0"]
    assert asked["interval_minutes"] == 180 and asked["run"] == run and asked["modes"] == ("mean",)
    said = capsys.readouterr().out
    assert str(run / "soundings" / "global") in said and "not drawn: Home: off" in said


def test_a_run_with_no_stored_columns_says_what_to_run(tmp_path, capsys):
    assert main(["sounding", str(tmp_path / "nothing"), "--point", "40,-97"]) == 2
    assert "there is no folder" in capsys.readouterr().err
    if hasattr(soundings, "views"):
        assert main(["sounding", str(tmp_path), "--point", "40,-97"]) == 2
        assert "woof hex products draws both" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["sounding", str(tmp_path), "--point", "91,0"])

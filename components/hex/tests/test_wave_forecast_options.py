"""The two forecast spellings must reach the same wave settings."""

import json

import pytest

from woof.hex import wave_options, wave_prepared
from woof.hex.cli import build_parser


def _forecast(*extra):
    return build_parser().parse_args([
        "forecast", "--mesh", "x1.2562", "--init-source", "reanalysis 2026-01-01 00Z",
        "--hours", "6", "--history-every-minutes", "60", "--out", "out", *extra,
    ])


@pytest.mark.parametrize("flag", ["--wave-options", "--waves-options"])
def test_forecast_wave_options_select_a_pack_and_prepared_input(tmp_path, flag):
    path = tmp_path / "prepared"
    args = _forecast("--waves", "on", flag, '{"source_pack":"janssen"}',
                     "--wave-input", str(path))
    with wave_options.environment(args):
        opts = wave_options.configuration()
    assert opts["enabled"]
    assert opts["source_pack"] == "janssen"
    assert opts.get("prepared") == str(path)
    words = wave_options.argument_values(args)
    assert json.loads(words[-1]) == {"source_pack": "janssen", "prepared": str(path)}
    with pytest.raises(FileNotFoundError) as exc:
        wave_prepared.ensure(mesh=None, grid_path=None, start_time=None, end_time=None,
                             output_root=tmp_path, options=opts)
    assert exc.value.filename == str(path / "manifest.json")


@pytest.mark.parametrize("extra,reason", [
    (["--wave-options", '{"nf":12}', "--waves-options", '{"nf":18}'], "disagree"),
    (["--wave-input", "a", "--waves-options", '{"prepared":"b"}'], "disagree"),
    (["--wave-options", '["not-an-object"]'], "JSON object"),
    (["--wave-options", '{"nd":2}'], "integer"),
])
def test_forecast_refuses_inconsistent_wave_settings(extra, reason):
    args = _forecast(*extra)
    with pytest.raises(ValueError, match=reason):
        with wave_options.environment(args):
            pass


def test_forecast_waves_stay_off_and_preserve_the_original_json():
    for text in ("{}", '{ "source_pack" : "st4" }'):
        args = _forecast("--waves-options", text)
        assert wave_options.argument_values(args) == ["--waves", "off", "--waves-options", text]
    with wave_options.environment(_forecast("--wave-input", "a")):
        assert wave_options.configuration()["enabled"] is False

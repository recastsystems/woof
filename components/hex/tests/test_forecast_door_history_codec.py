"""``--history-codec``: one door flag, one variable, read by the history writers of both hex routes."""
from __future__ import annotations

import argparse
import os

import pytest

from woof.hex import forecast_door as door


def _arguments(*extra, suite=None):
    parser = argparse.ArgumentParser()
    door.add_forecast_arguments(parser)
    argv = ["--mesh", "x1.40962", "--grid", "g.nc", "--static", "s.nc", "--init", "i.nc", "--init-source", "GFS",
            "--hours", "1", "--history-every-minutes", "60", "--out", "out", *extra]
    if suite is not None:
        argv += ["--physics-suite", suite]
    return parser.parse_args(argv)


def test_the_flag_takes_the_named_codecs_and_defaults_to_none():
    assert _arguments().history_codec is None
    assert _arguments("--history-codec", "deflate-fast").history_codec == "deflate-fast"
    with pytest.raises(SystemExit):
        _arguments("--history-codec", "lz4")
    parser = argparse.ArgumentParser()
    door.add_forecast_arguments(parser)
    assert "--history-codec" in parser.format_help()


@pytest.mark.parametrize("suite", [None, "arwen_mpas_column"])
def test_both_routes_see_the_codec_and_it_is_restored_after(monkeypatch, suite):
    """The variable is set before the route is chosen (physics_default.apply), so the MPAS route (a bare run) and
    the WOOF-ArWen route (--physics-suite arwen_mpas_column) both run with it; it is gone once the forecast returns."""
    monkeypatch.delenv(door.HISTORY_CODEC_ENVIRONMENT, raising=False)
    seen = {}

    def forecast(arguments):
        seen["codec"] = os.environ.get(door.HISTORY_CODEC_ENVIRONMENT)
        seen["suite"] = getattr(arguments, "physics_suite", None)
        return 0
    monkeypatch.setattr(door, "_run_forecast_with_codec", forecast)
    arguments = _arguments("--history-codec", "deflate-fast", suite=suite)
    assert door._run_forecast_with_outputs(arguments) == 0
    assert seen["codec"] == "deflate-fast"
    assert door.HISTORY_CODEC_ENVIRONMENT not in os.environ


def test_the_variable_reaches_the_route_split(monkeypatch):
    """One level deeper: the variable is still set where the door hands the run to its route."""
    monkeypatch.delenv(door.HISTORY_CODEC_ENVIRONMENT, raising=False)
    seen = []
    monkeypatch.setattr(door, "_run_forecast_with_ocean",
                        lambda arguments: seen.append(os.environ.get(door.HISTORY_CODEC_ENVIRONMENT)) or 0)
    from woof.hex import physics_default
    monkeypatch.setattr(physics_default, "apply", lambda arguments: None)
    door._run_forecast_with_outputs(_arguments("--history-codec", "deflate"))
    assert seen == ["deflate"]


def test_without_the_flag_nothing_is_set(monkeypatch):
    monkeypatch.setenv(door.HISTORY_CODEC_ENVIRONMENT, "deflate")
    seen = {}
    monkeypatch.setattr(door, "_run_forecast_with_codec",
                        lambda arguments: seen.setdefault("codec", os.environ.get(door.HISTORY_CODEC_ENVIRONMENT)) and 0)
    door._run_forecast_with_outputs(_arguments())
    assert seen["codec"] == "deflate" and os.environ[door.HISTORY_CODEC_ENVIRONMENT] == "deflate"


def test_a_codec_this_build_lacks_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(door, "_history_codecs_built", lambda: ("deflate", "deflate-fast"))
    monkeypatch.setattr(door, "_run_forecast_with_codec", lambda arguments: 0)
    with pytest.raises(door.ForecastDoorRefusal, match="--history-codec zstd is not built"):
        door._run_forecast_with_outputs(_arguments("--history-codec", "zstd"))


def _stream_bridge(tmp_path, abi):
    """A stand-in rw_mpas_stream that answers ``--abi`` with ``abi`` (the bundled build's line, or a rebuilt one's)."""
    bridge = tmp_path / "rw_mpas_stream"
    script = ["#!/bin/sh", f"[ \"$1\" = --abi ] && echo '{abi}' && exit 0", "exit 2", ""]
    bridge.write_text("\n".join(script))
    bridge.chmod(0o755)
    return str(bridge)


#: The --abi line of the bundled rw_mpas_stream built from engine 5bf7ed8ca24 (no codec member).
OLD_ABI = "mpas-native-stream/v1 raw-primitives native-netcdf read write permute connectivity compression"
NEW_ABI = OLD_ABI + " codec-deflate-fast"


@pytest.fixture
def stream_bridge(monkeypatch, tmp_path):
    from woof.hex import restart_v842

    def install(abi):
        path = _stream_bridge(tmp_path, abi)
        monkeypatch.setattr(restart_v842, "_bridge", lambda: path)
        getattr(restart_v842, "_ABI_WORDS", {}).pop(path, None)
        return path
    monkeypatch.delenv("GPUWM_HISTORY_COMPRESSION", raising=False)
    return install


def test_the_bridge_says_which_codecs_it_writes(stream_bridge):
    from woof.hex import restart_v842
    assert restart_v842.bridge_codecs(stream_bridge(OLD_ABI)) == {"deflate"}
    assert restart_v842.bridge_codecs(stream_bridge(NEW_ABI)) == {"deflate", "deflate-fast"}


def test_deflate_fast_is_refused_on_the_mpas_route_while_its_bridge_lacks_the_codec(monkeypatch, stream_bridge):
    """THE BREAKAGE: hrrrv5 / the default suite with --history-codec deflate-fast ran its start and first steps, then
    stopped at the first history write (restart_v842._call). Now the door names the cause before step 1."""
    monkeypatch.setenv(door.HISTORY_CODEC_ENVIRONMENT, "deflate-fast")
    path = stream_bridge(OLD_ABI)
    refusal = door.mpas_route_codec_refusal()
    assert refusal is not None
    assert "--history-codec deflate-fast" in refusal and "rw_mpas_stream" in refusal and path in refusal
    assert "first history write" in refusal and "tempo_edmf" in refusal
    stream_bridge(NEW_ABI)  # a bridge rebuilt with the codec lifts the refusal by its own --abi line
    assert door.mpas_route_codec_refusal() is None


def test_the_default_codec_and_uncompressed_histories_ask_nothing_of_the_bridge(monkeypatch, stream_bridge):
    stream_bridge(OLD_ABI)
    monkeypatch.delenv(door.HISTORY_CODEC_ENVIRONMENT, raising=False)
    assert door.mpas_route_codec_refusal() is None
    monkeypatch.setenv(door.HISTORY_CODEC_ENVIRONMENT, "deflate")
    assert door.mpas_route_codec_refusal() is None
    monkeypatch.setenv(door.HISTORY_CODEC_ENVIRONMENT, "deflate-fast")
    monkeypatch.setenv("GPUWM_HISTORY_COMPRESSION", "none")
    assert door.mpas_route_codec_refusal() is None


def test_the_forecast_door_refuses_before_the_route_runs(monkeypatch, stream_bridge):
    """End to end through ``_run_forecast``: an MPAS-route run with deflate-fast and the old bridge is refused at the
    door, before the route's admission (nothing after the route choice is reached)."""
    import types
    from woof.hex import analysis_door
    from woof.hex.mpasphys import forecast_v842

    stream_bridge(OLD_ABI)
    monkeypatch.setenv(door.HISTORY_CODEC_ENVIRONMENT, "deflate-fast")
    config = types.SimpleNamespace(options={})
    monkeypatch.setattr(analysis_door, "resolve_analysis", lambda arguments, registry_loader: None)
    monkeypatch.setattr(forecast_v842, "native_route", lambda arguments, default_mode: (config, ""))
    monkeypatch.setattr(door, "require_forecast_inputs", lambda arguments, native: None)
    reached = []
    monkeypatch.setattr(forecast_v842, "cpu_slot_refusal", lambda *a: reached.append("route") or None)
    with pytest.raises(door.ForecastDoorRefusal, match="rw_mpas_stream"):
        door._run_forecast(_arguments("--history-codec", "deflate-fast"))
    assert reached == []

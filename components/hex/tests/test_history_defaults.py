"""What a plain run writes in its history files: the fast lossless codec, and the ozone climatology once.

THE COSTS THESE DEFAULTS REMOVE (20 Dec 2026): the MPAS route wrote zlib level 4, about 2.6 times the processor work
of libdeflate level 1 for a file 0.5 percent smaller; and every hourly file held the monthly ozone climatology, 21 to
27 percent of it. The battery runs strict numerics (conftest), whose files are the reference and keep both, so each
test here names the mode it is about.
"""
from __future__ import annotations

import argparse
import os

import pytest

from woof.hex import forecast_door as door, history_compression as hc, numerics, restart_v842
from woof.hex.mpasphys import history_static

HOURLY = dict(output_interval="01:00:00", filename_template="history.$Y-$M-$D_$h.$m.$s.nc")
FAST = {"level": 1, "threads": 0, "codec": "deflate-fast"}
ZLIB = {"level": 4, "threads": 0}


@pytest.fixture(autouse=True)
def plain_environment(monkeypatch):
    for name in (hc.ENVIRONMENT, hc.LEVEL_ENVIRONMENT, hc.THREADS_ENVIRONMENT, hc.CODEC_ENVIRONMENT,
                 history_static.ENVIRONMENT):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(hc, "_exact_run", False)


def _numerics(monkeypatch, mode):
    monkeypatch.setattr(numerics, "_mode", mode)


def _bridge_writes(monkeypatch, *codecs):
    monkeypatch.setattr(restart_v842, "bridge_codecs", lambda bridge=None: frozenset({"deflate", *codecs}))


def _request():
    return hc.for_stream("output", HOURLY, append=False, record_index=0)


def test_a_plain_run_writes_history_with_the_fast_codec(monkeypatch):
    _numerics(monkeypatch, "fast")
    _bridge_writes(monkeypatch, "deflate-fast")
    assert hc.history_codec() == "deflate-fast"
    assert _request() == FAST


def test_strict_numerics_and_an_exact_run_keep_zlib(monkeypatch):
    _bridge_writes(monkeypatch, "deflate-fast")
    _numerics(monkeypatch, "strict")
    assert _request() == ZLIB
    _numerics(monkeypatch, "fast")
    hc.note_physics_mode("exact")
    assert _request() == ZLIB
    hc.note_physics_mode("correct")
    assert _request() == FAST


def test_a_zlib_level_or_a_named_codec_is_what_is_written(monkeypatch):
    _numerics(monkeypatch, "fast")
    _bridge_writes(monkeypatch, "deflate-fast")
    monkeypatch.setenv(hc.LEVEL_ENVIRONMENT, "6")
    assert _request() == {"level": 6, "threads": 0}
    monkeypatch.delenv(hc.LEVEL_ENVIRONMENT)
    monkeypatch.setenv(hc.CODEC_ENVIRONMENT, "deflate")
    assert _request() == ZLIB


def test_the_default_never_stops_a_run_whose_writer_lacks_the_fast_codec(monkeypatch, tmp_path):
    """An older rw_mpas_stream writes zlib for a run that named no codec, and the door lets it start; a named codec
    is still asked for by name, and the door refuses it before step 1."""
    _numerics(monkeypatch, "fast")
    _bridge_writes(monkeypatch)
    monkeypatch.setattr(restart_v842, "_bridge", lambda: str(tmp_path / "rw_mpas_stream"))
    assert _request() == ZLIB
    assert door.mpas_route_codec_refusal() is None
    monkeypatch.setenv(hc.CODEC_ENVIRONMENT, "deflate-fast")
    assert _request() == FAST
    assert "rw_mpas_stream" in door.mpas_route_codec_refusal()


def test_the_engine_column_writer_takes_the_default_and_steps_back_without_its_library(monkeypatch):
    from woof.hex import history_deflate
    _numerics(monkeypatch, "fast")
    monkeypatch.setattr(history_deflate._State, "library", None)
    with history_deflate.encoder({}) as stats:
        assert stats["engaged"] is False
    with history_deflate.frame(lambda: None, ()) as stats:
        assert stats["engaged"] is False
    monkeypatch.setenv(hc.CODEC_ENVIRONMENT, "deflate-fast")
    with pytest.raises(RuntimeError, match="deflate-fast"):
        with history_deflate.encoder({}):
            pass


def test_the_ozone_climatology_is_written_once_except_in_strict_numerics(monkeypatch):
    _numerics(monkeypatch, "fast")
    assert history_static.mode() == "ozone"
    monkeypatch.setenv(history_static.ENVIRONMENT, "0")
    assert history_static.mode() == "off"
    monkeypatch.delenv(history_static.ENVIRONMENT)
    _numerics(monkeypatch, "strict")
    assert history_static.mode() == "off"


@pytest.mark.parametrize("word,mode", [("every", "off"), ("first", "ozone"), (None, "ozone")])
def test_the_command_puts_the_ozone_back_in_every_file(monkeypatch, word, mode):
    _numerics(monkeypatch, "fast")
    parser = argparse.ArgumentParser()
    door.add_forecast_arguments(parser)
    arguments = parser.parse_args(
        ["--mesh", "x1.40962", "--grid", "g.nc", "--static", "s.nc", "--init", "i.nc", "--init-source", "GFS",
         "--hours", "1", "--history-every-minutes", "60", "--out", "out",
         *(["--history-ozone", word] if word else [])])
    seen = []
    monkeypatch.setattr(door, "_run_forecast_with_codec", lambda a: seen.append(history_static.mode()) or 0)
    assert door._run_forecast_with_outputs(arguments) == 0
    assert seen == [mode]
    assert history_static.ENVIRONMENT not in os.environ

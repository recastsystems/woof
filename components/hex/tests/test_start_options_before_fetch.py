# SPDX-License-Identifier: Apache-2.0
"""Every option a start can refuse is refused before its first download.

THE BREAKAGE THIS PREVENTS (19 Dec 2026): an hrrr-gfs start with convection_permitting and no --vertical-spec fetched
and decoded GFS and HRRR, then stopped at "--vertical-spec is required to build the init"; with it, and with a --geog
that suite does not read, it fetched both again and stopped at that.  The two halves of a blend also run side by side,
so a refusal one half made of its own options came after the other half had begun its download.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof.hex import blend_start as blend
from woof.hex import init_sources
from woof.hex.cli import build_parser


class Fetched(AssertionError):
    """A byte was asked for."""


@pytest.fixture(autouse=True)
def nothing_is_fetched(monkeypatch, tmp_path):
    def fetched(*args, **kwargs):
        raise Fetched(str(args[:1])[:200])
    for target, name in ((init_sources, "acquire"), (init_sources, "prepare_producer_geog"), (init_sources, "decode"),
                         (blend, "prefetch_inside_timed"), (blend, "_build_inside_and_blend")):
        monkeypatch.setattr(target, name, fetched)
    monkeypatch.setattr(init_sources, "resolve_writer", lambda explicit: tmp_path / "met_intermediate")
    monkeypatch.setattr(blend, "start_region", lambda *a, **k: None)
    monkeypatch.delenv("WOOF_HEX_HRRR_SURFACE", raising=False)


def _arguments(tmp_path: Path, *words: str, source: str = "hrrr-gfs", drop: tuple[str, ...] = (), cycle="2026-12-16T12"):
    given = {"--grid": tmp_path / "grid.nc", "--static": tmp_path / "static.nc", "--vertical-spec": "tc55-v1.json",
             "--physics-suite": "convection_permitting"}
    for path in (given["--grid"], given["--static"]):
        path.write_bytes(b"mesh")
    argv = ["init-source", "--source", source, "--cycle", cycle, "--out-dir", str(tmp_path / "out")]
    for flag, value in given.items():
        if flag not in drop and flag not in words:
            argv += [flag, str(value)]
    return build_parser().parse_args([*argv, *words])


CASES = [
    ((), ("--vertical-spec",), "--vertical-spec is required"),
    ((), ("--static",), "--static is required"),
    ((), ("--grid",), "--grid is required"),
    (("--static", "no-such-static.nc"), (), "--static no-such-static.nc is not a file"),
    (("--vertical-spec", "no-such-spec"), (), "no such file, and no packaged declaration"),
    (("--geog", "/geog"), (), "--geog /geog is read only by a suite"),
    (("--physics-suite", "no-such-suite"), (), "no-such-suite"),
    (("--physics-profile", "no-such-profile"), (), "no-such-profile"),
    (("--physics-suite", "arwen_mpas_column", "--physics", "config_microp_scheme=no_such_scheme"), (), "no_such_scheme"),
    (("--lead-hours", "3", "--soil-remap", "on"), (), "--soil-remap on"),
    (("--earth2-input", "/forecast"), (), "--earth2-input names a generated forecast"),
]


@pytest.mark.parametrize("source", ["hrrr-gfs", "gfs"])
@pytest.mark.parametrize("words,drop,said", CASES, ids=[case[2][:24] for case in CASES])
def test_a_refused_option_is_refused_before_the_fetch(tmp_path, source, words, drop, said):
    with pytest.raises(Exception) as caught:
        init_sources.run_init_source_command(_arguments(tmp_path, *words, source=source, drop=drop))
    assert not isinstance(caught.value, Fetched), "the option was read after a download began"
    assert said in str(caught.value)


@pytest.mark.parametrize("words,cycle,said", [
    (("--lead-hours", "19", "--boundary-cycle", "2026-12-16T12"), "2026-12-16T13", "the inside half cannot start there"),
    (("--lead-hours", "18", "--boundary-cycle", "2026-12-16T12"), "2026-12-16T13", "decoded with the hour after it"),
    (("--member", "3"), "2026-12-16T12", "declares no members"),
    (("--remap-window", "20,-120,50,-70"), "2026-12-16T12", "--remap-window applies to"),
    (("--case-template", "case.json"), "2026-12-16T12", "--case-template orders a single row"),
])
def test_what_only_one_half_refuses_is_refused_before_either_fetches(tmp_path, words, cycle, said):
    for stop in ((), ("--stop-after", "decode")):
        with pytest.raises(Exception) as caught:
            init_sources.run_init_source_command(_arguments(tmp_path, *words, *stop, cycle=cycle))
        assert not isinstance(caught.value, Fetched) and said in str(caught.value), (stop, caught.value)


def test_an_unknown_land_word_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_HRRR_SURFACE", "rrsf")
    with pytest.raises(blend.BlendRefusal, match="'rrsf' is not one of carry, table, rrfs"):
        init_sources.run_init_source_command(_arguments(tmp_path))


def test_a_good_start_goes_on_to_fetch_and_a_decode_needs_no_mesh(tmp_path):
    with pytest.raises(Fetched):
        init_sources.run_init_source_command(_arguments(tmp_path, source="gfs"))
    with pytest.raises(Fetched):
        init_sources.run_init_source_command(_arguments(tmp_path))
    decode = _arguments(tmp_path, "--stop-after", "decode", drop=("--grid", "--static"))
    with pytest.raises(Fetched):                           # the mesh is still being made beside this command
        init_sources.run_init_source_command(decode)


def test_the_outside_half_still_records_what_it_settled(tmp_path, monkeypatch):
    """The blend's check runs on a copy: the outside half's own command turns its soil remap off and says why."""
    seen = []
    real = init_sources.check_before_fetch

    def check(arguments, table, row):
        before = arguments.soil_remap
        ready = real(arguments, table, row)
        seen.append((before, arguments.soil_remap, ready.soil_off_reason))
        return ready
    monkeypatch.setattr(init_sources, "check_before_fetch", check)
    with pytest.raises(Fetched):
        init_sources.run_init_source_command(_arguments(tmp_path, "--lead-hours", "3"))
    assert [row[:2] for row in seen] == [("auto", "off"), ("auto", "off")] and all(row[2] for row in seen)


def test_an_ordering_start_names_its_files_before_the_fetch(tmp_path):
    with pytest.raises(init_sources.InitSourceRefusal, match="--order-map is required with --case-template"):
        init_sources.run_init_source_command(_arguments(tmp_path, "--case-template", "case.json", source="gfs"))


def test_a_blend_never_takes_its_own_output_as_its_outside_half(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    (out / "init.nc").write_bytes(b"an earlier blend")
    monkeypatch.setattr(blend, "init_valid_time", lambda path: None)
    with pytest.raises(blend.BlendRefusal, match="the blend's own output"):
        init_sources.run_init_source_command(_arguments(tmp_path, "--outside-init", str(out / "init.nc")))
    assert json.dumps(sorted(p.name for p in out.iterdir())) == '["init.nc"]'


def test_both_halves_of_a_blend_build_their_init_for_the_same_schemes(tmp_path):
    pytest.importorskip("cupy")      # the code under test imports it
    arguments = _arguments(tmp_path, "--physics-suite", "arwen_mpas_column", "--physics",
                           "config_microp_scheme=mp_nssl2m")
    assert blend.physics_words(arguments) == ["--physics-suite", "arwen_mpas_column", "--physics",
                                              "config_microp_scheme=mp_nssl2m"]
    from woof.hex.init_physics import init_selection

    species = init_selection("arwen_mpas_column", None, overrides=arguments.physics)["scalar_names"]
    assert set(species) - set(init_selection("arwen_mpas_column", None)["scalar_names"])

"""A hex run on a machine with no geography fetches what its mesh reads, and says so first.

THE BREAKAGE THIS PREVENTS (WOOF 1.2.10, a clean install on a fresh home, 19 Dec 2026): ``woof hex regional`` stopped
before its mesh until ``woof fetch-geog --datasets mesh`` had been run by hand.
"""
import argparse
import types

import pytest

from woof import geog_assets, run_geography, rustwx_static
from woof.hex import country_door, door_geography, global_door, mesh_plan_door, mesh_point, regional_door
from woof.hex.door_geography import GeographyRefusal, stage_door_geography


@pytest.fixture()
def bare(tmp_path, monkeypatch):
    """A machine whose geography folder holds nothing, with room on its disk."""
    root = tmp_path / "geog"
    monkeypatch.delenv(run_geography.FETCH_ENV, raising=False)
    monkeypatch.setenv("GPUWM_WPS_GEOG", str(root))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path / "cases"))
    monkeypatch.setattr(run_geography, "free_bytes", lambda root: 500_000_000_000)
    return root


def stager(calls):
    """Stands in for woof.geog_assets.fetch_geog: puts an index where the builder looks for each dataset."""
    def fetch(*, root, datasets, source, progress):
        calls.append((root, tuple(datasets), source))
        for name in rustwx_static.REQUIRED_GEOG_DATASETS:
            where = rustwx_static.geog_dataset_candidates(root, name)[0]
            where.mkdir(parents=True, exist_ok=True)
            (where / "index").write_text("type=continuous\n", encoding="utf-8")
        return len(datasets)
    return fetch


def test_a_bare_machine_fetches_the_mesh_set_once_and_says_its_size_first(bare, capsys):
    """The line is on the terminal as well as in the run's log: a door's own note goes to the log alone."""
    calls, said = [], []
    got = stage_door_geography(None, say=lambda line: said.append((line, len(calls))), fetch=stager(calls))
    assert len(calls) == 1 and calls[0][0] == bare and calls[0][2] == "hf"
    assert got == list(calls[0][1]) == rustwx_static.fetchable_for(rustwx_static.REQUIRED_GEOG_DATASETS)
    assert [before for _line, before in said] == [0], "one line, before the download"
    assert geog_assets.size_phrase(calls[0][1]) in said[0][0] and str(bare) in said[0][0]
    assert capsys.readouterr().err.splitlines() == [said[0][0]]
    assert stage_door_geography(None, say=said.append, fetch=stager(calls)) == [] and len(calls) == 1 and len(said) == 1


def test_a_named_folder_and_the_switch_fetch_nothing(bare, monkeypatch, tmp_path):
    calls = []
    assert stage_door_geography(tmp_path / "mine", fetch=stager(calls)) == []
    monkeypatch.setenv(run_geography.FETCH_ENV, "off")
    assert stage_door_geography(None, fetch=stager(calls)) == [] and calls == [] and not bare.exists()


def test_a_full_disk_is_refused_with_both_numbers_and_nothing_is_downloaded(bare, monkeypatch):
    calls = []
    monkeypatch.setattr(run_geography, "free_bytes", lambda root: 12_000_000_000)
    with pytest.raises(GeographyRefusal, match=r"12\.0 GB free .*Nothing was downloaded") as stopped:
        stage_door_geography(None, fetch=stager(calls))
    assert calls == [] and "GPUWM_WPS_GEOG" in str(stopped.value) and "unpacked" in str(stopped.value)


def test_a_download_that_fails_names_the_command(bare):
    def broken(**_):
        raise geog_assets.GeogFetchError("no route to host")
    with pytest.raises(GeographyRefusal, match="no route to host") as stopped:
        stage_door_geography(None, say=lambda line: None, fetch=broken)
    assert "woof fetch-geog --root" in str(stopped.value)


def test_free_bytes_reads_the_disk_of_a_folder_that_is_not_there_yet(tmp_path):
    assert run_geography.free_bytes(tmp_path / "a" / "b" / "c") > 0


class Reached(Exception):
    """The door asked for the geography."""


def ask(monkeypatch):
    def reached(explicit=None, **_):
        raise Reached(str(explicit))
    monkeypatch.setattr(door_geography, "stage_door_geography", reached)


def test_the_country_door_asks_before_its_mesh_and_a_kept_static_needs_none(monkeypatch, tmp_path):
    ask(monkeypatch)
    monkeypatch.delenv("WOOF_HEX_PREP_STORE", raising=False)
    static = tmp_path / "static.nc"
    value = {"paths": {"static": str(static)}, "row": {"geometry": {}}}
    args = argparse.Namespace(geog=None)
    monkeypatch.setattr(country_door, "_prepare_region", lambda *a: 7)
    with pytest.raises(Reached):
        country_door._prepare(args, value, types.SimpleNamespace(note=print))
    static.write_bytes(b"x")
    assert country_door._prepare(args, value, types.SimpleNamespace(note=print)) == 7


def test_the_point_mesh_asks_before_it_resolves_the_folder(monkeypatch, tmp_path):
    import inspect
    for door, before in ((mesh_point, "geog_root = resolve_geog(geog)"),
                         (mesh_plan_door, "geog = mesh_point.resolve_geog(arguments.geog)"),
                         (regional_door, "for name in stages:\n            stage_started"),
                         (global_door, 'if value.get("members"):\n            from .global_ensemble import run_ensemble')):
        source = inspect.getsource(door)
        assert 0 < source.index("stage_door_geography(") < source.index(before), door.__name__

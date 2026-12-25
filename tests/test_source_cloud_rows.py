"""Every source whose files hold cloud, rain or snow in the air gives them to the start and to every edge frame.

The breakage this prevents: RAP at 32 km, GEFS, NARR, ICON-EU and ICON global publish cloud and the mappings did not
read it, so runs from them started under a clear sky and nothing but water vapour came in through their edges.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

import pytest

from woof.boundary_fields import source_boundary_species
from woof.fetch_routes import resolve_request
from woof.ingest import source_cloud
from woof.source_adapters import get_source_adapter
from woof.source_authorities import packaged_authorities

ALL = ("qc", "qr", "qi", "qs", "qg")
CARRIED = {"rap": ALL, "rap13": ALL, "rrfs": ALL, "rrfs-public": ALL, "gefs": ("qc",), "gefs-v11": ("qc",),
           "gefs-v11-flat": ("qc",), "narr": ("qc", "qi"), "icon-eu": ("qc", "qr", "qi", "qs"),
           "icon-global": ("qc", "qr", "qi", "qs")}


def _mapping(source):
    return json.loads(packaged_authorities(get_source_adapter(source).packaged_profile)["mapping"].read_text("utf-8"))


@pytest.mark.parametrize("source", sorted(CARRIED))
def test_the_edges_carry_what_the_source_publishes(source):
    mapping = _mapping(source)
    assert source_boundary_species(source) == CARRIED[source] == source_cloud.edge_species(mapping, "source")
    # The strict choice gives what the releases before gave: vapour alone.
    assert source_cloud.edge_species(mapping, "wrf") == ()
    keeps_its_start = source in ("rrfs", "rap13", "rrfs-public")
    assert source_cloud.left_out(mapping["name"], "wrf") is not keeps_its_start
    assert source_cloud.edges_left_out(mapping["name"], "wrf")


def test_every_level_the_file_leaves_out_is_none_and_is_named():
    """RAP's 32 km file has no cloud at 50 and 75 hPa and GEFS none above 10 hPa: those levels are read as none."""
    for source, field, top in (("rap", "snow_mixing_ratio", 10000), ("gefs", "cloud_water_mixing_ratio", 1000)):
        mapping = _mapping(source)
        published = mapping["fields"][field]["published_levels"]
        ladder = mapping["coordinates"]["vertical"]["levels"]
        assert published["absent"] == "zero" and min(published["levels"]) == top
        assert set(published["levels"]) == {level for level in ladder if level >= top}


def test_a_gefs_fetch_takes_the_cloud_water_under_either_index_name():
    plan = resolve_request("gefs", cycle=datetime(2026, 12, 20, 12), hours=6)
    rows = [obj for obj in plan.objects if obj.role == "pgrb2b"]
    assert rows
    for obj in rows:
        for name in ("CLMR", "CLWMR"):  # the index of 2026 and that of 2020
            assert any(re.fullmatch(v, name) and re.fullmatch(level, "850 mb") for v, level in obj.record_index["select"])


@pytest.mark.parametrize("source", ["icon-eu", "icon-global"])
def test_an_icon_fetch_takes_the_columns_its_mapping_reads(source):
    plan = resolve_request(source, cycle=datetime(2026, 12, 20, 12), hours=3)
    keys = " ".join(obj.key for obj in plan.objects)
    for name in ("TQC", "TQI", "TQR", "TQS", "CLCL", "CLCM", "CLCH"):
        assert len(re.findall(rf"(?:^|[ /])p/{name}/", keys)) == len({obj.lead for obj in plan.objects if obj.role == "state"})
    fields = _mapping(source)["fields"]
    # ICON gives its cloud cover in per cent; the placement reads fractions.
    assert all(fields[name]["units"]["scale"] == 0.01 for name in ("low_cloud_cover", "medium_cloud_cover", "high_cloud_cover"))


def test_a_source_without_cloud_says_so_once(monkeypatch):
    said = []
    monkeypatch.setattr("woof.explain.warn", lambda text, **_: said.append(text))
    monkeypatch.setattr(source_cloud, "_SAID", set())
    for _ in range(2):
        assert source_cloud.edge_species(_mapping("gem-rdps"), "source") == ()
    assert len(said) == 1 and "publishes no cloud water" in said[0]
    source_cloud.edge_species(_mapping("rrfs"), "source")
    source_cloud.edge_species(_mapping("gem-rdps"), "wrf")
    assert len(said) == 1

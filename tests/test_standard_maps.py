"""The maps a render draws when nobody names a product: one short set, the same on every side."""

import argparse
import re
from pathlib import Path

import pytest

from woof import disk_budget, hubwind, live_products, render, render_compare, render_layout, rustwx

ROOT = Path(__file__).resolve().parents[1]


def test_the_renderer_and_the_price_name_the_same_maps():
    source = (ROOT / "tools/rustwx/crates/rustwx-products/src/standard_maps.rs").read_text(encoding="utf-8")
    table = source.split("pub const STANDARD_MAPS: &[&str] = &[", 1)[1].split("\n];", 1)[0]
    assert tuple(re.findall(r'^\s*"([^"]+)",$', table, re.M)) == rustwx.STANDARD_MAPS
    for name in ("STANDARD_KEYWORD", "STANDARD_WINDOWS_KEYWORD"):
        assert f'pub const {name}: &str = "{getattr(rustwx, name)}";' in source
    assert len(set(rustwx.STANDARD_MAPS)) == len(rustwx.STANDARD_MAPS) <= 40


def test_a_render_that_names_no_product_draws_the_standard_set():
    assert render_layout.DEFAULT_RENDER_PRODUCTS == rustwx.STANDARD_KEYWORD
    assert render.parse_products_rust(render_layout.DEFAULT_RENDER_PRODUCTS) == "standard"
    # `all` holds the set already, and a product named beside the set is added to it.
    assert render.parse_products_rust("standard,all") == "all"
    assert render.parse_products_rust("standard,hail_max_column") == "standard,hail_max_column"
    assert render.parse_products("standard") == render.parse_products("all")
    assert "standard" in rustwx.GROUP_KEYWORDS


def test_all_leaves_out_an_empty_heat_map_and_draws_a_named_one():
    source = (ROOT / "tools/rustwx/crates/rustwx-products/src/heat_and_cold.rs").read_text(encoding="utf-8")
    table = source.split("pub const HEAT_AND_COLD_MAPS: &[HeatOrColdMap] = &[", 1)[1].split("\n];", 1)[0]
    assert set(re.findall(r'slug: "([^"]+)"', table)) == set(rustwx.HEAT_AND_COLD_MAPS)
    assert render.parse_products_rust("sbcape,all,wbgt_2m") == "all,wbgt_2m"
    assert live_products.windowed_request("all,wbgt_2m") == "windowed"
    assert live_products.windows_only("all,wbgt_2m") is False


def test_the_finished_run_draws_the_sets_own_windows():
    assert live_products.windowed_request("standard") == "standard_windows"
    assert live_products.windowed_request("all") == "windowed"
    assert live_products.requests_windows("standard") is True
    assert live_products.windows_only("standard") is False
    assert live_products.windows_only("standard_windows") is True
    assert live_products.quicklook_products(None) == live_products.quicklook_products("all")


def test_the_first_maps_of_an_hour_are_in_the_set():
    from woof.product_publish import PRIORITY_PRODUCTS

    assert set(PRIORITY_PRODUCTS) <= set(rustwx.STANDARD_MAPS)


def test_the_disk_estimate_counts_the_set_and_not_the_catalog(monkeypatch):
    rows = [(name, "direct", 0.0) for name in ("composite_reflectivity", "2m_temperature", "ivt", "10m_u_wind")]
    rows += [("qpf_1h", "windowed", 1.0), ("qpf_6h", "windowed", 6.0), ("sbcape", "derived", 0.0)]
    monkeypatch.setattr(disk_budget, "_local_run_products", lambda hours: (rows, set(rustwx.GROUP_KEYWORDS)))
    assert disk_budget.pictures_per_frame("standard") == 4
    assert disk_budget.pictures_per_frame("standard_windows") == 1
    assert disk_budget.pictures_per_frame("standard,ivt,sbcape") == 5
    assert disk_budget.pictures_per_frame("all") == len(rows)


def test_the_measured_price_of_the_set_is_a_fraction_of_every_map():
    standard = disk_budget.projected_picture_bytes(400, 400, 12 * 3600.0, 3600.0, "standard")
    every = disk_budget.projected_picture_bytes(400, 400, 12 * 3600.0, 3600.0, "all")
    assert 0 < standard < every / 3


def test_hub_height_maps_join_the_set_only_for_a_run_that_sets_them_up(tmp_path, monkeypatch):
    wrfout = tmp_path / "wrfout_d01_2026-02-01_00_00_00"
    wrfout.write_bytes(b"")
    monkeypatch.setattr(render, "_file_variables", lambda path: set(hubwind._HUB_FIELDS))
    monkeypatch.setattr(render, "require_renderer", lambda: pytest.fail("the hub-height maps were asked for"))
    plain, wind = tmp_path / "plain.toml", tmp_path / "wind.toml"
    plain.write_text("name = 'x'\n", encoding="utf-8")
    wind.write_text("[hubwind]\nheights_m = [100]\n", encoding="utf-8")

    def ask(products, config):
        return hubwind.render(argparse.Namespace(wrfout=[wrfout], products=products, engine="rust", size="auto",
                                                 hubwind_config=config, out=tmp_path / "png", timeidx="all"))

    assert ask("standard", plain) is None
    assert ask("standard", None) is None
    with pytest.raises(BaseException, match="hub-height maps were asked for"):
        ask("standard", wind)
    with pytest.raises(BaseException, match="hub-height maps were asked for"):
        ask("all", plain)


def test_a_comparison_draws_its_own_whole_table_by_default():
    assert render_compare._reference_products("standard") == "all"
    assert render_compare._reference_products("") == "all"
    assert render_compare._reference_products("2m_temperature") == "2m_temperature"

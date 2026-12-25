"""What a products pass draws when nobody chooses: every map the run carries the fields for (woof.hex.products_door)."""

from __future__ import annotations

import argparse

from woof.hex import products_door as door

HOURLY = tuple(door.WINDOWED_REQUIREMENTS)


def _standard(monkeypatch, name, products, choice="standard"):
    monkeypatch.setenv(door.VIEW_PRODUCTS_ENV, choice)
    return door.view_named(name, products, door.view_products_table())


def test_the_default_draws_the_maps_a_run_carries(monkeypatch):
    monkeypatch.delenv(door.VIEW_PRODUCTS_ENV, raising=False)
    everywhere, regional = door.view_product_lists(HOURLY)
    assert door.view_named("global", everywhere, door.view_products_table()) == everywhere
    for slug in ("visibility", "fog_flag", "2m_relative_humidity_10m_winds", "700mb_rh_height_winds", "heat_index_2m",
                 "wind_chill_2m", "fire_weather_composite", "wbgt_2m", "olr", "700mb_height_winds", "mlcape", "srh_0_3km", "cloud_cover",
                 "2m_temp_0_24h_range", "qpf_12h"):
        assert slug in everywhere and slug in regional, slug
    assert len(everywhere) > 100 and len(regional) > len(everywhere)
    assert len(set(everywhere)) == len(everywhere) and len(set(regional)) == len(regional)
    assert not [p for p in regional if "ecape" in p], "the slow family stays a choice"
    storm = [p for p in everywhere if any(word in p for word in door.STORM_SCALE)]
    assert not storm, f"storm-scale maps on a whole globe: {storm}"


def test_each_cloud_layer_is_its_own_map_and_precipitation_type_is_one(monkeypatch):
    monkeypatch.delenv(door.VIEW_PRODUCTS_ENV, raising=False)
    for products in (*door.view_product_lists(HOURLY), door.REGIONAL_PRODUCTS):
        assert not set(door.REPLACED_PRODUCTS) & set(products)
        assert door.PRECIPITATION_TYPE_MAP in products
        assert {"cloud_cover", "low_cloud_cover", "middle_cloud_cover", "high_cloud_cover"} <= set(products)


def test_a_run_with_the_hail_model_draws_its_hail(monkeypatch):
    _, regional = door.view_product_lists(HOURLY)
    for products in (regional, _standard(monkeypatch, "mesh", regional)):
        assert {"hail_max_hailcast", "hail_max_hailcast_run", "hail_max_surface", "hail_max_surface_run"} <= set(products)


def test_the_standard_set_is_the_shorter_one(monkeypatch):
    everywhere, regional = door.view_product_lists(HOURLY)
    short = _standard(monkeypatch, "global", everywhere)
    assert set(short) == {p for p in door.GLOBAL_PRODUCTS if p not in door.REGIONAL_WINDOWED_PRODUCTS}
    assert set(_standard(monkeypatch, "north-america", regional)) == set(door.REGIONAL_PRODUCTS)
    lite = _standard(monkeypatch, "refined-context", regional, "lite")
    assert set(lite) == set(door.REGIONAL_PRODUCTS) - set(door.CONTEXT_LEFT_OUT)


def test_a_list_written_before_still_draws_what_it_names(monkeypatch):
    _, regional = door.view_product_lists(HOURLY)
    listed = _standard(monkeypatch, "mesh", regional, '{"mesh": ["precipitation_type", "visibility", "total_qpf"]}')
    assert set(listed) == {"precipitation_type", "visibility", "total_qpf"}
    assert _standard(monkeypatch, "global", regional, '{"mesh": ["total_qpf"]}') == regional


def test_the_grid_scale_snow_map_answers_to_both_its_names(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (0.7.15, map programs on gpuwm 3.0.20): the renderer's catalog names the map
    ``snow_accumulation_liquid`` and the default asked for ``nc``, so every run lost its snow total."""
    from woof.hex import render_door

    _, regional = door.view_product_lists(HOURLY)
    assert "snow_accumulation_liquid" in regional and "nc" not in regional
    assert _standard(monkeypatch, "mesh", regional, '{"mesh": ["nc"]}') == ("snow_accumulation_liquid",)
    assert render_door.current_products("nc, sbcape,snow_accumulation_liquid") == "snow_accumulation_liquid,sbcape"
    assert render_door.current_products("all") == "all"


def test_the_option_sets_the_choice(monkeypatch):
    parser = argparse.ArgumentParser()
    door.add_products_arguments(parser)
    monkeypatch.setenv(door.VIEW_PRODUCTS_ENV, "full")
    monkeypatch.setattr(door, "_run_products", lambda args: len(door.view_products_table()))
    assert parser.parse_args(["run"]).map_set is None
    assert door.run_products(parser.parse_args(["run", "--map-set", "standard"])) == 2


def test_the_store_keeps_the_planes_the_default_maps_read():
    from woof.hex import store_record

    planes = store_record.reader_planes()
    assert door.PRECIPITATION_TYPE_MAP[4:] in planes

"""3.0.15's new maps ship opt-in, labelled experimental (one switch: the `experimental` products keyword).

WHAT BREAKAGE THIS PREVENTS: a new capability on by default. 3.0.15 drew 170 maps under `woof render --products
all` where 3.0.14 drew 165 (freezing rain, sleet, snow and rain since the start, NBM-ratio snowfall), every ensemble
run drew the winter types, and 13 of the 84 event recipes, priced with the bigger catalog, wrote their histories at a
coarser interval. With the switch off the defaults are 3.0.14's; `experimental` adds exactly the new maps.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: The renderer's experimental rows (rustwx-products plot_design::EXPERIMENTAL_ROWS).
EXPERIMENTAL_ROWS = ("snow_nbm_window", "snowfall_10to1_24h", "snowfall_kuchera_24h", "snowfall_explicit_24h",
                     "snowfall_nbm_24h", "snow_liquid_accumulation", "ice_pellets_accumulation",
                     "freezing_rain_accumulation", "rain_accumulation")
#: gpuwm 3.0.14's plot recipe slugs (ae1e73b498 rustwx-models/src/lib.rs): their count and the sha256 of the sorted
#: slugs joined by newlines.
RECIPES_3014 = (323, "16fd9021489aff168f1dfcd0ae2889d1c279d23bbde677f479e75009007d2533")
#: gpuwm 3.0.14's ensemble product fields (ae1e73b498 batch_products.DEFAULT_THRESHOLDS), in order.
ENSEMBLE_3014 = ("qpf_1h", "qpf_3h", "qpf_6h", "wind10", "gust", "refl", "temperature2", "dewpoint2", "rain_total",
                 "uh", "uh01", "uh02", "uh03", "humidity2", "visibility", "temperature2_below_freezing",
                 "freezing_rain_rate", "freezing_rain_total", "ice_accretion", "ice_accretion_horizontal")


def _rust(path):
    return (ROOT / "tools/rustwx/crates" / path).read_text(encoding="utf-8")


def test_renderer_all_draws_the_3014_recipes_and_experimental_adds_exactly_the_new_ones():
    block = re.search(r"pub const EXPERIMENTAL_ROWS: &\[&str\] = &\[(.*?)\];",
                      _rust("rustwx-products/src/plot_design.rs"), re.S).group(1)
    assert tuple(re.findall(r'"([a-z0-9_]+)"', block)) == EXPERIMENTAL_ROWS
    assert 'pub const EXPERIMENTAL_KEYWORD: &str = "experimental";' in _rust("rustwx-products/src/plot_design.rs")
    slugs = set(re.findall(r'slug: "([a-z0-9_]+)"', _rust("rustwx-models/src/lib.rs")))
    assert set(EXPERIMENTAL_ROWS) <= slugs, "each experimental row is a recipe, drawn when named"
    older = sorted(slugs - set(EXPERIMENTAL_ROWS))
    assert (len(older), hashlib.sha256("\n".join(older).encode()).hexdigest()) == RECIPES_3014


def test_python_doors_know_the_switch():
    from woof import rustwx
    from woof.ensemble.production import products_experimental
    assert rustwx.EXPERIMENTAL_KEYWORD == "experimental" and "experimental" in rustwx.GROUP_KEYWORDS
    assert products_experimental("all,experimental") and products_experimental("Experimental")
    assert not any(products_experimental(value) for value in (None, "", "all", "none", "total_qpf,rain_accumulation"))


def test_render_door_keeps_experimental_beside_all():
    from woof.render import parse_products_rust
    assert parse_products_rust("all,experimental") == "all,experimental"
    assert parse_products_rust("all,total_qpf") == "all"
    assert parse_products_rust("experimental") == "experimental"


def test_ensemble_default_set_is_3014s_and_experimental_adds_exactly_the_winter_types():
    from woof.ensemble.batch_products import (DEFAULT_THRESHOLDS, EXPERIMENTAL_THRESHOLDS, PRODUCT_THRESHOLDS,
                                               default_product_requests)
    from woof.ensemble.precip_type import DAY_WINDOWS, DEPTH_CHANGE, FIELDS
    assert tuple(DEFAULT_THRESHOLDS) == ENSEMBLE_3014
    assert set(EXPERIMENTAL_THRESHOLDS) == set(FIELDS) | set(DAY_WINDOWS) | {DEPTH_CHANGE}
    plain, _ = default_product_requests(PRODUCT_THRESHOLDS)
    assert tuple(r.field for r in plain) == ENSEMBLE_3014
    added, _ = default_product_requests(PRODUCT_THRESHOLDS, experimental=True)
    assert [r.field for r in added] == list(ENSEMBLE_3014) + list(EXPERIMENTAL_THRESHOLDS)
    named, _ = default_product_requests(PRODUCT_THRESHOLDS, thresholds={"snow_10to1_total": [50.8]})
    assert [r.field for r in named] == list(ENSEMBLE_3014) + ["snow_10to1_total"]
    # The ensemble ice accretion's typed liquids (a defect fix, on by default) stay in the default set.
    assert {"freezing_rain_total", "ice_accretion", "ice_accretion_horizontal"} <= set(DEFAULT_THRESHOLDS)


def test_collector_plans_no_winter_buffers_unless_asked():
    import numpy as np
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    from woof.ensemble.batch_products import PRODUCT_THRESHOLDS, default_product_requests
    from woof.ensemble.precip_type import memory_plan
    winter = {spec.name for spec in memory_plan((8, 8)).arrays}

    class Probe:
        events = {}
    for experimental in (False, True):
        probe = Probe()
        probe.requests = default_product_requests(PRODUCT_THRESHOLDS, experimental=experimental)[0]
        names = {spec.name for spec in HeadlineDiagnosticCollector.memory_plan(probe, (8, 8)).arrays}
        assert bool(winter & names) is experimental


def test_picture_pricing_leaves_experimental_rows_out_of_all(monkeypatch):
    from woof import disk_budget
    rows = [("total_qpf", "direct", 0.0), ("cape", "derived", 0.0)] + [
        (slug, "experimental", 0.0) for slug in EXPERIMENTAL_ROWS]
    monkeypatch.setattr(disk_budget, "_local_run_products", lambda run_hours: (rows, {"all", "experimental"}))
    monkeypatch.setattr("woof.first_products.early_render_requested", lambda products: True)
    assert set(disk_budget._picture_products("all")) == {"total_qpf", "cape"}
    assert set(disk_budget._picture_products("all,experimental")) == {"total_qpf", "cape", *EXPERIMENTAL_ROWS}
    assert set(disk_budget._picture_products("experimental")) == set(EXPERIMENTAL_ROWS)


def test_event_recipes_take_3014s_history_intervals():
    from tools.wiki_seed.recipe_intervals import PIN, differences, recipe_intervals
    pin = json.loads(PIN.read_text(encoding="utf-8"))["rows"]
    assert len(pin) == 84
    assert differences(recipe_intervals(), pin) == []


def _renderer_with_experimental():
    from woof import rustwx
    from woof.runplan import render_catalog
    try:
        if rustwx.find_renderer() is None:
            return None
    except Exception:
        return None
    catalog = render_catalog()
    return catalog if "experimental" in (catalog.get("group_keywords") or ()) else None


def test_event_recipes_price_inside_their_budget_at_3014s_intervals(tmp_path):
    """Re-priced with the renderer's own catalog, every recipe keeps its saved intervals (none takes a coarser one).

    Needs a renderer built from this tree (one that knows the `experimental` keyword); an older one prices the
    experimental rows into `all`, which is the breakage this test catches."""
    if _renderer_with_experimental() is None:
        pytest.skip("no renderer of this tree (one with the experimental keyword) on this host")
    from tools.wiki_seed import refresh_recipe_picture_prices as refresh
    recipes = tmp_path / "recipes"
    shutil.copytree(ROOT / "woof/gui/seed/recipes", recipes)
    receipt = tmp_path / "receipt.json"
    import sys
    argv = sys.argv
    sys.argv = ["refresh", "--recipes", str(recipes), "--receipt", str(receipt)]
    try:
        refresh.main()
    finally:
        sys.argv = argv
    rows = json.loads(receipt.read_text())["rows"]
    assert len(rows) == 84
    assert [r for r in rows if r["intervals_before"] != r["intervals_after"]] == []


def test_renderer_catalog_labels_the_experimental_rows():
    catalog = _renderer_with_experimental()
    if catalog is None:
        pytest.skip("no renderer of this tree (one with the experimental keyword) on this host")
    local = {row["name"]: row for row in catalog["local_run"]["products"]}
    assert {name for name, row in local.items() if row.get("kind") == "experimental"} <= set(EXPERIMENTAL_ROWS)

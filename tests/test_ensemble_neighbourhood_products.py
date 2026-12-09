"""NMEP and LPMM request identity, allocation ledger and NetCDF schema without CUDA."""

from dataclasses import replace

import numpy as np
import pytest

from woof.ensemble.batch_products import (DEFAULT_NEIGHBOURHOODS, FieldProducts,
    neighbourhood_cells, product_memory_plan, with_neighbourhood_products, without_neighbourhood)


def test_plain_request_identity_and_ledger_are_unchanged():
    plain = FieldProducts("refl", "dBZ", (20, 35), paintball=True)
    assert plain.describe() == {"field": "refl", "units": "dBZ", "thresholds": [20.0, 35.0],
        "comparison": "ge", "paintball": True, "spaghetti": False, "postage": False}
    assert without_neighbourhood(plain) is plain
    rows = [r["name"] for r in product_memory_plan((plain,), {"refl": (4, 6)}, members=3,
                                                   include_pmm=True).inventory(3)]
    assert not any(name.endswith((":nmep", ":lpmm")) for name in rows)


def test_neighbourhood_request_prices_its_planes_and_round_trips():
    request = FieldProducts("refl", "dBZ", (20, 35, 40), nmep_km=(40, 20), lpmm_km=60,
                            grid_spacing_m=3000)
    assert request.nmep_km == (40.0, 20.0) and request.lpmm_km == 60.0
    described = request.describe()
    assert described["nmep_km"] == [40.0, 20.0] and described["lpmm_km"] == 60.0
    assert described["grid_spacing_m"] == 3000.0
    # The isolated product worker rebuilds requests from describe().
    rebuilt = FieldProducts.from_description(described)
    assert rebuilt == request
    rows = {r["name"]: r for r in product_memory_plan((request,), {"refl": (4, 6)},
                                                       members=14).inventory(14)}
    assert rows["refl:nmep"]["shape"] == (2, 3, 4, 6)
    assert rows["refl:lpmm"]["shape"] == (4, 6)
    stripped = without_neighbourhood(request)
    assert stripped == FieldProducts("refl", "dBZ", (20, 35, 40))
    assert neighbourhood_cells(request) == ((40000 / 3000, 20000 / 3000), 20.0)


@pytest.mark.parametrize("kwargs,match", [
    ({"nmep_km": (40,)}, "grid spacing"),
    ({"lpmm_km": 60}, "grid spacing"),
    ({"grid_spacing_m": 3000}, "names no neighbourhood"),
    ({"nmep_km": (40,), "grid_spacing_m": 3000, "thresholds": ()}, "thresholds"),
    ({"nmep_km": (0,), "grid_spacing_m": 3000}, "positive"),
    ({"nmep_km": (40, 40), "grid_spacing_m": 3000}, "duplicate"),
    ({"lpmm_km": np.inf, "grid_spacing_m": 3000}, "positive"),
    ({"lpmm_km": 60, "grid_spacing_m": -1}, "grid spacing"),
])
def test_neighbourhood_requests_refuse_by_name(kwargs, match):
    arguments = {"field": "refl", "units": "dBZ", "thresholds": (35,)}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=match):
        FieldProducts(**arguments)


def test_neighbourhood_planes_need_a_two_dimensional_grid():
    request = FieldProducts("refl", "dBZ", (35,), nmep_km=(40,), grid_spacing_m=3000)
    with pytest.raises(ValueError, match="two-dimensional"):
        product_memory_plan((request,), {"refl": (2, 4, 6)}, members=3)


def test_table_attaches_rows_only_to_named_fields():
    requests = (FieldProducts("refl", "dBZ", (20, 35, 40, 50), paintball=True),
                FieldProducts("temperature2", "K", (273.15,)),
                FieldProducts("uh", "m2 s-2", (75,)),
                FieldProducts("uh01", "m2 s-2", (10,)))
    attached = with_neighbourhood_products(requests, grid_spacing_m=3000)
    assert attached[0] == replace(requests[0], nmep_km=DEFAULT_NEIGHBOURHOODS["refl"]["nmep_km"],
                                  lpmm_km=DEFAULT_NEIGHBOURHOODS["refl"]["lpmm_km"], grid_spacing_m=3000.0)
    assert attached[1] is requests[1]
    assert attached[2].nmep_km == (40.0,) and attached[2].lpmm_km == DEFAULT_NEIGHBOURHOODS["uh"]["lpmm_km"]
    assert attached[3].nmep_km == (40.0,) and attached[3].lpmm_km is None
    # A field the table names but without thresholds keeps only its LPMM.
    bare = with_neighbourhood_products((FieldProducts("refl", "dBZ"),), grid_spacing_m=3000)[0]
    assert bare.nmep_km == () and bare.lpmm_km == DEFAULT_NEIGHBOURHOODS["refl"]["lpmm_km"]
    with pytest.raises(ValueError, match="grid spacing"):
        with_neighbourhood_products(requests, grid_spacing_m=0)

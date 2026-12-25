"""New forecast sizes for the card that is there and takes the command line's own spacings.

A 48, 80 or 96 GB card was sized as a 32 GB one and any larger choice was refused, so two thirds of a 96 GB card
could not be used from the page; an outer grid finer than 0.5 km was refused though ``woof domain`` goes to 0.05 km.
"""

from __future__ import annotations

import pytest

from woof.gui.cards import card_of, read_card
from woof.gui.machines import card_class
from test_gui_server import FakeRunner, gui, request  # noqa: F401 - the live server fixture

DRAFT = {"name": "big-card", "source": "gfs", "cycle": "2026-09-24T00", "lat": 39.5, "lon": -97.0, "width_km": 600,
         "height_km": 600, "hours": 1, "dx_km": 3, "card": "96gb", "dry_run": True}


@pytest.mark.parametrize(("mib", "card"), [(10240, "10gb"), (24564, "24gb"), (32607, "32gb"), (46068, "45gb"),
                                           (49140, "48gb"), (81559, "80gb"), (97887, "96gb"), (8192, "8gb")])
def test_a_card_is_sized_as_the_card_it_is(mib, card):
    assert card_of(mib / 1024) == card
    assert card_class(mib) == card


def test_an_unmeasured_card_has_no_size():
    assert card_of(None) is None and card_of(0) is None and card_class(None) is None


@pytest.mark.parametrize(("text", "card"), [("96gb", "96gb"), ("80GB", "80gb"), ("RTX 5090", "32gb"), ("a100", "40gb"),
                                            ("rtx 3080 10gb", "10gb"), ("48", "48gb"), ("", None), ("huge", None)])
def test_a_card_is_read_in_every_spelling_the_command_line_takes(text, card):
    assert read_card(text) == card


def test_this_computers_own_card_size_reaches_the_page(gui, monkeypatch):  # noqa: F811
    server, _runner = gui
    whole = FakeRunner.query

    def query(self, argv, **kwargs):
        if "--probe" in argv:
            return {"devices": [{"name": "card", "index": 0, "memory_total_bytes": 97887 * 2**20}]}
        return whole(self, argv, **kwargs)

    monkeypatch.setattr(FakeRunner, "query", query)
    _, body = request(server, "GET", "/api/system")
    assert (body["card"], body["card_gb"]) == ("96gb", 96)


def test_a_start_is_sized_for_a_96_gb_card_and_a_50_m_grid(gui):  # noqa: F811
    server, _runner = gui
    response, body = request(server, "POST", "/api/create/start", body=DRAFT)
    assert response.status == 200, body
    assert body["plan"]["config"]["intent"]["card"] == "96gb"
    fine = {**DRAFT, "dx_km": 0.05, "width_km": 20, "height_km": 20}
    response, body = request(server, "POST", "/api/create/start", body=fine)
    assert response.status == 200, body
    assert body["plan"]["config"]["intent"]["root_dx_km"] == 0.05
    response, body = request(server, "POST", "/api/create/start", body={**DRAFT, "card": "huge"})
    assert response.status == 400 and "96gb" in body["fix"]
    response, body = request(server, "POST", "/api/create/start", body={**DRAFT, "dx_km": 0.01})
    assert response.status == 400 and "0.05" in body["message"]


def test_the_page_takes_the_command_lines_own_spacings():
    from woof import domain_wizard
    from woof.gui import api

    assert (api.DX_MIN_KM, api.DX_MAX_KM) == (domain_wizard.MIN_ROOT_DX_KM, domain_wizard.MAX_ROOT_DX_KM)


def test_the_physics_check_prices_a_card_past_the_listed_ones():
    from woof.physics_catalog import check

    fit = check({"dx_km": 3, "nz": 49, "source": "gfs", "card": "96gb"})["card_fit"]
    small = check({"dx_km": 3, "nz": 49, "source": "gfs", "card": "32gb"})["card_fit"]
    assert fit["columns"] > 2 * small["columns"]

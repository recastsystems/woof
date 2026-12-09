"""--cumulus cu_grell_freitas: the Grell-Freitas derivative kernel set, opt-in and experimental.

THE BREAKAGE THIS PREVENTS: a 3 km recording with Grell-Freitas ran 12 minutes and stopped with a seal defect that did
not name the scheme, because no kernel set had the scheme's rows (2026-11-26). Now its derivative is built into a
kernel set the window runs; a row whose set has no such form is refused by name; a gradient door waits for the row's
passing adjoint-test; without --cumulus every row is the object it was."""
import argparse
import inspect
import json
from pathlib import Path

import pytest

from woof.hex import ad_doors as d

THREE_KM = "hrrrv5-q3.96.38278.n40.60w91.30"
TWELVE_KM = "hrrrv5-q12.96.2890.n40.60w91.30"
GF = "cu_grell_freitas"
DATA = Path(d.__file__).parent / "data"


def _rows():
    return json.loads((DATA / "ad-doors.v1.json").read_text())["rows"]


def _args(cumulus):
    return argparse.Namespace(cumulus=cumulus)


def test_grell_freitas_is_no_longer_refused_and_new_tiedtke_is_unchanged():
    assert GF not in d.CUMULUS_REFUSED
    for scheme in (GF, "cu_ntiedtke", None):
        d.refuse_cumulus(_args(scheme), "adjoint-test")
    assert set(d.CUMULUS_KSETS) <= set(d.CUMULUS_SCHEMES)


@pytest.mark.parametrize("row", [THREE_KM, TWELVE_KM])
def test_the_verdict_door_runs_the_grell_freitas_kernel_set(row):
    table_row = _rows()[row]
    got = d.cumulus_row(row, table_row, _args(GF), "adjoint-test")
    assert got["assets"]["kernels"] == "latest/kset/storm-bs5-lean2-astra2-dyn6-gf/kernels.json"
    assert got["assets"]["cubins"] == "latest/kset/storm-bs5-lean2-astra2-dyn6-gf/cubins"
    assert {k: v for k, v in got["assets"].items() if k not in ("kernels", "cubins")} == {
        k: v for k, v in table_row["assets"].items() if k not in ("kernels", "cubins")}
    assert table_row["assets"]["kernels"] == "latest/kset/storm-bs5-lean2-astra2-dyn6/kernels.json"


@pytest.mark.parametrize("row", [THREE_KM, TWELVE_KM])
@pytest.mark.parametrize("door", ["tangent", "sensitivity", "param-grad"])
def test_a_gradient_door_on_an_unchecked_row_runs_with_one_line(row, door, capsys):
    table_row = {k: v for k, v in _rows()[row].items() if k != "cumulus_checked"}
    d.cumulus_row(row, table_row, _args(GF), door)   # 0.7.4: a line, not a refusal
    assert "no adjoint-test with this scheme's derivative live that passed" in capsys.readouterr().out
    opened = {**table_row, "cumulus_checked": {GF: "receipt.json"}}
    d.cumulus_row(row, opened, _args(GF), door)
    assert "that passed" not in capsys.readouterr().out


def test_a_row_whose_kernel_set_has_no_grell_freitas_form_is_refused_by_name():
    with pytest.raises(d.AdDoorError, match="has no cu_grell_freitas rows"):
        d.cumulus_row("hrrrv5-x1.40962", _rows()["hrrrv5-x1.40962"], _args(GF), "adjoint-test")


@pytest.mark.parametrize("row", sorted(_rows()))
@pytest.mark.parametrize("scheme", [None, "cu_ntiedtke"])
def test_without_a_live_scheme_every_row_is_untouched(row, scheme):
    table_row = _rows()[row]
    assert d.cumulus_row(row, table_row, _args(scheme), "adjoint-test") is table_row
    assert d.cumulus_row(row, table_row, argparse.Namespace(), "tangent") is table_row


def test_the_grell_freitas_kernel_set_is_a_pinned_download():
    assets = json.loads((DATA / "ad-assets.json").read_text())["assets"]
    for gf_set in d.CUMULUS_KSETS[GF].values():
        holders = [name for name, a in assets.items() if any(h.rstrip("/") == gf_set for h in a.get("holds") or ())]
        assert len(holders) == 1, holders
        pin = assets[holders[0]]
        assert pin["kind"] == "ad-kset" and len(pin["sha256"]) == 64 and pin["bytes"] > 0


def test_the_kernel_set_swap_is_in_the_context_before_the_card_family_and_any_download():
    body = inspect.getsource(d.Context.__init__)
    assert body.index("self.row = cumulus_row(") < body.index("_rows.arch_row(")
    assert body.index("self.row = cumulus_row(") < body.index("resolve_assets(")
    assert body.index("refuse_cumulus_route(self, door)") > body.index("route_window_words(")


def test_a_card_family_whose_pack_does_not_map_the_grell_freitas_set_is_refused_by_name():
    from woof.hex.ad import rows as _rows
    table = d.load_table()
    row = d.cumulus_row(THREE_KM, table["rows"][THREE_KM], _args(GF), "adjoint-test")
    packed = _rows.arch_row(table, THREE_KM, row, "9.0", "adjoint-test", steps=3, own_plan=True, card=0)
    with pytest.raises(d.AdDoorError, match="compute capability 12.0 only"):
        d.refuse_cumulus_card_family(_args(GF), "adjoint-test", packed)
    plain = _rows.arch_row(table, THREE_KM, table["rows"][THREE_KM], "9.0", "adjoint-test", steps=3, own_plan=True,
                           card=0)
    d.refuse_cumulus_card_family(_args(None), "adjoint-test", plain)   # without the word: no refusal
    d.refuse_cumulus_card_family(_args(GF), "adjoint-test", row)   # a 12.0 card: no pack, no refusal
    body = inspect.getsource(d.Context.__init__)
    assert body.index("_rows.arch_row(") < body.index("refuse_cumulus_card_family(") < body.index("resolve_assets(")

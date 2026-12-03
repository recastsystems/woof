# SPDX-License-Identifier: Apache-2.0
"""The card memory a derivative door asks for comes from what runs of that door and window length held on the card's
family (the row's ``card_peak_mib`` for the family it ships images for, the pack's proof figures for another family),
never less than the row's own figure, and the door's line says the figure it prices and the run behind it.

THE BREAKAGE: the doors printed one figure a row before a window started ("row hrrrv5-q3... needs 96,600 MiB of card
memory") and admitted a card on it. On a card of compute capability 9.0 the 3 km row's adjoint-test held 129,568 MiB
over one step, 136,300 over two and 141,818 over fifteen: a card with 100 GB was told the window fits and would have
run out of card memory minutes in. On a card of compute capability 12.0 the 12 km row's adjoint-test held 28,574 MiB
over six steps and 27,194 over fifteen, so a window between them priced by the longer run alone is priced under the
shorter one.
"""
import argparse
import copy

import pytest

from woof.hex import ad_doors as d
from woof.hex.ad import assets, rows

Q3, Q12, X1 = "hrrrv5-q3.96.38278.n40.60w91.30", "hrrrv5-q12.96.2890.n40.60w91.30", "hrrrv5-x1.40962"

#: What each run held (MiB), read from the door receipts (card_peak_mib, with the receipt's row, door, steps and arch).
HELD_90_Q3 = {"adjoint-test": {1: 129568, 2: 136300, 15: 141818}, "tangent": {1: 129568, 2: 136300, 15: 125482},
              "sensitivity": {1: 85386, 2: 93874, 15: 103964}, "param-grad": {1: 118252, 2: 118274}}   # 2 steps: the exact route's run (the default's 92,572)
HELD_120 = {Q3: {"adjoint-test": {1: 81456}, "sensitivity": {2: 87700}},
            Q12: {"adjoint-test": {2: 25040, 6: 28574, 15: 27194}, "sensitivity": {15: 27530}, "tangent": {15: 17012}},
            X1: {"adjoint-test": {1: 61650}}}


def _parse(argv):
    parser = argparse.ArgumentParser()
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser.parse_args(argv)


class Priced(Exception):
    pass


_CHECK_CARDS = d.Context.check_cards   # the door's own card rules, wrapped below to read the price where they ran


@pytest.fixture
def card(monkeypatch, tmp_path):
    """A card of the given compute capability and size, a host that fits, a runner, an empty row cache, and an asset
    root that must not be resolved. Returns a setter: card(cc, total_mib)."""
    for name in d.NO_LOCAL_GPU_ENV:
        monkeypatch.delenv(name, raising=False)

    def asset_root(cache=None, **kw):
        raise AssertionError("the asset root was resolved")

    monkeypatch.setattr(assets, "asset_root", asset_root)
    monkeypatch.setattr(assets, "_fetch", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
    for name in ("WOOF_HEX_AD_ASSETS", rows.IMAGE_BUILDER_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(rows.ROWS_ENV, str(tmp_path / "rows"))
    monkeypatch.setattr(d, "resolve_runner", lambda explicit: tmp_path / "runner")
    monkeypatch.setattr(d, "host_available_mib", lambda meminfo=None: 900000)
    monkeypatch.setattr(d, "refuse_plan_libraries_missing", lambda *a, **k: None)

    def set_card(cc, total):
        monkeypatch.setattr(d, "compute_capability", lambda c: cc)
        monkeypatch.setattr(d, "total_mib", lambda c: total)
        monkeypatch.setattr(d, "free_mib", lambda c: total - 500)
    return set_card


def _priced(monkeypatch, tmp_path, door, row, steps=None, plan=True, extra=()):
    """(need_mib, needs_line) of the door's own context, read where the card rules of the window's admission have run."""
    seen = {}

    def check_cards(self, state=None):
        out = _CHECK_CARDS(self, state)
        if state is False:
            seen["need"], seen["line"] = self.need_mib(), self.needs_line()
            raise Priced
        return out

    monkeypatch.setattr(d.Context, "check_cards", check_cards)
    argv = [door, "--row", row, "--out", str(tmp_path / f"o-{door}-{steps}")]
    if steps is not None:
        argv += ["--steps", str(steps)]
    if plan:
        (tmp_path / "plan").mkdir(exist_ok=True)
        argv += ["--plan", str(tmp_path / "plan")]
    argv += list(extra)
    with pytest.raises(Priced):
        d.Context(_parse(argv), door)
    return seen["need"], seen["line"]


def _held_words(door, steps, mib):
    return f"a run of {door} over {steps} step{'' if steps == 1 else 's'} on this card's family held {mib:,} MiB"


def _without_peaks(monkeypatch, drop_pack=False):
    """The shipped table with no row's card_peak_mib (the door's figure before any run is read)."""
    table = copy.deepcopy(d.load_table())
    for row in table["rows"].values():
        row.pop("card_peak_mib", None)
    monkeypatch.setattr(d, "load_table", lambda path=None: copy.deepcopy(table))


# ------------------------------------------------------------------------------------------- compute capability 9.0
@pytest.mark.parametrize("door,steps,proven", [
    ("adjoint-test", 1, 1), ("adjoint-test", 2, 2), ("adjoint-test", 15, 15), ("adjoint-test", 7, 15),
    ("adjoint-test", None, 15), ("tangent", 1, 1), ("tangent", 2, 2), ("sensitivity", 1, 1), ("sensitivity", 2, 2),
    ("sensitivity", 15, 15), ("sensitivity", 7, 15)])
def test_on_compute_capability_9_the_3km_row_asks_what_its_run_of_that_length_held(card, monkeypatch, tmp_path, door,
                                                                                      steps, proven):
    card("9.0", 143771)
    figure = max(m for s, m in HELD_90_Q3[door].items() if s <= proven)   # that run, or a shorter one that held more
    need, line = _priced(monkeypatch, tmp_path, door, Q3, steps)
    assert need >= figure
    assert f"needs {need:,} MiB of card memory" in line                   # the line states the figure it prices
    assert _held_words(door, proven, figure) in line                      # and the run behind it
    _without_peaks(monkeypatch)                                           # the family's figures come from the pack
    assert _priced(monkeypatch, tmp_path, door, Q3, steps)[0] == need


def test_on_compute_capability_9_the_pack_figures_are_the_receipts():
    proof = d.load_table()["arch_packs"]["sm_90"]["proven"][Q3]
    assert {k: {int(s): m for s, m in v.items()} for k, v in proof["card_peak_mib"].items()} == HELD_90_Q3


def test_a_100_gb_card_of_compute_capability_9_is_refused_the_3km_adjoint_test(card, monkeypatch, tmp_path):
    card("9.0", 102400)
    with pytest.raises(d.AdDoorError, match=r"needs 129,?568 MiB"):
        _priced(monkeypatch, tmp_path, "adjoint-test", Q3, 1)


def test_on_compute_capability_9_the_exact_route_asks_what_its_run_held(card, monkeypatch, tmp_path):
    """A run of sensitivity over 2 steps on the exact route (--boundary-layer taped) held 93,874 MiB on such a card,
    where the row's own figure for that route is 93,000 MiB: the door admits that route there, so it asks for the run."""
    card("9.0", 143771)
    need, line = _priced(monkeypatch, tmp_path, "sensitivity", Q3, 2, extra=["--boundary-layer", "taped"])
    assert need == 93874 and _held_words("sensitivity", 2, 93874) in line


# ------------------------------------------------------------------------------------------ compute capability 12.0
def test_on_compute_capability_12_the_rows_carry_their_receipts():
    table = d.load_table()
    for name, held in HELD_120.items():
        got = table["rows"][name]["card_peak_mib"]
        assert {k: {int(s): m for s, m in v.items()} for k, v in got.items()} == held, name
        assert table["rows"][name]["card_peak_mib_source"]


@pytest.mark.parametrize("name,door,steps", [
    (Q3, "adjoint-test", 1), (Q3, "adjoint-test", 2), (Q3, "adjoint-test", None), (Q3, "sensitivity", 1),
    (Q3, "sensitivity", 2), (Q3, "sensitivity", 15), (Q3, "tangent", 1),
    (Q12, "adjoint-test", 2), (Q12, "adjoint-test", 6), (Q12, "adjoint-test", 7), (Q12, "adjoint-test", 15),
    (Q12, "sensitivity", 15), (Q12, "tangent", 15), (Q12, "tangent", 1), (Q12, "sensitivity", None),
    (X1, "adjoint-test", 1), (X1, "adjoint-test", None), (X1, "sensitivity", None), (X1, "tangent", 1)])
def test_on_compute_capability_12_a_door_asks_at_least_its_receipt_and_never_less_than_before(card, monkeypatch,
                                                                                               tmp_path, name, door,
                                                                                               steps):
    card("12.0", 97887)
    need, line = _priced(monkeypatch, tmp_path, door, name, steps, plan=False)
    assert f"needs {need:,} MiB of card memory" in line
    window = steps or d.door_steps(d.load_table()["rows"][name], door)
    held = HELD_120[name].get(door, {})
    longer = [s for s in held if s >= window]
    if longer:
        run = min(longer)
        figure = max(m for s, m in held.items() if s <= run)
        assert need >= figure
        assert _held_words(door, run, figure) in line
    else:
        assert "on this card's family held" not in line                  # no run of that length: the row's figure
    _without_peaks(monkeypatch)
    before = _priced(monkeypatch, tmp_path, door, name, steps, plan=False)[0]
    assert need == max([before] + ([figure] if longer else []))           # never under the row's present figure


def test_on_compute_capability_12_a_run_that_held_more_than_the_row_figure_raises_it(card, monkeypatch, tmp_path):
    card("12.0", 97887)
    table = copy.deepcopy(d.load_table())
    table["rows"][Q12]["card_peak_mib"]["adjoint-test"]["6"] = 31000
    monkeypatch.setattr(d, "load_table", lambda path=None: copy.deepcopy(table))
    need, line = _priced(monkeypatch, tmp_path, "adjoint-test", Q12, 6, plan=False)
    assert need == 31000 and _held_words("adjoint-test", 6, 31000) in line
    assert _priced(monkeypatch, tmp_path, "adjoint-test", Q12, 3, plan=False)[0] == 31000     # the next longer run
    assert _priced(monkeypatch, tmp_path, "adjoint-test", Q12, 7, plan=False)[0] == 31000     # a shorter one held more
    assert _priced(monkeypatch, tmp_path, "adjoint-test", Q12, 1, plan=False)[0] < 31000      # the 2-step run's figure


def test_a_card_of_compute_capability_12_too_small_for_the_run_is_refused(card, monkeypatch, tmp_path):
    card("12.0", 31500)   # holds the row figure (28,700 MiB), not the run of 32,000
    table = copy.deepcopy(d.load_table())
    table["rows"][Q12]["card_peak_mib"]["tangent"]["15"] = 32000
    monkeypatch.setattr(d, "load_table", lambda path=None: copy.deepcopy(table))
    with pytest.raises(d.AdDoorError, match=r"needs 32,?000 MiB"):
        _priced(monkeypatch, tmp_path, "tangent", Q12, 15, plan=False)


# ----------------------------------------------------------------------------------------------- the one mechanism
def test_a_window_is_priced_at_the_next_longer_run_and_never_under_a_shorter_one():
    peaks = {"2": 25040, "6": 28574, "15": 27194}
    assert rows.pack_card_need(peaks, 6) == {"mib": 28574, "steps": 6}
    assert rows.pack_card_need(peaks, 7) == {"mib": 28574, "steps": 15}
    assert rows.pack_card_need(peaks, 1) == {"mib": 25040, "steps": 2}
    assert rows.pack_card_need(peaks, 16) is None and rows.pack_card_need(None, 3) is None


def test_another_family_takes_the_pack_figures_never_the_shipped_family_receipts():
    table = copy.deepcopy(d.load_table())
    row = copy.deepcopy(table["rows"][Q3])
    row["card_peak_mib"] = {"tangent": {"1": 500000}}                    # a shipped-family run that held a lot
    out = rows.arch_row(table, Q3, row, "9.0", "tangent", steps=1)
    assert out["card_peak_mib"] == table["arch_packs"]["sm_90"]["proven"][Q3]["card_peak_mib"]
    assert out["need_free_mib"] == 129568 and out["card_held_mib"] == {"door": "tangent", "steps": 1, "mib": 129568}
    assert rows.door_card_need(out, "tangent", 1)["need_free_mib"] == 129568   # the door's own call: the same figure
    assert rows.arch_row(table, Q3, row, "12.0", "tangent", steps=1) is row   # the shipped family: the row itself
    assert rows.door_card_need(row, "tangent", 1)["need_free_mib"] == 500000
    assert rows.door_card_need(row, "adjoint-test", 1) is row                 # no run of that door: unchanged

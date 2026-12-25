"""One card through the global door, the one-card MPAS refusal and its --memory-margin, and the rank processes'
halo field release.

THE BREAKAGES THESE PREVENT (2026-11-25/26, 96 GB RTX PRO 6000 cards):

* ``woof hex global --devices 0`` handed the forecast door ``--samehost-devices 0``, and every MPAS-suite run stopped
  after admission with "same-host MPAS physics needs at least two rank devices": one card, the most common shape,
  could not be named.
* The 24 km globe (x1.1024002) peaks at 94,049 MiB on one card; an empty card reports 96,693 MiB free.  The door
  refuses it by its 10 % margin (a run that fills 96 % of a card dies on its first extra product pass or history
  frame), and the refusal must say it needs two cards or the explicit override, with the value that admits it.
* Rank processes kept every field a step handed to a halo round until a later round retired it (22.5 GB a rank at
  24 km on two cards): WOOF_HEX_HALO_FIELD_RELEASE is read, and its default releases after the fence.
"""
import os

import pytest

from woof.hex import global_door
from woof.hex.cli import build_parser
from woof.hex.device_admission import (MIB, ROUTE_RUN_MARGIN, CardProfile, model_for_card,
                                      route_required_free_bytes)
from woof.hex.forecast_door import ForecastDoorRefusal, memory_margin, one_card_refusal

PRO6000 = CardProfile(name="RTX PRO 6000", multiprocessors=188, max_threads_per_sm=1536)
FREE = 101_390_548_992          # an empty 96 GB card, as the 24 km runs read it
TOTAL = 97_887 * MIB
CELLS, LEVELS, SUITE = 1_024_002, 55, "mesoscale_reference"


def _args(tmp_path, *extra):
    from test_global_door import _args as door_args
    return door_args(tmp_path, *extra)


def test_one_named_card_is_a_one_card_forecast_not_a_rank_list(tmp_path, monkeypatch):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    value = global_door.plan(_args(tmp_path, "--devices", "1"))
    forecast = value["commands"]["forecast"]
    assert "--samehost-devices" not in forecast
    assert value["forecast_device"] == "1"
    build_parser().parse_args(forecast)
    two = global_door.plan(_args(tmp_path, "--devices", "0,1"))
    assert two["forecast_device"] is None
    assert two["commands"]["forecast"][two["commands"]["forecast"].index("--samehost-devices") + 1] == "0,1"


def test_the_one_card_is_found_among_the_cards_this_process_may_use(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    monkeypatch.setattr("woof.hex.card_queue.granted", lambda environ=None: [])
    assert global_door.one_card_visible("1") == "6"
    with pytest.raises(global_door.GlobalDoorError, match="may use 2 card"):
        global_door.one_card_visible("2")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert global_door.one_card_visible("3") == "3"


def test_the_forecast_door_takes_one_named_card(monkeypatch):
    """THE BREAKAGE (22 Dec 2026): ``forecast --physics-suite hrrrv5 --devices 0`` stopped after admission with
    "same-host MPAS physics needs at least two rank devices"."""
    from woof.hex.forecast_door import bind_one_named_card
    monkeypatch.setattr("woof.hex.card_queue.granted", lambda environ=None: [])
    monkeypatch.delenv("WOOF_HEX_HOSTS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    one = build_parser().parse_args(["forecast", "--devices", "1"])
    bind_one_named_card(one)
    assert one.samehost_devices is None and os.environ["CUDA_VISIBLE_DEVICES"] == "6"
    two = build_parser().parse_args(["forecast", "--devices", "0,0"])
    bind_one_named_card(two)
    assert two.samehost_devices == "0,0" and os.environ["CUDA_VISIBLE_DEVICES"] == "6"
    with pytest.raises(ValueError, match="may use 1 card"):
        bind_one_named_card(build_parser().parse_args(["forecast", "--devices", "3"]))


def test_the_memory_margin_reaches_the_forecast_door(tmp_path, monkeypatch):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [])
    forecast = global_door.plan(_args(tmp_path, "--devices", "0", "--memory-margin", "0.02"))["commands"]["forecast"]
    assert forecast[forecast.index("--memory-margin") + 1] == "0.02"
    assert build_parser().parse_args(forecast).memory_margin == pytest.approx(0.02)


def _priced(fraction):
    model = model_for_card(PRO6000, "global", levels=LEVELS)
    return route_required_free_bytes(CELLS, model, route="mpas", suite=SUITE, run_margin=fraction)


def test_the_24km_globe_on_one_card_needs_the_override_and_the_refusal_says_so():
    assert _priced(None) == _priced(ROUTE_RUN_MARGIN) > FREE          # refused by the default margin
    peak = _priced(0.0)
    assert peak / MIB == pytest.approx(94_049.0)                        # the measured run, no margin
    assert _priced(0.028) <= FREE < _priced(0.03)                        # 0.03 does not fit that card; 0.028 does
    words = one_card_refusal(mesh="hex-x1.1024002-native", cells=CELLS, levels=LEVELS, suite=SUITE, free=FREE,
                             total=TOTAL, required=_priced(None), peak=peak, priced=_priced,
                             run_margin=ROUTE_RUN_MARGIN)
    assert "peaks at 94,049.0 MiB on one card" in words
    assert "It needs 2 cards like this one: woof hex global --devices 0,1 (the rank ledger asks" in words
    assert "--memory-margin 0.028" in words and "Forecast has not started" in words


def test_a_mesh_no_margin_fits_says_so_and_offers_no_override():
    small = 80_000 * MIB
    words = one_card_refusal(mesh="m", cells=CELLS, levels=LEVELS, suite=SUITE, free=small, total=TOTAL,
                             required=_priced(None), peak=_priced(0.0), priced=_priced, run_margin=0.1)
    assert "--memory-margin" not in words and "even with none" in words


@pytest.mark.parametrize("raw", [-0.1, 1.0, float("nan"), float("inf")])
def test_a_memory_margin_outside_zero_to_one_is_refused(raw):
    class Args:
        memory_margin = raw
    with pytest.raises(ForecastDoorRefusal, match="--memory-margin"):
        memory_margin(Args())


def test_the_rank_processes_release_halo_fields_after_the_fence_by_default(monkeypatch):
    from woof.hex.partition_process_transport_v841 import fields_released_after_fence
    monkeypatch.delenv("WOOF_HEX_HALO_FIELD_RELEASE", raising=False)
    assert fields_released_after_fence()
    monkeypatch.setenv("WOOF_HEX_HALO_FIELD_RELEASE", "completion")
    assert not fields_released_after_fence()
    monkeypatch.setenv("WOOF_HEX_HALO_FIELD_RELEASE", "sometimes")
    with pytest.raises(ValueError):
        fields_released_after_fence()

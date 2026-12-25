"""Budget the child build and the host-store sweep separately."""
from __future__ import annotations

from dataclasses import replace

import pytest

from test_offline_child_snapshot_price import CHILD_TOML, _auto, _card


@pytest.fixture(scope="module")
def child_cfg(tmp_path_factory):
    from woof.offline_child import resolve_child_run_config
    path = tmp_path_factory.mktemp("child") / "child.toml"
    path.write_text(CHILD_TOML)
    return resolve_child_run_config(path)


def _envelope(cfg, pricing, machine):
    from woof.core import streaming
    return streaming.streamed_envelope(cfg, pricing.options, machine=machine,
                                       decision=pricing.decision,
                                       resident_estimate=pricing.estimate)


def test_the_host_store_child_is_priced_with_its_snapshot_released(child_cfg):
    from woof import downscale_pricing as dp
    machine = _card()
    pricing = dp.price_child(child_cfg, _auto(), machine=machine, basis=dp.DECLARED_BASIS)
    assert pricing.decision.stream and pricing.decision.store == "host"
    assert pricing.options.snapshot_released
    terms = dict(_envelope(child_cfg, pricing, machine).terms)
    assert "released" in terms["basis"]
    # The build (the whole child, no buffers) is priced and fits the budget.
    assert terms["build_bytes"] > pricing.options.resident_snapshot_bytes > 11.9 * 10 ** 9
    assert terms["build_bytes"] <= pricing.budget_bytes


def test_the_released_child_takes_fewer_larger_tiles(child_cfg):
    """With the snapshot beside the buffers this card got 42 tiles of 105 x 116; released, far fewer."""
    from woof import downscale_pricing as dp
    machine = _card()
    released = dp.price_child(child_cfg, _auto(), machine=machine, basis=dp.DECLARED_BASIS)
    tiles = released.decision.ntiles
    assert tiles <= 12
    assert released.decision.tile_nx * released.decision.tile_ny >= 245 * 174


def test_a_child_whose_build_cannot_fit_is_refused(child_cfg):
    from woof import downscale_pricing as dp
    from tilestream.autoplan import CannotPlan
    big = replace(child_cfg, nx=900, ny=840)
    with pytest.raises(CannotPlan) as refused:
        dp.price_child(big, _auto(), machine=_card(), basis=dp.DECLARED_BASIS)
    nx, ny = refused.value.detail["largest_child"]
    assert 700 < nx < 900 and 660 < ny < 840
    assert "building the child whole on the card" in str(refused.value)


def test_other_routes_release_nothing():
    from woof.core import streaming
    assert streaming.OFF.snapshot_released is False
    assert _auto().snapshot_released is False
    assert "snapshot_released" not in streaming.StreamingOptions.from_mapping(
        {"mode": "auto"}).to_mapping()


def test_help_names_the_release():
    import subprocess
    import sys
    from woof.downscale_pricing import CHILD_SNAPSHOT_HELP_PHRASE, CHILD_STREAM_HELP_PHRASE
    out = subprocess.run(
        [sys.executable, "-c", "from woof.cli import main; main([\"downscale\", \"--help\"])"],
        capture_output=True, text=True).stdout
    assert out.count(CHILD_STREAM_HELP_PHRASE) == 1
    assert out.count(CHILD_SNAPSHOT_HELP_PHRASE) == 1


def test_the_store_survey_names_the_field_that_went_non_finite(monkeypatch):
    """The released child's NaN survey reads the store by its own member names (``state/u``).

    It used to look the bare attribute names up, found nothing in a real store, and told a run that had just gone
    non-finite that no carrier was non-finite.
    """
    from types import SimpleNamespace

    import numpy as np
    from woof.core import dycore
    from woof.offline_child_run import _survey_nonfinite_store

    if dycore.cp is None:   # no CuPy (the public CPU job): numpy holds every array here
        monkeypatch.setattr(dycore, "cp", SimpleNamespace(get_array_module=lambda array: np))

    class _Stepper:
        def read_store(self):
            u = np.ones((4, 5, 7), np.float32)
            u[1, 2, 3] = np.nan
            return {"state/u": u, "state/w": np.ones((5, 5, 6), np.float32),
                    "state/thp": np.ones((4, 5, 6), np.float32),
                    "scratch/mp_rainnc": np.full((5, 6), np.nan, np.float32)}

    survey = _survey_nonfinite_store(_Stepper())
    assert "error" not in survey
    assert set(survey["surveyed"]) == {"U", "W", "T"}
    (entry,) = survey["fields"]
    assert entry["field"] == "U" and entry["count"] == 1
    assert entry["cell"] == {"k": 1, "j": 2, "i": 3}

"""The steadier backward run is a choice: unset, the cloud scheme's reverse has the source it had, and no guard is installed."""
from __future__ import annotations

import types

import pytest

pytest.importorskip("cupy")
pytest.importorskip("woof.ad.gfs_v17.analytical.tempo325_ad_fast")

from woof_rda.engines.fourdvar import column_guard as G, fast_tempo_ad as F  # noqa: E402

SWITCHES = {"WOOF_RDA_TEMPO_SLOPE_AT_SATURATION": F._slope_at_saturation, "WOOF_RDA_TEMPO_TABLE_SLOPE": F._slope_of_step_tables,
            "WOOF_RDA_TEMPO_LEFTOVER_SLOPE": F._slope_of_leftovers}


@pytest.fixture(scope="module")
def source():
    from woof.ad.gfs_v17.analytical.tempo325_ad_fast import generate_fast_f32_source
    return F._sedi_min_blocks(F._sedi_scratch_in_card_memory(F._patch_tempo_source_zero_tape(generate_fast_f32_source(check=True)[0])))


def _forecast_copy(src):
    a = src.index("namespace adp_f {\n")
    return src[a:src.index("} // namespace adp_f\n", a)]


@pytest.mark.parametrize("name", SWITCHES)
def test_unset_the_source_is_the_one_before_and_set_only_the_backward_copies_change(source, monkeypatch, name):
    monkeypatch.delenv(name, raising=False)
    assert SWITCHES[name](source) == source
    monkeypatch.setenv(name, "1")
    changed = SWITCHES[name](source)
    assert changed != source and _forecast_copy(changed) == _forecast_copy(source)


def test_unset_no_guard_is_installed(monkeypatch):
    monkeypatch.delenv("WOOF_RDA_GRADIENT_GUARD", raising=False)
    model, control = types.SimpleNamespace(), types.SimpleNamespace()
    assert G.guard_name(None) == "block"
    got = G.install(G.guard_name(None), model, control, None, 0)
    assert got == {"steps": None, "ends": None} and model.step_guard is None and control.column_guard is None
    assert G.receipt("block", got) == {"gradient_guard": "block"}
    monkeypatch.setenv("WOOF_RDA_GRADIENT_GUARD", "all")
    with pytest.raises(ValueError, match="choose one of block, steps, ends, columns"):
        G.guard_name(None)

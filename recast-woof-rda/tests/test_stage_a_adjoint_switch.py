"""The one-pass stage-a reverse is opt-in (WOOF_RDA_TEMPO_STAGE_A_REVERSE=adjoint) and leaves the twin's source alone.

The adjoint is its own module, cut from the twin's source; with the switch unset nothing about it is built or run.
"""
from types import SimpleNamespace

import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("woof.ad.gfs_v17.analytical.tempo325_ad_fast")

import numpy as np  # noqa: E402

from woof_rda.engines.fourdvar import fast_tempo_ad as F  # noqa: E402


@pytest.mark.parametrize("value, mode", [(None, "tangent"), ("", "tangent"), ("off", "tangent"),
                                         ("adjoint", "adjoint"), (" Adjoint ", "adjoint")])
def test_the_switch(monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv(F.STAGE_A_REVERSE_ENV, raising=False)
    else:
        monkeypatch.setenv(F.STAGE_A_REVERSE_ENV, value)
    assert F.stage_a_reverse_mode() == mode


def test_an_unknown_value_stops(monkeypatch):
    monkeypatch.setenv(F.STAGE_A_REVERSE_ENV, "adjiont")
    with pytest.raises(ValueError, match="adjiont"):
        F.stage_a_reverse_mode()


class _Built(Exception):
    pass


def _twin_source(monkeypatch, value):
    def loader(source, options, want):
        raise _Built(source)

    fake = SimpleNamespace(
        float32=np.float32,
        cuda=SimpleNamespace(nvrtc=SimpleNamespace(getVersion=lambda: (12, 9)),
                             Device=lambda: SimpleNamespace(compute_capability="120")))
    monkeypatch.setattr(F, "cp", fake)
    monkeypatch.setattr(F, "load_twin_module", loader)
    if value is None:
        monkeypatch.delenv(F.STAGE_A_REVERSE_ENV, raising=False)
    else:
        monkeypatch.setenv(F.STAGE_A_REVERSE_ENV, value)
    with pytest.raises(_Built) as built:
        F.ZeroTapeTempoTwin(SimpleNamespace(blob=np.zeros(1, np.float32)), 59)
    return built.value.args[0]


def test_the_twin_source_does_not_change_and_the_adjoint_is_cut_from_it(monkeypatch):
    off = _twin_source(monkeypatch, None)
    on = _twin_source(monkeypatch, "adjoint")
    assert on == off
    assert "adr_rt" not in off and "tempo_f32_stage_a_adjoint" not in off
    adj = F.stage_a_adjoint_source(off)
    assert 'extern "C" __global__ void __launch_bounds__(ADR_BLOCK, ADR_MINB) tempo_f32_stage_a_adjoint(' in adj
    assert "namespace adr {" in adj and "adp_rt::DF32<1>" not in adj.split("namespace adr {", 1)[1].split(
        "} // namespace adr", 1)[0]
    assert "tempo_f32_stage_a_ad_p0_df3" not in adj and "tempo_f32_sedi_ice_ad" not in adj


def test_a_drifted_source_stops(monkeypatch):
    src = _twin_source(monkeypatch, None)
    with pytest.raises(RuntimeError, match="TEMPO source changed"):
        F.stage_a_adjoint_source(src.replace("namespace adp1 {\n", "namespace adp1  {\n"))

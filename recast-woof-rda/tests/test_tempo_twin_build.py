"""The microphysics reverse is built by the engine's rule for the card (WOOF-RDA 1.2.5).

NVRTC 12 and 13 build this source wrong for compute capability 12.x cards. The engine and woof hex build it as PTX of an
older architecture there; this package compiled its copy for the card.
"""
from types import SimpleNamespace

import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("woof.ad.gfs_v17.analytical.tempo325_ad_fast")

import numpy as np  # noqa: E402

from woof_rda.engines.fourdvar import fast_tempo_ad as F  # noqa: E402


class _Built(Exception):
    pass


@pytest.mark.parametrize("card, target", [("120", "compute_89"), ("89", None)])
def test_the_twin_is_built_by_the_engines_rule(monkeypatch, card, target):
    def loader(source, options, want):
        raise _Built(want, "tempo_f32_stage_a_ad_p0_df3" in source, "-DSEDI_BLOCK=128" in options)

    def direct(*a, **k):
        raise AssertionError("compiled for the card, not by the engine's rule")

    fake = SimpleNamespace(
        float32=np.float32, RawModule=direct,
        cuda=SimpleNamespace(nvrtc=SimpleNamespace(getVersion=lambda: (12, 9)),
                             Device=lambda: SimpleNamespace(compute_capability=card)))
    monkeypatch.setattr(F, "cp", fake)
    monkeypatch.setattr(F, "load_twin_module", loader, raising=False)
    with pytest.raises(_Built) as built:
        F.ZeroTapeTempoTwin(SimpleNamespace(blob=np.zeros(1, np.float32)), 59)
    assert built.value.args == (target, True, True)

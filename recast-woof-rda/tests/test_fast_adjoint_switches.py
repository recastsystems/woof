"""The experimental fast-adjoint switches: off unless asked for, and only the reversed step's record changes."""
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

T = pytest.importorskip("woof_rda.engines.fourdvar.tuned_compiled_model")


@dataclass(frozen=True)
class _Cfg:
    config_number_of_sub_steps: int = 4
    config_dynamics_split_steps: int = 3

    def validate(self, **_):
        if self.config_number_of_sub_steps < 1:
            raise ValueError("substeps")


class _Drv:
    validated = []

    def __init__(self):
        self.config = _Cfg()
        self.configuration, self.configuration_sha256 = "payload-4", "sha-4"
        self.evidence, self.authority_ruler, self.authority_ruler_sha256 = "ev", None, None

    @staticmethod
    def _validate_config(cfg):
        _Drv.validated.append(cfg.config_number_of_sub_steps)


def _admit(cfg, ruler, fingerprint):
    n = cfg.config_number_of_sub_steps
    return (f"payload-{n}", f"sha-{n}", "ev", None, None)


def _model(n_ad, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(T, "_resolve_cuda_receipt_provenance", _admit)
    m = object.__new__(T.TunedCompiledHrrrv5Model)
    m.dycore = _Drv()
    m.ad_acoustic_sub_steps = n_ad
    seen = []

    def as_run(pre, diab, xbar, *, step_idx=0):
        d = m.dycore
        seen.append((d.config.config_number_of_sub_steps, d.configuration, d.configuration_sha256))
        if pre == "fail":
            raise RuntimeError("record failed")
        return "out", step_idx

    m._dynamics_ad_step_as_run = as_run
    return m, seen


def test_substeps_unset_is_the_exact_adjoint(monkeypatch):
    monkeypatch.delenv("WOOF_RDA_AD_ACOUSTIC_SUBSTEPS", raising=False)
    assert T._fast_ad_substeps() is None
    m, seen = _model(None)
    assert T.TunedCompiledHrrrv5Model._dynamics_ad_step(m, "pre", None, {}, step_idx=3) == ("out", 3)
    assert seen == [(4, "payload-4", "sha-4")] and m.dycore.config.config_number_of_sub_steps == 4


def test_substeps_change_only_the_reversed_step(monkeypatch):
    monkeypatch.setenv("WOOF_RDA_AD_ACOUSTIC_SUBSTEPS", "2")
    assert T._fast_ad_substeps() == 2
    m, seen = _model(2, monkeypatch)
    cfg = m.dycore.config
    for k in (5, 4):
        assert T.TunedCompiledHrrrv5Model._dynamics_ad_step(m, "pre", None, {}, step_idx=k) == ("out", k)
    # the record ran on an admitted config of its own, and the forecast's config and admission came back
    assert seen == [(2, "payload-2", "sha-2")] * 2
    assert m.dycore.config is cfg and (m.dycore.configuration, m.dycore.configuration_sha256) == ("payload-4", "sha-4")
    assert m._ad_admission_cache[3].config_number_of_sub_steps == 2


def test_the_forecast_config_comes_back_when_the_record_fails(monkeypatch):
    m, seen = _model(2, monkeypatch)
    cfg = m.dycore.config
    with pytest.raises(RuntimeError):
        T.TunedCompiledHrrrv5Model._dynamics_ad_step(m, "fail", None, {})
    assert seen == [(2, "payload-2", "sha-2")] and m.dycore.config is cfg and m.dycore.configuration == "payload-4"


def test_a_linked_authority_driver_is_refused(monkeypatch):
    m, seen = _model(2, monkeypatch)
    m.dycore.authority_ruler = object()
    with pytest.raises(RuntimeError, match="linked authority ruler"):
        T.TunedCompiledHrrrv5Model._dynamics_ad_step(m, "pre", None, {})
    assert seen == []


def test_the_admission_uses_the_real_driver_payload():
    from woof.hex.cuda_driver import _resolve_cuda_receipt_provenance, cuda_configuration_payload
    assert T._resolve_cuda_receipt_provenance is _resolve_cuda_receipt_provenance
    assert callable(cuda_configuration_payload)


@pytest.mark.parametrize("raw", ["0", "-2"])
def test_substeps_must_be_positive(monkeypatch, raw):
    monkeypatch.setenv("WOOF_RDA_AD_ACOUSTIC_SUBSTEPS", raw)
    with pytest.raises(ValueError):
        T._fast_ad_substeps()


@pytest.mark.parametrize("raw,on", [("", False), ("0", False), ("1", True), ("on", True)])
def test_frozen_limiter_switch(monkeypatch, raw, on):
    monkeypatch.setenv("WOOF_RDA_AD_FREEZE_FCT", raw)
    assert T._fast_ad_flag("WOOF_RDA_AD_FREEZE_FCT") is on

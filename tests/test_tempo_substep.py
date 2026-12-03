"""TEMPO over a long model step on the column route (woof.core.tempo_substep): experimental, opt-in.

Without a word (RunConfig tempo_sedi_semi -1, tempo_inner_seconds 0, the defaults) every model step makes the
one explicit TEMPO call it always made, whatever the step.  tempo_sedi_semi = 1 turns on the semi-Lagrangian
sedimentation (kernel flag 2: rain, graupel, hail, snow, ice) and max(nint(dt / 300), 1) calls, the GFS physics
driver's count; tempo_inner_seconds above 0 with the explicit sedimentation makes ceil(dt / inner) calls of
dt / n, the state carried in place, surface amounts summed, hail maxima folded, reflectivity on the last call.

Breakage these tests prevent: the opt-in leaking into the default (a step above 150 s sub-cycled or given the
semi-Lagrangian sedimentation with no word given, or the module publishing the long-step identity or a default
inner step that makes the hex door retire its 150 s TEMPO cap or hand the engine an inner step nobody asked
for), and the sub-cycled arithmetic dropping or double counting surface precipitation or forming reflectivity
before the last call."""
import dataclasses

import numpy as np
import pytest

import woof.core.tempo_substep as tempo_substep
from woof.core.tempo_substep import (DEFAULT_DECFL, EXPLICIT_LONGEST_SECONDS, INNER_WORD, SEMI_INNER_SECONDS,
                                      SEMI_KERNEL_FLAG, SEMI_LAGRANGIAN_IDENTITY, decfl, inner_seconds,
                                      sedi_semi_flag, substep_count)


@dataclasses.dataclass
class _Cfg:
    tempo_inner_seconds: float = 0.0
    tempo_sedi_semi: int = -1
    tempo_decfl: int = 0


def test_constants():
    assert (EXPLICIT_LONGEST_SECONDS, SEMI_INNER_SECONDS, DEFAULT_DECFL, SEMI_KERNEL_FLAG) == (150.0, 300.0, 10, 2)
    assert SEMI_LAGRANGIAN_IDENTITY == "tempo-arwen-column-semi-lagrangian-v1"
    assert INNER_WORD == "tempo_inner_seconds"
    assert decfl(_Cfg()) == 10 and decfl(_Cfg(tempo_decfl=4)) == 4 and decfl(None) == 10


@pytest.mark.parametrize("dt", [1.0, 20.0, 90.0, 150.0, 151.0, 300.0, 360.0, 600.0, 720.0, 1200.0])
def test_default_is_one_explicit_call_a_step_whatever_the_step(dt):
    assert substep_count(dt, cfg=_Cfg()) == 1
    assert substep_count(dt, cfg=None) == 1
    assert sedi_semi_flag(dt, _Cfg()) == 0 and sedi_semi_flag(dt, None) == 0
    assert sedi_semi_flag(dt, _Cfg(tempo_sedi_semi=0)) == 0
    assert substep_count(dt, cfg=_Cfg(tempo_sedi_semi=0)) == 1
    assert inner_seconds(_Cfg()) is None and inner_seconds(None) is None


def test_the_module_publishes_no_default_on_names():
    # A hex door that finds either name treats the engine as sub-cycling by default (it retires the
    # 150 s cap on LONG_STEP_IDENTITY and passes its table step above DEFAULT_INNER_SECONDS).
    for name in ("LONG_STEP_IDENTITY", "DEFAULT_INNER_SECONDS", "SUBSTEP_WORD", "SUBSTEP_IDENTITY"):
        assert not hasattr(tempo_substep, name), name


def test_no_environment_word_turns_it_on(monkeypatch):
    monkeypatch.setenv("WOOF_TEMPO_SUBSTEP_SECONDS", "120")
    assert substep_count(360.0, cfg=_Cfg()) == 1
    assert sedi_semi_flag(360.0, _Cfg()) == 0


@pytest.mark.parametrize("dt,calls", [(20.0, 1), (150.0, 1), (151.0, 1), (300.0, 1), (360.0, 1), (449.0, 1),
                                      (450.0, 2), (600.0, 2), (720.0, 2), (1200.0, 4)])
def test_semi_lagrangian_word_one_call_per_inner_step(dt, calls):
    cfg = _Cfg(tempo_sedi_semi=1)
    assert sedi_semi_flag(dt, cfg) == SEMI_KERNEL_FLAG
    assert inner_seconds(cfg, semi=True) == 300.0
    assert substep_count(dt, cfg=cfg) == calls


def test_semi_lagrangian_word_with_its_own_inner_step():
    assert substep_count(720.0, cfg=_Cfg(180.0, tempo_sedi_semi=1)) == 4
    assert substep_count(60.0, cfg=_Cfg(tempo_sedi_semi=1)) == 1


@pytest.mark.parametrize("dt,calls", [(20.0, 1), (150.0, 1), (151.0, 2), (300.0, 2), (360.0, 3),
                                      (600.0, 4), (720.0, 5), (1200.0, 8)])
def test_inner_word_explicit_count_is_ceiling(dt, calls):
    assert substep_count(dt, cfg=_Cfg(150.0)) == calls
    assert substep_count(dt, cfg=_Cfg(150.0, tempo_sedi_semi=0)) == calls


def test_inner_word_other_inner_steps():
    assert substep_count(360.0, cfg=_Cfg(90.0)) == 4
    assert substep_count(360.0, cfg=_Cfg(120.0)) == 3
    assert substep_count(360.0, cfg=_Cfg(360.0)) == 1
    assert substep_count(360.0, cfg=_Cfg(400.0)) == 1
    assert substep_count(360.0, seconds=60.0, cfg=_Cfg(90.0)) == 6
    assert substep_count(360.0, seconds=60.0, cfg=_Cfg()) == 6


@pytest.mark.parametrize("raw", [-5.0, float("nan"), float("inf"), 0.0])
def test_bad_explicit_seconds_refused(raw):
    with pytest.raises(ValueError):
        substep_count(360.0, seconds=raw)


def test_runconfig_fields_default_and_validation():
    from woof.config import RunConfig, validate_run_config
    field = RunConfig.__dataclass_fields__["tempo_inner_seconds"]
    assert field.default == 0.0 and field.kw_only
    assert RunConfig.__dataclass_fields__["tempo_sedi_semi"].default == -1
    assert RunConfig.__dataclass_fields__["tempo_decfl"].default == 0
    base = dict(nx=8, ny=8, nz=10, dx=3000.0, dy=3000.0, ztop=20000.0, dt=360.0, run_seconds=3600.0, moist=True)
    tempo = RunConfig(**base, mp_physics=900)
    assert tempo.tempo_inner_seconds == 0.0
    validate_run_config(dataclasses.replace(tempo, tempo_inner_seconds=90.0))
    validate_run_config(dataclasses.replace(tempo, tempo_sedi_semi=0, tempo_decfl=4))
    validate_run_config(dataclasses.replace(tempo, tempo_sedi_semi=1))
    for bad in (-1.0, float("nan"), float("inf"), "90", True):
        with pytest.raises(ValueError, match="tempo_inner_seconds"):
            validate_run_config(dataclasses.replace(tempo, tempo_inner_seconds=bad))
    for bad in (2, -2, True, 1.0, "1"):
        with pytest.raises(ValueError, match="tempo_sedi_semi"):
            validate_run_config(dataclasses.replace(tempo, tempo_sedi_semi=bad))
    for bad in (-1, 2.5, True, "10"):
        with pytest.raises(ValueError, match="tempo_decfl"):
            validate_run_config(dataclasses.replace(tempo, tempo_decfl=bad))
    with pytest.raises(ValueError, match="does not execute TEMPO"):
        validate_run_config(dataclasses.replace(RunConfig(**base, mp_physics=8), tempo_inner_seconds=90.0))
    with pytest.raises(ValueError, match="does not execute TEMPO"):
        validate_run_config(dataclasses.replace(RunConfig(**base, mp_physics=8), tempo_sedi_semi=1))


class _FakeRuntime:
    """Records each call; adds 1 mm of rain and sets a hail maximum per call."""

    def __init__(self):
        self.calls = []

    def step(self, fields, dt, cfg, **kwargs):
        self.calls.append((dt, cfg.refl10cm, kwargs.get("refl_out"), cfg.semi_sedi, cfg.semi_sedi_decfl))
        fields["t"] += 1.0
        sfc = {k: np.zeros(2) for k in ("rain_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip",
                                         "graupel_liquid_equiv_precip", "frz_rain_precip", "frozen_fraction",
                                         "max_hail_diameter_sfc", "max_hail_diameter_column")}
        sfc["rain_precip"] += 1.0
        sfc["snow_liquid_equiv_precip"] += 0.5
        sfc["max_hail_diameter_sfc"] += len(self.calls)
        sfc["max_hail_diameter_column"] += 10.0 - len(self.calls)
        return {"surface": sfc, "column": {"n": len(self.calls)}}


def test_substepped_sums_amounts_keeps_last_reflectivity(monkeypatch):
    import woof.core.tempo as tempo
    from woof.core.tempo_runtime import TempoConfig
    monkeypatch.setattr(tempo, "cp", np)
    rt = _FakeRuntime()
    fields = {"t": np.zeros(3)}
    refl = object()
    out = tempo._substepped(rt, fields, 360.0, 3, TempoConfig(refl10cm=True), None, None, None, None,
                            {"refl_out": refl, "skip_coldiag": True})
    assert [c[0] for c in rt.calls] == [120.0, 120.0, 120.0]
    assert [c[1] for c in rt.calls] == [False, False, True]
    assert [c[2] for c in rt.calls] == [None, None, refl]
    assert np.all(fields["t"] == 3.0)
    assert np.all(out["surface"]["rain_precip"] == 3.0)
    assert np.all(out["surface"]["snow_liquid_equiv_precip"] == 1.5)
    assert np.all(out["surface"]["max_hail_diameter_sfc"] == 3.0)
    assert np.all(out["surface"]["max_hail_diameter_column"] == 9.0)
    assert out["column"] == {"n": 3}


def test_substepped_keeps_the_sedimentation(monkeypatch):
    import woof.core.tempo as tempo
    from woof.core.tempo_runtime import TempoConfig
    monkeypatch.setattr(tempo, "cp", np)
    rt = _FakeRuntime()
    fields = {"t": np.zeros(3)}
    out = tempo._substepped(rt, fields, 720.0, 2, TempoConfig(refl10cm=True, semi_sedi=2, semi_sedi_decfl=10),
                            None, None, None, None, {"refl_out": None, "skip_coldiag": True})
    assert [c[0] for c in rt.calls] == [360.0, 360.0]
    assert [c[3:] for c in rt.calls] == [(2, 10), (2, 10)]
    assert np.all(out["surface"]["rain_precip"] == 2.0)


def test_apply_reads_the_step_and_the_sedimentation_from_runconfig():
    # tempo.apply asks substep_count and sedi_semi_flag with the run's cfg, so a word is read, and its one-call
    # branch passes the whole step.
    import inspect
    import woof.core.tempo as tempo
    source = inspect.getsource(tempo.apply)
    assert "substep_count(float(dt), cfg=cfg)" in source
    assert "sedi_semi_flag(float(dt), cfg)" in source
    assert "semi_sedi_decfl=_decfl(cfg) if semi else 0" in source
    assert "sub_dt = float(dt) / n_sub" in source


def test_ctx_carries_decfl_in_the_old_pad():
    pytest.importorskip("cupy")
    from woof.core import tempo_runtime as tr
    for version in ("v3.0.3", "v3.2.5"):
        names = tr.ctx_dtype(version).names
        assert names[-2:] == ("rain_snow_closed_flag", "semi_sedi_decfl")
        assert tr.ctx_dtype(version).itemsize % 8 == 0

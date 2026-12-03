"""GFS v17's TEMPO defaults (tempo_profile "gfs_v17", a runtime with host_constants "gfs").

* The fused binary32 kernel (woof.core.tempo_gfs_fast) is GFS v17's default in fast numerics;
  WOOF_TEMPO_GFS_FAST=0 keeps the unfused binary32 column.  No other runtime takes it unless asked.
* GFS v17's TEMPO runs TEMPO's upstream depletion limiters in both numerics modes, as NOAA's GFS v17
  does; woof's closed limiters stay the fast-numerics default of every other TEMPO run.

Breakage the limiter half prevents: with the closed limiter the lowest level's whole sedimentation flux
reaches the ground, so about 1e-13 m of snow fell on ~700 of 2,048 dry real 60 km columns where NOAA's
Fortran drops none, and the frozen fraction read 0.99 for 0.
"""
import numpy as np
import pytest

from woof.core import tempo_runtime as trt


def test_fused_kernel_is_the_gfs_default_and_only_the_gfs_default(monkeypatch):
    monkeypatch.delenv("WOOF_TEMPO_GFS_FAST", raising=False)
    assert trt.gfs_fast_selected("gfs") is True
    assert trt.gfs_fast_selected("tempo") is False
    monkeypatch.setenv("WOOF_TEMPO_GFS_FAST", "")
    assert trt.gfs_fast_selected("gfs") is True
    assert trt.gfs_fast_selected("tempo") is False
    monkeypatch.setenv("WOOF_TEMPO_GFS_FAST", "0")
    assert trt.gfs_fast_selected("gfs") is False
    assert trt.gfs_fast_selected("tempo") is False
    monkeypatch.setenv("WOOF_TEMPO_GFS_FAST", "1")
    assert trt.gfs_fast_selected("gfs") is True
    assert trt.gfs_fast_selected("tempo") is True


@pytest.mark.parametrize("mode", ["fast", "strict"])
def test_gfs_tempo_runs_upstream_limiters_unless_named(monkeypatch, mode):
    from woof import numerics
    monkeypatch.setattr(numerics, "mode", lambda: mode)
    assert trt.rain_snow_limiter(None, "gfs") == "upstream"
    assert trt.rain_snow_limiter("auto", "gfs") == "upstream"
    assert trt.rain_snow_limiter("closed", "gfs") == "closed"
    assert trt.rain_snow_limiter("closed-reclosure", "gfs") == "closed-reclosure"
    # every other TEMPO run keeps its default
    assert trt.rain_snow_limiter(None) == ("closed" if mode == "fast" else "upstream")
    assert trt.rain_snow_limiter("auto", "tempo") == ("closed" if mode == "fast" else "upstream")


def test_the_runtime_and_the_gfs_slot_use_the_profile_rules():
    import inspect
    from woof.core.gfs_v17_bind import GfsV17Bindings
    step = inspect.getsource(trt.TempoRuntime.step)
    assert "rain_snow_limiter(cfg.rain_snow_limiter, self.host_constants)" in step
    assert "gfs_fast_selected(self.host_constants)" in step
    assert '"WOOF_TEMPO_GFS_FAST", "0"' not in step
    slot = inspect.getsource(GfsV17Bindings.mp_tempo)
    assert 'rain_snow_limiter="upstream"' in slot
    assert '"closed"' not in slot


def _trace_snow_columns(cp, nz=55, ncol=64):
    """Dry, ice-saturated, below-freezing columns with a trace of snow (1e-10 kg/kg, between TEMPO's r1 and
    low_limit_mass_for_precip in mass content) in the lowest two levels and nothing else falling."""
    z = np.linspace(20.0, 18000.0, nz)
    t = np.maximum(268.0 - 0.0065 * z, 210.0)
    p = 100000.0 * np.exp(-z / 7600.0)
    es_i = 611.2 * np.exp(22.46 * (t - 273.16) / (t - 0.53))
    qv = 0.622 * es_i / (p - es_i)
    exner = (p / 100000.0) ** (287.05 / 1004.6)
    theta = t / exner
    host = {"t": theta, "p": p, "qv": qv, "dz": np.gradient(z)}
    qs = np.zeros(nz)
    qs[:2] = 1.0e-10
    host["qs"] = qs
    fields = {}
    for name in trt.STATE_FIELDS:
        col = host.get(name, np.zeros(nz))
        fields[name] = cp.asarray(np.ascontiguousarray(
            np.repeat(col[:, None], ncol, axis=1)[:, None, :].astype(np.float32)))
    pii = cp.asarray(np.ascontiguousarray(np.repeat(exner[:, None], ncol, axis=1)[:, None, :].astype(np.float32)))
    return fields, pii


@pytest.mark.gpu
@pytest.mark.parametrize("fused", ["", "0"])
def test_gfs_trace_snow_stays_aloft_as_in_noaa_tempo(monkeypatch, fused):
    cp = pytest.importorskip("cupy")
    from woof import numerics
    from woof.tempo_assets import ensure_tempo_tables
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.setenv("WOOF_TEMPO_GFS_FAST", fused)
    nz, ncol = 55, 64
    rt = trt.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=nz, hailaware=False, version="v3.2.5",
                          host_constants="gfs")
    assert rt.fast_float

    def run(limiter):
        fields, pii = _trace_snow_columns(cp, nz, ncol)
        cfg = trt.TempoConfig(aerosolaware=False, hailaware=False, hailhyperaware=False, semi_sedi=1,
                              refl10cm=False, rain_snow_limiter=limiter)
        rt.first_call = True
        out = rt.step(fields, 360.0, cfg, exner=pii, skip_coldiag=True)
        s = {k: cp.asnumpy(v) for k, v in out["surface"].items()}
        return s, rt.limiter

    sfc, limiter = run(None)
    assert limiter == "upstream"
    assert (rt._gfs_fast_mod is not None) == (fused != "0")
    assert np.all(sfc["snow_liquid_equiv_precip"] == 0.0)
    assert np.all(sfc["frozen_fraction"] == 0.0)
    if fused == "0":
        # the cause, on the unfused column: the closed limiter books the trace to the ground
        closed, _ = run("closed")
        assert np.all(closed["snow_liquid_equiv_precip"] > 0.0)
        assert np.all(closed["frozen_fraction"] > 0.5)


@pytest.mark.gpu
def test_other_tempo_runs_never_take_the_fused_kernel_by_default(monkeypatch):
    cp = pytest.importorskip("cupy")
    from woof import numerics
    from woof.tempo_assets import ensure_tempo_tables
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.delenv("WOOF_TEMPO_GFS_FAST", raising=False)
    nz, ncol = 55, 64
    rt = trt.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=nz, hailaware=False, version="v3.2.5")
    fields, pii = _trace_snow_columns(cp, nz, ncol)
    cfg = trt.TempoConfig(aerosolaware=False, hailaware=False, hailhyperaware=False, semi_sedi=1, refl10cm=False)
    rt.step(fields, 360.0, cfg, exner=pii, skip_coldiag=True)
    assert rt._gfs_fast_mod is None
    assert rt.limiter == "closed"

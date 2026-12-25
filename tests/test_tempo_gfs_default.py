"""GFS v17's TEMPO defaults (tempo_profile "gfs_v17", a runtime with host_constants "gfs").

* The fused binary32 kernel (woof.core.tempo_gfs_fast) is GFS v17's default in fast numerics;
  WOOF_TEMPO_GFS_FAST=0 keeps the unfused binary32 column.  No other runtime takes it unless asked.
* GFS v17's TEMPO runs woof's closed limiter in fast numerics, as every other TEMPO run does, and NOAA's
  own in strict numerics.  NOAA's makes 2 % of the explicit precipitation from nothing in each 360 s call.

Breakage the ground rule prevents: were the lowest level's whole sedimentation flux booked at the ground, as
the closed limiter does elsewhere, about 1e-13 m of snow would fall on ~700 of 2,048 dry real 60 km columns
where NOAA's Fortran drops none, and the frozen fraction would read 0.99 for 0.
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


@pytest.mark.parametrize("host", ["gfs", "tempo"])
@pytest.mark.parametrize("mode", ["fast", "strict"])
def test_the_limiter_is_closed_in_fast_numerics_and_noaas_in_strict(monkeypatch, mode, host):
    """The breakage: until 3.0.20 GFS v17 ran NOAA's limiter in fast numerics too, and each 360 s call made 2 % of the
    explicit precipitation from nothing (2,048 real 60 km columns)."""
    from woof import numerics
    monkeypatch.setattr(numerics, "mode", lambda: mode)
    default = "closed" if mode == "fast" else "upstream"
    assert trt.rain_snow_limiter(None, host) == trt.rain_snow_limiter("auto", host) == default
    for named in ("closed", "closed-reclosure", "upstream"):
        assert trt.rain_snow_limiter(named, host) == named


def test_the_runtime_and_the_gfs_slot_use_the_profile_rules():
    import inspect
    from woof.core.gfs_v17_bind import GfsV17Bindings
    step = inspect.getsource(trt.TempoRuntime.step)
    assert "rain_snow_limiter(cfg.rain_snow_limiter, self.host_constants)" in step
    assert "closed_flag(self.limiter, self.host_constants)" in step
    assert "gfs_fast_selected(self.host_constants)" in step
    assert '"WOOF_TEMPO_GFS_FAST", "0"' not in step
    slot = inspect.getsource(GfsV17Bindings.mp_tempo)
    assert 'rain_snow_limiter="upstream" if self.numerics == "strict" else None' in slot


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

    for named, ran in ((None, "closed"), ("upstream", "upstream")):
        sfc, limiter = run(named)
        assert limiter == ran
        assert (rt._gfs_fast_mod is not None) == (fused != "0")
        assert np.all(sfc["snow_liquid_equiv_precip"] == 0.0), ran
        assert np.all(sfc["frozen_fraction"] == 0.0), ran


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


class _Columns:
    """The two things sea_droplets_mask reads of a state: its shape and its scratch."""

    def __init__(self, nz, ny, nx):
        self.p = np.zeros((nz, ny, nx), np.float32)

    def scratch(self, shape, slot, dtype=None):
        return np.full(shape, np.nan, np.float32)


def test_the_cloud_over_sea_takes_the_sea_droplet_number(monkeypatch):
    """The breakage: NOAA's driver passes TEMPO no land mask, so sea cloud held twice its droplets, rained late and
    built up; at 60 km the sea's cloud water reached two to three times ERA5's in three days."""
    from woof.core import regional_speed, tempo
    fields = {"xland": np.array([[1.0, 2.0, 2.0, 1.0]], np.float32), "xice": np.array([[0.0, 0.0, 1.0, 0.5]], np.float32)}
    state = _Columns(5, 1, 4)
    monkeypatch.delenv(tempo.SEA_DROPLETS_ENV, raising=False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    np.testing.assert_array_equal(tempo.sea_droplets_mask(state, fields), [[1.0, 0.0, 0.0, 0.0]])
    assert tempo.sea_droplets_mask(state, {}) is None                       # no mask, NOAA's one number
    monkeypatch.setenv(tempo.SEA_DROPLETS_ENV, "0")
    assert tempo.sea_droplets_mask(state, fields) is None
    assert regional_speed.switches_set({tempo.SEA_DROPLETS_ENV: "0"}) == {tempo.SEA_DROPLETS_ENV: "0"}
    monkeypatch.delenv(tempo.SEA_DROPLETS_ENV)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)  # the derivative holds one number
    assert tempo.sea_droplets_mask(state, fields) is None
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    assert tempo.sea_droplets_mask(state, fields) is None


def _warm_cloud_columns(ncol=64, nz=55):
    """A saturated warm cloud of 0.6 g/kg between about 700 and 1500 m, nothing falling."""
    z = np.linspace(20.0, 18000.0, nz)
    t = np.maximum(290.0 - 0.0065 * z, 210.0)
    p = 100000.0 * np.exp(-z / 7600.0)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    cloudy = (z > 600.0) & (z < 1500.0)
    host = {"p": p, "qv": 0.622 * es / (p - es) * np.where(cloudy, 1.0, 0.5), "dz": np.gradient(z),
            "qc": np.where(cloudy, 6.0e-4, 0.0)}
    exner = (p / 100000.0) ** (287.05 / 1004.6)
    host["t"] = t / exner
    return host, exner


@pytest.mark.gpu
def test_a_checkpoint_knows_the_droplet_mask():
    """The breakage: a scratch array the checkpoint does not know stops a gfs_v17 run at its first checkpoint."""
    from woof.io.restart import classify_scratch_slot

    assert classify_scratch_slot("mp_tempo_land") == classify_scratch_slot("mp_tempo_absent_nc")


def test_sea_columns_rain_out_sooner_and_land_columns_keep_their_bits(monkeypatch):
    cp = pytest.importorskip("cupy")
    from woof import numerics
    from woof.tempo_assets import ensure_tempo_tables
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    monkeypatch.delenv("WOOF_TEMPO_GFS_FAST", raising=False)
    nz, ncol = 55, 64
    host, exner = _warm_cloud_columns(ncol, nz)
    up = lambda col: cp.asarray(np.ascontiguousarray(np.repeat(col[:, None], ncol, 1)[:, None, :].astype(np.float32)))
    rt = trt.TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=nz, hailaware=False, version="v3.2.5",
                          host_constants="gfs")
    cfg = trt.TempoConfig(aerosolaware=False, hailaware=False, hailhyperaware=False, semi_sedi=1, refl10cm=False)

    def run(land):
        fields = {n: up(host.get(n, np.zeros(nz))) for n in trt.STATE_FIELDS}
        rt.first_call, rain = True, 0.0
        for _ in range(5):
            out = rt.step(fields, 360.0, cfg, exner=up(exner), skip_coldiag=True, land=land)
            rain = rain + out["surface"]["rain_precip"]
        return {n: cp.asnumpy(fields[n])[:, 0] for n in trt.UPDATED_FIELDS}, cp.asnumpy(rain).ravel()

    mask = np.ones((1, ncol), np.float32)
    mask[0, ncol // 2:] = 0.0
    one, rain_one = run(None)
    two, rain_two = run(cp.asarray(mask))
    assert rt._gfs_fast_mod is not None
    half = ncol // 2
    for name in one:
        np.testing.assert_array_equal(two[name][:, :half], one[name][:, :half], err_msg=name)
    np.testing.assert_array_equal(rain_two[:half], rain_one[:half])
    cloud = two["qc"].sum(0)
    assert cloud[-1] < 0.95 * cloud[0]          # half an hour of drizzle from 0.6 g/kg: 9 % less water over sea
    assert rain_two[-1] > rain_two[0]
    with pytest.raises(ValueError, match="land mask"):
        run(cp.zeros((1, ncol - 1), cp.float32))

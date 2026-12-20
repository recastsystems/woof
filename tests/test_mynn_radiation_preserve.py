"""EXPERIMENTAL, opt-in (3.0.16): ``GPUWM_MYNN_RADIATION_CLOUD=preserve``.

THE BREAKAGE the switch addresses: after the first step WRF's MYNN merge
(module_radiation_driver.F:1403-1429) and NOAA WRF 3.9's gsd_41 merge set
radiation's cloud fraction to CLDFRA_BL in every layer, so a layer of
resolved cloud MYNN gives no fraction is radiated as clear sky.  Under
``preserve`` the larger of the two fractions and of each phase's water is
kept.  Off (the default) the merge is the reference's, unchanged: the
existing merge tests (test_mynn_gsd41.py, test_mynn_radiation_coupling.py)
pin that.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

from woof.core import mynn_radiation as mr

F = np.float32


@pytest.fixture(autouse=True)
def _fast_numerics(monkeypatch):
    """The switch is a fast-numerics option; the test process itself runs strict."""
    from woof import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")


def _fields(xp, seed=17, n=4096):
    rng = np.random.default_rng(seed)
    qc = np.where(rng.random(n) < 0.4, F(0.0), rng.random(n).astype(F) * F(4e-4))
    qi = np.where(rng.random(n) < 0.5, F(0.0), rng.random(n).astype(F) * F(5e-5))
    qc_bl = np.where(rng.random(n) < 0.3, F(0.0), rng.random(n).astype(F) * F(1e-3))
    qi_bl = np.where(rng.random(n) < 0.3, F(0.0), rng.random(n).astype(F) * F(1e-4))
    cldfra_bl = np.where(rng.random(n) < 0.4, F(0.0), rng.random(n).astype(F))
    t = (F(230.0) + rng.random(n).astype(F) * F(50.0)).astype(F)
    t[:8] = [254.0, 269.0, 253.9, 269.1, 261.5, 240.0, 275.0, 254.0]
    cldfra = np.where(rng.random(n) < 0.5, F(0.0), rng.random(n).astype(F))
    return [xp.asarray(a) for a in (qc, qi, qc_bl, qi_bl, cldfra_bl, t, cldfra)]


def _merge(version, fields, itimestep=5):
    qc, qi, qc_bl, qi_bl, cldfra_bl, t, cldfra = (a.copy() for a in fields)
    return mr.merge_mynn_bl_clouds(
        qc, qi, cldfra, qc_bl=qc_bl, qi_bl=qi_bl, cldfra_bl=cldfra_bl,
        bl_pbl_physics=5, icloud_bl=1, itimestep=itimestep,
        bl_mynn_version=version, temperature=t)


def test_the_switch_reads_wrf_by_default_and_refuses_other_words(monkeypatch):
    monkeypatch.delenv(mr.RADIATION_CLOUD_ENV, raising=False)
    assert mr.preserve_resolved_cloud() is False
    monkeypatch.setenv(mr.RADIATION_CLOUD_ENV, "wrf")
    assert mr.preserve_resolved_cloud() is False
    monkeypatch.setenv(mr.RADIATION_CLOUD_ENV, "Preserve")
    assert mr.preserve_resolved_cloud() is True
    monkeypatch.setenv(mr.RADIATION_CLOUD_ENV, "keep")
    with pytest.raises(ValueError, match="wrf' or 'preserve"):
        mr.preserve_resolved_cloud()


@pytest.mark.parametrize("version", ["wrf_461", "gsd_41"])
def test_the_reference_merge_radiates_resolved_cloud_as_clear_and_preserve_does_not(monkeypatch, version):
    """A resolved deck (qc 2e-4, qi 1e-5) in a layer MYNN gives no fraction."""
    qc, qi = np.array([2e-4], F), np.array([1e-5], F)
    zero = np.zeros(1, F)
    fields = [qc, qi, zero, zero, zero, np.array([260.0], F), np.array([1.0], F)]
    monkeypatch.delenv(mr.RADIATION_CLOUD_ENV, raising=False)
    oqc, oqi, ocf = _merge(version, fields)
    assert oqc[0] == qc[0] and oqi[0] == qi[0] and ocf[0] == 0.0     # the breakage
    monkeypatch.setenv(mr.RADIATION_CLOUD_ENV, "preserve")
    oqc, oqi, ocf = _merge(version, fields)
    assert oqc[0] == qc[0] and oqi[0] == qi[0] and ocf[0] == 1.0
    # A resolved fraction of 0 (cal_cldfra1 below its 1 % cut) with water: filled.
    fields[6] = np.zeros(1, F)
    oqc, oqi, ocf = _merge(version, fields)
    assert ocf[0] == 1.0


@pytest.mark.parametrize("version", ["wrf_461", "gsd_41"])
def test_preserve_takes_the_larger_water_and_fraction_per_layer(monkeypatch, version):
    monkeypatch.setenv(mr.RADIATION_CLOUD_ENV, "preserve")
    fields = _fields(np)
    qc, qi, qc_bl, qi_bl, cldfra_bl, t, cldfra = fields
    oqc, oqi, ocf = _merge(version, fields)
    if version == "gsd_41":
        a = np.where(t <= F(254), F(0), np.where(t >= F(269), F(1), (t - F(254)) / F(15))).astype(F)
        w = (qc_bl * cldfra_bl).astype(F)
        ml, mi = (w * a).astype(F), (w * (F(1) - a)).astype(F)
    else:
        ml, mi = qc_bl, qi_bl
    assert np.array_equal(oqc, np.maximum(qc, ml))
    assert np.array_equal(oqi, np.maximum(qi, mi))
    f = np.maximum(cldfra, cldfra_bl)
    assert np.array_equal(ocf, np.where((f == 0) & ((oqc > 0) | (oqi > 0)), F(1), f))
    # Nothing is removed: no layer loses water or fraction.
    assert (oqc >= qc).all() and (oqi >= qi).all() and (ocf >= cldfra).all() and (ocf >= cldfra_bl).all()
    # The supplied masks are the layers whose water MYNN raised.
    monkeypatch.setenv(mr.RADIATION_CLOUD_ENV, "preserve")
    sl, si = mr.mynn_bl_cloud_supplied(qc, qi, qc_bl=qc_bl, qi_bl=qi_bl, cldfra_bl=cldfra_bl,
                                       bl_pbl_physics=5, icloud_bl=1, bl_mynn_version=version,
                                       temperature=t)
    assert np.array_equal(sl, oqc > qc) and np.array_equal(si, oqi > qi)


@requires_gpu
@pytest.mark.parametrize("version", ["wrf_461", "gsd_41"])
def test_the_legacy_adapter_kernel_matches_the_shared_merge(monkeypatch, version):
    """rla_mynn_preserve (legacy RRTMG, solar diagnostics) and the shared merge
    every other coupling calls give the same cloud, bit for bit."""
    import cupy as cp
    from woof.core.rrtmg_legacy import _adapter_kernel
    monkeypatch.setenv(mr.RADIATION_CLOUD_ENV, "preserve")
    host = _fields(np, seed=23)
    qc, qi, qc_bl, qi_bl, cldfra_bl, t, cldfra = (cp.asarray(a.copy()) for a in host)
    re_c = cp.full(qc.shape, 9.0, cp.float32)
    re_i = cp.full(qc.shape, 30.0, cp.float32)
    n = qc.size
    _adapter_kernel("rla_mynn_preserve")(
        ((n + 127) // 128,), (128,),
        (np.int64(n), qc, qi, qc_bl, qi_bl, cldfra_bl, t, np.int32(version == "gsd_41"),
         cldfra, re_c, re_i, np.int32(1)))
    oqc, oqi, ocf = _merge(version, host)
    assert np.array_equal(cp.asnumpy(qc), oqc)
    assert np.array_equal(cp.asnumpy(qi), oqi)
    assert np.array_equal(cp.asnumpy(cldfra), ocf)
    raised_c, raised_i = oqc > host[0], oqi > host[1]
    assert np.array_equal(cp.asnumpy(re_c) == 0, raised_c)
    assert np.array_equal(cp.asnumpy(re_i) == 0, raised_i)


def test_strict_numerics_refuse_the_switch_at_the_door_and_at_the_merge(monkeypatch):
    """A strict run keeps WRF's merge: the switch is refused before anything is prepared."""
    from woof.core import regional_speed
    strict = {"GPUWM_NUMERICS": "strict", mr.RADIATION_CLOUD_ENV: "preserve"}
    with pytest.raises(ValueError, match="GPUWM_MYNN_RADIATION_CLOUD=preserve is refused"):
        regional_speed.door(strict)
    with pytest.raises(ValueError, match="WOOF_MYNN_W30=1 is refused"):
        regional_speed.door({"GPUWM_WRF_EXACT": "1", "WOOF_MYNN_W30": "1"})
    assert regional_speed.switches_set({mr.RADIATION_CLOUD_ENV: "preserve"}) == {mr.RADIATION_CLOUD_ENV: "preserve"}
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    monkeypatch.setenv(mr.RADIATION_CLOUD_ENV, "preserve")
    with pytest.raises(ValueError, match="keep WRF's merge"):
        mr.preserve_resolved_cloud()

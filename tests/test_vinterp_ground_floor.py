"""``vinterp_ground_floor`` (the default): below-ground isobaric levels stay out
of an above-ground target's quadratic stencil, and the ground value never makes
it overshoot.

The column is the specified row of a 3 km domain's west edge, 16 Dec 2026
06Z, from IFS open data (15 Dec 12Z +18 h): ground at 892 hPa, the source's
own below-ground extrapolation +11.1 C (1000 hPa) and +6.9 C (925 hPa), its
2 m value +0.5 C, +6.96 C at 850 hPa and +1.53 C at 700 hPa.  real.exe's
lagrange_order = 2 averages a parabola through 925 hPa, the ground and
850 hPa with one through the ground, 850 and 700 hPa; the first sags under
both neighbours (the night ring 1.0-1.9 K under HRRR's analysis at ~50-400 m).
"""

import dataclasses
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof.config import ConfigurationRefused, RunConfig, validate_run_config
from woof.verify.npref import np_wrf_real_vert_interp

K = 273.15
SOURCE_P = np.array([100000.0, 92500.0, 85000.0, 70000.0])
SOURCE_T = np.array([11.09, 6.90, 6.96, 1.53]) + K
GROUND_P, GROUND_T = 89200.0, 0.50 + K
# Nine model levels from 1 to 40 hPa above the ground: four in the linear
# band, five in the quadratic one.
TARGET_P = np.array([89100.0, 88900.0, 88600.0, 88300.0, 87800.0,
                     87300.0, 86700.0, 86000.0, 85200.0])


def _cfg(**changes):
    base = RunConfig(nx=10, ny=10, nz=10, dx=3000.0, dy=3000.0,
                     ztop=20000.0, dt=15.0, run_seconds=60.0)
    return dataclasses.replace(base, **changes)


def _column(ground_floor=False):
    return np_wrf_real_vert_interp(
        SOURCE_T[:, None, None], np.array([[GROUND_T]]),
        SOURCE_P[:, None, None], np.array([[GROUND_P]]),
        TARGET_P[:, None, None], extrap="temperature",
        ground_floor=ground_floor)[:, 0, 0]


def _upper_parabola(pt):
    xs = [math.log(GROUND_P), math.log(85000.0), math.log(70000.0)]
    ys = [GROUND_T, SOURCE_T[2], SOURCE_T[3]]
    xt = math.log(pt)
    x0, x1, x2 = xs
    return (ys[0] * (xt - x1) * (xt - x2) / ((x0 - x1) * (x0 - x2))
            + ys[1] * (xt - x0) * (xt - x2) / ((x1 - x0) * (x1 - x2))
            + ys[2] * (xt - x0) * (xt - x1) / ((x2 - x0) * (x2 - x1)))


def test_key_is_on_by_default_and_typed():
    assert _cfg().vinterp_ground_floor is True
    for bad in (1, "true", None):
        with pytest.raises(ConfigurationRefused, match="vinterp_ground_floor"):
            validate_run_config(_cfg(vinterp_ground_floor=bad))


@pytest.fixture
def fast(monkeypatch):
    import woof.numerics as numerics
    monkeypatch.setattr(numerics, "mode", lambda: "fast")


def _isobaric():
    return np.stack([np.full((2, 3), p, np.float32) for p in SOURCE_P])


def test_strict_numerics_and_exact_mode_keep_real_exes_placement(monkeypatch):
    import woof.numerics as numerics
    from woof.ingest.real import WRF_COLUMN_ASSEMBLY, column_assembly_options, source_column_assembly
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    validate_run_config(_cfg())
    strict = source_column_assembly(_isobaric(), _cfg())
    assert "ground_floor" not in strict and column_assembly_options(strict) == WRF_COLUMN_ASSEMBLY


def test_real_exe_column_sags_and_the_floor_lifts_it():
    wrf = _column()
    floor = _column(ground_floor=True)
    # The linear band (the lowest four levels) is real.exe's either way.
    np.testing.assert_array_equal(floor[:4], wrf[:4])
    # real.exe's averaged pair puts level 5 under both the ground value's
    # line to 850 hPa and the upper parabola: 1.1 K under it here.
    line = GROUND_T + (SOURCE_T[2] - GROUND_T) * (
        math.log(GROUND_P / TARGET_P[4]) / math.log(GROUND_P / 85000.0))
    assert wrf[4] < line - 0.5
    # With the floor every quadratic level is the upper parabola alone,
    # between the ground value and the level above it.
    for k in range(4, len(TARGET_P)):
        held = min(max(_upper_parabola(TARGET_P[k]), GROUND_T), SOURCE_T[2])
        assert floor[k] == pytest.approx(held, abs=1e-9)
    assert floor[4] - wrf[4] > 1.0


#: The coldest column of the 3 km Hokkaido start from IFS open data, 20 Dec
#: 2026 12Z, in shape: the ground 6 hPa under 850 hPa, 2 m air 12 K colder.
COLD_P = np.array([100000.0, 92500.0, 85000.0, 70000.0, 60000.0, 50000.0])
COLD_T = np.array([-2.0, -4.0, -12.0, -20.0, -28.0, -38.0]) + K
COLD_GROUND_P, COLD_GROUND_T = 85650.0, -24.0 + K
COLD_TARGET = np.array([85600.0, 85500.0, 85300.0, 85100.0, 84500.0, 83000.0, 80400.0, 77000.0, 73000.0, 69000.0, 64000.0])


def _cold(ground_floor):
    return np_wrf_real_vert_interp(
        COLD_T[:, None, None], np.array([[COLD_GROUND_T]]), COLD_P[:, None, None], np.array([[COLD_GROUND_P]]),
        COLD_TARGET[:, None, None], extrap="temperature", ground_floor=ground_floor)[:, 0, 0]


def test_no_level_is_colder_than_the_source_values_around_it():
    """The breakage this prevents: false cold air just above mountains, tens of kelvins under anything the source has."""
    wrf, floor = _cold(False), _cold(True)
    log = np.log
    line = np.interp(-log(COLD_TARGET), -log(COLD_P), COLD_T)
    aloft = COLD_TARGET < 84900.0
    assert np.abs(wrf - line)[aloft].max() > 20.0
    assert np.abs(floor - line)[aloft].max() < 4.0
    assert floor.min() >= COLD_T.min() and (floor[:4] == wrf[:4]).all()


#: A valley of the same start, 1 km inland of the Hokkaido range: the model's ground lies 261 m under ECMWF's, whose 2 m
#: air is 8 K colder than the level 6 hPa above it.  Potential temperature, K; the targets are the model's own levels.
VALLEY_P = np.array([100000.0, 92500.0, 85000.0, 70000.0, 60000.0, 50000.0])
VALLEY_TH = np.array([263.9, 265.3, 268.6, 280.3, 287.5, 293.5])
VALLEY_GROUND_P, VALLEY_GROUND_TH = 93063.6, 256.7
VALLEY_TARGET = np.array([96300.0, 96100.0, 95800.0, 95500.0, 95200.0, 94800.0, 94300.0, 93700.0, 93000.0, 92200.0])


def test_a_valley_under_the_sources_ground_takes_no_colder_air_than_the_source_has():
    """The breakage this prevents: a layer 95 m above a valley floor 18 K colder than anything ECMWF has there."""
    def column(floor):
        return np_wrf_real_vert_interp(
            VALLEY_TH[:, None, None], np.array([[VALLEY_GROUND_TH]]), VALLEY_P[:, None, None],
            np.array([[VALLEY_GROUND_P]]), VALLEY_TARGET[:, None, None], ground_floor=floor)[:, 0, 0]
    wrf, floor = column(False), column(True)
    assert wrf.min() < VALLEY_GROUND_TH - 15.0
    assert floor.min() >= VALLEY_GROUND_TH and floor[4:8].max() <= VALLEY_TH[0]
    np.testing.assert_array_equal(floor[:4], wrf[:4])


def test_a_target_whose_parabola_holds_no_ground_value_keeps_real_exe():
    deep_p = np.array([100000.0, 97500.0, 95000.0, 92500.0, 90000.0, 85000.0, 70000.0])
    deep_t = np.array([15.0, 14.0, 9.0, 11.0, 6.9, 6.96, 1.53]) + K
    ground, below = 89200.0, np.array([99000.0, 98000.0, 96000.0, 93600.0])
    args = (deep_t[:, None, None], np.array([[GROUND_T]]), deep_p[:, None, None], np.array([[ground]]),
            below[:, None, None])
    kwargs = dict(extrap="temperature", vboundb=0)
    np.testing.assert_array_equal(
        np_wrf_real_vert_interp(*args, ground_floor=True, **kwargs),
        np_wrf_real_vert_interp(*args, **kwargs))


def test_assembly_receipt_carries_it_on_isobaric_sources_only(fast):
    from woof.ingest.real import (WRF_COLUMN_ASSEMBLY, _assembled_plan,
                                   source_column_assembly)
    iso = np.stack([np.full((2, 3), p, np.float32) for p in SOURCE_P])
    model = iso + np.arange(6, dtype=np.float32).reshape(2, 3)[None] * 10.0

    class Plan:
        def apply(self, field, surface_value, **options):
            return options

    on = source_column_assembly(iso, _cfg(vinterp_ground_floor=True))
    off = source_column_assembly(iso, _cfg(vinterp_ground_floor=False))
    assert on["ground_floor"] is True and "ground_floor" not in off
    assert _assembled_plan(Plan(), on).apply(None, None) == {
        **WRF_COLUMN_ASSEMBLY, "ground_floor": True}
    plain = Plan()
    assert _assembled_plan(plain, off) is plain
    assert "ground_floor" not in source_column_assembly(
        model, _cfg(vinterp_ground_floor=True))


@pytest.mark.parametrize("road", ["columns", "plan"])
def test_the_cpu_bridge_has_the_same_rule(road):
    from woof.ingest.cpu_backend import CpuPreprocessBackend
    try:
        native = CpuPreprocessBackend()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    rng = np.random.default_rng(23)
    ny, nx = 6, 40
    source = np.broadcast_to(COLD_P[:, None, None], (len(COLD_P), ny, nx)).astype(np.float32).copy()
    values = (COLD_T[:, None, None] + rng.normal(0.0, 3.0, source.shape)).astype(np.float32)
    ground = rng.uniform(72000.0, 103000.0, (ny, nx)).astype(np.float32)
    ground_t = (COLD_GROUND_T + rng.normal(0.0, 5.0, (ny, nx))).astype(np.float32)
    target = (ground[None] * np.linspace(1.002, 0.7, 24)[:, None, None]).astype(np.float32)
    for floor in (False, True):
        options = dict(extrap="temperature", ground_floor=floor)
        want = np_wrf_real_vert_interp(values, ground_t, source, ground, target, **options)
        if road == "columns":
            got = native.wrf_vertical_interpolate(values, ground_t, source, ground, target, **options)
        else:
            plan = native.prepare_vertical_geometry(source, ground, target, interp_in_logp=True, force_sfc_in_vinterp=1,
                                                    zap_close_levels=500.0, workers=2)
            if plan is None:
                pytest.skip("this bridge holds no vertical plan")
            got = plan.apply(values, ground_t, source, ground, target, vboundb=4, workers=2, **options)
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-2)


def test_default_drops_out_of_identity_tables():
    from woof.checkpoint_identity import CAMPAIGN_IMPLICIT_RUN_KEYS
    assert CAMPAIGN_IMPLICIT_RUN_KEYS["vinterp_ground_floor"] is True


@requires_gpu
def test_cuda_operator_matches_the_mirror_both_ways():
    import cupy as cp
    from woof.ingest.vert import wrf_vert_interp_gpu
    rng = np.random.default_rng(17)
    ny, nx = 8, 16
    nsource = len(SOURCE_P)
    temp = (SOURCE_T[:, None, None]
            + rng.normal(0.0, 1.5, (nsource, ny, nx))).astype(np.float32)
    ground = rng.uniform(86500.0, 99000.0, (ny, nx)).astype(np.float32)
    sfc_t = (GROUND_T + rng.normal(0.0, 2.0, (ny, nx))).astype(np.float32)
    frac = np.linspace(0.999, 0.83, 12)[:, None, None]
    target = (ground[None] * frac).astype(np.float32)
    source = np.broadcast_to(SOURCE_P[:, None, None],
                             (nsource, ny, nx)).astype(np.float32)
    for floor in (False, True):
        got = cp.asnumpy(wrf_vert_interp_gpu(
            temp, sfc_t, source, ground, target, extrap="temperature",
            ground_floor=floor))
        want = np_wrf_real_vert_interp(
            temp, sfc_t, source, ground, target, extrap="temperature",
            ground_floor=floor)
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-3)
    plain = cp.asnumpy(wrf_vert_interp_gpu(
        temp, sfc_t, source, ground, target, extrap="temperature"))
    floored = cp.asnumpy(wrf_vert_interp_gpu(
        temp, sfc_t, source, ground, target, extrap="temperature",
        ground_floor=True))
    # The default module is untouched: off is real.exe's operator.
    np.testing.assert_array_equal(plain, cp.asnumpy(wrf_vert_interp_gpu(
        temp, sfc_t, source, ground, target, extrap="temperature",
        ground_floor=False)))
    np.testing.assert_array_equal(plain[:4], floored[:4])
    assert np.abs(plain - floored).max() > 0.1


#: vert_interp.cu's file pin (as tests/test_mp8_frozen.py has it).  The rule must not move it.
VERT_INTERP_CU_SHA256 = "09e1d9b24c736440dbb9c9c29191e84eaecbd46825479c44d7294fdee1020a8b"


def test_default_kernel_text_does_not_move():
    """The breakage this prevents: the 3.0.17 build of the key moved
    vert_interp.cu (its rule behind a define in the file), so the default
    module's text, its pins and its first-run image moved with the key off.
    The tier is now the unit's text edited in memory when the key is on."""
    from woof.core import kernels
    from woof.ingest.vert import _WRF_VI_DEFINE, WRF_VERT_INTERP_LEVEL_TIERS
    unit = (Path(kernels.__file__).parent / "vert_interp.cu").read_bytes()
    assert hashlib.sha256(unit).hexdigest() == VERT_INTERP_CU_SHA256
    assert b"isfc" not in unit
    assert "isfc" not in kernels.module_source("vert_interp")
    floor_define = kernels.VINTERP_GROUND_FLOOR_DEFINE
    for tier in WRF_VERT_INTERP_LEVEL_TIERS:
        plain = kernels.module_source_int_defines(
            "vert_interp", ((_WRF_VI_DEFINE, tier),))
        floor = kernels.module_source_int_defines(
            "vert_interp", ((_WRF_VI_DEFINE, tier), (floor_define, 1)))
        assert "isfc" not in plain
        # The tier is the default tier's source, its own define and the
        # edits, and nothing else.
        undone = floor
        for old, new, count in kernels.VINTERP_GROUND_FLOOR_EDITS:
            assert undone.count(new) == count
            undone = undone.replace(new, old)
        head = f"#define {_WRF_VI_DEFINE} {tier}\n"
        assert undone == plain.replace(head, head + f"#define {floor_define} 1\n", 1)


def test_the_floor_tier_is_vert_interps_alone():
    from woof.core import kernels
    with pytest.raises(ValueError, match="no ground-floor form"):
        kernels.module_source_int_defines(
            "advection", ((kernels.VINTERP_GROUND_FLOOR_DEFINE, 1),))


def test_the_floor_kernel_is_its_own_tier_and_off_is_the_default_module(monkeypatch):
    from woof.ingest import vert
    calls = []
    monkeypatch.setattr(vert, "get_kernel", lambda *a: calls.append(("plain",) + a))
    monkeypatch.setattr(vert, "get_kernel_int_defines", lambda *a: calls.append(("tier",) + a))
    first = vert.WRF_VERT_INTERP_LEVEL_TIERS[0]
    vert._wrf_vert_kernel(first)
    vert._wrf_vert_kernel(first, True)
    assert calls[0] == ("plain", "vert_interp", "wrf_real_vertical_interpolate")
    assert calls[1] == ("tier", "vert_interp", "wrf_real_vertical_interpolate",
                        ((vert._WRF_VI_DEFINE, first), ("WRF_VI_GROUND_FLOOR", 1)))

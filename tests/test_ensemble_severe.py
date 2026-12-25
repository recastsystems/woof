"""The ensemble's severe-weather and pressure maps (woof.ensemble.severe).

THE BREAKAGE THIS PREVENTS (20 Dec 2026 list): an ensemble had no CAPE, helicity, shear, tornado parameter, hail,
lightning, sea-level pressure or 500 hPa map, though a single run draws them.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.ensemble import severe
from woof.ensemble.batch_products import (DEFAULT_THRESHOLDS, HOURLY_FIELDS, SEVERE_FIELDS, default_product_requests,
                                           frame_requests, frame_signs, merged_signs)

ROOT = Path(__file__).resolve().parents[1]
G, RD, KAPPA = 9.81, 287.0, 2.0 / 7.0


def _frame(ny=7, nx=9, nz=40):
    """A streamed member's frame: a moist boundary layer under a dry-adiabatic layer with veering, strengthening wind,
    the surface temperature rising to the east and the ground to the north.

    The column is hydrostatic, and as in a WRF frame a layer's pressure is the mean of its two interfaces'; its
    temperature and vapour are the air's where that pressure is (``truth.z``). The levels are the middle column's."""
    # Interfaces crowd toward the ground, to about 16 km.
    z_agl = 16000.0 * (np.linspace(0.0, 1.0, nz + 1) ** 1.6)
    y, x = np.mgrid[0:ny, 0:nx]
    hgt = 60.0 * y
    z_int = hgt[None] + z_agl[:, None, None]
    agl = 0.5 * (z_int[:-1] + z_int[1:]) - hgt[None]
    t2 = 298.0 + 0.8 * x

    def air(h, t2):
        temp = np.where(h < 1000.0, t2 - 0.0095 * h, np.where(h < 11000.0, t2 - 9.5 - 0.0071 * (h - 1000.0), t2 - 80.5))
        return temp, np.where(h < 1200.0, 0.0145, 0.0145 * np.exp(-(h - 1200.0) / 2200.0))
    ps = 100200.0 * np.exp(-G * hgt / (RD * 297.0))
    fine = np.arange(0.0, 16001.0, 2.0)
    middle, vapour = air(fine[:-1, None] + 1.0, t2[:1].ravel()[None])
    lnp = np.concatenate((np.zeros((1, nx)), np.cumsum(
        -9.80665 * 2.0 / (RD * middle * (1.0 + vapour * 461.6 / RD) / (1.0 + vapour)), axis=0)))
    at = np.stack([np.interp(z_agl, fine, lnp[:, i]) for i in range(nx)], axis=1)[:, None]
    pressure = 0.5 * ps[None] * (np.exp(at[:-1]) + np.exp(at[1:]))
    there = np.stack([np.interp(-np.log(pressure[:, 0, i] / ps[0, i]), -lnp[:, i], fine) for i in range(nx)], axis=1)[:, None]
    there = np.broadcast_to(there, pressure.shape)
    temp, qv = air(there, t2[None])
    ug = 2.0 + 24.0 * np.minimum(agl / 6000.0, 1.0)
    vg = 12.0 * np.minimum(agl / 1000.0, 1.0)
    f = np.float32
    frame = {"U": np.repeat(ug[:, :, :1], nx + 1, axis=2).astype(f), "V": np.repeat(vg[:, :1], ny + 1, axis=1).astype(f),
             "PH": np.zeros((nz + 1, ny, nx), f), "PHB": (z_int * 9.80665).astype(f),
             "T": (temp * (1.0e5 / pressure) ** KAPPA - 300.0).astype(f), "QVAPOR": qv.astype(f),
             "P": (0.01 * pressure).astype(f), "PB": (0.99 * pressure).astype(f), "HGT": hgt.astype(f),
             "PSFC": ps.astype(f), "T2": t2.astype(f), "Q2": np.full((ny, nx), 0.015, f),
             "U10": np.full((ny, nx), 2.0, f), "V10": np.full((ny, nx), 1.5, f)}
    middle = np.exp(at[:, 0, nx // 2])
    levels = (middle - middle[-1]) / (middle[0] - middle[-1])
    frame |= {"ZNW": levels.astype(f), "ZNU": (0.5 * (levels[:-1] + levels[1:])).astype(f)}
    height = lambda pa, y, x: float(np.interp(np.log(ps[y, x] / pa), -lnp[:, x], fine) + hgt[y, x])
    return frame, SimpleNamespace(height=height, z=there + hgt[None], agl=agl, t=temp, p=pressure, q=qv, u=ug, v=vg, ps=ps, hgt=hgt)


def _run(cupy, rows, *, words=None, shift=(0.0, 0.0), latitude=35.0, grid=None):
    from woof.ensemble.batch_storage import BatchStorage
    shape = rows["HGT"].shape
    storage = BatchStorage(severe.memory_plan(shape), 1, array_module=cupy, available_bytes=1 << 30)
    arrays = dict(storage.arrays)
    if words is not None:
        arrays["severe:band"] = arrays["severe:band"][:words]
    return {name: cupy.asnumpy(plane) for name, plane in
            severe.diagnose(rows, latitude=np.full(shape, latitude, np.float32), grid=grid, workspace=arrays,
                            array_module=cupy, shift=shift).items()}


def test_the_kernels_are_the_post_processors_word_for_word():
    source = ROOT / "tools" / "rustwx" / "crates" / "rw-post" / "kernels"
    if not source.is_dir():
        pytest.skip("the post-processor's source is not in this tree")
    for name in ("severe_c.cu", "woof_math.cuh"):
        assert (severe.KERNEL_DIRECTORY / name).read_bytes() == (source / name).read_bytes(), name
    text = (source.parent / "src" / "severe" / "mod.rs").read_text(encoding="utf-8")
    names = [line.strip().strip('",') for line in text.split("pub const FIELDS", 1)[1].split("[", 2)[2].split("]", 1)[0].splitlines() if line.strip()]
    crate = {"shear_0_6km": "bulk_shear_0_6km", "stp_fixed": "stp"}
    for field, plane in severe.PLANES.items():
        if plane is not None:
            assert names[plane] == crate.get(field, field)
    assert len(names) == severe.NPLANES


def test_an_ordinary_ensemble_asks_for_every_severe_and_pressure_map():
    requests, missing = default_product_requests(DEFAULT_THRESHOLDS)
    asked = {request.field: request for request in requests}
    assert set(HOURLY_FIELDS) <= set(asked) and not missing
    assert set(severe.FIELDS) | {"hail", "ltg3"} == set(HOURLY_FIELDS)
    assert asked["mslp"].comparison == "lt" and asked["mucape"].comparison == "ge"
    assert all(request.paintball and request.spaghetti and request.postage_stamp for request in asked.values())


def test_an_amount_no_member_reaches_is_not_drawn():
    requests = default_product_requests(("mucape", "hail", "mslp", "z500"))[0]
    planes = lambda cape, hail: {"mucape": np.full((1, 3, 3), cape, np.float32), "hail": np.full((1, 3, 3), hail, np.float32),
                                 "mslp": np.full((1, 3, 3), 1012.0, np.float32), "z500": np.full((1, 3, 3), 5700.0, np.float32)}
    signs = merged_signs(frame_signs(planes(300.0, 0.0), np), frame_signs(planes(1500.0, 4.0), np))
    drawn, rows = frame_requests(requests, signs)
    kept = {request.field: request.thresholds for request in drawn}
    assert kept["mucape"] == (500.0, 1000.0) and "hail" not in kept
    assert len(kept["mslp"]) == 3 and len(kept["z500"]) == 4
    said = {row["field"]: row["reason"] for row in rows}
    assert "25.4 mm" in said["hail"] and set(SEVERE_FIELDS) >= {"hail", "mucape"}


def test_a_member_without_its_column_makes_none():
    frame, _ = _frame(3, 4, 8)
    assert severe.member_inputs(state=None, fields={k: v for k, v in frame.items() if k != "PH"}, streamed=True) is None
    rows, shift = severe.member_inputs(state=None, fields=frame, streamed=True)
    assert shift == (0.0, 0.0) and set(rows) == {*severe.VOLUMES, *severe.SURFACE, *severe.LEVELS, "PB"}


def _es(t):
    return 610.94 * np.exp(17.625 * (t - 273.15) / (t - 273.15 + 243.04))


def _surface_cape(column):
    """Surface-based CAPE of one column by small steps: a dry adiabat to saturation, then dT/dlnp of the pseudoadiabat."""
    eps = RD / 461.6
    ps, t, r = column["ps"], column["t2"], column["q2"]
    lnp = np.linspace(np.log(ps), np.log(column["p"][-1]), 60001)
    env_lnp = np.concatenate(([np.log(ps)], np.log(column["p"])))
    env_t = np.concatenate(([t], column["t"]))
    env_r = np.concatenate(([r], column["q"]))
    te, re = np.interp(-lnp, -env_lnp, env_t), np.interp(-lnp, -env_lnp, env_r)
    cp, lv = 3.5 * RD, 2.501e6
    parcel, rp, buoyancy = t, r, np.empty_like(lnp)
    for k, x in enumerate(lnp):
        p = np.exp(x)
        rs = eps * _es(parcel) / (p - _es(parcel))
        saturated = rp >= rs
        rp = rs if saturated else rp
        buoyancy[k] = parcel * (1 + rp / eps) / (1 + rp) - te[k] * (1 + re[k] / eps) / (1 + re[k])
        if k + 1 < len(lnp):
            step = lnp[k + 1] - x
            slope = RD * parcel / cp
            if saturated:
                slope *= (1 + lv * rs / (RD * parcel)) / (1 + lv * lv * rs * eps / (cp * RD * parcel * parcel))
            parcel += slope * step
    positive = np.maximum(buoyancy, 0.0)
    return RD * float(np.sum(0.5 * (positive[:-1] + positive[1:]) * -np.diff(lnp)))


@pytest.mark.gpu
@requires_gpu
def test_the_fields_of_a_known_column():
    cupy = pytest.importorskip("cupy")
    frame, truth = _frame()
    rows, shift = severe.member_inputs(state=None, fields=frame, streamed=True)
    out = _run(cupy, rows, shift=shift)
    assert all(np.isfinite(plane).all() for plane in out.values())
    # CAPE: this column by 60,000 small steps. (The kernel lifts on SHARPpy's fitted adiabat, which is a little warmer.)
    for i in (0, 8):
        exact = _surface_cape({"ps": truth.ps[2, i], "t2": float(frame["T2"][2, i]), "q2": 0.015,
                               "p": truth.p[:, 2, i], "t": truth.t[:, 2, i], "q": truth.q[:, 2, i]})
        assert out["sbcape"][2, i] == pytest.approx(exact, rel=0.06), i
    assert (out["mucape"] >= out["sbcape"]).all() and (out["mlcape"] > 1000.0).all()
    # Shear: the wind at 6 km less the 10 m wind. Helicity: the hodograph's area from the storm's motion, by the layers.
    column = lambda values, h: np.interp(h, truth.agl[:, 0, 0], values[:, 0, 0])
    u6, v6 = column(truth.u, 6000.0), column(truth.v, 6000.0)
    assert out["shear_0_6km"][0, 0] == pytest.approx(np.hypot(u6 - 2.0, v6 - 1.5), rel=1e-4)
    assert 100.0 < out["srh_0_1km"][0, 0] < out["srh_0_3km"][0, 0] < 500.0
    # The tornado parameter from its own four parts (an LCL under 1 km and CIN above -50 J/kg are worth 1 each).
    parts = out["sbcape"] / 1500.0 * out["srh_0_1km"] / 150.0 * out["shear_0_6km"] / 20.0
    assert (out["stp_fixed"] <= parts * 1.0001).all() and (out["stp_fixed"] > 0.3 * parts).all()
    # Pressure: sea level from the ground to within 1 hPa of the hypsometric value; 500 hPa where the column has it.
    reduced = truth.ps * np.exp(G * truth.hgt / (RD * 297.0)) / 100.0
    assert np.abs(out["mslp"] - reduced).max() < 1.5
    z500 = truth.height(50000.0, 3, 4)
    assert out["z500"][3, 4] == pytest.approx(z500, abs=0.7)
    # A frame without mass levels (a converted hex one) has its layers' pressures at their middles, higher up.
    middle = np.interp(-np.log(50000.0), -np.log(truth.p[:, 3, 4]), truth.agl[:, 3, 4] + truth.hgt[3, 4])
    high = _run(cupy, {**rows, "ZNU": None, "ZNW": None}, shift=shift)["z500"][3, 4]
    assert high == pytest.approx(middle, abs=0.01) and middle - z500 > 2.0


@pytest.mark.gpu
@requires_gpu
def test_the_bands_and_a_resident_member_give_the_same_words():
    cupy = pytest.importorskip("cupy")
    frame, _ = _frame(11, 6, 30)
    whole = _run(cupy, severe.member_inputs(state=None, fields=frame, streamed=True)[0])
    # Room for two rows at a time.
    words = 3 * severe.BAND_VOLUMES * 31 * 7
    assert severe.band_rows((11, 6), 30, words) == 2
    bands = _run(cupy, severe.member_inputs(state=None, fields=frame, streamed=True)[0], words=words)
    for name in severe.FIELDS:
        np.testing.assert_array_equal(whole[name], bands[name])
    on = lambda name: cupy.asarray(frame[name])
    state = SimpleNamespace(u=on("U"), v=on("V"), php=on("PH"), phb=on("PHB"), p=on("P") + on("PB"), ht=on("HGT"),
                            qv=on("QVAPOR"), znu=on("ZNU"), znw=on("ZNW"), total_theta=lambda: on("T") + np.float32(300.0))
    held = {name: on(name) for name in ("PSFC", "T2", "Q2", "U10", "V10")}
    rows, shift = severe.member_inputs(state=state, fields=held, streamed=False)
    resident = _run(cupy, rows, shift=shift)
    for name in severe.FIELDS:
        np.testing.assert_allclose(resident[name], whole[name], rtol=2e-4, atol=2e-3)


def _shuell(ps, zs, t, q, z):
    """Sea-level pressure (hPa) as NCEP's post-processor reduces it (Shuell): ground and sea-level virtual temperature at
    6.5 K/km from the lowest level, the sea-level one held to 290.66 K under a warm column."""
    ground = t * (1.0 + 0.608 * q) + 0.0065 * (z - zs)
    sea = ground + 0.0065 * zs
    sea = np.where(sea <= 290.66, sea, np.where(ground <= 290.66, 290.66, 290.66 - 0.005 * (ground - 290.66) ** 2))
    return 0.01 * ps * np.exp(2.0 * 9.80665 * zs / (287.04 * (sea + ground)))


@pytest.mark.gpu
@requires_gpu
def test_sea_level_pressure_over_cold_high_ground_is_the_single_runs():
    """THE BREAKAGE THIS PREVENTS (21 Dec 2026): the ensemble kept the reduction the single-run map had left (wrf-python's,
    whose sea-level temperature falls below the warm limit's square the colder the ground is): 2 hPa low on average over a
    winter frame with no ground above 660 m, tens of hPa over cold plateaus."""
    cupy = pytest.importorskip("cupy")
    frame, truth = _frame()
    # The same columns on ground from sea level to 3,000 m, 35 K colder in the west and as warm as before in the east.
    lift = np.linspace(0.0, 3000.0, 7)[:, None] - truth.hgt
    cold = np.linspace(-35.0, 0.0, 9)[None]
    ps = (truth.ps * np.exp(-G * lift / (RD * 270.0))).astype(np.float32)
    ratio = (ps / frame["PSFC"]).astype(np.float32)
    frame["P"], frame["PB"], frame["PSFC"] = frame["P"] * ratio, frame["PB"] * ratio, ps
    frame["T"] = ((truth.t + cold) * (1.0e5 / (truth.p * ratio)) ** KAPPA - 300.0).astype(np.float32)
    frame["PHB"] = (frame["PHB"] + 9.80665 * lift).astype(np.float32)
    frame["HGT"] = (truth.hgt + lift).astype(np.float32)
    frame["QVAPOR"] = frame["QVAPOR"] * np.float32(0.1)
    got = _run(cupy, severe.member_inputs(state=None, fields=frame, streamed=True)[0])["mslp"]
    want = _shuell(ps, truth.hgt + lift, truth.t[0] + cold, frame["QVAPOR"][0], truth.z[0] + lift)
    assert np.abs(got - want).max() < 0.03, np.abs(got - want).max()


#: Three grids and, on each, the single run's sea-level pressure (hPa) at five cells, from rustwx-calc
#: mslp_smoothing.rs the_ensembles_card_draws_the_same_pressure, which holds the same numbers.
PRESSURE_GRIDS = {
    "3 km": (90, 120, ((45, 30), (10, 60), (70, 69), (0, 0), (45, 110)), (1015.2475, 1013.4898, 1016.5331, 1013.2856, 1015.25)),
    "20 km": (60, 80, ((30, 20), (5, 40), (50, 44), (0, 0), (30, 70)), (1015.7176, 1014.8049, 1015.5, 1012.9615, 1014.5)),
    "2 degrees, round the Earth": (90, 180, ((45, 30), (3, 60), (80, 0), (60, 179), (45, 110)), (1016.5907, 1012.8970, 1016.1534, 1016.0, 1015.25)),
}


def _hills(name, ny, nx):
    """``(pressure as reduced in hPa, ground, latitude, longitude)``: hills in the west and flat ground in the east."""
    j, i = np.mgrid[0:ny, 0:nx].astype(np.float64)
    west = i < 0.55 * nx
    ground = np.where(west, 900.0 + 800.0 * np.sin(0.35 * i) * np.cos(0.3 * j), 100.0)
    noise = 3.0 * np.sin(0.9 * i + 0.7 * j) * np.minimum(ground / 1000.0, 2.0)
    pressure = 1013.0 + 0.05 * j + np.where(west, noise, 0.0)
    if name.startswith("2"):
        latitude, longitude = (-89.0 + 2.0 * j, -180.0 + 2.0 * i) if "degrees" in name else \
                              (35.0 + 0.18 * j + 0.004 * i, -110.0 + 0.22 * i)
    else:
        latitude, longitude = 35.0 + 0.027 * j + 0.0004 * i, -110.0 + 0.033 * i
    return tuple(value.astype(np.float32) for value in (pressure, ground, latitude, longitude))


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("name", PRESSURE_GRIDS)
def test_sea_level_pressure_over_hills_is_smoothed_as_the_single_runs_map(name):
    """THE BREAKAGE THIS PREVENTS (22 Dec 2026, ten 3 km members over Oklahoma): the ensemble drew the raw reduction, whose
    noise over hills the single run's map takes out: 2 hPa isobars closed round single hills in the ensemble's mean."""
    cupy = pytest.importorskip("cupy")
    ny, nx, cells, want = PRESSURE_GRIDS[name]
    raw, ground, latitude, longitude = _hills(name, ny, nx)
    grid = severe.pressure_grid(latitude, longitude)
    plane, planes = cupy.asarray(raw), cupy.zeros((severe.SMOOTH_PLANES - 1, ny, nx), cupy.float32)
    severe.smooth_pressure(plane, cupy.asarray(ground), grid, planes, cupy)
    got = cupy.asnumpy(plane)
    np.testing.assert_allclose([got[at] for at in cells], want, rtol=0, atol=2e-3)
    assert abs(got - raw).max() > 1.0
    # Flat ground away from the hills keeps its pressure word for word.
    far = slice(int(0.55 * nx) + 20, nx - 1)
    np.testing.assert_array_equal(got[:, far], raw[:, far])


@pytest.mark.gpu
@requires_gpu
def test_a_members_pressure_is_smoothed_after_its_bands_and_nothing_else_changes():
    cupy = pytest.importorskip("cupy")
    frame, _ = _frame(12, 14, 12)
    y, x = np.mgrid[0:12, 0:14]
    lift = (400.0 * np.sin(1.7 * x) * np.cos(1.1 * y) + 400.0).astype(np.float32)
    frame["HGT"], frame["PHB"] = frame["HGT"] + lift, frame["PHB"] + np.float32(9.80665) * lift
    rows = severe.member_inputs(state=None, fields=frame, streamed=True)[0]
    latitude, longitude = (35.0 + 0.027 * y + 0.0004 * x).astype(np.float32), (-110.0 + 0.033 * x).astype(np.float32)
    grid = severe.pressure_grid(latitude, longitude)
    raw, drawn = _run(cupy, rows), _run(cupy, rows, grid=grid)
    want, planes = cupy.asarray(raw["mslp"]), cupy.zeros((severe.SMOOTH_PLANES - 1, 12, 14), cupy.float32)
    severe.smooth_pressure(want, cupy.asarray(frame["HGT"]), grid, planes, cupy)
    np.testing.assert_array_equal(drawn["mslp"], cupy.asnumpy(want))
    assert np.abs(drawn["mslp"] - raw["mslp"]).max() > 0.5
    # The run's collector hands the member's own grid over. A failure in that call is contained: the run would go on
    # without any severe or pressure map.
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    collector = object.__new__(HeadlineDiagnosticCollector)
    collector.xp, collector.available_bytes = cupy, 1 << 30
    for _ in range(2):
        made = collector._member_severe(state=None, fields=frame, streamed=True, latitude=latitude, longitude=longitude,
                                        geometry="here", device=0)
        np.testing.assert_array_equal(cupy.asnumpy(made["mslp"]), drawn["mslp"])
    for name in set(severe.FIELDS) - {"mslp"}:
        np.testing.assert_array_equal(drawn[name], raw[name], err_msg=name)


def test_the_maps_switch_turns_the_ensembles_smoothing_off(monkeypatch):
    _, _, latitude, longitude = _hills("3 km", 90, 120)
    assert severe.pressure_grid(latitude, longitude).length == severe.ROUGH_LENGTH_M
    monkeypatch.setenv(severe.SMOOTH_ENV, "0")
    assert severe.pressure_grid(latitude, longitude) is None
    monkeypatch.setenv(severe.SMOOTH_ENV, "60")
    assert severe.pressure_grid(latitude, longitude).length == 60_000.0


@pytest.mark.gpu
@requires_gpu
def test_a_southern_storm_reads_as_its_mirror_image_north_of_the_equator():
    """THE BREAKAGE THIS PREVENTS (21 Dec 2026): the ensemble took the Bunkers right mover everywhere, so south of the
    equator its helicity was the harmless anticyclonic kind and its tornado parameter about 0 where the single run's maps
    of the same column showed the storm."""
    cupy = pytest.importorskip("cupy")
    frame, _ = _frame()
    north = _run(cupy, severe.member_inputs(state=None, fields=frame, streamed=True)[0])
    mirrored = dict(frame, V=-frame["V"], V10=-frame["V10"])
    south = _run(cupy, severe.member_inputs(state=None, fields=mirrored, streamed=True)[0], latitude=-35.0)
    assert north["srh_0_1km"].min() > 100.0 and north["stp_fixed"].max() > 1.0
    for name in severe.FIELDS:
        np.testing.assert_array_equal(south[name], north[name], err_msg=name)
    # The member's own rows are as they were.
    assert np.array_equal(mirrored["V10"], -frame["V10"])

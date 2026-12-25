"""The surface layer of the first history frame (woof.core.start_surface).

Breakage these prevent (23 Dec 2026): the frame at the start of a run held one placeholder friction velocity and no
fluxes, so the gust of the start hour was the 10 m wind and rose to 1.7 times it one hour later.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import start_surface

NY, NX, NZ = 21, 34, 16


def _cupy():
    return pytest.importorskip("cupy", exc_type=ImportError)


def _start(seed=0):
    """A cold start: (history rows, driver surface fields) of 3 km columns, half land and half water, 1 to 14 m/s."""
    rng = np.random.default_rng(seed)
    f32 = np.float32
    x = np.linspace(0.0, 1.0, NX)[None, :]
    height = np.concatenate(([0.0], np.cumsum(np.geomspace(40.0, 900.0, NZ))))[:, None, None]
    ground = 200.0 + 100.0 * rng.random((NY, NX))
    z = height + ground
    mass = 0.5 * (height[1:] + height[:-1])
    speed = (1.0 + 13.0 * x) * (mass / 20.0) ** 0.14
    p = 1.0e5 * np.exp(-0.5 * (z[1:] + z[:-1]) / 8400.0)
    # Nearly mixed up to 800 m: turbulence brings the wind of that layer down, still air does not.
    theta = 292.0 + 0.0002 * mass + 0.0035 * np.maximum(mass - 800.0, 0.0) + np.zeros((NZ, NY, NX))
    water = np.broadcast_to(x > 0.5, (NY, NX))
    air = theta[0] * (p[0] / 1.0e5) ** (2.0 / 7.0)
    frame = {
        "U": np.broadcast_to(np.concatenate((speed, speed[..., -1:]), -1), (NZ, NY, NX + 1)), "V": np.zeros((NZ, NY + 1, NX)),
        "T": theta - 300.0, "QVAPOR": np.full((NZ, NY, NX), 0.007), "P": 0.1 * p, "PB": 0.9 * p,
        "PH": 0.0 * z, "PHB": 9.81 * z, "HGT": ground, "PSFC": p[0] * 1.0024, "T2": air + 0.0, "Q2": np.full((NY, NX), 0.007),
        "U10": speed[0] * 0.93 + np.zeros((NY, NX)), "V10": np.zeros((NY, NX)),
        "UST": np.full((NY, NX), 1.0e-4), "HFX": np.zeros((NY, NX)), "QFX": np.zeros((NY, NX)), "LH": np.zeros((NY, NX)),
        "QKE": np.zeros((NZ, NY, NX)),
    }
    carriers = {
        "tsk": air + rng.uniform(-4.0, 9.0, (NY, NX)), "znt": np.where(water, 1.0e-4, 0.15), "xland": np.where(water, 2.0, 1.0),
        "mavail": np.where(water, 1.0, 0.3), "lakemask": np.zeros((NY, NX)), "pblh": np.zeros((NY, NX)),
        "ust": frame["UST"], "hfx": frame["HFX"], "qfx": frame["QFX"], "lh": frame["LH"],
    }
    return ({name: np.ascontiguousarray(value, dtype=f32) for name, value in frame.items()},
            {name: np.ascontiguousarray(value, dtype=f32) for name, value in carriers.items()})


def _cfg(**changed):
    return SimpleNamespace(**{**dict(sf_sfclay_physics=1, dx=3000.0, isfflx=1), **changed})


def _physics(carriers, **changed):
    cfg = _cfg()
    return SimpleNamespace(**{**dict(fields=carriers, refl_config=cfg, call_counts={"sfclay": 0},
                                     cell_spacing=lambda c: c.dx), **changed})


def test_only_a_first_frame_with_start_values_is_due():
    _, fields = _start()
    assert start_surface.due(_physics(fields))
    assert not start_surface.due(None)
    assert not start_surface.due(_physics(fields, call_counts={"sfclay": 1}))
    assert not start_surface.due(_physics(fields, refl_config=_cfg(sf_sfclay_physics=0)))
    assert not start_surface.due(_physics(fields, refl_config=None))
    # A start that brings its own friction velocity, or a flux, is left alone.
    ust, hfx = fields["ust"].copy(), fields["hfx"].copy()
    ust[2, 3], hfx[2, 3] = 0.3, 12.0
    assert not start_surface.due(_physics({**fields, "ust": ust}))
    assert not start_surface.due(_physics({**fields, "hfx": hfx}))


def test_a_wrf_exact_run_keeps_wrfs_placeholders(monkeypatch):
    from woof import wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    frame, fields = _start()
    assert not start_surface.due(_physics(fields))
    assert start_surface.fill_streamed(frame, lambda key: fields[key.removeprefix("fields/")], _cfg()) is frame


@pytest.mark.gpu
def test_the_first_frame_holds_the_surface_layer_of_its_own_ground_and_air():
    xp = _cupy()
    frame, host = _start()
    fields = {name: xp.asarray(value) for name, value in host.items()}
    state = SimpleNamespace(physics=_physics(fields))
    made = start_surface.fill({name: xp.asarray(value) for name, value in frame.items()}, state)
    ust, hfx, qfx, lh = (xp.asnumpy(made[name]) for name in start_surface.ROWS)
    # The neutral log law, within what stability does to it.
    wind = np.hypot(0.5 * (frame["U"][0][:, 1:] + frame["U"][0][:, :-1]), 0.0)
    depth = (frame["PHB"][1] - frame["PHB"][0]) / 9.81
    ratio = ust[:, 8:] / (0.4 * wind / np.log(0.5 * depth / host["znt"]))[:, 8:]
    assert 0.3 < ratio.min() and ratio.max() < 2.0 and abs(np.median(ratio) - 1.0) < 0.25
    warmer = host["tsk"] - frame["T2"]
    assert (hfx[warmer > 1.0] > 0).all() and (hfx[warmer < -1.0] < 0).all() and 30.0 < hfx.max() < 900.0
    assert np.isfinite(qfx).all() and np.isfinite(lh).all() and lh[:, NX // 2 + 1:].mean() > 5.0
    # It stands: another round moves the friction velocity by less than a hundredth.
    calls, start_surface.CALLS = start_surface.CALLS, 2 * start_surface.CALLS
    try:
        longer = xp.asnumpy(start_surface.fill({name: xp.asarray(value) for name, value in frame.items()}, state)["UST"])
    finally:
        start_surface.CALLS = calls
    assert np.percentile(np.abs(longer / ust - 1.0), 95) < 0.01
    # The model's own fields keep every bit.
    assert all(np.array_equal(xp.asnumpy(fields[name]), host[name]) for name in host)


@pytest.mark.gpu
def test_host_card_tiled_and_banded_frames_get_the_same_rows(monkeypatch):
    xp = _cupy()
    frame, host = _start(3)
    fields = {name: xp.asarray(value) for name, value in host.items()}
    state = SimpleNamespace(physics=_physics(fields))
    card = start_surface.fill({name: xp.asarray(value) for name, value in frame.items()}, state)
    plain = start_surface.fill(dict(frame), state)
    tiled = start_surface.fill_streamed(dict(frame), lambda key: host[key.removeprefix("fields/")], _cfg())
    monkeypatch.setattr(start_surface, "COLUMNS", 3 * NX)
    banded = start_surface.fill(dict(frame), state)
    planes = start_surface.fill(dict(frame), SimpleNamespace(
        physics=_physics(fields, cell_spacing=lambda c: xp.full((NY, NX), c.dx, xp.float32))))
    for name in start_surface.ROWS:
        assert isinstance(plain[name], np.ndarray) and isinstance(tiled[name], np.ndarray)
        for other in (plain, tiled, banded, planes):
            np.testing.assert_array_equal(xp.asnumpy(card[name]), other[name], err_msg=name)


@pytest.mark.gpu
def test_the_start_hours_gust_is_a_gust_on_the_map_and_in_the_ensemble():
    from woof.ensemble import gust
    xp = _cupy()
    frame, host = _start(5)
    wind = np.hypot(frame["U10"], frame["V10"])
    assert np.median(gust.host_gust(frame) / wind) < 1.1, "the placeholder rows no longer show the fault this test is about"
    fields = {name: xp.asarray(value) for name, value in host.items()}
    physics = _physics(fields, scheme_dispatch={})
    file = start_surface.fill(dict(frame), SimpleNamespace(physics=physics))
    own = gust.host_gust(file)
    assert 1.2 < np.nanmedian(own / wind) < 2.5
    card = {name: xp.asarray(value) for name, value in frame.items()}
    state = SimpleNamespace(u=card["U"], v=card["V"], php=card["PH"], phb=card["PHB"], ht=card["HGT"], qv=card["QVAPOR"],
                            p=card["P"] + card["PB"], total_theta=lambda: card["T"] + xp.float32(300.0), physics=physics)
    surface = {name: card[name] for name in ("PSFC", "U10", "V10", "T2", "Q2", "UST", "HFX", "QFX")}
    inputs, shift = gust.member_inputs(state=state, fields=surface, streamed=False)
    work = {spec.name: xp.zeros(spec.shape, dtype=spec.dtype) for spec in gust.memory_plan((NY, NX)).arrays}
    np.testing.assert_allclose(xp.asnumpy(gust.diagnose(inputs, workspace=work, array_module=xp, shift=shift)), own,
                               atol=2e-3, equal_nan=True)

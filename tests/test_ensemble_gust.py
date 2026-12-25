"""The ensemble member gust (woof.ensemble.gust) is the single-run map's gust (rw_post group_e::gust::plane).

Breakage these prevent: a member gust that brings the low-level jet down through a stable night, reads MYNN's dead
TKE_PBL as calm air, drops the floor at the 10 m wind, or takes another formula than the single-run map would draw
ensemble gust maps that disagree with the single-run gust map of the same member.
"""
import inspect

import numpy as np
import pytest

from woof.ensemble import gust
from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector


def test_every_ensemble_makes_its_members_gust_and_a_caller_can_leave_it_out(tmp_path, monkeypatch):
    # THE BREAKAGE THIS PREVENTS: unsaid (None), the gust followed the percentile switch, and an ordinary ensemble drew
    # no gust map.
    assert inspect.signature(HeadlineDiagnosticCollector).parameters["gust"].default is None
    from datetime import datetime
    monkeypatch.delenv("WOOF_ENSEMBLE_PERCENTILES", raising=False)
    plain = HeadlineDiagnosticCollector(tmp_path, members=2, renderer=tmp_path / "r", start_time=datetime(2026, 12, 13),
                                        array_module=np)
    assert plain.gust is True and plain.gust_unavailable is None
    without = HeadlineDiagnosticCollector(tmp_path / "off", members=2, renderer=tmp_path / "r",
                                          start_time=datetime(2026, 12, 13), array_module=np, gust=False)
    assert without.gust is False
    collector = object.__new__(HeadlineDiagnosticCollector)
    collector.requests, collector.events = (), {}
    collector.gust = False
    assert not any(spec.name.startswith("gust:") for spec in collector.memory_plan((40, 50)).arrays)
    collector.gust = True
    names = {spec.name for spec in collector.memory_plan((40, 50)).arrays}
    assert {"gust:out", "gust:u", "gust:v", "gust:status"} <= names


cp = None


def _cupy():
    global cp
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    return cp


def _workspace(xp, shape):
    return {spec.name: xp.zeros(spec.shape, dtype=spec.dtype) for spec in gust.memory_plan(shape).arrays}


def _frame(ny, nx, nz, seed=7, tke="QKE"):
    """Random but physical columns: a mixed layer of random depth and turbulence under stable air, winds growing up."""
    rng = np.random.default_rng(seed)
    hgt = rng.uniform(0, 2500, (ny, nx)).astype(np.float32)
    dz = rng.uniform(40, 400, (nz + 1, ny, nx))
    dz[0] = 0
    agl = np.cumsum(dz, axis=0)
    base = np.linspace(0, 20000, nz + 1) * gust.HEIGHT_GRAVITY
    mid = 0.5 * (agl[:-1] + agl[1:])
    top = rng.uniform(50, 2500, (ny, nx))
    theta = 295 + rng.uniform(-0.5, 6, (ny, nx)) + np.where(mid > top, 0.006 * (mid - top), 0) + rng.normal(0, 0.05, mid.shape)
    turb = np.where(mid < top, rng.uniform(0, 4, (ny, nx)) * (1 - mid / top) + 0.02, 0.01)
    frame = dict(U=rng.normal(8, 6, (nz, ny, nx + 1)), V=rng.normal(0, 6, (nz, ny + 1, nx)),
                 PH=(agl + hgt) * gust.HEIGHT_GRAVITY - base[:, None, None],
                 PHB=np.broadcast_to(base[:, None, None], (nz + 1, ny, nx)).copy(), T=theta - 300.0,
                 QVAPOR=np.full(mid.shape, 0.008), HGT=hgt, PSFC=rng.uniform(7e4, 1.02e5, (ny, nx)),
                 U10=rng.normal(3, 3, (ny, nx)), V10=rng.normal(0, 3, (ny, nx)), Q2=np.full((ny, nx), 0.009),
                 UST=rng.uniform(0.02, 0.8, (ny, nx)), HFX=rng.uniform(-60, 400, (ny, nx)), QFX=rng.uniform(0, 2e-4, (ny, nx)),
                 TKE_PBL=np.zeros((nz + 1, ny, nx)))
    frame["T2"] = (theta[0] + 0.3) * (frame["PSFC"] / 1e5) ** (287 / 1004.5)
    if tke == "QKE":
        frame["QKE"] = 2 * turb
    elif tke == "TKE_PBL":
        frame["TKE_PBL"] = np.concatenate((turb[:1], 0.5 * (turb[:-1] + turb[1:]), turb[-1:]))
    return {name: np.asarray(value, np.float32) for name, value in frame.items()}


def _night_and_day():
    """One column twice: a 20 m/s jet at 300 m over a stable night, and the same winds in a mixed afternoon layer."""
    zstag = np.array([0, 40, 120, 240, 360, 640, 1160.0, 2400.0])
    wind = np.array([3, 7, 14, 20, 16, 12, 12.0], np.float32)
    theta = np.array([[297, 299, 302, 305, 306, 309, 312.0], [297, 296.9, 296.9, 296.9, 296.9, 303, 306.0]]).T
    qke = np.array([[0.1] * 7, [4.0] * 7]).T
    flat = lambda value: np.full((1, 2), value, np.float32)
    return dict(U=np.broadcast_to(wind[:, None, None], (7, 1, 3)).copy(), V=np.zeros((7, 2, 2), np.float32),
                PH=np.zeros((8, 1, 2), np.float32),
                PHB=np.broadcast_to((zstag * gust.HEIGHT_GRAVITY)[:, None, None], (8, 1, 2)).astype(np.float32).copy(),
                T=(theta[:, None] - 300).astype(np.float32), QVAPOR=np.zeros((7, 1, 2), np.float32),
                QKE=qke[:, None].astype(np.float32), TKE_PBL=np.zeros((8, 1, 2), np.float32), HGT=flat(0), PSFC=flat(1e5),
                U10=flat(2), V10=flat(0), T2=np.array([[295.0, 297.5]], np.float32), Q2=flat(0), UST=flat(0.1),
                HFX=flat(-20), QFX=flat(0))


def test_a_low_level_jet_stays_aloft_at_night_and_comes_down_by_day():
    frame = _night_and_day()
    night, held = gust.reference(frame)[0]
    # A friction velocity of 0.1 m/s lets 0.77 m/s through to the ground, whatever blows above.
    assert night < 4.0 and abs(held - 2.771) < 1e-3
    frame["UST"] = np.array([[0.1, 3.0]], np.float32)
    night, day = gust.reference(frame)[0]
    assert night < 4.0 and day >= 20.0


def test_a_windy_day_does_not_get_the_wind_of_the_boundary_layers_top():
    """Breakage it prevents (24 Dec 2026): in a windy, well-mixed layer the turbulence gust is the wind of the layer's top.
    On 10 December 2025 (3 km, Ohio valley) it drew 15 m/s at 336 of 433 airport reports where 56 had it, 4.8 m/s too much."""
    z = np.array([10.0, 50, 150, 400, 800, 1200, 2000])
    zstag = np.concatenate(([0.0], 0.5 * (z[:-1] + z[1:]), [2400.0]))
    z = 0.5 * (zstag[:-1] + zstag[1:])
    column = lambda values: np.asarray(values, np.float32)[:, None, None]
    flat = lambda value: np.full((1, 1), value, np.float32)
    wind = 8.0 * np.log(z / 0.1) / np.log(10 / 0.1)
    frame = dict(U=np.broadcast_to(column(wind), (7, 1, 2)).copy(), V=np.zeros((7, 2, 1), np.float32),
                 PH=np.zeros((8, 1, 1), np.float32), PHB=column(zstag * gust.HEIGHT_GRAVITY),
                 T=column([-20, -20, -20, -20, -20, -12, -8.0]), QVAPOR=np.zeros((7, 1, 1), np.float32),
                 QKE=column([4.4, 4.3, 4.2, 4.0, 3.6, 0.2, 0.1]), HGT=flat(0), PSFC=flat(1e5), U10=flat(8), V10=flat(0), T2=flat(280.0), Q2=flat(0),
                 UST=flat(0.7), HFX=flat(0), QFX=flat(0))
    top = gust.host_gust({**frame, "HFX": None})[0, 0]
    assert top == pytest.approx(wind[4], abs=1e-3) and top > 15.0          # without the fluxes: the layer's top
    for made in (gust.host_gust(frame), gust.reference(frame)):
        assert made[0, 0] == pytest.approx(8 + 7.71 * 0.7, abs=1e-3)       # 13.4 m/s


def test_a_dead_tke_carrier_is_passed_over():
    frame = _frame(3, 4, 12)
    volume, factor = gust.turbulence(frame)
    assert volume is frame["QKE"] and factor == 0.5
    del frame["QKE"]
    assert gust.turbulence(frame) == (None, 0.0)


def test_a_start_value_is_no_turbulence():
    """Breakage it prevents: BouLac, GBM, UW and MYJ start with one positive energy in every cell and Shin-Hong's
    TKE_PBL keeps it for good; read as turbulence it made the gust the 10 m wind."""
    frame = _frame(3, 4, 12, tke=None)
    frame["TKE_PBL"][:12] = 0.005
    assert gust.turbulence(frame) == (None, 0.0)
    np.testing.assert_array_equal(gust.host_gust(frame), gust.host_gust({**frame, "TKE_PBL": None}))
    frame["TKE_PBL"][3, 1, 1] = 0.3
    assert gust.turbulence(frame)[0] is frame["TKE_PBL"]


def test_a_scheme_without_energy_gets_the_gust_of_one_that_has_it():
    """Breakage it prevents (23 Dec 2026): YSU members and every first frame took the surface-layer similarity gust, 2.6 m/s
    above the turbulence gust over a warm afternoon, so a mixed set showed a spread that was only the two formulas'."""
    frame = _night_and_day()
    frame["UST"], frame["HFX"] = (np.array([[night, day]], np.float32) for night, day in ((0.1, 3.0), (-20.0, 300.0)))
    own = gust.host_gust(frame)
    none = {**frame, "QKE": None}
    np.testing.assert_array_equal(gust.host_gust(none), own)
    np.testing.assert_allclose(gust.reference(none), own, atol=2e-4)
    assert own[0, 0] < 4.0 and own[0, 1] == 20.0
    # 3.75 u*^2, and 80 m up under 300 W m-2 the free convection part beside it (rw-post's gust.rs has the same case).
    rows = dict(PSFC=98000.0, T2=296.0, Q2=0.0, UST=0.4, HFX=300.0, LH=0.0)
    np.testing.assert_allclose(gust.surface_energy(rows, np.array([0.0, 80.0])), [0.6, 1.017], atol=0.01)


@pytest.mark.parametrize("scheme", [1, 2, 4, 5, 7, 8, 9, 11, 12, 16, 17, 99])
def test_a_card_member_hands_over_the_turbulence_its_own_file_holds(scheme):
    """Breakage it prevents (23 Dec 2026): the driver's output table has no QKE or TKE_PBL, so a member on the card got the
    similarity gust while its own map drew the turbulence gust: the chance of 15 m/s was half of what it should be."""
    from types import SimpleNamespace
    from woof.core.physics_inventory import PHYSICS_SLOT_DISPATCH as route
    from woof.io.history_layout import live_state_history_fields, turbulence_history_fields
    if scheme not in route["bl_pbl_physics"]:
        pytest.skip(f"boundary-layer scheme {scheme} is not routed")
    ny, nx, nz = 3, 4, 12
    frame = _frame(ny, nx, nz, tke=None)
    energy = np.random.default_rng(scheme).uniform(0.05, 2.0, (nz, ny, nx)).astype(np.float32)
    faces = np.concatenate((energy, np.zeros((1, ny, nx), np.float32)))
    carriers = {2: dict(tke_myj=energy), 4: dict(tke_myj=energy), 5: dict(qke=2 * energy, tke_pbl=0 * faces),
                8: dict(tke_pbl=energy), 9: dict(tke_pbl=faces), 11: dict(tke_pbl=0 * faces + np.float32(0.005)),
                12: dict(tke_pbl=energy), 17: dict(keps_tke=energy)}.get(scheme, {})
    physics = SimpleNamespace(fields=dict(carriers), scheme_dispatch={
        "bl_pbl_physics": route["bl_pbl_physics"][scheme], "sf_sfclay_physics": route["sf_sfclay_physics"][1]})
    written = {name: value for name, value in live_state_history_fields(SimpleNamespace(physics=physics)).items()
               if name in ("QKE", "TKE_PBL")}
    handed = turbulence_history_fields(physics)
    assert handed.keys() == written.keys() and all(handed[name] is written[name] for name in written)
    state = SimpleNamespace(u=frame["U"], v=frame["V"], php=frame["PH"], phb=frame["PHB"], ht=frame["HGT"],
                            qv=frame["QVAPOR"], total_theta=lambda: frame["T"] + np.float32(300.0), physics=physics)
    fields = {name: frame[name] for name in ("PSFC", "U10", "V10", "T2", "Q2", "UST", "HFX", "QFX")}
    inputs, _ = gust.member_inputs(state=state, fields=fields, streamed=False)
    assert (gust.turbulence(inputs)[0] is not None) == (scheme in (2, 4, 5, 8, 9, 12, 17))


@pytest.mark.parametrize("carrier", ["QKE", "TKE_PBL", None])
def test_the_host_gust_of_a_history_frame_is_the_reference(carrier):
    """The station scores make the gust of a saved history file with it (woof.verify.ensemble)."""
    frame = _frame(17, 13, 24, tke=carrier)
    frame["U10"][1, 3], frame["T"][5, 2, 2], frame["Q2"][4, 4] = np.nan, np.nan, -1e-5
    expected = gust.reference(frame)
    assert np.isnan(expected[1, 3]) and np.isfinite(expected).sum() > 0.95 * expected.size
    np.testing.assert_allclose(gust.host_gust(frame), expected, atol=2e-4, equal_nan=True)
    np.testing.assert_allclose(gust.host_gust(_night_and_day()), gust.reference(_night_and_day()), atol=2e-4)
    for name in ("HFX", "QFX"):                          # its own energy and no fluxes: the turbulence gust alone
        if carrier is not None:
            bare = {**frame, name: None}
            np.testing.assert_allclose(gust.host_gust(bare), gust.reference(bare), atol=2e-4, equal_nan=True)
            assert np.nanmean(gust.host_gust(bare)) > np.nanmean(expected)
    del frame["PH"]
    assert gust.host_gust(frame) is None


@pytest.mark.gpu
@pytest.mark.parametrize("carrier", ["QKE", "TKE_PBL", None])
def test_gpu_gust_is_the_reference_and_resident_equals_streamed(carrier):
    xp = _cupy()
    ny, nx, nz = 23, 31, 24
    frame = _frame(ny, nx, nz, tke=carrier)
    frame["U10"][1, 3] = np.nan
    expected = gust.reference(frame)
    assert np.isnan(expected[1, 3]) and np.isfinite(expected).sum() > 0.95 * expected.size
    inputs, shift = gust.member_inputs(state=None, fields=frame, streamed=True)
    streamed = xp.asnumpy(gust.diagnose(inputs, workspace=_workspace(xp, (ny, nx)), array_module=xp, shift=shift)).copy()
    np.testing.assert_allclose(streamed, expected, atol=2e-4, equal_nan=True)
    # A resident member of a moving domain: device state, frame-relative winds plus the shift, PHB one value per level.
    from types import SimpleNamespace
    move = (np.float32(2.5), np.float32(-1.25))
    on = lambda name: xp.asarray(frame[name])
    state = SimpleNamespace(u=on("U") - move[0], v=on("V") - move[1], php=on("PH"), phb=xp.asarray(frame["PHB"][:, 0, 0]),
                            ht=on("HGT"), qv=on("QVAPOR"), total_theta=lambda: on("T") + np.float32(300.0),
                            _moving_frame_velocity=(float(move[0]), float(move[1])))
    fields = {name: on(name) for name in frame if name not in gust.VOLUMES + ("HGT",)}
    inputs, moved = gust.member_inputs(state=state, streamed=False, fields=fields)
    resident = xp.asnumpy(gust.diagnose(inputs, workspace=_workspace(xp, (ny, nx)), array_module=xp, shift=moved))
    np.testing.assert_allclose(resident, streamed, atol=2e-3, equal_nan=True)


@pytest.mark.gpu
def test_a_layer_carrier_gives_the_gust_of_the_file_the_writer_makes_of_it():
    """MYJ and BouLac members on the card hold one energy a layer; their file holds it on the full levels under a zero top
    face, and the map takes each layer's mean of its two faces."""
    from woof.io.wrfout import wrf_axis_array
    xp = _cupy()
    frame = _frame(23, 31, 24, tke="TKE_PBL")
    layers = frame["TKE_PBL"][:-1].copy()
    file = {**frame, "TKE_PBL": wrf_axis_array("TKE_PBL", layers, nx=31, ny=23, nz=24)}
    inputs, shift = gust.member_inputs(state=None, fields={**frame, "TKE_PBL": layers}, streamed=True)
    made = xp.asnumpy(gust.diagnose(inputs, workspace=_workspace(xp, (23, 31)), array_module=xp, shift=shift))
    np.testing.assert_allclose(made, gust.reference(file), atol=2e-4, equal_nan=True)


@pytest.mark.gpu
@pytest.mark.parametrize("carrier", ["QKE", "TKE_PBL", None])
def test_the_gust_compiles_in_binary32_and_gives_the_same_wind(monkeypatch, carrier):
    """A default run compiles every kernel in binary32.

    Breakage it prevents: the gust's running planes were read through pointers that have no binary32 form, so its
    compile failed, the kernel fell back to binary64 and every ensemble printed the compiler's message.
    """
    from woof import fp32_source
    xp = _cupy()
    frame = _frame(23, 31, 24, tke=carrier)
    inputs, shift = gust.member_inputs(state=None, fields=frame, streamed=True)
    text = fp32_source.rewrite(gust.SOURCE, gust.KERNEL_OPTIONS)
    assert text.startswith(fp32_source.MARKER) or fp32_source.MARKER in text
    kernel = xp.RawModule(code=text, options=gust.KERNEL_OPTIONS).get_function("member_gust_level")
    monkeypatch.setattr(gust, "_kernel", lambda _xp: kernel)
    fast = xp.asnumpy(gust.diagnose(inputs, workspace=_workspace(xp, (23, 31)), array_module=xp, shift=shift))
    # A column whose parcel sits on the threshold may take the next level's wind; the rest agree to 1 cm/s.
    apart = np.abs(fast - gust.reference(frame))
    assert (apart < 0.01).mean() > 0.99, np.sort(apart, axis=None)[-8:]


def test_the_severe_fields_keep_the_map_renderers_words_without_a_note(monkeypatch, capsys):
    """They are the renderer's own kernels, so a binary32 run compiles them as written and says nothing about it."""
    from woof import fp32
    from woof.ensemble import severe
    monkeypatch.setattr(fp32, "active", lambda: True)
    assert fp32.source_for(severe.source(), severe.KERNEL_OPTIONS) == severe.source()
    assert capsys.readouterr() == ("", "")


def test_member_without_its_rows_has_no_gust():
    assert gust.member_inputs(state=None, fields={"U10": 1, "V10": 1}, streamed=True) is None
    frame = _frame(3, 4, 12, tke=None)
    assert gust.member_inputs(state=None, fields=frame, streamed=True) is not None
    del frame["HFX"]
    assert gust.member_inputs(state=None, fields=frame, streamed=True) is None

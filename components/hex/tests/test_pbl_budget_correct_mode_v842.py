"""Correct mode PB1 to PB4: the heat and water that cross the ground reach the column of bl_ysu and bl_mynn.

THE BREAKAGE THIS PREVENTS: MPAS-A v8.4.2 warms a column over Noah land by (psfc/1000 hPa)^0.286 of its heat flux (14 %
short at 590 hPa), gives it 1 % less (YSU) or 2 % more (MYNN) water than the surface evaporated, and MYNN deletes every
downward vapour flux, so dew never leaves the air.  The budget is taken on the dry mass that todynamics multiplies the
rates by, from the slot drivers the MPAS suites run.  MYNN-EDMF over Noah land and the large-eddy mixing with varying
surface fluxes lost the same heat.
"""
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys import bl_mynn_v842 as mynn, pbl_budget_v842 as budget, ysu_v842 as ysu
from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842, correct_source, resolve_namelist

from test_mpasphys_correct_mode_v842 import deck

ALL = frozenset({"PB1", "PB2", "PB3", "PB4"})
CUDA = {"pbl": "hex-cuda"}


def test_the_findings_follow_the_schemes():
    ours = lambda config: {finding for finding in config.corrections if finding.startswith("PB")} - {"PB5", "PB6", "PB7"}   # filled cloud, rounding and friction, plumes, not the ground
    assert ours(resolve_namelist(deck(mode="correct"), backends=CUDA)) == ALL & {"PB1", "PB2"}        # YSU, Noah
    assert ours(resolve_namelist(deck("convection_permitting", mode="correct"), backends=CUDA)) == ALL      # MYNN, Noah
    assert not ours(resolve_namelist(deck(), backends=CUDA))                                    # exact
    skipped = resolve_namelist(deck("convection_permitting", mode="correct", skip="PB1"), backends=CUDA)
    assert ours(skipped) == ALL - {"PB1"}


@pytest.mark.parametrize("table", ["mpasphys_rrfs", "mpasphys_rrfs_44c0849"])
def test_the_rrfs_suites_correct_the_heat_of_noah_land(table):
    from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist

    def on(suite, mode="correct", skip=(), **options):
        rows = "\n".join(f"{key}='{value}'" for key, value in {"config_physics_suite": suite, **options}.items())
        config = route_namelist(f"&physics\n{rows}\n/", physics_mode=mode, correct_skip=skip, table_key=table)
        return "PB1" in config.corrections

    assert on("rrfs_convection_permitting") and on("rrfs_mesoscale_reference")                      # MYNN, YSU
    assert not on("rrfs_mesoscale_reference", mode="exact") and not on("rrfs_mesoscale_reference", skip=("PB1",))
    assert not on("hrrrv5")                                                                         # RUC divides its own
    assert on("hrrrv5", config_lsm_scheme="sf_noah") and on("hrrrv5", config_lsm_scheme="sf_noahmp")


def test_the_large_eddy_mixing_follows_the_land_scheme():
    from types import SimpleNamespace
    config = lambda land="sf_noah", mode="correct", skip=(): SimpleNamespace(
        mode=mode, selectors={"land_surface": land}, correct_skip=frozenset(skip))
    takes = budget.mixing_takes_land_heat
    assert takes(config()) and takes(config("sf_noahmp"))
    assert not any(map(takes, (config("sf_ruc"), config("off"), config(mode="exact"), config(skip=["PB1"]))))


def test_the_mynn_text_changes_only_where_it_is_wrong():
    exact = mynn.MYNN_MODULE_CUDA
    assert correct_source(exact, mynn.MYNN_TEXT_CORRECTIONS, (), "test") == exact
    corrected = correct_source(exact, mynn.MYNN_TEXT_CORRECTIONS, ALL, "test")
    changed = [(a, b) for a, b in zip(exact.splitlines(), corrected.splitlines()) if a != b]
    assert [b.split(" = ")[0] for _, b in changed] == ["rhosfc", "qvflux"]
    assert set(CORRECTIONS_V842) >= ALL


N, NZ, DT = 48, 40, 20.0
CONSTANTS = dict(cp=1004.5, g=9.80616, rovcp=287.0 / 1004.5, rovg=287.0 / 9.80616, rd=287.0, rv=461.6,
                 ep1=461.6 / 287.0 - 1.0, ep2=287.0 / 461.6, xlv=2.5e6, karman=0.4)


def _columns(psfc: float, night: bool):
    """Sheared, moist columns with MPAS_to_physics's densities and hydrostatic pressures (float64)."""
    r = np.random.default_rng(11)
    dz = np.repeat(np.minimum(40.0 * 1.12 ** np.arange(NZ), 900.0)[:, None], N, 1)
    z = np.cumsum(dz, 0) - 0.5 * dz
    t = r.uniform(285.0, 305.0, N) - np.where(z < 900.0, (0.0 if night else 9.7e-3) * z, 0.0)
    t = t - np.where(z >= 900.0, 6.0e-3 * (z - 900.0) + (0.0 if night else 7.0), 0.0)
    t = np.maximum(t, 210.0)
    qv = r.uniform(0.006, 0.016, N) * np.exp(-z / 2200.0)
    fall = np.exp(-9.80616 * dz / (287.0 * t * (1.0 + 0.608 * qv)))                       # hydrostatic, layer by layer
    p = psfc * np.cumprod(fall, 0) / np.sqrt(fall)
    dry = p / (287.0 * t * (1.0 + 1.608 * qv))
    rho = dry * (1.0 + qv)
    face = np.empty((NZ + 1, N))
    face[NZ] = psfc * np.prod(fall, 0)
    for k in range(NZ - 1, -1, -1):
        face[k] = face[k + 1] + 9.80616 * rho[k] * dz[k]
    ground = face[0]
    u = r.uniform(3.0, 9.0, N) * (z / 20.0) ** 0.15
    zero = np.zeros_like(qv)
    state = dict(u_p=u, v_p=0.3 * u, w_p=zero, t_p=t, pi_p=(p / 1e5) ** (287.0 / 1004.5), dz_p=dz, rho_p=rho, qv_p=qv,
                 qc_p=zero, qi_p=zero, qs_p=zero, psfc_p=ground, pres2_hyd_p=face,
                 pres_hyd_p=0.5 * (face[1:] + face[:-1]))
    state["th_p"] = t / state["pi_p"]
    surface = dict(hfx=r.uniform(-60, -20, N) if night else r.uniform(150, 400, N),
                   qfx=r.uniform(-2.5e-5, -8e-6, N) if night else r.uniform(5e-5, 2e-4, N),
                   ust=r.uniform(0.1, 0.3, N) if night else r.uniform(0.3, 0.7, N),
                   xland=np.where(np.arange(N) % 4 == 3, 2.0, 1.0), znt=np.full(N, 0.1),
                   hpbl=np.full(N, 150.0 if night else 1000.0))
    return state, surface, dry


def _budget(state, surface, dry, theta_rate, water_rates):
    """(theta heat W/m2, water kg/m2/s) of the column; todynamics multiplies the rates by the dry mass."""
    heat = 1004.5 * (theta_rate * state["rho_p"] * state["dz_p"]).sum(0)
    return heat, sum((rate * dry * state["dz_p"]).sum(0) for rate in water_rates)


def _ysu(cp, state, surface, corrections):
    f = lambda a: cp.asarray(np.ascontiguousarray(a), cp.float32)
    plane = lambda: cp.zeros((NZ, N), cp.float32)
    speed = np.hypot(state["u_p"][0], state["v_p"][0])
    resistance = 0.4 * speed / surface["ust"]
    diag = {k: f(v) for k, v in dict(znt=surface["znt"], ust=surface["ust"], hfx=surface["hfx"], qfx=surface["qfx"],
                                     wspd=speed, br=np.where(surface["hfx"] > 0, -0.1, 0.05), u10=0.8 * state["u_p"][0],
                                     v10=0.8 * state["v_p"][0], fm=resistance, fh=resistance).items()}
    diag.update({k: cp.zeros(N, cp.float32) for k in ("hpbl", "wstar", "delta")}, kpbl=cp.zeros(N, cp.int32))
    diag.update({k: plane() for k in ("kzh", "kzm", "kzq", "exch_h")})
    tend = {k: plane() for k in ("rthratenlw", "rthratensw", "rublten", "rvblten", "rthblten", "rqvblten", "rqcblten",
                                 "rqiblten")}
    ysu.driver_pbl({k: f(state[k]) for k in ("pres_hyd_p", "pres2_hyd_p", "t_p", "dz_p", "pi_p", "u_p", "v_p", "qv_p",
                                             "qc_p", "qi_p", "psfc_p")},
                   diag_physics=diag, sfc_input={"xland": f(surface["xland"])}, tend_physics=tend, constants=CONSTANTS,
                   dt=DT, config_ysu_pblmix=True, f_qc=True, f_qi=True,
                   device_math_header=ysu.shared_device_math_header(), corrections=corrections)
    np.testing.assert_array_equal(diag["hfx"].get(), np.float32(surface["hfx"]))             # the energy flux stays
    wide = lambda name: tend[name].get().astype(np.float64)
    return wide("rthblten"), [wide(n) for n in ("rqvblten", "rqcblten", "rqiblten")]


def _maths() -> str:
    found = sorted(Path.home().glob(".cache/gpuwm-hex/physics-resources/releases/*/v8.4.2/maths/*/"
                                    "bl-mynn-shared-maths.cuh"))
    if not found:
        pytest.skip("installed MYNN shared maths absent (woof hex physics-resources build)")
    return found[0].read_text()


def _mynn(cp, state, surface, corrections):
    level = lambda a: cp.asfortranarray(cp.asarray(np.asarray(a).T, cp.float32))
    f = lambda a: cp.asarray(np.ascontiguousarray(a), cp.float32)
    a = dict(delt=DT, do_restart=False, do_dacycling=False, icloud_bl=0, spp_pbl=0, errflg=0, initflag=1,
             errmsg=cp.empty(512, cp.uint8), f_qc=True, f_qi=True, f_qs=True, f_nc=False, f_ni=False, f_nifa=False,
             f_nwfa=False, f_nbca=False, f_qoz=False)
    for low, high, top in (("i", "i", N), ("j", "j", 1), ("k", "k", NZ)):
        for kind in ("d", "m", "t"):
            a[f"{low}{kind}s"], a[f"{high}{kind}e"] = 1, top + int(low == "k" and kind == "m")
    names = dict(dz="dz_p", u="u_p", v="v_p", th="th_p", tt="t_p", p="pres_hyd_p", exner="pi_p", rho="rho_p", qv="qv_p",
                 qc="qc_p", qi="qi_p", qs="qs_p")
    a.update({k: level(state[v]) for k, v in names.items()}, w=level(np.zeros((NZ + 1, N))))
    a.update({k: cp.zeros((N, NZ), cp.float32, order="F") for k in (
        "nc ni nifa nwfa nbca qoz qke qke_adv tsq qsq cov rublten rvblten rthblten rqvblten rqcblten rqiblten rqsblten "
        "rncblten rniblten rnwfablten rnifablten rnbcablten rqozblten exch_h exch_m el_pbl dqke qwt qshear qbuoy qdiss "
        "sh3d sm3d tke_pbl qc_bl qi_bl cldfra_bl edmf_a edmf_w edmf_qt edmf_thl edmf_ent edmf_qc sub_thl sub_sqv "
        "det_thl det_sqv rthraten").split()})
    kinematic = surface["hfx"] / (state["rho_p"][0] * 1004.5) + 0.608 * state["th_p"][0] * surface["qfx"] / state["rho_p"][0]
    one = np.ones(N)
    a.update({k: f(v) for k, v in dict(
        ps=state["psfc_p"], dx=3000.0 * one, znt=surface["znt"], xland=surface["xland"], ts=state["t_p"][0] + 1.0,
        qsfc=1.1 * state["qv_p"][0], ust=surface["ust"], ch=0.01 * one, hfx=surface["hfx"], qfx=surface["qfx"],
        rmol=-0.4 * 9.81 * kinematic / (state["th_p"][0] * surface["ust"] ** 3), uoce=0 * one, voce=0 * one,
        wspd=np.hypot(state["u_p"][0], state["v_p"][0]), pblh=surface["hpbl"], maxmf=0 * one, maxwidth=0 * one,
        ztop_plume=0 * one).items()}, kpbl=cp.ones(N, cp.int32), ktop_plume=cp.zeros(N, cp.int32))
    constants = cp.asarray([1004.5, 1846.4, 2106.0, 4190.0, 461.6 / 287.0 - 1.0, 287.0 / 461.6, 9.80616, 0.4, 1e5, 287.0,
                            461.6, 0.6112, 17.67, 29.65, 273.15, 3.5e5, 2.85e6, 2.5e6], cp.float32)
    mynn.MynnBlDriver(shared_math_source=_maths()).run(
        a, constants, options=mynn.MynnOptions.from_namelist({}), corrections=corrections | {"RP1", "RP7"})
    np.testing.assert_array_equal(a["hfx"].get(), np.float32(surface["hfx"]))
    wide = lambda name: a[name].get().astype(np.float64).T
    return wide("rthblten"), [wide(n) for n in ("rqvblten", "rqcblten", "rqiblten", "rqsblten")]


@pytest.fixture
def cp(monkeypatch):
    cupy = pytest.importorskip("cupy")
    monkeypatch.setenv("WOOF_HEX_NUMERICS", "fast")                                        # what a forecast runs
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    return cupy


@pytest.mark.gpu
@pytest.mark.parametrize("psfc", [100000.0, 60000.0])
@pytest.mark.parametrize("night", [False, True])
def test_ysu_gives_the_column_what_crossed_the_ground(cp, psfc, night):
    state, surface, dry = _columns(psfc, night)
    pi_s, land = (state["psfc_p"] / 1e5) ** (2.0 / 7.0), surface["xland"] < 1.5
    heat, water = _budget(state, surface, dry, *_ysu(cp, state, surface, ALL))
    assert (heat * pi_s)[land] == pytest.approx(surface["hfx"][land], rel=3e-3, abs=1.0)
    assert heat[~land] == pytest.approx(surface["hfx"][~land], rel=3e-3, abs=1.0)
    assert water == pytest.approx(surface["qfx"], rel=5e-4, abs=8e-8)
    heat, water = _budget(state, surface, dry, *_ysu(cp, state, surface, frozenset()))
    assert heat[land] == pytest.approx(surface["hfx"][land], rel=3e-3, abs=1.0)              # native: pi_s of it
    if not night:
        assert np.median(np.abs(water / surface["qfx"] - 1.0)) > 3e-3


@pytest.mark.gpu
@pytest.mark.parametrize("night", [False, True])
def test_mynn_gives_the_column_what_crossed_the_ground(cp, night):
    state, surface, dry = _columns(60000.0, night)
    land, change = surface["xland"] < 1.5, (1e5 / state["psfc_p"]) ** (2.0 / 7.0)
    rates, water = _mynn(cp, state, surface, ALL), None
    heat, water = _budget(state, surface, dry, *rates)
    assert water == pytest.approx(surface["qfx"], rel=1e-3, abs=1.5e-7)
    # The scheme's own dissipative heating is in both runs: PB1 alone adds (1/pi_s - 1)*HFX on land, nothing over water.
    without, _ = _budget(state, surface, dry, *_mynn(cp, state, surface, ALL - {"PB1"}))
    assert (heat - without)[land] == pytest.approx(((change - 1.0) * surface["hfx"])[land], rel=0.15)
    assert np.abs(heat - without)[~land].max() < 1e-3
    _, native = _budget(state, surface, dry, *_mynn(cp, state, surface, frozenset()))
    if night:
        assert np.abs(native).max() < 0.05 * np.abs(surface["qfx"]).min()                    # every downward flux deleted
    else:
        assert np.median(native / surface["qfx"]) > 1.005


def test_the_fork_rate_correction_is_the_change_over_dry_mass():
    """MY6's two formulas against q_new = q + (1 + qv)*(s_new - s), from the driver's s_new/(1 - s_new) (float64)."""
    r = np.random.default_rng(3)
    qv, qc, dt = r.uniform(1e-4, 0.025, 500), r.uniform(0.0, 2e-3, 500), 20.0
    sv, sc = qv / (1 + qv) + r.uniform(-2e-4, 2e-4, 500), qc / (1 + qv) * r.uniform(0.5, 1.5, 500)
    vapour, cloud = (sv / (1 - sv) - qv) / dt, (sc / (1 - sv) - qc) / dt                   # as the driver returns them
    fixed = vapour / (1 + (qv + dt * vapour))
    assert fixed == pytest.approx((1 + qv) * (sv - qv / (1 + qv)) / dt, rel=1e-9, abs=1e-16)
    assert cloud * (1 - dt * fixed) - qc * fixed == pytest.approx((1 + qv) * (sc - qc / (1 + qv)) / dt, rel=1e-9, abs=1e-16)


def _mynn_edmf(cp, state, surface, corrections):
    """MYNN-EDMF v6.1.1, the hrrrv5 default's module, through its MPAS driver and the slot's PB1 and MY6 steps."""
    from types import SimpleNamespace
    from woof.hex.mpasphys.rrfs import bl_mynnedmf_v611 as edmf
    a = dict(edmf.option_arguments({}))
    for low, high, top in (("i", "i", N), ("j", "j", 1), ("k", "k", NZ)):
        for kind in ("d", "m", "t"):
            a[f"{low}{kind}s"], a[f"{high}{kind}e"] = 1, top + int(low == "k" and kind != "t")
    volumes = dict(dz="dz_p", u="u_p", v="v_p", w="w_p", th="th_p", tk="t_p", p="pres_hyd_p", exner="pi_p", rho="rho_p",
                   qv="qv_p", qc="qc_p", qi="qi_p", qs="qs_p", pint="pres2_hyd_p")
    one = np.ones(N)
    planes = dict(dx=3000.0 * one, znt=surface["znt"], xland=surface["xland"], ts=state["t_p"][0] + 1.0,
                  qsfc=1.1 * state["qv_p"][0], ps=state["psfc_p"], ust=surface["ust"], ch=0.01 * one, hfx=surface["hfx"],
                  qfx=surface["qfx"], wspd=np.hypot(state["u_p"][0], state["v_p"][0]), pblh=surface["hpbl"])
    rates = ("rqvblten", "rqcblten", "rqiblten", "rqsblten")
    for name, spec in edmf.ARGUMENTS.items():
        if name not in a and not spec["dimensions"]:
            a[name] = name in ("f_qc", "f_qi", "f_qs") if spec["kind"] == "bool" else 0
    a.update(delt=DT, initflag=1, nchem=1, ndvel=1)
    for name, spec in edmf.ARGUMENTS.items():
        if not spec["dimensions"]:
            continue
        if spec["optional"] and name not in volumes and name not in rates:
            a[name] = None
            continue
        shape = edmf.argument_shape(spec, a)
        host = np.zeros(shape, np.int32 if "int" in str(spec["kind"]) else np.float32, order="F")
        if name in volumes:
            values = state[volumes[name]][:shape[1]].T
            host[:, :values.shape[1], 0] = values
        elif name in planes:
            host[:, 0] = planes[name]
        a[name] = cp.asarray(host, order="F")
    call = SimpleNamespace(corrections=corrections)
    budget.mynnedmf_land_heat(call, a)
    edmf.MynnEdmfCuda().run(a)
    budget.mynnedmf_dry_mass_rates(call, a)
    wide = lambda name: a[name].get().astype(np.float64)[:, :NZ, 0].T
    return wide("rthblten"), [wide(name) for name in rates]


@pytest.mark.gpu
def test_the_rrfs_mynn_edmf_gives_the_column_the_water_that_crossed_the_ground(cp):
    state, surface, dry = _columns(100000.0, False)
    _, water = _budget(state, surface, dry, *_mynn_edmf(cp, state, surface, frozenset({"MY6"})))
    assert water == pytest.approx(surface["qfx"], rel=3e-3, abs=2e-7)
    _, native = _budget(state, surface, dry, *_mynn_edmf(cp, state, surface, frozenset()))
    assert np.median(np.abs(native / surface["qfx"] - 1.0)) > 3e-3


@pytest.mark.gpu
def test_the_rrfs_mynn_edmf_gives_the_column_the_heat_of_noah_land(cp):
    state, surface, dry = _columns(60000.0, False)
    land, change = surface["xland"] < 1.5, (1e5 / state["psfc_p"]) ** (2.0 / 7.0)
    heat, _ = _budget(state, surface, dry, *_mynn_edmf(cp, state, surface, frozenset({"MY6", "PB1"})))
    without, _ = _budget(state, surface, dry, *_mynn_edmf(cp, state, surface, frozenset({"MY6"})))
    assert (heat - without)[land] == pytest.approx(((change - 1.0) * surface["hfx"])[land], rel=0.15)
    assert np.abs(heat - without)[~land].max() < 1e-3


@pytest.mark.gpu
def test_the_large_eddy_mixing_reads_the_heat_of_land_over_the_exner_function(cp):
    from types import SimpleNamespace
    planes = {("diag_physics", "hfx"): [300.0, 300.0, -20.0], ("sfc_input", "xland"): [1.0, 2.0, 1.0],
              ("diag", "surface_pressure"): [6.0e4, 6.0e4, 8.4e4]}
    field = lambda pool, name: cp.asarray(planes[pool, name], cp.float32)
    config = SimpleNamespace(mode="correct", selectors={"land_surface": "sf_noah"}, correct_skip=frozenset())
    assert budget.mixing_heat_flux(config, field).get() == pytest.approx(
        [300.0 * (1.0 / 0.6) ** (2.0 / 7.0), 300.0, -20.0 * (1.0 / 0.84) ** (2.0 / 7.0)], rel=1e-6)
    config.mode = "exact"
    assert budget.mixing_heat_flux(config, field).get() == pytest.approx([300.0, 300.0, -20.0], rel=1e-7)


@pytest.mark.gpu
def test_the_large_eddy_mixing_on_arwens_physics_gets_the_whole_heat_of_land(cp, monkeypatch):
    from collections import Counter
    from types import SimpleNamespace
    from woof.hex.cuda_arwen_physics_v841 import PersistentTwoPhaseCudaPhysicsBackendV841 as Backend
    plane = lambda *values: cp.asarray([values], cp.float32)
    fields = dict(ust=plane(0.3, 0.3), hfx=plane(300, 300), qfx=plane(1e-4, 1e-4), xland=plane(1, 2), lakemask=plane(0, 0),
                  psfc=plane(7e4, 7e4))
    seam = SimpleNamespace(
        _cfg=SimpleNamespace(bl_pbl_physics=0, sf_surface_physics=2, sf_lake_physics=0, physics_mode="correct"),
        _driver=SimpleNamespace(fields=fields),
        surface_fluxes_device=lambda: {k: fields[k].reshape(2) for k in ("ust", "hfx", "qfx")})
    given = {}
    les = SimpleNamespace(set=given.__setitem__, counts=Counter())
    phase = SimpleNamespace(_phase="begun", _les_columns=None, _seam=seam)
    for word, over in (("1", (1.0 / 0.7) ** (2.0 / 7.0)), ("0", 1.0)):
        monkeypatch.setenv("WOOF_PBL_LAND_HEAT", word)
        Backend.refresh_les(phase, les)
        assert given["hfx"].get() == pytest.approx([300.0 * over, 300.0], rel=1e-6)
    assert fields["hfx"].get().tolist() == [[300.0, 300.0]] and set(given) == {"ustm", "hfx", "qfx"}

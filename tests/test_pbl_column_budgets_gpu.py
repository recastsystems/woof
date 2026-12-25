"""Every boundary layer, and the mixing of a run without one, closes the heat and the water of real columns.

THE BREAKAGE THIS PREVENTS: on ground at 771 hPa a run without a boundary-layer scheme gave the air 380 of the 408 W/m2
the land gave up, and QNSE 393 of 517; TEMF gave it 504 of 437; k-epsilon and UW lost or made up to 2% and 5% of the
evaporation (docs/regional-fast.md, "Land and boundary-layer fixes on by default").  The columns are cut from 3 km
forecasts: low and high ground, wet and dry, day and night, over snow and over the sea.  The numerics and the defaults
are those of a plain ``woof forecast``.

A budget is a difference of float32 values over the step, and in a mixed layer every level rounds alike: one unit of
300 K in 4,000 kg/m2 is 2 W/m2 at a 60 s step.  So the columns take a 300 s step, and each is run at eight temperatures a
degree or so apart: the rounding differs among them, a missing flux does not.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _N = cp.cuda.runtime.getDeviceCount()
except Exception:                                     # pragma: no cover
    _N = 0
if not _N:
    pytest.skip("no CUDA device", allow_module_level=True)

pytestmark = pytest.mark.gpu

import _pbl_columns as columns  # noqa: E402
from woof.core import pbl_budget  # noqa: E402

COLUMNS = columns.columns()
SHIFTS = (0.0, 0.37, -0.61, 1.13, -0.23, 0.71, -1.07, 0.93)
#: EEPS's binary32 column scatters by 1 W/m2 from start to start, either way: 48 starts give -0.05 +- 0.16, the eight
#: above +0.50.
MORE_SHIFTS = {"EEPS": SHIFTS + tuple(float(x) for x in np.random.default_rng(1).uniform(-1.2, 1.2, 40))}
HIGH, LOW = "high dry day", "low wet day"
CLOSED = dict(rel=2e-3, abs=0.5), dict(rel=1e-3, abs=3e-8)      # W/m2 and kg/m2/s, test_pbl_budget_gpu.py's limits


def _road(pbl, measure, sfclay=1, *, cpm=0.0, dt=300.0, **more):
    """``measure``: what the scheme conserves (columns.budget).  ``cpm``: it divides HFX by cp*(1 + cpm*qv)."""
    return dict(bl_pbl_physics=pbl, sf_sfclay_physics=sfclay, dt=dt, **more), measure, cpm


ROADS = {
    "none, TKE": _road(0, "heat_dry", cpm=0.8, km_opt=2), "none, 3-D Smagorinsky": _road(0, "heat_dry", cpm=0.8, km_opt=3),
    "none, SMS-3DTKE": _road(0, "heat_dry", cpm=0.8, km_opt=5),
    "YSU": _road(1, "theta_heat"), "MYJ": _road(2, "theta_heat", 2), "GFS": _road(3, "static", 3, cpm=0.8),
    "QNSE": _road(4, "heat", 4), "MYNN": _road(5, "heat", 5, cpm=0.84), "ACM2": _road(7, "theta_heat", 7, cpm=0.84),
    "BouLac": _road(8, "theta_heat"), "UW": _road(9, "static"), "TEMF": _road(10, "heat", 10),
    "Shin-Hong": _road(11, "theta_heat"), "GBM": _road(12, "heat"), "EEPS": _road(16, "theta_heat", cpm=0.85),
    "k-epsilon": _road(17, "theta_heat"), "MRF": _road(99, "static", cpm=0.8), "GFS v17": _road(901, "static"),
    "SASE": _road(900, "theta_heat", km_opt=0),
    "YSU, slab": _road(1, "theta_heat", sf_surface_physics=1), "YSU, RUC": _road(1, "theta_heat", sf_surface_physics=3),
    "YSU, Noah-MP": _road(1, "theta_heat", sf_surface_physics=4), "QNSE, RUC": _road(4, "heat", 4, sf_surface_physics=3),
    "ACM2, Pleim-Xiu": _road(7, "theta_heat", 7, cpm=0.84, sf_surface_physics=7),
    "GFS, RUC": _road(3, "static", 3, cpm=0.8, sf_surface_physics=3), "UW, RUC": _road(9, "static", sf_surface_physics=3),
    "GBM, RUC": _road(12, "heat", sf_surface_physics=3), "MRF, RUC": _road(99, "static", cpm=0.8, sf_surface_physics=3),
    "GFS v17, RUC": _road(901, "static", sf_surface_physics=3),
}
#: HFX is formed from potential temperature, so its energy is pi_s*HFX: by every surface layer but TEMF's over water, and
#: by RUC over land.  These six take it as energy over the sea too (pbl_budget's note says why it stays).
ENERGY_OVER_WATER = (3, 9, 10, 12, 99, 901)


@pytest.fixture(autouse=True)
def plain_run(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    for name in (*pbl_budget.ENVS, "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    yield monkeypatch
    cp.get_default_memory_pool().free_all_blocks()


def _budget(road, column, shifts=SHIFTS, steps=4):
    """What the ground gives and what the column gets: heat W/m2 without the scheme's own friction, water kg/m2/s."""
    settings, measure, cpm = ROADS[road]
    rows = []
    for shift in shifts:
        col = dict(COLUMNS[column])
        col.update(theta=col["theta"] + shift, tsk=col["tsk"] + shift)
        r = columns.budget(*columns.column_state(col, **settings), steps=steps)
        sea = float(col["xland"]) > 1.5
        potential = settings["bl_pbl_physics"] not in ENERGY_OVER_WATER if sea else settings.get("sf_surface_physics") == 3
        # MYNN's flux enters with the density of the ground pressure and its first layer has that of its own middle.
        denser = r["p_ratio"] if settings["bl_pbl_physics"] == 5 else 1.0
        rows.append((r["hfx"] * (r["pi_s"] if potential else 1.0) * denser / (1.0 + cpm * r["qv1"]),
                     r[measure] - r["friction"], r["qfx"] * denser, r["water"]))
    return np.mean(rows, axis=0)


@pytest.mark.parametrize("column", COLUMNS)
@pytest.mark.parametrize("road", ROADS)
def test_the_column_receives_what_the_ground_gives(road, column):
    hfx, heat, qfx, water = _budget(road, column, MORE_SHIFTS.get(road, SHIFTS))
    assert water == pytest.approx(qfx, **CLOSED[1])
    if road == "SASE":                                # its subgrid energy goes back to heat inside its own step
        assert heat > hfx - 0.5
    else:
        assert heat == pytest.approx(hfx, **CLOSED[0])


@pytest.mark.parametrize("road,switch,off", [
    ("none, TKE", pbl_budget.LAND_HEAT_ENV, 0.05), ("none, 3-D Smagorinsky", pbl_budget.LAND_HEAT_ENV, 0.05),
    ("none, SMS-3DTKE", pbl_budget.LAND_HEAT_ENV, 0.05), ("QNSE", pbl_budget.LAND_HEAT_ENV, 0.05),
    ("QNSE", pbl_budget.SURFACE_FLUX_ENV, 0.05), ("MYJ", pbl_budget.SURFACE_FLUX_ENV, 0.05),
    ("TEMF", pbl_budget.LAND_HEAT_ENV, 0.05), ("TEMF", pbl_budget.AIR_DENSITY_ENV, 0.05),
    ("MRF", pbl_budget.AIR_DENSITY_ENV, 0.05), ("YSU, slab", pbl_budget.LAND_HEAT_ENV, 0.05),
    ("ACM2, Pleim-Xiu", pbl_budget.LAND_HEAT_ENV, 0.05), ("GFS, RUC", pbl_budget.LAND_HEAT_ENV, 0.05),
    ("UW, RUC", pbl_budget.LAND_HEAT_ENV, 0.05), ("GBM, RUC", pbl_budget.LAND_HEAT_ENV, 0.05),
    ("MRF, RUC", pbl_budget.LAND_HEAT_ENV, 0.05), ("GFS v17, RUC", pbl_budget.LAND_HEAT_ENV, 0.05)])
def test_wrf_text_misses_the_heat_on_high_ground(plain_run, road, switch, off):
    plain_run.setenv(switch, "0")
    hfx, heat, _, _ = _budget(road, HIGH)
    assert hfx > 50.0 and abs(heat - hfx) > off * hfx


HIGH_WATER = {
    "GFS": (3, 3), "UW": (9, 1), "UW, MYNN": (9, 5), "GBM": (12, 1), "MRF": (99, 1), "GFS v17": (901, 1),
    "GFS v17, 91": (901, 91)}


def _lake(lake=True, height=1900.0, shift=0.0, **settings):
    """The column over ground at 798 hPa as one over water 8 K warmer than its air."""
    col = dict(COLUMNS["high wet day"])
    air = float(col["theta"][0]) * (float(col["psfc"]) / 1.0e5) ** columns.KAPPA
    col.update(xland=2.0, veg=17, soil=14, tsk=air + 8.0 + shift, theta=col["theta"] + shift, snow=0.0)
    return columns.column_state(col, height=height, lake=lake, **settings)


@pytest.mark.parametrize("water", ["lake", "no lake mask"])
@pytest.mark.parametrize("road", HIGH_WATER)
def test_a_lake_at_1900_m_heats_the_air_by_what_it_gives(plain_run, road, water):
    """THE BREAKAGE THIS PREVENTS: its surface layer publishes a flux of potential temperature, which these schemes took as
    W/m2, so the air got 6.6% more heat than the water lost."""
    pbl, sfclay = HIGH_WATER[road]
    cpm = 0.8 if pbl in (3, 99) else 0.0
    measure = "heat" if pbl == 12 else "static"

    def mean():
        rows = []
        for shift in SHIFTS:
            r = columns.budget(*_lake(water == "lake", shift=shift, bl_pbl_physics=pbl, sf_sfclay_physics=sfclay, dt=300.0),
                               steps=4)
            rows.append((r["pi_s"] * r["hfx"] / (1.0 + cpm * r["qv1"]), r[measure] - r["friction"], r["pi_s"]))
        return np.mean(rows, axis=0)

    gives, gets, pi_s = mean()
    print(f"HIGHWATER {road} {water}: gives {gives:.2f} gets {gets:.2f} pi_s {pi_s:.4f}")
    # MYNN's surface layer starts at a small flux: 16 W/m2, of which the error was 1.1.
    assert gives > 15.0 and gets == pytest.approx(gives, **CLOSED[0])
    plain_run.setenv(pbl_budget.LAND_HEAT_ENV, "0")
    gives, gets, pi_s = mean()
    print(f"HIGHWATER {road} {water}, switch 0: gives {gives:.2f} gets {gets:.2f}")
    assert gets == pytest.approx(gives / pi_s, **CLOSED[0])


OCEANS = {"Pollard": dict(sf_ocean_physics=1), "PWP": dict(sf_ocean_physics=2, ocean_levels=30)}


def _coupled(ocean, *, sea, steps, pbl=901, monkeypatch=None):
    """One column over a prognostic ocean: the heat (W/m2) the ocean was handed at each step, and the final state."""
    from woof.core import surface_ocean
    settings = dict(bl_pbl_physics=pbl, sf_sfclay_physics=1, dt=300.0, oml_hml0=50.0,
                    ocean_mld_climatology="configured_uniform_mld", **OCEANS[ocean])
    if sea:
        col = dict(COLUMNS["cold air over sea"])            # 15 K warmer: PWP takes no sea below freezing
        made = columns.column_state(dict(col, theta=col["theta"] + 15.0, tsk=col["tsk"] + 15.0), **settings)
    else:                                                  # PWP leaves lakes to the lake model: high water without a mask
        made = _lake(ocean == "Pollard", **settings)
    given, step = [], surface_ocean.launch_ocean_step
    monkeypatch.setattr(surface_ocean, "launch_ocean_step", lambda fields, **kw: (
        given.append(float(fields["hfx"].mean())), step(fields, **kw))[1])
    r = columns.budget(*made, steps=steps)
    monkeypatch.setattr(surface_ocean, "launch_ocean_step", step)
    return r, given, made


@pytest.mark.parametrize("ocean", OCEANS)
def test_an_ocean_gives_high_water_s_heat_and_the_sea_does_not_change(plain_run, ocean):
    r, given, _ = _coupled(ocean, sea=False, steps=4, monkeypatch=plain_run)
    print(f"OCEAN {ocean} high: published {r['hfx']:.2f} ocean gives {given[-1]:.2f} air gets {r['static']:.2f}")
    assert given[-1] == pytest.approx(r["pi_s"] * r["hfx"], rel=1e-5)
    assert r["static"] == pytest.approx(given[-1], rel=2e-3, abs=2.0)      # one column, not the mean of eight

    def sea():
        r, given, (state, _, driver) = _coupled(ocean, sea=True, steps=4, monkeypatch=plain_run)
        assert given[-1] == pytest.approx(r["hfx"], rel=1e-6) and abs(r["hfx"]) > 50.0
        fields = {n: driver.fields[n].get() for n in ("hfx", "qfx", "tsk", "tml" if ocean == "Pollard" else "om_tmp")}
        return dict(fields, rtheta=driver.pbl_tendencies.rtheta.get(), rqv=driver.pbl_tendencies.rqv.get())
    on = sea()
    plain_run.setenv(pbl_budget.LAND_HEAT_ENV, "0")
    off = sea()
    assert all(on[name].tobytes() == off[name].tobytes() for name in on)


@pytest.mark.parametrize("road,switch,off", [
    ("k-epsilon", pbl_budget.COLUMN_WATER_ENV, 1e-2), ("UW", pbl_budget.COLUMN_WATER_ENV, 1e-2),
    ("QNSE", pbl_budget.COLUMN_WATER_ENV, 1e-2), ("MYJ", pbl_budget.COLUMN_WATER_ENV, 1e-2),
    ("GFS", pbl_budget.COLUMN_WATER_ENV, 2e-3), ("MRF", pbl_budget.AIR_DENSITY_ENV, 0.1),
    ("SASE", pbl_budget.AIR_DENSITY_ENV, 1e-2), ("GBM", pbl_budget.COLUMN_WATER_ENV, 1e-2)])
def test_wrf_text_misses_the_water_of_a_humid_column(plain_run, road, switch, off):
    plain_run.setenv(switch, "0")
    _, _, qfx, water = _budget(road, LOW)
    assert qfx > 5.0e-5 and abs(water - qfx) > off * qfx


def test_the_counter_gradient_flux_of_k_epsilon_makes_no_heat(plain_run):
    """Its potential-energy equation needs an hour and a half to fill: then WRF's divergence doubles the surface heat."""
    hfx, heat, _, _ = _budget("k-epsilon", HIGH, shifts=(0.0,), steps=90)
    assert heat == pytest.approx(hfx, **CLOSED[0])
    plain_run.setenv(pbl_budget.KEPS_HEAT_ENV, "0")
    hfx, heat, _, _ = _budget("k-epsilon", HIGH, shifts=(0.0,), steps=90)
    assert heat > 1.5 * hfx


def _dry_ground(sfclay, land):
    """Latent and sensible heat (W/m2) of dry high ground after 10 min, and its moisture exchange over its heat exchange."""
    settings = dict(bl_pbl_physics=1 if sfclay == 1 else 3, sf_sfclay_physics=sfclay, sf_surface_physics=land, dt=60.0)
    state, cfg, driver = columns.column_state(COLUMNS[HIGH], **settings)
    if land == 1:                                    # the slab's moisture is a number of its land-use table
        driver.fields["mavail"].fill(0.05)
    r = columns.budget(state, cfg, driver, steps=10)
    flqc, flhc = (float(driver.fields[name].mean()) for name in ("flqc", "flhc"))
    return 2.5e6 * r["qfx"], r["hfx"], 1004.5 * flqc / flhc


def test_dry_sand_under_the_gfs_surface_layer_does_not_evaporate_like_a_lake(plain_run):
    """RUC's nearly dry sand gave the air 890 W/m2 of latent heat at noon, against 4 under the MM5 layer."""
    lh, hfx, _ = _dry_ground(3, land=3)
    assert hfx > 100.0 and lh < max(2.0 * _dry_ground(1, land=3)[0], 50.0)
    plain_run.setenv(pbl_budget.GFS_MAVAIL_ENV, "0")
    assert _dry_ground(3, land=3)[0] > 3.0 * lh


def test_the_slab_under_the_gfs_surface_layer_evaporates_by_its_moisture(plain_run):
    """The slab's evaporation is FLQC times a difference of humidity (module_sf_slab.F:411), so FLQC must hold the share of
    wet ground, 0.05 here; the air's own heat capacity is up to 1 % above cp."""
    lh, hfx, share = _dry_ground(3, land=1)
    assert hfx > 100.0 and share == pytest.approx(0.05, rel=0.01)
    assert _dry_ground(1, land=1)[2] <= 0.05         # the MM5 layer adds a resistance for moisture
    plain_run.setenv(pbl_budget.GFS_MAVAIL_ENV, "0")
    wet, _, share = _dry_ground(3, land=1)
    assert share == pytest.approx(1.0, rel=0.01) and wet > 3.0 * lh


@pytest.mark.parametrize("road", ["QNSE", "MYJ"])
def test_a_deep_mixed_layer_does_not_round_one_way(road, plain_run):
    """At the 15 s step of a 3 km run QNSE's solve in full temperatures left a deep dry layer 2 W/m2 off, always the same
    way: every level of a mixed layer rounds alike."""
    plain_run.setitem(ROADS, road, _road(ROADS[road][0]["bl_pbl_physics"], ROADS[road][1],
                                         ROADS[road][0]["sf_sfclay_physics"], dt=15.0))
    hfx, heat, _, _ = _budget(road, HIGH, steps=40)
    assert heat == pytest.approx(hfx, **CLOSED[0])


def test_strict_keeps_wrf(plain_run):
    """WRF's own text has every one of these errors: strict numerics and physics.mode = "exact" keep it."""
    from types import SimpleNamespace
    from woof import correct_mode
    cfg = lambda pbl, mode="correct", **more: SimpleNamespace(**{
        "bl_pbl_physics": pbl, "sf_surface_physics": 2, "diff_opt": 2, "isfflx": 1, **correct_mode.resolve(mode).settings, **more})
    checks = {pbl_budget.land_heat_applies: (0, 1, 2, 4, 10), pbl_budget.surface_flux_applies: (2, 4),
              pbl_budget.column_water_in_kernel: (2, 3, 4), pbl_budget.column_water_applies: (9, 12, 17, 99),
              pbl_budget.air_density_applies: (10, 99, 900), pbl_budget.keps_heat_applies: (17,)}
    gfs = dict(sf_sfclay_physics=3, sf_surface_physics=3)
    assert pbl_budget.gfs_mavail_applies(cfg(3, **gfs)) and not pbl_budget.gfs_mavail_applies(cfg(3, "exact", **gfs))
    for applies, schemes in checks.items():
        assert all(applies(cfg(pbl)) for pbl in schemes), applies.__name__
        assert not any(applies(cfg(pbl, "exact")) for pbl in schemes), applies.__name__
    assert not pbl_budget.land_heat_applies(cfg(0, isfflx=0))           # a prescribed kinematic flux, nothing to correct
    assert not pbl_budget.land_heat_applies(cfg(4, sf_surface_physics=3))   # RUC's HFX is already divided by pi_s
    plain_run.setenv("GPUWM_WRF_EXACT", "1")
    for applies, schemes in checks.items():
        assert not any(applies(cfg(pbl)) for pbl in schemes), applies.__name__
    for name in (pbl_budget.SURFACE_FLUX_ENV, pbl_budget.KEPS_HEAT_ENV):
        plain_run.setenv(name, "1")
    with pytest.raises(ValueError, match="refused under strict numerics"):
        pbl_budget.surface_flux_applies(cfg(4))
    with pytest.raises(ValueError, match="refused under strict numerics"):
        pbl_budget.keps_heat_applies(cfg(17))

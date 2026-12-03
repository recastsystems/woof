"""A sea-ice column of woof's prognostic ice that crosses Noah-MP's threshold mid-run, on one rank and several.

THE BREAKAGE THIS GUARDS (hex 0.7.0 demo pair, global 10 km L127 tempo_edmf, 8 ranks, 2026-11-27): at step 907 one
ice-edge column on rank 6 melted below xice 0.02.  It kept MPAS's sea-ice categories (xland 1, ivgtyp ISICE), so
Noah-MP's layout called the ocean column glacier, and the census check against the init's classification stopped the
run (sea_ice 142570 -> 142569, glacier 150805 -> 150806).  woof.hex.engine_ice_crossing converts the crossing to open
water before the step's physics and makes that layout the census authority.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.core.noahmp_runtime import classify_noahmp_surface
from woof.hex.cuda_arwen_physics_v841 import (
    PersistentTwoPhaseCudaPhysicsBackendV841 as Backend,
    _GLACIER_CUDA_PROVENANCE,
)
from woof.hex.engine_ice_crossing import LOG_PREFIX, EngineIceCrossings, engine_ice_live

ISICE, ISWATER, THR = 15, 17, 0.02
NSOIL = 4

#            0 land  1 glac  2 glac*  3 ice  4 ice  5 ice   6 wat  7 wat  8 wat+ice 9 lake 10 wat 11 wat
XLAND = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
XICE = [0.0, 0.0, 0.01, 0.9, 0.3, 0.025, 0.0, 0.0, 0.3, 0.6, 0.0, 0.0]
IVG = [5, ISICE, ISICE, ISICE, ISICE, ISICE, ISWATER, ISWATER, ISWATER, ISWATER, ISWATER, ISWATER]
#: woof.ocean.seaice ice_initialize: lake < .5 and (xland > 1.5 or xice > 0); column 9 is a lake.
MASK = [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1]

#: step -> {column: xice written by that step's ice_step (after its LSM)}
SCHEDULE = {2: {5: np.float32(0.015)},           # ice-edge melt below the threshold (the step-907 event)
            4: {10: np.float32(0.05)},           # open water freezes above it
            6: {10: np.float32(0.005)},          # and melts again
            7: {8: np.float32(0.01), 2: np.float32(0.0)}}  # no category crossing for Noah-MP's classes


def fields_for(cols):
    n = len(cols)
    pick = lambda values, dtype: np.asarray([values[c] for c in cols], dtype=dtype).reshape(1, n)
    f = {"xland": pick(XLAND, np.float32), "xice": pick(XICE, np.float32), "ivgtyp": pick(IVG, np.int32),
         "isltyp": np.where(pick(IVG, np.int32) == ISWATER, 14, np.where(pick(IVG, np.int32) == ISICE, 16, 6)
                            ).astype(np.int32),
         "ice_ocean_mask": pick(MASK, np.float32), "ice_volume": pick(XICE, np.float32) * np.float32(2)}
    for name, value in (("vegfra", 0.0), ("tmn", 271.0), ("snow", 30.0), ("snowc", 1.0), ("snowh", 0.1),
                        ("albedo", 0.7), ("albbck", 0.8), ("emiss", 0.97), ("embck", 0.98), ("sst", 271.4),
                        ("tsk", 255.0)):
        f[name] = np.full((1, n), value, dtype=np.float32)
    for name, value in (("tslb", 260.0), ("smois", 1.0), ("sh2o", 0.0)):
        f[name] = np.full((NSOIL, 1, n), value, dtype=np.float32)
    return f


def engine_census(f):
    """What the engine publishes from its device layout at the LSM (noahmp_surface_device.layout)."""
    m = classify_noahmp_surface(f["xland"], f["xice"], f["ivgtyp"], xice_threshold=THR, isice=ISICE)
    census = {"land": int(m["sflx_land"].sum()), "water": int(m["open_water"].sum()),
              "sea_ice": int(m["sea_ice"].sum()), "glacier": int(m["glacier"].sum())}
    if census["glacier"]:
        census["glacier_path"] = _GLACIER_CUDA_PROVENANCE
    return census


def initial_classification(cols):
    f = fields_for(cols)
    m = classify_noahmp_surface(f["xland"], f["xice"], f["ivgtyp"], xice_threshold=THR, isice=ISICE)
    return {"sflx_land_columns": int(m["sflx_land"].sum()), "open_water_columns": int(m["open_water"].sum()),
            "sea_ice_columns": int(m["sea_ice"].sum()), "glacier_columns": int(m["glacier"].sum())}


def rank(cols, *, converter=True):
    f = fields_for(cols)
    params = SimpleNamespace(xice_threshold=THR, land_use=SimpleNamespace(isice=ISICE, iswater=ISWATER))
    seam = SimpleNamespace(_driver=SimpleNamespace(fields=f, noahmp_params=params), last_noahmp_census=None)
    init = {k: [v[c] for c in cols] for k, v in (("xland", XLAND), ("xice", XICE), ("ivgtyp", IVG))}
    b = SimpleNamespace(_seam=seam, _constructor=SimpleNamespace(
        expected_surface_classification=lambda: initial_classification(cols)))
    if converter:
        b._engine_ice = EngineIceCrossings(seam, init)
    return b


def run_step(b, step, cols):
    """One composite step: the backend's pre-physics hook, the engine's LSM census, the check, the ice step."""
    Backend._engine_ice_step(b, step)
    f = b._seam._driver.fields
    b._seam.last_noahmp_census = engine_census(f)
    checked = dict(Backend._validate_noahmp_census(b, require=True))
    for column, value in SCHEDULE.get(step, {}).items():
        if column in cols:
            f["xice"][0, cols.index(column)] = value
    return checked


ALL = list(range(12))


def test_the_step_907_event_stops_a_run_without_the_conversion():
    """The defect as it was: the authority is the init's classification and the melted column becomes glacier."""
    b = rank(ALL, converter=False)
    for step in (1, 2):
        run_step(b, step, ALL)
    with pytest.raises(ValueError, match="census/provenance differs") as error:
        run_step(b, 3, ALL)
    assert "'sea_ice': 4, 'glacier': 3" in str(error.value) and "'sea_ice': 5, 'glacier': 2" in str(error.value)


def test_one_rank_converts_the_crossing_to_open_water_and_the_check_passes(capsys):
    b = rank(ALL)
    f = b._seam._driver.fields
    first = run_step(b, 1, ALL)
    assert first == engine_census(fields_for(ALL))
    run_step(b, 2, ALL)
    capsys.readouterr()
    third = run_step(b, 3, ALL)            # column 5 melted to 0.015 at the end of step 2
    err = capsys.readouterr().err
    assert f"{LOG_PREFIX} step 3: 1 sea-ice column(s) melted" in err
    assert third["glacier"] == 2 and third["sea_ice"] == 4 and third["water"] == 5
    c = 5
    assert f["xland"][0, c] == 2 and f["ivgtyp"][0, c] == ISWATER and f["isltyp"][0, c] == 14
    assert f["snow"][0, c] == 0 and f["snowh"][0, c] == 0 and f["albedo"][0, c] == np.float32(.08)
    assert np.all(f["tslb"][:, 0, c] == np.float32(273.16)) and np.all(f["sh2o"][:, 0, c] == 1)
    assert f["tmn"][0, c] == f["sst"][0, c]
    assert f["xice"][0, c] == np.float32(0.015)          # the ice owner's area is left to the ice owner
    # Every column that did not cross is untouched.
    fresh = fields_for(ALL)
    for name, value in f.items():
        others = np.delete(value.reshape(-1, 12), [5], axis=1)
        expect = np.delete(fresh[name].reshape(-1, 12), [5], axis=1)
        assert np.array_equal(others, expect), name


def test_freeze_and_remelt_follow_and_land_ice_and_lakes_never_convert(capsys):
    b = rank(ALL)
    f = b._seam._driver.fields
    seen = [run_step(b, step, ALL) for step in range(1, 10)]
    err = capsys.readouterr().err
    assert f"{LOG_PREFIX} step 5: 0 sea-ice column(s) melted below xice 0.02 -> open water, 1 open-water" in err
    assert f"{LOG_PREFIX} step 7: 1 sea-ice column(s) melted" in err
    assert err.count(f"{LOG_PREFIX} step") == 3
    assert seen[4]["sea_ice"] == 5 and seen[6]["sea_ice"] == 4      # column 10 as ice at step 5, water at step 7
    assert f["xland"][0, 10] == 2 and f["ivgtyp"][0, 10] == ISWATER
    # Land ice (1, 2), the land column and the lake keep their init categories whatever their ice does.
    fresh = fields_for(ALL)
    for c in (0, 1, 2, 9):
        for name in ("xland", "ivgtyp", "isltyp", "snow", "tslb"):
            assert np.array_equal(f[name][..., c], fresh[name][..., c]), (c, name)
    assert seen[-1]["glacier"] == 2


def test_the_converter_says_it_is_armed(capsys):
    rank(ALL)
    err = capsys.readouterr().err
    assert f"{LOG_PREFIX} armed:" in err and "3 sea-ice and 4 open-water columns" in err


def test_no_crossing_writes_nothing():
    b = rank(ALL)
    f = b._seam._driver.fields
    before = {k: v.copy() for k, v in f.items()}
    Backend._engine_ice_step(b, 1)
    Backend._engine_ice_step(b, 2)
    assert all(np.array_equal(before[k], f[k]) and before[k].dtype == f[k].dtype for k in f)


@pytest.mark.parametrize("parts", [[ALL[:4], ALL[4:9], ALL[9:]], [ALL[:6], ALL[6:]], [[c] for c in ALL]])
def test_several_ranks_equal_one_rank_and_only_the_crossing_rank_converts(parts, capsys):
    whole = rank(ALL)
    ranks = [rank(cols) for cols in parts]
    for step in range(1, 10):
        one = run_step(whole, step, ALL)
        each = [run_step(r, step, cols) for r, cols in zip(ranks, parts)]
        for key in ("land", "water", "sea_ice", "glacier"):
            assert sum(c[key] for c in each) == one[key], (step, key)
    for r, cols in zip(ranks, parts):
        for name, value in r._seam._driver.fields.items():
            assert np.array_equal(value, whole._seam._driver.fields[name][..., cols]), (cols, name)
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith(f"{LOG_PREFIX} step")]
    assert len(lines) == 3 * 2       # three conversions, printed by the whole run and by the one rank holding it


def test_a_rebuilt_seam_reconverts_from_restored_fields():
    """Rollback rebuilds the seam from the constructor; the converter holds no step state, so it converts again."""
    b = rank(ALL)
    for step in range(1, 4):
        run_step(b, step, ALL)
    f = b._seam._driver.fields
    restored = fields_for(ALL)
    restored["xice"][...] = f["xice"]           # a restore that carries the ice but not the categories
    b._seam._driver.fields = restored
    b._engine_ice = EngineIceCrossings(b._seam, {k: v for k, v in (("xland", XLAND), ("xice", XICE),
                                                                    ("ivgtyp", IVG))})
    assert run_step(b, 4, ALL) == engine_census(f)
    assert restored["xland"][0, 5] == 2


def test_live_only_with_the_engine_ice_under_noahmp():
    params = SimpleNamespace(xice_threshold=THR)
    live = SimpleNamespace(_driver=SimpleNamespace(fields={"ice_volume": 0, "ice_ocean_mask": 0},
                                                   noahmp_params=params))
    assert engine_ice_live(live)
    assert not engine_ice_live(SimpleNamespace(_driver=SimpleNamespace(fields={}, noahmp_params=params)))
    assert not engine_ice_live(SimpleNamespace(_driver=SimpleNamespace(
        fields={"ice_volume": 0, "ice_ocean_mask": 0}, noahmp_params=None)))


def test_a_backend_without_the_converter_keeps_the_init_authority():
    b = rank(ALL, converter=False)
    assert Backend.noahmp_routing_census(b) == engine_census(fields_for(ALL))


# --- gpuwm 3.0.8 from ea645aa438: the engine's own ice step converts a melt crossing (WRF's rule) ---------------
# The engine's woof.ocean.seaice.step now turns a sea-ice column on land categories that its ice_step takes from at or
# above the land surface's threshold to below it into open water, in the same step (WRF v4.6.1
# surface driver, the sea-ice point that turns to a water point; convert_melt_crossings, kernel ice_class_crossing).  On such an engine the melt
# half above finds nothing at a crossing; it still converts a column whose XICE is below the threshold under sea-ice
# categories WITHOUT a crossing inside an ice step (a seam rebuilt from the constructor with the ice carried, the last
# test above), which the engine's rule never meets.  The freeze half is hex's alone.  These run the engine's real
# kernel on a card and skip on an engine without it.


def _engine_rule():
    seaice = pytest.importorskip("woof.ocean.seaice")
    if not hasattr(seaice, "convert_melt_crossings"):
        pytest.skip("this woof has no melt-crossing rule in its ice step (before 3.0.8 ea645aa438)")
    return seaice


def _device_rank(cols):
    import cupy as cp
    b = rank(cols)
    seam = b._seam
    seam._driver.fields = {k: cp.ascontiguousarray(cp.asarray(v)) for k, v in seam._driver.fields.items()}
    b._engine_ice = EngineIceCrossings(seam, {k: [v[c] for c in cols]
                                              for k, v in (("xland", XLAND), ("xice", XICE), ("ivgtyp", IVG))})
    return b


def _engine_ice_step(seaice, b, step, cols):
    """run_step with the engine's ice step: XICE as the schedule writes it, then the engine's class rule."""
    import cupy as cp
    driver = b._seam._driver
    f = driver.fields
    Backend._engine_ice_step(b, step)
    b._seam.last_noahmp_census = engine_census(f)
    checked = dict(Backend._validate_noahmp_census(b, require=True))
    before = f["xice"].copy()
    for column, value in SCHEDULE.get(step, {}).items():
        if column in cols:
            f["xice"][0, cols.index(column)] = value
    identity = seaice.class_identity(driver, SimpleNamespace(fractional_seaice=1))
    assert identity == (pytest.approx(THR), ISWATER)
    seaice.convert_melt_crossings(driver, identity, cp.ascontiguousarray(before))
    return checked


def test_on_the_engine_rule_the_melt_half_finds_nothing_and_the_layout_is_the_same(capsys):
    """Steps 1-9 of the schedule on the engine's kernel: the same census every step as hex's conversion alone, the
    freeze still hex's, every field the same but the melted columns' TSLB (WRF's SST, not MPAS's 273.16 K)."""
    import cupy as cp
    seaice = _engine_rule()
    alone = rank(ALL)
    expect = [run_step(alone, step, ALL) for step in range(1, 10)]
    on_engine = _device_rank(ALL)
    capsys.readouterr()
    got = [_engine_ice_step(seaice, on_engine, step, ALL) for step in range(1, 10)]
    assert got == expect
    err = capsys.readouterr().err
    assert f"{LOG_PREFIX} step 5: 0 sea-ice column(s) melted below xice 0.02 -> open water, 1 open-water" in err
    assert "melted below" in err and err.count(f"{LOG_PREFIX} step") == 1   # the freeze; no melt is left to hex
    assert on_engine._engine_ice.conversions == {"melted": 0, "froze": 1}
    host = {k: cp.asnumpy(v) for k, v in on_engine._seam._driver.fields.items()}
    ref = alone._seam._driver.fields
    for name, value in host.items():
        if name == "tslb":
            continue
        assert np.array_equal(value, ref[name]) and value.dtype == ref[name].dtype, name
    melted = [5, 10]
    keep = [c for c in ALL if c not in melted]
    assert np.array_equal(host["tslb"][..., keep], ref["tslb"][..., keep])
    assert np.all(host["tslb"][:, 0, melted] == host["sst"][0, melted])
    assert np.all(ref["tslb"][:, 0, melted] == np.float32(273.16))


def test_on_the_engine_rule_a_rebuilt_seam_still_needs_the_melt_half(capsys):
    """No crossing inside an ice step, so the engine writes nothing; the column would run as glacier; hex converts."""
    import cupy as cp
    seaice = _engine_rule()
    b = _device_rank(ALL)
    f = b._seam._driver.fields
    f["xice"][0, 5] = np.float32(0.015)          # restored ice under the constructor's sea-ice categories
    before = f["xice"].copy()
    seaice.convert_melt_crossings(b._seam._driver, (THR, ISWATER), before)
    assert float(f["xland"][0, 5]) == 1 and int(f["ivgtyp"][0, 5]) == ISICE
    assert engine_census(f)["glacier"] == 3      # the engine's layout alone would run the land-ice column here
    capsys.readouterr()
    census = Backend._engine_ice_step(b, 4) or b._engine_ice_census
    assert census["glacier"] == 2 and census["water"] == 5
    assert f"{LOG_PREFIX} step 4: 1 sea-ice column(s) melted" in capsys.readouterr().err
    assert float(f["xland"][0, 5]) == 2 and int(f["ivgtyp"][0, 5]) == ISWATER
    assert cp.all(f["tslb"][:, 0, 5] == np.float32(273.16))

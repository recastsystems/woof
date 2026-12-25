"""NOAA's limit on z/L in stable air: correct mode's in MPAS-A's MYNN surface layer (RP11), by name in RRFS's two."""
import math

import numpy as np
import pytest

from woof.hex.mpasphys import sf_mynn_v842 as mmm, stable_surface as S
from woof.hex.mpasphys.rrfs import sf_mynnsfc_v600 as v600, sf_mynnsfc_v610 as v610

SOURCES = {"mmm": mmm._cuda_source, "v600": v600.cuda_source, "v610": v610.cuda_source, "v610 fast": v610.fast_cuda_source}


def limit(dx, z0, green):
    """woof's GFS surface layer (gfs_surface.cu, gs_stability and the land call above it), in Python."""
    k = min(dx / 3000.0, 1.0)
    f = math.sqrt(min(max((z0 - 0.1) / 0.9, 0.0), 1.0) * max(green, 0.1))
    return 0.3 / math.sqrt(min(max(k * f, 0.05), k))


@pytest.fixture(autouse=True)
def _plain(monkeypatch):
    monkeypatch.delenv(S.ENV, raising=False)


@pytest.mark.parametrize("name", SOURCES)
def test_the_default_leaves_the_source_as_it_was(name, monkeypatch):
    plain = SOURCES[name]()
    assert "hex_gfs_zol_limit" not in plain and SOURCES[name](stable="mynn") == plain
    monkeypatch.setenv(S.ENV, "gfs")
    named = SOURCES[name]()
    assert named.count("zol = fminf(zol,hex_gfs_zol_limit(") == (1 if name == "mmm" else 3)
    assert SOURCES[name](stable="mynn") == plain                                # a caller's word goes before the variable


def test_correct_mode_gives_mpas_mynn_the_limit_and_a_name_still_decides(monkeypatch):
    named = mmm._cuda_source(stable="gfs")
    assert mmm._cuda_source({"RP11"}) == named and mmm._cuda_source({"RP3"}) == mmm._cuda_source({"RP3"}, stable="mynn")
    assert mmm.green_cover({"vegfra": "percent"}, {"RP11"}) == "percent" and mmm.green_cover({"vegfra": "percent"}, {"RP3"}) is None
    monkeypatch.setenv(S.ENV, "mynn")
    assert mmm._cuda_source({"RP11"}) == mmm._cuda_source() and mmm.green_cover({"vegfra": "percent"}, {"RP11"}) is None
    assert S.form("gfs", ()) == "gfs"


def test_a_plain_run_with_mpas_mynn_applies_the_limit_and_exact_mode_does_not():
    from woof.hex.mpasphys.driver_v842 import resolve_namelist
    text = "&physics\nconfig_physics_suite='convection_permitting'\n/"
    plain, exact = (resolve_namelist(text, physics_mode=mode, default_backend="hex-cuda") for mode in ("correct", "exact"))
    assert S.FINDING in plain.corrections and not plain.gaps and S.FINDING not in exact.corrections
    assert S.FINDING not in resolve_namelist(text.replace("convection_permitting", "mesoscale_reference"), physics_mode="correct",
                                             default_backend="hex-cuda").corrections


@pytest.mark.parametrize("waves", [False, True])
def test_wave_feedback_and_the_limit_fit_in_one_source(waves):
    for name, source in SOURCES.items():
        assert ("ocean_z0" in source(waves=waves, stable="gfs")) == waves, name


def test_a_wrong_name_is_refused_and_so_is_a_scheme_without_the_form(monkeypatch):
    S.refuse("the MM5 surface layer")
    monkeypatch.setenv(S.ENV, "gfs")
    with pytest.raises(ValueError, match="the MM5 surface layer has no such form"):
        S.refuse("the MM5 surface layer")
    monkeypatch.setenv(S.ENV, "ecmwf")
    with pytest.raises(ValueError, match="'ecmwf' is not one of mynn, gfs"):
        S.form()


def test_the_green_cover_is_read_only_where_the_limit_needs_it(monkeypatch):
    surface = {"vegfra": "percent"}
    assert S.noaa_fields(v600._SURFACE) is v600._SURFACE and mmm.green_cover(surface) is None
    monkeypatch.setenv(S.ENV, "gfs")
    assert S.noaa_fields(v600._SURFACE) == {**v600._SURFACE, "sigmaf": "vegfra"} and mmm.green_cover(surface) == "percent"


def test_the_limits_are_noaas():
    assert limit(3000.0, 0.02, 0.4) == pytest.approx(1.342, abs=1e-3)           # open snow
    assert limit(3000.0, 1.0, 1.0) == pytest.approx(0.3)                        # forest in leaf
    assert limit(3000.0, 1.0, 0.1) == pytest.approx(0.533, abs=1e-3)            # bare forest
    assert limit(150.0, 0.02, 0.4) == pytest.approx(1.342, abs=1e-3)            # the 0.05 is the least at any spacing


#: Columns: calm and very cold ground over grass, over forest in leaf, over bare forest, at 1 km spacing, then a windy one.
WIND, Z0, GREEN, DX = [1.0, 1.0, 1.0, 1.0, 12.0], [0.02, 1.0, 1.0, 1.0, 0.02], [40.0, 100.0, 5.0, 100.0, 40.0], [3e3, 3e3, 3e3, 1e3, 3e3]


def columns(cp, module):
    """(z/L, heat exchange, sensible heat) after ten calls on air at 268 K over ground at 258 K."""
    n, rows = len(WIND), {}
    one = lambda value: np.full(n, value, np.float32)
    common = {"dx": DX, "znt": Z0, "xland": one(1.0), "tsk": one(258.0), "psfcpa": one(1.0e5), "pblh": one(200.0), "ust": one(0.1),
              "mavail": one(1.0), "qsfc": one(1.0e-3), "snowh": one(0.0)}
    if module is mmm:
        rows = {"u1d": WIND, "t1d": one(268.0), "qv1d": one(1.0e-3), "p1d": one(99800.0), "dz8w1d": one(20.0), "rho1d": one(1.3),
                "u1d2": WIND, "dz2w1d": one(40.0), **common}
    else:
        rows = {"u3d": WIND, "t3d": one(268.0), "qv3d": one(1.0e-3), "p3d": one(99800.0), "dz8w": one(20.0), "rho3d": one(1.3),
                "th3d": one(268.2), "u3d2": WIND, "dz8w2": one(40.0), "sigmaf": GREEN, **common}
    packed = cp.zeros((len(module.FIELDS), n), cp.float32)
    for name, values in rows.items():
        packed[module.FIELDS.index(name)] = cp.asarray(np.asarray(values, np.float32))
    for step in range(1, 11):
        if module is mmm:
            constants = cp.asarray([1004.0, 9.81, 2.0 / 7.0, 287.0, 2.5e6, 0.6112, 17.67, 29.65, 273.15, 0.608, 0.622, 0.4], cp.float32)
            mmm.run_packed(packed, constants, itimestep=int(step == 1), green=cp.asarray(GREEN, cp.float32))
        else:
            options = {"flag_iter": 1, "isfflx": 1, "flagc_lsm": 3, "itimestep": step, "initflag": int(step == 1)}
            module.run_packed(packed, cp.asarray([options.get(name, 0) for name in module.OPTIONS], cp.int32))
    return [packed[module.FIELDS.index(name)].get() for name in ("zol", "chs", "hfx")]


@pytest.mark.gpu
@pytest.mark.parametrize("module", [mmm, v600, v610], ids=["mmm", "v600", "v610"])
def test_calm_cold_ground_keeps_its_hold_on_the_air(module, monkeypatch):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no card")
    own = columns(cp, module)
    monkeypatch.setenv(S.ENV, "gfs")
    held = columns(cp, module)
    most = [limit(dx, z0, green / 100.0) for dx, z0, green in zip(DX, Z0, GREEN)]
    np.testing.assert_allclose(held[0][:4], most[:4], rtol=1e-5)
    assert np.all(own[0][:4] > most[:4]) and np.all(held[1][:4] > 1.5 * own[1][:4]) and np.all(held[2][:4] < own[2][:4])
    assert own[0][4] < most[4] and all(a[4] == b[4] for a, b in zip(own, held))   # the windy column is untouched, bit for bit


def test_the_mm5_layer_refuses_when_it_is_called_and_its_module_still_serves_the_land_diagnostics(monkeypatch):
    from woof.hex.mpasphys import sfclay_mm5_v842 as mm5
    monkeypatch.setenv(S.ENV, "gfs")
    with pytest.raises(ValueError, match="for the MYNN surface layers"):
        mm5.launch_columns(None, None, scheme=mm5.SCHEMES[0])
    cupy = pytest.importorskip("cupy")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no card")
    mm5._kernels.cache_clear()
    assert len(mm5._kernels(0)) == 2

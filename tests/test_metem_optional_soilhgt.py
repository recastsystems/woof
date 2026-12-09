"""A met_em without SOILHGT initializes the way real.exe initializes it.

ERA5 met_em files made without the invariant surface geopotential carry no
SOILHGT (the driving model's terrain).  real.exe treats SOILHGT as optional
(``flag_soilhgt``, module_initialize_real.F:947-957 and :1392-1428, the same
in WRF 4.6.1 and 4.8.0): it takes the surface pressure from sea-level
pressure with ``sfcprs`` and skips the terrain-difference adjustments.
``woof run --met-em`` refused such a file at preparation with "SOILHGT
requires the mass-grid surface inventory".
"""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.config import RunConfig
from woof.core.grid import make_vertical_coord
from woof.ingest import real as R
from woof.ingest.horiz import HorizontalSnapshot


def _inventory(*, soilhgt, slp=True):
    shapes = {name: (1, 7, 11, 13) for name in ("TT", "GHT", "RH", "PRES")}
    shapes.update(UU=(1, 7, 11, 14), VV=(1, 7, 12, 13), PSFC=(1, 11, 13))
    if soilhgt:
        shapes["SOILHGT"] = (1, 11, 13)
    if slp:
        shapes["PMSL"] = (1, 11, 13)
    attrs = {"FLAG_PSFC": 1, **({"FLAG_SLP": 1} if slp else {}),
             **({"FLAG_SOILHGT": 1} if soilhgt else {})}
    return SimpleNamespace(path=Path("met_em.d01.2011-04-27_12:00:00.nc"), nx=13, ny=11,
                           global_attributes=attrs, variables=shapes)


def test_the_door_prices_a_met_em_without_soilhgt():
    from woof.metem_door import metgrid_analysis_shapes
    priced = metgrid_analysis_shapes(_inventory(soilhgt=False))
    assert "SOILHGT" not in priced
    assert priced["PSFC"] == (11, 13) and priced["PMSL"] == (11, 13)
    # With SOILHGT the inventory is priced exactly as before.
    assert metgrid_analysis_shapes(_inventory(soilhgt=True))["SOILHGT"] == (11, 13)


def test_psfc_stays_required_and_the_refusal_names_it():
    from woof.metem_door import metgrid_analysis_shapes
    inventory = _inventory(soilhgt=False)
    del inventory.variables["PSFC"]
    with pytest.raises(ValueError, match=r"PSFC \(the driving model's surface pressure"):
        metgrid_analysis_shapes(inventory)


def _case(attributes, fields=None, levels=(1000., 850., 700., 500., 300.)):
    return SimpleNamespace(path=Path("met_em.d01.test"), lane="rh",
                           snapshot=SimpleNamespace(levels_hpa=np.array(levels), fields=fields or {}),
                           attributes=attributes, geometry={"num_metgrid_levels": len(levels) + 1})


def test_controls_take_real_exe_sfcprs_without_soilhgt():
    from woof.metem_door import metgrid_initialization_controls
    pmsl = {"PMSL": np.full((1, 1), 101300.)}
    for requested in (False, True):
        run = SimpleNamespace(controls={"domains": {"sfcp_to_sfcp": [requested]}})
        controls = metgrid_initialization_controls(
            _case({"FLAG_PSFC": 1, "FLAG_SLP": 1}, pmsl), run)
        # sfcprs2 and sfcprs3 both need SOILHGT; real.exe falls to sfcprs.
        assert controls["sfcp_to_sfcp"] is False
        assert controls["flag_soilhgt"] is False
    run = SimpleNamespace(controls={})
    # Neither SOILHGT nor PMSL: real.exe stops too ("not enough info").
    with pytest.raises(ValueError, match="neither SOILHGT .* nor PMSL"):
        metgrid_initialization_controls(_case({"FLAG_PSFC": 1}), run)
    with pytest.raises(ValueError, match="FLAG_PSFC"):
        metgrid_initialization_controls(_case({"FLAG_SLP": 1}, pmsl), run)
    # With SOILHGT nothing changes: no flag key, sfcprs3.
    present = metgrid_initialization_controls(
        _case({"FLAG_PSFC": 1, "FLAG_SLP": 1, "FLAG_SOILHGT": 1}, pmsl), run)
    assert present["sfcp_to_sfcp"] is False and "flag_soilhgt" not in present


def _sfcprs_reference(t, q, z, p, slp, ter, t_sfc, k850, k700, k500):
    """An independent float64 reading of WRF sfcprs (module_initialize_real.F:8120-8426)."""
    g, rd, gamma = 9.81, 287.0, 6.5e-3
    tc = 273.15 + 17.5
    if k850 is None:
        return slp * (1.0 + gamma * ter / t_sfc) ** (-g / (rd * gamma))
    psfc = slp * (slp / p[k850]) ** (-ter / z[k850])
    p1 = np.where(psfc >= 95000., 85000., np.where(psfc >= 70000., psfc - 10000., 50000.))
    tv = [t[k] * (1.0 + 0.608 * q[k]) for k in (k850, k700, k500)]
    g78 = np.log(tv[0] / tv[1]) / np.log(p[k850] / p[k700])
    g57 = np.log(tv[1] / tv[2]) / np.log(p[k700] / p[k500])
    t1 = np.where(psfc >= 95000., tv[0],
                  np.where(psfc >= 85000., tv[1] * (p1 / p[k700]) ** g78,
                           np.where(psfc >= 70000., tv[2] * (p1 / p[k500]) ** g57, tv[2])))
    tslv = t1 * (slp / p1) ** (gamma * rd / g)
    tsfc = tslv - gamma * ter
    tfixed = tc - 0.005 * (tsfc - tc) ** 2
    warm = tslv >= tc
    tslv = np.where(warm & (tsfc <= tc), tc, np.where(warm & (tsfc > tc), tfixed, tslv))
    return slp * np.exp(-ter * g / (rd / 2.0 * (tsfc + tslv)))


def _column_case(terrain_m, *, levels_hpa=(1000., 925., 850., 700., 500., 300., 150., 80., 40.)):
    ny, nx, nz = 3, 4, 8
    levels = np.asarray(levels_hpa, dtype=np.float64)
    mass = (levels.size, ny, nx)
    height = 44330.0 * (1.0 - (levels * 100.0 / 101325.0) ** 0.1903)
    height = np.broadcast_to(height[:, None, None], mass).copy()
    tt = np.maximum(216.65, 288.15 - 6.5e-3 * height)
    psfc = 101325.0 * (1.0 - 2.25577e-5 * terrain_m) ** 5.25588
    fields = {
        "TT": tt.astype(np.float32),
        "RH": np.full(mass, 55.0, dtype=np.float32),
        "GHT": height.astype(np.float32),
        "UU": np.full((levels.size, ny, nx + 1), 7.0, dtype=np.float32),
        "VV": np.full((levels.size, ny + 1, nx), -3.0, dtype=np.float32),
        "PSFC": np.full((ny, nx), psfc, dtype=np.float32),
        "PMSL": np.linspace(100800.0, 101600.0, ny * nx, dtype=np.float32).reshape(ny, nx),
        "T2": np.full((ny, nx), 287.0, dtype=np.float32),
        "RH2": np.full((ny, nx), 60.0, dtype=np.float32),
        "U10": np.full((ny, nx + 1), 4.0, dtype=np.float32),
        "V10": np.full((ny + 1, nx), -2.0, dtype=np.float32),
    }
    snapshot = HorizontalSnapshot(valid_time=datetime(2011, 4, 27, 12), levels_hpa=levels,
                                  fields=fields)
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0, dt=12.0,
                    run_seconds=60.0, moist=True, mp_physics=8, base_temp=290.0,
                    hybrid_opt=2, etac=0.2, hypsometric_opt=2, terrain_opt=1)
    terrain = np.linspace(0.0, terrain_m, ny * nx).reshape(ny, nx)
    return snapshot, cfg, make_vertical_coord(nz, hybrid_opt=2, etac=0.2), terrain


@pytest.mark.parametrize("levels_hpa", [
    (1000., 925., 850., 700., 500., 300., 150., 80., 40.),   # 850/700/500 found
    (1000., 900., 750., 600., 400., 250., 150., 80., 40.),   # not found: the fallback
])
def test_initialize_real_without_soilhgt_runs_wrf_sfcprs(levels_hpa):
    snapshot, cfg, coord, terrain = _column_case(450.0, levels_hpa=levels_hpa)
    # Before the fix this was the only answer for a source without terrain.
    with pytest.raises(ValueError, match="source_orography is required"):
        R.initialize_real(snapshot, cfg, coord, terrain, sfcp_to_sfcp=False,
                          preprocess_backend="cpu", state_backend="preprocess")
    result = R.initialize_real(snapshot, cfg, coord, terrain, sfcp_to_sfcp=False,
                               flag_soilhgt=False, preprocess_backend="cpu",
                               state_backend="preprocess")
    f = {name: np.asarray(value, np.float64) for name, value in snapshot.fields.items()}
    pressure = np.broadcast_to(snapshot.levels_hpa[:, None, None] * 100.0, f["TT"].shape)
    qv = R._cap_stratospheric_qv(R._saturation_mixing_ratio(f["TT"], pressure, f["RH"]), pressure)
    found = R._sfcprs_levels(snapshot.levels_hpa * 100.0)
    expected = _sfcprs_reference(f["TT"], qv, f["GHT"], pressure, f["PMSL"], terrain, f["T2"],
                                 *(found or (None, None, None)))
    got = np.asarray(result.surface_pressure, np.float64)
    np.testing.assert_allclose(got, expected, rtol=2e-6, atol=0.0)
    # The column was built: a finite, positive dry mass on every cell.
    assert np.isfinite(np.asarray(result.dry_mass)).all()
    assert (np.asarray(result.dry_mass) > 0).all()


def test_no_soilhgt_refuses_a_supplied_orography_and_a_missing_pmsl():
    snapshot, cfg, coord, terrain = _column_case(300.0)
    with pytest.raises(ValueError, match="no terrain of its own"):
        R.initialize_real(snapshot, cfg, coord, terrain, source_orography=terrain,
                          flag_soilhgt=False, preprocess_backend="cpu", state_backend="preprocess")
    fields = {k: v for k, v in snapshot.fields.items() if k != "PMSL"}
    from dataclasses import replace
    with pytest.raises(KeyError, match="PMSL"):
        R.initialize_real(replace(snapshot, fields=fields), cfg, coord, terrain,
                          flag_soilhgt=False, preprocess_backend="cpu", state_backend="preprocess")


def test_the_reader_accepts_a_met_em_without_soilhgt(tmp_path):
    pytest.importorskip("netCDF4")
    from test_metem_ingest import write_case
    from woof.ingest.metem import SOILHGT_ABSENT_NOTE, read_met_em
    from woof.netcdf_bridge import open_dataset
    path = tmp_path / "met_em.d01.2021-06-01_00_00_00.nc"
    try:
        write_case(path, mutate=lambda ds: ds.renameVariable("SOILHGT", "NOT_SOILHGT"),
                   global_override={"FLAG_PSFC": 1})
        with open_dataset(path):
            pass
    except Exception as error:  # a bridge too old to read the fixture
        pytest.skip(f"netCDF bridge unavailable: {error}")
    case = read_met_em(path)
    assert case.source_orography is None
    assert "SOILHGT" not in case.statics
    assert SOILHGT_ABSENT_NOTE in case.notes
    with_soil = read_met_em(write_case(tmp_path / "met_em.d01.2021-06-01_00_00_00.nc",
                                       global_override={"FLAG_PSFC": 1, "FLAG_SOILHGT": 1}))
    assert with_soil.source_orography is not None and SOILHGT_ABSENT_NOTE not in with_soil.notes

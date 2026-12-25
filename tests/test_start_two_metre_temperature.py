"""The first map's 2 m temperature is that of our ground, not of the source's.

real.exe moves the source's skin and soil temperature to the model's ground and leaves its 2 m temperature.  A start from
GFS on 3 km showed the temperature of GFS's smooth mountains for one map: over the Himalaya (15 Jul 2025 06 UTC) 13 % of
the land changed by more than 3 K in the first 15 minutes, 0 % with the source's own profile between the two grounds.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof import correct_mode
from woof.ingest.hrrr_physics import _validate_prepared_near_surface
from woof.ingest.real import two_metre_temperature_on_our_ground
from test_real_init import _analyzed_hrrr_real_init


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    import woof.numerics as numerics
    monkeypatch.setattr(numerics, "mode", lambda: "fast")


def test_it_follows_the_source_s_own_profile():
    """A ridge 100 hPa above the source's ground, inside an inversion, a valley 50 hPa below it, and equal ground."""
    pressure = np.array([1000.0, 950.0, 900.0, 800.0])[:, None, None] * np.ones((1, 1, 3)) * 100.0
    temperature = np.array([270.0, 272.0, 275.0, 268.0])[:, None, None] * np.ones((1, 1, 3))
    source = np.array([[1000.0, 1000.0, 950.0]]) * 100.0
    ours = np.array([[900.0, 1050.0, 950.0]]) * 100.0
    moved = two_metre_temperature_on_our_ground(np.full((1, 3), 269.0), temperature, pressure, source, ours)
    assert moved[0, 0] == pytest.approx(274.0) and moved[0, 2] == 269.0
    # 50 hPa below the lowest level: about 390 m at 6.5 K/km.
    assert moved[0, 1] == pytest.approx(269.0 + 6.5e-3 * 287.0 * 270.0 / 9.81 * np.log(1.05), abs=0.02)


def _start(**overrides):
    return _analyzed_hrrr_real_init(28, shape=(4, 5), mp28_aerosol_source="synthetic", **overrides)


def test_a_start_from_isobaric_files_has_it_and_the_forecast_reads_it():
    from woof.ingest.prepared_cache import CachedInitialResult
    result, _ = _start()
    assert result.surface_temperature.shape == (4, 5)
    met = SimpleNamespace(fields={
        "T2": np.full((4, 5), 289.0), "SKINTEMP": np.full((4, 5), 290.0), "LANDSEA": np.ones((4, 5)),
        "U10": np.zeros((4, 6)), "V10": np.zeros((5, 5))})
    result = CachedInitialResult(
        state=None, coord=None, base=None, surface_pressure=np.asarray(result.surface_pressure),
        surface_qv=np.asarray(result.surface_qv), hydrometeor_initialization={},
        surface_temperature=np.full((4, 5), 281.0))
    cfg = SimpleNamespace(ny=4, nx=5)
    assert (_validate_prepared_near_surface(result, met, cfg)["T2"] == 281.0).all()


@pytest.mark.parametrize("how", ["exact", "strict"])
def test_real_exe_s_own_stays_where_it_is_asked_for(how, monkeypatch):
    overrides = {}
    if how == "exact":
        overrides = correct_mode.resolve("exact").settings
    else:
        import woof.numerics as numerics
        monkeypatch.setattr(numerics, "mode", lambda: "strict")
    assert _start(**overrides)[0].surface_temperature is None


@pytest.mark.parametrize("moved", [True, False])
def test_the_prepared_cache_keeps_it(moved, tmp_path):
    """And a start without it writes the arrays it always wrote."""
    from woof.ingest.prepared_cache import PreparedCacheReader, write_prepared_cache
    from test_prepared_cache import _fixture
    initial, met, boundaries = _fixture()
    if moved:
        initial.surface_temperature = np.arange(4.0).reshape(2, 2) + 280.0
    path = tmp_path / "prepared"
    write_prepared_cache(path, identity={"source": "abc"}, initial_result=initial, met=met, boundaries=boundaries)
    reader = PreparedCacheReader(path, expected_identity={"source": "abc"})
    assert ("result/surface_temperature" in reader.arrays) is moved
    if moved:
        np.testing.assert_array_equal(
            reader.read_array("result/surface_temperature"), initial.surface_temperature)

"""A grid whose lid lies above the WIF climatology's top (the GFS v17 127-level grid, lid 79.3 km, top layer at
0.6-1.9 Pa) is initialized with the column's top value there, on request; every grid inside the climatology is
interpolated word for word as before.

THE BREAKAGE THIS PREVENTS (1 Dec 2026, 60 km x1.163842, GFS 2024-05-21 00Z, tempo_edmf): the aerosol-aware TEMPO
init stopped the forecast before step 1 with "model eta level lies above the WIF climatology top; WRF's
lagrange_setup treats the same state as fatal".  WRF's real.exe keeps that refusal (``above_top="refuse"``, the
default); the MPAS route asks for ``"constant"``, the same constant extrapolation the call already makes below the
deepest climatology level.
"""
import numpy as np
import pytest

from woof.ingest.wif_climatology import WifClimatologyError, load_wif_climatology, wif_fields_for_grid

from test_wif_climatology import _synthetic_dat  # noqa: E402  (the module's own synthetic monthly file)


def _grid():
    lat = np.array([[10.0, 10.0], [20.0, 20.0]])
    lon = np.array([[-100.0, -90.0], [-100.0, -90.0]])
    phb = np.zeros((4, 2, 2), dtype=np.float32)
    phb[1] = 9.81 * 50.0
    return lat, lon, phb


@pytest.mark.parametrize("backend", ["numpy", "rust"])
def test_inside_the_climatology_both_modes_give_the_same_words(tmp_path, backend):
    if backend == "rust":
        from woof.ingest.wif_climatology import WifClimatologyError as _E, _cpu_backend
        try:
            _cpu_backend()
        except (_E, OSError) as error:
            pytest.skip(f"the Rust CPU bridge is not built here: {error}")
    path, _ = _synthetic_dat(tmp_path)
    clim = load_wif_climatology(path)
    lat, lon, phb = _grid()
    pd = np.stack([np.full((2, 2), 9.0e4), np.full((2, 2), 6.0e4), np.full((2, 2), 2.0e4)]).astype(np.float32)
    before = wif_fields_for_grid(clim, lat, lon, "2026-08-25_18:00:00", pd, phb, backend=backend)[0]
    after = wif_fields_for_grid(clim, lat, lon, "2026-08-25_18:00:00", pd, phb, backend=backend,
                                above_top="constant")[0]
    for name in before:
        assert before[name].tobytes() == after[name].tobytes(), name


def test_above_the_top_refuses_by_default_and_takes_the_top_value_on_request(tmp_path):
    path, _ = _synthetic_dat(tmp_path)
    clim = load_wif_climatology(path)
    lat, lon, phb = _grid()
    top = float(np.min(clim.pressure))
    pd = np.stack([np.full((2, 2), 9.0e4), np.full((2, 2), 6.0e4),
                   np.full((2, 2), top * 0.25)]).astype(np.float32)
    with pytest.raises(WifClimatologyError, match="above the WIF climatology top"):
        wif_fields_for_grid(clim, lat, lon, "2026-08-25_18:00:00", pd, phb, backend="numpy")
    above = wif_fields_for_grid(clim, lat, lon, "2026-08-25_18:00:00", pd, phb, backend="numpy",
                                above_top="constant")[0]
    # The level above the top equals the level placed exactly at each column's top pressure.
    from woof.ingest.wif_climatology import monthly_interp_to_date, orient_bottom_up, four_pt_bilinear
    horiz = {n: four_pt_bilinear(getattr(clim, n), clim.latitude, clim.longitude, lat, lon)
             for n in ("qnwfa", "qnifa", "pressure")}
    now = {n: monthly_interp_to_date(horiz[n], "2026-08-25_18:00:00") for n in horiz}
    p_now, (w_now, i_now) = orient_bottom_up(now["pressure"], now["qnwfa"], now["qnifa"])
    at_top = pd.copy()
    at_top[2] = p_now[-1]
    exact = wif_fields_for_grid(clim, lat, lon, "2026-08-25_18:00:00", at_top, phb, backend="numpy")[0]
    for name in ("nwfa", "nifa"):
        assert above[name][:2].tobytes() == exact[name][:2].tobytes()
        assert above[name][2].tobytes() == exact[name][2].tobytes()
        assert np.all(np.isfinite(above[name]))
    with pytest.raises(WifClimatologyError, match="above_top"):
        wif_fields_for_grid(clim, lat, lon, "2026-08-25_18:00:00", pd, phb, backend="numpy", above_top="clip")

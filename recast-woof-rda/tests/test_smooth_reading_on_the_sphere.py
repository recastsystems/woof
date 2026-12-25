"""Corrections on a global or variable mesh, and near the pole and the date line, come without steps, and their transpose is exact."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof_rda.engines.fourdvar import global_vr_support as G


def _box(lat0, lat1, lon0, lon1, n):
    lat, lon = np.meshgrid(np.linspace(lat0, lat1, n), np.linspace(lon0, lon1, n), indexing="ij")
    return NS(lat_deg=lat.ravel(), lon_deg=((lon + 180.0) % 360.0 - 180.0).ravel(), nVert=3), n


def _second_difference(field, n):
    f = field.reshape(n, n)
    return np.abs(f[1:-1, 2:] - 2.0 * f[1:-1, 1:-1] + f[1:-1, :-2])


def test_no_steps_near_the_date_line_at_65_north():
    """At 0.01 degree a smooth correction bends by almost nothing between neighbours; with four nearest points it jumped."""
    geom, n = _box(64.0, 65.5, 178.0, 182.0, 150)
    b = G.SphericalSurface2DCoarseB(geom, dx_km=18.0, corr_km=45.0, cell_dx_km=np.full(n * n, 3.0), use_cupy=False)
    v = np.random.default_rng(3).standard_normal(b.coarse_size).astype("f4")
    x = b.fwd(v)
    step = _second_difference(x, n).max() / np.std(x)
    print("largest step over size, ground", step)
    assert step < 0.02
    b = G.SphericalSynopticCoarseB(geom, dx_km=25.0, corr_km=240.0, cell_dx_km=np.full(n * n, 3.0), use_cupy=False)
    x = b.fwd(np.random.default_rng(3).standard_normal(b.coarse_size).astype("f4"))[:, 1]
    step = _second_difference(x, n).max() / np.std(x)
    print("largest step over size, large scale", step)
    assert step < 0.02


@pytest.mark.parametrize("fine", (True, False))
def test_the_transpose_is_exact_and_a_constant_stays(fine):
    """Also where the dense points of a variable mesh meet the sparse ones."""
    xyz, lat, lon = G.fibonacci_sphere_nodes(9000)
    dx = np.full(lat.size, 240.0)
    if fine:
        dx = np.where(np.hypot(lat - 39.0, (lon + 97.0) * 0.78) < 20.0, 15.0, 240.0)
    geom = NS(lat_deg=lat, lon_deg=lon, nVert=3)
    rng = np.random.default_rng(5)
    for make in (G.SphericalSurface2DCoarseB, G.SphericalSynopticCoarseB):
        b = make(geom, cell_dx_km=dx, use_cupy=False)
        assert b.is_vr_adaptive == fine
        v = rng.standard_normal(b.coarse_size).astype("f4")
        fv = b.fwd(v)
        y = rng.standard_normal(fv.shape).astype("f4")
        left, right = float(np.sum(fv.astype("f8") * y)), float(np.sum(v.astype("f8") * b.adj(y)))
        assert left == pytest.approx(right, rel=2e-4, abs=1e-3 * float(np.linalg.norm(fv)))
    idx, w = G.smooth_interp_weights(G.latlon_to_unit_xyz(lat, lon), b.nodes_xyz)
    assert (w >= 0).all() and w.sum(axis=1) == pytest.approx(1.0, abs=1e-6) and w.shape[1] < 40
    print("points a cell reads, at most", w.shape[1])


def test_a_cell_out_of_reach_reads_the_nearest_point():
    pts = G.latlon_to_unit_xyz(np.array([0.0, 0.0, 1.0, 1.0]), np.array([0.0, 1.0, 0.0, 1.0]))
    idx, w = G.smooth_interp_weights(G.latlon_to_unit_xyz(np.array([60.0, 0.5]), np.array([1.0, 0.5])), pts)
    assert w[0].sum() == 1.0 and idx[0, np.argmax(w[0])] in (2, 3)
    np.testing.assert_allclose(np.sort(w[1])[-4:], 0.25, atol=0.02)

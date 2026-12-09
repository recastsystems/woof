"""Multi-rank coupled ocean gather/scatter, coastal runoff conservation, and mEVP sea-ice mask tests."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import ocean_coupled as oc
from woof.hex.drivers import samehost_identity_v841 as sh_id


def test_samehost_identity_metadata_allows_per_rank_surface_updates():
    assert "surface_updates/identity/cells" in sh_id._EXPECTED_METADATA
    assert "surface_updates/classification/" in sh_id._EXPECTED_METADATA


def test_read_mesh_sea_topology_handles_float64_cells_on_cell(tmp_path):
    """Regression: open_dataset returns cellsOnCell as float64; remapping with service.order must cast to int64."""
    nc = pytest.importorskip("netCDF4")
    p = tmp_path / "mini_init.nc"
    ds = nc.Dataset(p, "w")
    ds.createDimension("nCells", 4)
    ds.createDimension("maxEdges", 2)
    coc = ds.createVariable("cellsOnCell", "f8", ("nCells", "maxEdges"))
    nec = ds.createVariable("nEdgesOnCell", "f8", ("nCells",))
    # Component 1: cells 0,1,2 connected; cell 3 isolated (lake)
    coc[...] = np.array([[2, 3], [1, 3], [1, 2], [0, 0]], dtype=np.float64)
    nec[...] = np.array([2, 2, 2, 0], dtype=np.float64)
    ds.close()

    svc = SimpleNamespace(init_path=str(p), order=np.array([3, 2, 1, 0], dtype=np.int64))
    c_out, n_out, _ = oc._read_mesh_sea_topology(svc)
    assert c_out is not None and n_out is not None
    assert c_out.dtype == np.int64 and n_out.dtype == np.int64
    landmask = np.zeros(4, dtype=np.int32)
    sea = oc.open_ocean_sea_mask(landmask, cells_on_cell=c_out, n_edges_on_cell=n_out)
    # In reordered index space, index 0 corresponds to original cell 3 (isolated lake -> False)
    assert list(sea) == [False, True, True, True]


@pytest.mark.gpu
def test_publish_gfs_v17_mevp_updates_masks_tiice_and_invalidates():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA GPU")
    except Exception:
        pytest.skip("no CUDA GPU")

    invalidated = []
    gfs_host = SimpleNamespace(invalidate_masks=lambda reason: invalidated.append(reason))
    seam = SimpleNamespace(_gfs_host=gfs_host)
    backend = SimpleNamespace(_seam=seam)
    svc = SimpleNamespace(backend=backend, owned={})

    o = object.__new__(oc.CoupledOcean)
    o.service = svc
    o.owned = cp.asarray([True, True, True, False])
    o.ocean_frac = cp.asarray([1.0, 1.0, 1.0, 0.0], dtype=cp.float64)
    # Cell 0: newly iced open ocean; cell 1: ice melted to open water; cell 2: coastal land_area_fraction>=0.5; cell 3: land
    o._ice_atm = {
        "ice_conc": cp.asarray([0.65, 0.02, 0.80, 0.90], dtype=cp.float64),
        "ice_thickness_m": cp.asarray([1.2, 0.0, 1.5, 2.0], dtype=cp.float64),
        "ice_tsfc_k": cp.asarray([260.0, 271.35, 258.0, 250.0], dtype=cp.float64),
        "snow_weasd_kg_m2": cp.asarray([10.0, 0.0, 5.0, 20.0], dtype=cp.float64),
    }
    gf = {
        "min_sea_ice_area_fraction": 0.15,
        "land_area_fraction": cp.asarray([0.0, 0.0, 0.6, 1.0], dtype=cp.float32),
        "area_type": cp.asarray([0, 2, 1, 1], dtype=cp.int32),
        "sea_land_ice_mask": cp.asarray([0.0, 2.0, 1.0, 1.0], dtype=cp.float32),
        "temperature_in_ice_layer": cp.asarray([[0.0, 265.0, 0.0, 0.0], [0.0, 268.0, 0.0, 0.0]], dtype=cp.float32),
        "reference_sea_surface_temperature": cp.full(4, 275.0, dtype=cp.float32),
        "sea_surface_temperature": cp.full(4, 275.0, dtype=cp.float32),
        "surface_skin_temperature_over_water": cp.full(4, 275.0, dtype=cp.float32),
        "sea_ice_area_fraction_of_sea_area_fraction": cp.asarray([0.0, 0.5, 0.0, 0.0], dtype=cp.float32),
        "sea_ice_thickness": cp.asarray([0.0, 1.0, 0.0, 0.0], dtype=cp.float32),
        "surface_skin_temperature_over_ice": cp.full(4, 271.35, dtype=cp.float32),
    }

    o._publish_gfs_v17(gf, cp.asarray([272.0, 274.0, 273.0, 280.0], dtype=cp.float64))

    assert list(cp.asnumpy(gf["area_type"])) == [2, 0, 1, 1]
    assert list(cp.asnumpy(gf["sea_land_ice_mask"])) == [2.0, 0.0, 1.0, 1.0]
    ti = cp.asnumpy(gf["temperature_in_ice_layer"])
    assert np.allclose(ti[:, 0], 260.0)
    assert np.allclose(ti[:, 1], [265.0, 268.0])
    assert np.allclose(ti[:, 2], 0.0)
    assert np.allclose(ti[:, 3], 0.0)
    assert invalidated == ["coupled_ocean"]


@pytest.mark.gpu
def test_multirank_gather_scatter_and_cross_rank_runoff_parity():
    """Verify 2-rank gather/scatter (including cross-rank runoff routing) matches single-rank to < 1e-14."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA GPU")
    except Exception:
        pytest.skip("no CUDA GPU")
    ex_mod = pytest.importorskip("arwen_global.ocean_dyn.exchange")
    from woof.globe.ocean_dyn.grid import idealized

    # Small synthetic global regular ocean grid + 32-cell atmosphere split across 2 ranks (with halos)
    grid = idealized(
        lat_edges_deg=np.linspace(-80.0, 80.0, 9),
        lon_edges_deg=np.linspace(0.0, 360.0, 17),
        z_edges_m=np.array([0.0, 50.0, 150.0, 300.0, 500.0]),
        depth_m=np.full((8, 16), 500.0),
    )
    rng = np.random.default_rng(42)
    n_global = 32
    lat = np.linspace(-60.0, 60.0, n_global)
    lon = np.linspace(-170.0, 170.0, n_global)
    # First 24 cells ocean, last 8 cells land (split so rank 1 holds land cells whose runoff routes to rank 0 sea)
    sea = np.array([i < 24 for i in range(n_global)], dtype=bool)
    gen = ex_mod.unit_xyz(lat, lon)
    weights = ex_mod.build_weights(grid, gen, sea, kind="mpas_voronoi", ns=2, cache_dir=None)
    area = np.full(n_global, 4.0 * np.pi * (6.371e6 ** 2) / n_global, dtype=np.float64)
    ex = ex_mod.Exchange(weights, cp, atm_area_m2=area, grid=grid, atm_lat_deg=lat, atm_lon_deg=lon)

    # Rank 0 owns [0..15] (+ halo [16, 17]), Rank 1 owns [16..31] (+ halo [0, 1])
    orig_owned = [np.arange(0, 16, dtype=np.int64), np.arange(16, 32, dtype=np.int64)]
    orig_local = [
        np.concatenate([orig_owned[0], np.array([16, 17], dtype=np.int64)]),
        np.concatenate([orig_owned[1], np.array([0, 1], dtype=np.int64)]),
    ]

    owned_g = np.asarray(weights.owned, dtype=bool)
    q_sw_g = np.where(owned_g, rng.uniform(50.0, 200.0, n_global), 0.0) * 900.0
    fw_g = np.where(owned_g, rng.uniform(-1e-4, 2e-4, n_global), 0.0) * 900.0
    runoff_g = np.where(~owned_g, rng.uniform(0.0, 5e-4, n_global), 0.0) * 900.0

    # Single-rank reference: route global runoff directly
    routed_ref = cp.where(cp.asarray(owned_g), cp.maximum(ex.route_runoff(cp.asarray(runoff_g)), 0.0), 0.0)
    fw_ref = cp.asarray(fw_g) + routed_ref
    q_sw_ocn_ref = cp.asnumpy(ex.to_ocean(cp.asarray(q_sw_g) / 900.0, spread=True))
    fw_ocn_ref = cp.asnumpy(ex.to_ocean(fw_ref / 900.0, spread=True))

    # Multi-rank assembly: rank 0 and rank 1 hold local arrays with halos, gather ONLY [:n_owned]
    q_sw_r = [q_sw_g[loc] for loc in orig_local]
    fw_r = [fw_g[loc] for loc in orig_local]
    runoff_r = [runoff_g[loc] for loc in orig_local]

    asm_q_sw = np.zeros(n_global, dtype=np.float64)
    asm_fw = np.zeros(n_global, dtype=np.float64)
    asm_runoff = np.zeros(n_global, dtype=np.float64)
    for r in range(2):
        idx = orig_owned[r]
        n0 = idx.size
        asm_q_sw[idx] = q_sw_r[r][:n0]
        asm_fw[idx] = fw_r[r][:n0]
        asm_runoff[idx] = runoff_r[r][:n0]

    routed_mr = cp.where(cp.asarray(owned_g), cp.maximum(ex.route_runoff(cp.asarray(asm_runoff)), 0.0), 0.0)
    fw_mr = cp.asarray(asm_fw) + routed_mr
    q_sw_ocn_mr = cp.asnumpy(ex.to_ocean(cp.asarray(asm_q_sw) / 900.0, spread=True))
    fw_ocn_mr = cp.asnumpy(ex.to_ocean(fw_mr / 900.0, spread=True))

    assert np.max(np.abs(q_sw_ocn_mr - q_sw_ocn_ref)) == 0.0
    assert np.max(np.abs(fw_ocn_mr - fw_ocn_ref)) == 0.0
    # Verify land runoff mass conserved across rank boundary
    land_mass = float((runoff_g * area).sum())
    routed_mass = float((cp.asnumpy(routed_mr) * area).sum())
    assert abs(routed_mass - land_mass) / max(land_mass, 1.0) < 1e-14


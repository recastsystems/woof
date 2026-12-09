"""Regression test: RRFS ResidentDriverTendencies must respect padded (nlev, nc+1)/(nlev, ne+1) RK output strides.

THE BREAKAGE THIS PREVENTS (0.7.5, and 0.7.6 before this fix):
ResidentDriverTendencies allocated padded (nlev, ncells+1) and (nlev, nedges+1) outputs when
glue.padded_dynamics_sources is True (all single-process regional hrrrv5 runs), then passed the
padded stride as an extra trailing argument to mpas_rk_cells_v842_f32 / mpas_rk_edges_v842_f32,
which only take 18 / 11 parameters and index by unpadded ncells / nedges. Every level k > 0
shifted physics tendencies by +k cells (and every scalar species s >= 1 by nlev*s + k cells),
turning MYNN PBL diffusion into a growing 2*dz low-level oscillation that blew up every 3 km
hrrrv5 run at step 27-28.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _has_cuda() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _make_fake_glue(cp, cache, *, padded: bool, nlev: int, ncells: int, nedges: int, seed: int = 7):
    from woof.hex.mpasphys.rrfs.driver_rrfs import ResidentDriverTendencies

    rng = np.random.default_rng(seed)
    mass = cp.asarray(rng.uniform(0.5, 1.5, (nlev, ncells)).astype(np.float32))
    mass_edge = cp.asarray(rng.uniform(0.5, 1.5, (nlev, nedges)).astype(np.float32))
    theta = cp.asarray(rng.uniform(285.0, 320.0, (nlev, ncells)).astype(np.float32))
    scalars = cp.asarray(rng.uniform(0.0, 0.02, (4, nlev, ncells)).astype(np.float32))
    scalars_tend = cp.zeros_like(scalars)

    rates = {
        "rthblten": cp.asarray(rng.normal(0.0, 1e-2, (nlev, ncells)).astype(np.float32)),
        "rqvblten": cp.asarray(rng.normal(0.0, 1e-5, (nlev, ncells)).astype(np.float32)),
        "rqcblten": cp.asarray(rng.normal(0.0, 1e-6, (nlev, ncells)).astype(np.float32)),
        "rqiblten": cp.asarray(rng.normal(0.0, 1e-6, (nlev, ncells)).astype(np.float32)),
        "rublten": cp.asarray(rng.normal(0.0, 1e-2, (nlev, ncells)).astype(np.float32)),
        "rvblten": cp.asarray(rng.normal(0.0, 1e-2, (nlev, ncells)).astype(np.float32)),
        "rthratenlw": cp.asarray(rng.normal(0.0, 1e-3, (nlev, ncells)).astype(np.float32)),
        "rthratensw": cp.asarray(rng.normal(0.0, 1e-3, (nlev, ncells)).astype(np.float32)),
        "rucuten": cp.zeros((nlev, ncells), dtype=cp.float32),
        "rvcuten": cp.zeros((nlev, ncells), dtype=cp.float32),
        "rthcuten": cp.zeros((nlev, ncells), dtype=cp.float32),
        "rqvcuten": cp.zeros((nlev, ncells), dtype=cp.float32),
        "rqccuten": cp.zeros((nlev, ncells), dtype=cp.float32),
        "rqicuten": cp.zeros((nlev, ncells), dtype=cp.float32),
        "rqrcuten": cp.zeros((nlev, ncells), dtype=cp.float32),
        "rqscuten": cp.zeros((nlev, ncells), dtype=cp.float32),
        "ru_pbl_edge": cp.zeros((nlev, nedges), dtype=cp.float32),
        "ru_cu_edge": cp.zeros((nlev, nedges), dtype=cp.float32),
    }

    coe = np.stack([
        rng.integers(0, ncells, size=nedges, dtype=np.int32),
        rng.integers(0, ncells, size=nedges, dtype=np.int32),
    ], axis=1)
    geom = SimpleNamespace(
        n_cells=ncells,
        n_edges=nedges,
        n_cells_solve=ncells,
        n_edges_solve=nedges,
        cells_on_edge=cp.asarray(coe),
        east_cell=cp.asarray(rng.uniform(-1.0, 1.0, (ncells, 3)).astype(np.float32)),
        north_cell=cp.asarray(rng.uniform(-1.0, 1.0, (ncells, 3)).astype(np.float32)),
        edge_normal_vectors=cp.asarray(rng.uniform(-1.0, 1.0, (nedges, 3)).astype(np.float32)),
        cell_mask=cp.ones(ncells, dtype=cp.int32),
        edge_mask=cp.ones(nedges, dtype=cp.int32),
        bdy_mask_cell=cp.zeros(ncells, dtype=cp.int32),
    )

    state_fields = {"rho_zz": mass, "theta_m": theta, "scalars": scalars}
    diag_fields = {"rho_edge": mass_edge}
    tend_fields = {"scalars_tend": scalars_tend}
    adopted = {}

    class _Provider:
        level = 1

        def field(self, group, name):
            if group == "state":
                return state_fields[name]
            if group == "diag":
                return diag_fields[name]
            if group == "tend":
                return tend_fields[name]
            return rates[name]

        def adopt_tendency(self, name, arr, *, padded=False):
            adopted[name] = (arr, padded)

        def commit(self):
            pass

    selectors = {
        "config_pbl_scheme": "bl_mynnedmf",
        "config_convection_scheme": "off",
        "config_radt_lw_scheme": "rrtmg_lw",
        "config_radt_sw_scheme": "rrtmg_sw",
        "config_gwdo_scheme": "off",
        "config_ngw_scheme": False,
    }
    assembler = SimpleNamespace(
        selectors=selectors,
        scalar_names=("qv", "qc", "qi", "qr"),
        geometry=geom,
        regional_garbage=False,
        pbl_edge=cp.zeros((nlev, nedges), dtype=cp.float32),
        convection_edge=cp.zeros((nlev, nedges), dtype=cp.float32),
        tend_u_phys=cp.zeros((nlev, nedges), dtype=cp.float32),
        exchange_halo_group=lambda group: None,
    )
    glue = SimpleNamespace(
        provider=_Provider(),
        cp=cp,
        cache=cache,
        assembler=assembler,
        padded_dynamics_sources=padded,
        active_scalars=None,
        session=SimpleNamespace(layout=SimpleNamespace(fields=[])),
        local_rates=rates,
        invalid=cp.zeros(1, dtype=cp.int32),
        ncells=ncells,
        dimensions={'nEdgesSolve': nedges},
    )
    return ResidentDriverTendencies(glue), glue


@pytest.mark.gpu
def test_padded_dynamics_sources_match_unpadded_bit_for_bit():
    cp = pytest.importorskip("cupy")
    if not _has_cuda():
        pytest.skip("no CUDA device")
    from woof.hex.mpasphys.compile_v842 import MpasPhysicsKernelCache

    cache = MpasPhysicsKernelCache()
    nlev, ncells, nedges = 8, 17, 23
    unpadded_driver, _ = _make_fake_glue(cp, cache, padded=False, nlev=nlev, ncells=ncells, nedges=nedges, seed=19)
    padded_driver, _ = _make_fake_glue(cp, cache, padded=True, nlev=nlev, ncells=ncells, nedges=nedges, seed=19)

    call = SimpleNamespace(pools={'rk_step': 1, 'dynamics_substep': 1})
    ref = unpadded_driver.run(call)
    got = padded_driver.run(call)

    assert got.rho_theta.shape == (nlev, ncells + 1)
    assert got.scalars.shape == (4, nlev, ncells + 1)
    assert got.rho_u.shape == (nlev, nedges + 1)

    np.testing.assert_array_equal(cp.asnumpy(got.rho_theta[:, :ncells]), cp.asnumpy(ref.rho_theta))
    np.testing.assert_array_equal(cp.asnumpy(got.scalars[:, :, :ncells]), cp.asnumpy(ref.scalars))
    np.testing.assert_array_equal(cp.asnumpy(got.rho_u[:, :nedges]), cp.asnumpy(ref.rho_u))

    # Garbage slot must stay cleanly zeroed
    np.testing.assert_array_equal(cp.asnumpy(got.rho_theta[:, ncells]), np.zeros(nlev, dtype=np.float32))
    np.testing.assert_array_equal(cp.asnumpy(got.scalars[:, :, ncells]), np.zeros((4, nlev), dtype=np.float32))
    np.testing.assert_array_equal(cp.asnumpy(got.rho_u[:, nedges]), np.zeros(nlev, dtype=np.float32))

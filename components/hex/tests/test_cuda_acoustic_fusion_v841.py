"""Full-buffer acoustic fusion comparison, including padding and specified cells."""
from __future__ import annotations
import os
from types import SimpleNamespace
import numpy as np
import pytest
from woof.hex.cuda_acoustic_fusion_v841 import (
    ARGUMENT_NAMES, CUDA_FUSED_SOURCE, KERNEL_NAME, MODULE_KEY, _extract, _name,
    SHARED_SOURCE, CUDA_REGIONAL_SOURCE, launch,
)


def test_fusion_retains_original_arithmetic():
    for name, source in (("acoustic_prepare_v841", SHARED_SOURCE),
                         ("acoustic_rs_ts_regional_v841", CUDA_REGIONAL_SOURCE),
                         ("acoustic_column_solve_regional_v841", CUDA_REGIONAL_SOURCE)):
        _, body = _extract(source, name)
        for line in body.splitlines():
            if any(token in line for token in ("REGIONAL_ELEMENT_LOOP", "element %", "element /")):
                continue
            assert line in CUDA_FUSED_SOURCE
    assert len(ARGUMENT_NAMES) == len(set(ARGUMENT_NAMES))
    assert "element % ncells" not in CUDA_FUSED_SOURCE


def test_reordered_mesh_keeps_the_declared_physical_garbage_donor():
    from woof.hex.cuda_regional_forecast_v841 import regional_garbage_donor
    assert regional_garbage_donor({}, 7) == 6
    assert regional_garbage_donor({'regional_garbage_donor_cell': np.int32(2)}, 7) == 2
    for bad in (-1, 7, 1.5, True):
        with pytest.raises(ValueError, match='real cell'):
            regional_garbage_donor({'regional_garbage_donor_cell':bad}, 7)


def test_constructor_and_geometry_pads_use_the_same_physical_donor():
    from woof.hex.cuda_regional_forecast_v841 import pad_regional_physics_host, pad_regional_physics_column
    values=np.array([[1.,2.,3.]],dtype=np.float32)
    assert pad_regional_physics_column(values).tobytes()==np.array([[1.,2.,3.,3.]],dtype=np.float32).tobytes()
    padded,gwdo,receipt=pad_regional_physics_host(
        {'n_columns':3,'temperature':values}, {'height':values[0]}, n_cells_solve=3,donor_cell=0)
    assert padded['temperature'].tobytes()==np.array([[1.,2.,3.,1.]],dtype=np.float32).tobytes()
    assert gwdo['height'].tobytes()==np.array([1.,2.,3.,1.],dtype=np.float32).tobytes()
    assert receipt['donor_cell']==0


def test_fast_regional_acoustic_requires_opt_in(monkeypatch):
    from woof.hex import numerics
    from woof.hex.cuda_regional_forecast_v841 import fast_regional_acoustic_enabled

    switch = "WOOF_HEX_FAST_REGIONAL_ACOUSTIC"
    driver = SimpleNamespace(regional_v841=object(), halo_exchanger_v841=None)
    monkeypatch.delenv(switch, raising=False)
    assert not fast_regional_acoustic_enabled(driver)
    monkeypatch.setenv(switch, "1")
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    assert fast_regional_acoustic_enabled(driver)
    assert not fast_regional_acoustic_enabled(SimpleNamespace(**vars(driver) | {"regional_v841": None}))
    assert not fast_regional_acoustic_enabled(SimpleNamespace(**vars(driver) | {"halo_exchanger_v841": object()}))
    driver.lts_acoustic_tapped = True
    assert not fast_regional_acoustic_enabled(driver)
    driver.lts_acoustic_tapped = False
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    assert not fast_regional_acoustic_enabled(driver)


@pytest.mark.parametrize("nlev", [55, 118])
@pytest.mark.gpu
def test_shared_column_matches_regional_substeps(nlev, monkeypatch):
    if os.environ.get("WOOF_HEX_FUSION_GPU_TEST") != "1":
        pytest.skip("set WOOF_HEX_FUSION_GPU_TEST=1 inside a card grant")
    import cupy as cp
    from woof.hex.cuda_acoustic import CudaAcousticForcing, CudaAcousticState
    from woof.hex.cuda_acoustic_v841 import _kernel as shared_kernel
    from woof.hex.cuda_backend.runtime import KernelCache
    from woof.hex.cuda_horizontal import _CUDA_SOURCE as horizontal_source
    from woof.hex.cuda_regional_forecast_v841 import (
        RegionalGarbageDiscipline, advance_acoustic_step_regional_cuda_v841,
    )
    from woof.hex.cuda_regional_v841 import CudaRegionalKernels
    from woof.hex.cuda_solve_region_v841 import SolveRegionKernels

    monkeypatch.delenv("WOOF_HEX_ACOUSTIC_FUSION", raising=False)
    cache = KernelCache()
    rng = np.random.default_rng(217)
    ncells, nedges = 131, 132
    # A chain with a specified cell and one missing neighbour at each end.
    cells = np.arange(ncells, dtype=np.int32)
    connectivity = np.stack((np.r_[-1, cells[:-1], -1], np.r_[cells[:-1], -1, -1]), axis=1).astype(np.int32)
    edges = np.stack((cells, cells + 1), axis=1)
    edges[-1] = nedges - 1
    spec_cell = cp.asarray(((cells == 0) | (cells == ncells - 2)).astype(np.float32))
    spec_edge = cp.asarray((np.any(connectivity < 0, axis=1)).astype(np.float32))

    def sample(shape, lo=0.02, hi=0.2):
        return cp.asarray(rng.uniform(lo, hi, shape).astype(np.float32))

    mesh = SimpleNamespace(
        max_edges=2, n_edges_on_cell=cp.asarray(np.r_[np.full(ncells - 1, 2), 0], dtype=cp.int32),
        edges_on_cell=cp.asarray(edges),
        edge_sign_on_cell=cp.tile(cp.asarray([-1, 1], dtype=cp.float32), (ncells, 1)),
        cells_on_edge=cp.asarray(np.where(connectivity < 0, ncells - 1, connectivity)),
        dv_edge=sample(nedges), spec_zone_mask_edge=spec_edge,
    )
    context = SimpleNamespace(
        inv_area_cell=sample(ncells), inv_dc_edge=sample(nedges),
        **{name: sample(nlev + 1) for name in ("etp", "etm", "ewp", "ewm")},
    )
    discipline = RegionalGarbageDiscipline(
        n_cells_solve=ncells - 1, n_edges_solve=nedges - 1, n_vertices_solve=2 * ncells,
    )
    discipline.fused = SolveRegionKernels.for_cache(cache)
    discipline.hold_immutable(mesh.dv_edge, spec_cell, spec_edge, context.inv_area_cell, context.inv_dc_edge)
    cache.post_launch = discipline.scrub

    def shared_launch(name, count, args):
        shared_kernel(name, cache)(((count + 127) // 128,), (128,), args)

    runtime = SimpleNamespace(
        kernels=CudaRegionalKernels(cache), shared_launch=shared_launch,
        cells_on_edge_sentinel=cp.asarray(connectivity), n_cells_solve=ncells - 1,
        spec_zone_mask_cell=spec_cell, acoustic_invalid=cp.zeros(1, dtype=cp.int32),
    )
    cell_shape, edge_shape = (nlev, ncells), (nlev, nedges)
    interfaces = (nlev + 1, ncells)
    dss = sample(cell_shape)
    dss[: nlev // 2] = 0
    forcing = CudaAcousticForcing(
        rho_zz=sample(cell_shape), theta_m=sample(cell_shape, 280, 350),
        zz=sample(cell_shape), exner=sample(cell_shape),
        cqu=sample(edge_shape), zxu=sample(edge_shape), dss=dss, tend_ru=sample(edge_shape),
        tend_rho=sample(cell_shape), tend_rt=sample(cell_shape), tend_rw=sample(interfaces),
        w=sample(interfaces), rw=sample(interfaces), rw_save=sample(interfaces),
    )
    coefficients = SimpleNamespace(
        **{name: sample(cell_shape) for name in ("cofwr", "cofwz", "cofwt", "a_tri", "alpha_tri", "gamma_tri")},
        coftz=sample(interfaces), cofrz=sample(nlev + 1),
    )
    kwargs = {name: sample(nlev + 1) for name in ("fzm", "fzp", "rdzw")}
    reference = CudaAcousticState.zeros(nlev, ncells, nedges)
    fused = reference.copy()
    damping = cache.raw_kernel("divergence_damping_f32", horizontal_source, module_key="hexcore.cuda_horizontal")
    coefficient = np.float32(0.05)
    fused_damp = (forcing.theta_m, spec_edge, coefficient, ncells - 1)
    for step in range(1, 5):
        previous = cp.zeros_like(reference.rtheta_pp) if step == 1 else reference.rtheta_pp.copy()
        for state, fused_path in ((reference, False), (fused, True)):
            advance_acoustic_step_regional_cuda_v841(
                runtime, mesh, state, forcing, coefficients, context=context,
                small_step=step, dts=0.125, fused_column=fused_path,
                fused_damp=fused_damp if fused_path else None, **kwargs,
            )
            if not fused_path or step == 4:
                damping(((nedges + 127) // 128,), (128,), (
                    forcing.theta_m, state.rtheta_pp, state.rtheta_pp_old if fused_path else previous,
                    mesh.cells_on_edge, spec_edge, coefficient, np.int32(ncells - 1),
                    np.int32(nlev), np.int32(ncells), np.int32(nedges), state.ru_p,
                ))
        cp.testing.assert_array_equal(reference.rtheta_pp_old, previous)
        for field in CudaAcousticState.__slots__:
            if field == "ru_p" and step < 4:
                continue  # The fused path damps immediately before the next momentum update.
            cp.testing.assert_allclose(getattr(fused, field), getattr(reference, field), rtol=3e-6, atol=1e-7,
                                       err_msg=f"step {step}: {field}")
    assert int(runtime.acoustic_invalid.item()) == 0


@pytest.mark.parametrize("nlev", [59, 118])
@pytest.mark.gpu
def test_fork_fused_column_matches_split_substeps(nlev):
    if os.environ.get("WOOF_HEX_FUSION_GPU_TEST") != "1":
        pytest.skip("set WOOF_HEX_FUSION_GPU_TEST=1 inside a card grant")
    import cupy as cp
    from woof.hex.cuda_acoustic import CudaAcousticForcing, CudaAcousticState
    from woof.hex.cuda_acoustic_rrfs import advance_acoustic_step_cuda_rrfs
    from woof.hex.cuda_compile_rrfs import RRFSKernelCache

    rng = np.random.default_rng(312)
    ncells = nedges = 68
    active = ncells - 1
    indices = np.arange(active, dtype=np.int32)

    def sample(shape, lo=-0.2, hi=0.2):
        return cp.asarray(rng.uniform(lo, hi, shape).astype(np.float32))

    mesh = SimpleNamespace(
        n_edges_on_cell=cp.asarray(np.r_[np.full(active, 2), 0], dtype=cp.int32),
        cells_on_edge=cp.asarray(np.vstack((np.stack((indices, (indices + 1) % active), axis=1),
                                          [active, active])), dtype=cp.int32),
        edges_on_cell=cp.asarray(np.vstack((np.stack((indices, (indices - 1) % active), axis=1),
                                          [active, active])), dtype=cp.int32),
        edge_sign_on_cell=cp.tile(cp.asarray([1, -1], dtype=cp.float32), (ncells, 1)),
        dv_edge=sample(nedges, 0.1, 0.4),
    )
    cell_shape = (nlev, ncells)
    interfaces = (nlev + 1, ncells)
    dss = sample(cell_shape, 0.01, 0.2)
    dss[:nlev // 2] = 0.0
    forcing = CudaAcousticForcing(
        rho_zz=sample(cell_shape, 0.1, 1.0), theta_m=sample(cell_shape, 280, 350),
        zz=sample(cell_shape, 0.3, 1.0), exner=sample(cell_shape, 0.3, 1.0),
        cqu=sample(cell_shape, 0.3, 1.0), zxu=sample(cell_shape), dss=dss,
        tend_ru=sample(cell_shape), tend_rho=sample(cell_shape), tend_rt=sample(cell_shape),
        tend_rw=sample(interfaces), w=sample(interfaces), rw=sample(interfaces), rw_save=sample(interfaces),
    )
    coefficients = SimpleNamespace(
        **{name: sample(cell_shape) for name in ("cofwr", "cofwz", "cofwt", "a_tri", "alpha_tri", "gamma_tri")},
        coftz=sample(interfaces), cofrz=sample(nlev),
    )
    spec_cell = cp.zeros(ncells, dtype=cp.float32)
    spec_cell[1:3] = 1.0
    spec_edge = cp.zeros(nedges, dtype=cp.float32)
    spec_edge[1:3] = 0.25
    kwargs = dict(
        context=SimpleNamespace(inv_area_cell=sample(ncells), inv_dc_edge=sample(nedges)),
        spec_zone_mask_cell=spec_cell, spec_zone_mask_edge=spec_edge,
        cell_solve_count=active, cell_end=active, edge_end=active,
        kernel_cache=RRFSKernelCache(), epssm=0.1, dts=0.125,
        **{name: sample(nlev) for name in ("fzm", "fzp", "rdzw")},
    )
    baseline = CudaAcousticState.zeros(nlev, ncells, nedges)
    for field in CudaAcousticState.__slots__:
        values = getattr(baseline, field)
        values[:, active] = -0.0
    candidate = baseline.copy()
    for step in range(1, 5):
        advance_acoustic_step_cuda_rrfs(mesh, baseline, forcing, coefficients, small_step=step, **kwargs)
        advance_acoustic_step_cuda_rrfs(mesh, candidate, forcing, coefficients, small_step=step,
                                       fused_column=True, **kwargs)
        for field in CudaAcousticState.__slots__:
            actual = getattr(candidate, field).view(cp.uint32)
            expected = getattr(baseline, field).view(cp.uint32)
            cp.testing.assert_array_equal(actual, expected, err_msg=f"step {step}: {field}")


@pytest.mark.parametrize("small_step", [1, 2, 6])
@pytest.mark.parametrize("nlev,ncells", [(2, 7), (7, 129), (55, 257)])
@pytest.mark.gpu
def test_all_acoustic_buffers_match_on_device(small_step, nlev, ncells):
    if os.environ.get("WOOF_HEX_FUSION_GPU_TEST") != "1":
        pytest.skip("set WOOF_HEX_FUSION_GPU_TEST=1 inside a card grant")
    import cupy as cp
    from woof.hex.cuda_backend.runtime import KernelCache
    cache = KernelCache()
    rng = np.random.default_rng(726)
    nedges, max_edges = 3 * ncells, 3
    interface = {"rw_p", "ww_avg", "w", "rw", "rw_save", "tend_rw", "coftz"}
    vertical = {"rdzw", "fzm", "fzp", "cofrz", "ewm", "etp", "etm", "ewp"}
    values = dict(nlev=np.int32(nlev), ncells=np.int32(ncells), nedges=np.int32(nedges),
                  max_edges=np.int32(max_edges), small_step=np.int32(small_step), dts=np.float32(0.125))
    values.update(
        n_edges_on_cell=cp.full(ncells, max_edges, dtype=cp.int32),
        edges_on_cell=cp.asarray(rng.integers(0, nedges, (ncells, max_edges), dtype=np.int32)),
        cells_on_edge=cp.asarray(rng.integers(0, ncells, (nedges, 2), dtype=np.int32)),
        spec_zone_mask_cell=cp.asarray((np.arange(ncells) % 7 == 0).astype(np.float32)),
    )
    for name in ARGUMENT_NAMES:
        if name in values:
            continue
        shape = ((nlev + 1, ncells) if name in interface else
                 (nlev + 1,) if name in vertical else
                 (ncells, max_edges) if name == "edge_sign_on_cell" else
                 (nedges,) if name == "dv_edge" else
                 (ncells,) if name == "inv_area_cell" else
                 (nlev, nedges) if name == "ru_p" else (nlev, ncells))
        values[name] = cp.asarray(rng.uniform(0.02, 0.2, shape).astype(np.float32))
    reference = {name: value.copy() if isinstance(value, cp.ndarray) else value
                 for name, value in values.items()}
    for name, source, key, count in (
        ("acoustic_prepare_v841", SHARED_SOURCE, "hexcore.cuda_acoustic_v841", ncells),
        ("acoustic_rs_ts_regional_v841", CUDA_REGIONAL_SOURCE, "hexcore.cuda_regional_v841", nlev * ncells),
        ("acoustic_column_solve_regional_v841", CUDA_REGIONAL_SOURCE, "hexcore.cuda_regional_v841", ncells)):
        declarations, _ = _extract(source, name)
        kernel = cache.raw_kernel(name, source, module_key=key)
        kernel(((count + 127) // 128,), (128,), tuple(reference[_name(d)] for d in declarations))
    launch(SimpleNamespace(kernels=SimpleNamespace(cache=cache)), values, ncells)
    cp.cuda.get_current_stream().synchronize()
    for name, value in values.items():
        if isinstance(value, cp.ndarray):
            assert value.get().tobytes() == reference[name].get().tobytes(), name

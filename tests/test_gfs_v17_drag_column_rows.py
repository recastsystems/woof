"""The GFS v17 drag's ladder row per cell on a variable-resolution mesh (woof.core.ugwpv1_gsldrag.column_rows).

CPU: which meshes keep one row (every quasi-uniform x1 mesh: byte for byte as before), which get a row per cell, and
the source edits.  Card: on real 60 km columns (WOOF_GFSV17_DRAG_DECK) given the areas of a variable mesh, the
per-column kernels give every column exactly what the one-row kernels give it at that column's own row, in binary64,
binary32 and the fast binary32 module (PSL and both fast NGW kernels).
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from woof.core import ugwpv1_gsldrag as m

DECK = os.environ.get("WOOF_GFSV17_DRAG_DECK")
R = m.GFS_PHYSCONS["rerth"]


def _icosahedral_areas(n_cells: int, spread: float = 1.2, seed: int = 0) -> np.ndarray:
    """Cell areas of a quasi-uniform mesh of ``n_cells`` cells: mean 4 pi R^2 / n, spacing spread ``spread``."""
    rng = np.random.default_rng(seed)
    mean = 4.0 * math.pi * R * R / n_cells
    dx = math.sqrt(mean) * np.exp(rng.uniform(-0.5, 0.5, n_cells) * math.log(spread))
    return dx * dx


@pytest.mark.parametrize("cells", [40962, 163842, 655362, 2621442, 5898242])
def test_every_quasi_uniform_mesh_keeps_its_one_row(cells):
    area = _icosahedral_areas(cells)
    assert m.column_rows(area, area) is None


def test_ladder_index_is_gfs_resolution_row_for_every_spacing():
    names = [row[0] for row in m.GFS_RESOLUTION_LADDER]
    dx = np.exp(np.linspace(math.log(1.0e3), math.log(400.0e3), 4001))
    got = m.ladder_index(dx)
    want = [names.index(m.gfs_resolution_row(float(d))[0]) for d in dx]
    assert got.tolist() == want


def test_a_60_15_mesh_gets_a_row_per_cell():
    dx = np.concatenate([np.full(100, 60.0e3), np.full(50, 30.0e3), np.full(80, 15.0e3)])
    rows = m.column_rows(dx * dx, dx * dx)
    assert rows is not None
    assert rows.mesh_rows == ("C192", "C384", "C768")
    assert rows.tauamp.tolist() == [1.5e-3] * 100 + [0.8e-3] * 50 + [0.5e-3] * 80
    assert not rows.per_column_dx_factor and set(rows.dx_factor.tolist()) == {6.0}
    r = rows.receipt()
    assert r["host_columns_per_row"] == {"C192": 100, "C384": 50, "C768": 80} and r["per_column"] == ["knob_ugwp_tauamp"]


def test_a_mesh_reaching_below_10_km_takes_the_length_factor_per_cell_too():
    dx = np.array([60.0e3, 15.0e3, 7.5e3, 3.0e3])
    rows = m.column_rows(dx * dx, dx * dx)
    assert rows.per_column_dx_factor and rows.dx_factor.tolist() == [6.0, 6.0, 2.0, 2.0]
    assert rows.tauamp.tolist() == [1.5e-3, 0.5e-3, 0.35e-3, 0.13e-3]


def test_a_rank_decides_on_the_whole_mesh():
    whole = np.array([60.0e3, 15.0e3]) ** 2
    rows = m.column_rows(np.array([15.0e3]) ** 2, whole)
    assert rows is not None and rows.tauamp.tolist() == [0.5e-3]
    # a rank of a quasi-uniform mesh keeps the mesh's one row whatever its own columns are
    assert m.column_rows(np.array([60.0e3]) ** 2, _icosahedral_areas(163842)) is None


def test_named_knobs_win():
    dx = np.array([60.0e3, 15.0e3, 3.0e3])
    assert m.column_rows(dx * dx, dx * dx, {"knob_ugwp_tauamp": 1.0e-3}) is None
    rows = m.column_rows(dx * dx, dx * dx, {"psl_gwd_dx_factor": 4.0})
    assert not rows.per_column_dx_factor and rows.dx_factor.tolist() == [4.0, 4.0, 4.0]


def test_the_kernel_files_are_untouched_and_the_edits_hold_once():
    src = m.module_source()
    assert "tamp_col" not in src and "dxf_col" not in src
    edited = m.per_column_source(src)
    assert edited.count("tamp_col[j] * flat_gw") == 1 and edited.count("dxf_col[c] * (delx + dely)") == 1
    with pytest.raises(RuntimeError, match="expected 1 occurrence"):
        m.per_column_source(edited)


def test_the_fast_source_takes_the_edits():
    from woof.core import gfs_v17_fast_kernels as fk
    plain, rows = fk._ugwp_fast_source(), fk._ugwp_fast_source(per_column=True)
    assert "tamp_col" not in plain
    # psl and the generic, fast and fast25 NGW kernels each read the column's own value
    assert rows.count("tamp_col[j] * flat_gw") == 3 and rows.count("dxf_col[c]") == 1


# ------------------------------------------------------------------------------------------------- on a card
def _card():
    pytest.importorskip("cupy")
    import cupy as cp
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    if not DECK or not os.path.isfile(DECK):
        pytest.skip("WOOF_GFSV17_DRAG_DECK not set")
    return cp


def _variable_areas(n: int) -> np.ndarray:
    """Spacings of a 60-3 km mesh over the deck's columns: every ladder row from C192 to C3072 appears."""
    dx = np.array([60.0e3, 30.0e3, 15.0e3, 12.0e3, 9.0e3, 7.5e3, 5.0e3, 3.0e3])
    return np.resize(dx, n) ** 2


def _one_row_settings(index: int) -> m.GfsV17DragSettings:
    cres, tau, factor, _ = m.GFS_RESOLUTION_LADDER[index]
    return m.GfsV17DragSettings(knob_ugwp_tauamp=tau, psl_gwd_dx_factor=factor, resolution=cres)


@pytest.mark.parametrize("precision", ["double", "single"])
def test_per_column_rows_are_each_columns_one_row_run(precision):
    cp = _card()
    z = dict(np.load(DECK))
    n = int(z["u"].shape[1])
    area = _variable_areas(n)
    rows = m.column_rows(area, area)
    assert rows is not None and rows.per_column_dx_factor and len(rows.mesh_rows) >= 5
    cols = {k: z[k] for k in m.MASS_FIELDS + m.INTERFACE_FIELDS + m.SURFACE_FIELDS + ("kpbl", "vtype")}
    stat = {k: z[k] for k in m.STATIC_FIELDS + m.STATIC_PLANES}
    dtp = float(z.get("dtp", 150.0))
    mean = m.GfsV17DragSettings.for_mesh(float(np.sqrt(area.mean())))
    got = m.GfsV17Drag(z["zu"], mean, precision=precision, threads=1024, rows=rows).run(cols, stat, dtp=dtp)
    got = {k: cp.asnumpy(v) for k, v in got.items()}
    for index in np.unique(rows.index):
        want = m.GfsV17Drag(z["zu"], _one_row_settings(int(index)), precision=precision, threads=1024).run(
            cols, stat, dtp=dtp)
        mask = rows.index == index
        for key, value in want.items():
            value = cp.asnumpy(value)
            assert np.array_equal(np.ascontiguousarray(got[key][..., mask]).view(np.uint8), np.ascontiguousarray(value[..., mask]).view(np.uint8)), (key, index)


def test_the_derivative_takes_each_cells_own_row_too():
    """THE BREAKAGE THIS PREVENTS: the drag's tangent and adjoint run kernels that take one ladder row a call, so on
    a variable mesh the 4D-Var window failed to build its binary64 copy of a drag that carries rows, or
    differentiated another drag than the forecast ran."""
    cp = _card()
    from woof.ad.gfsv17_drag_photochem.drag import ACTIVE, OUTPUTS, GfsV17DragTwin
    from woof.ad.gfsv17_drag_photochem.slots import _binary64
    z = dict(np.load(DECK))
    n = int(z["u"].shape[1])
    area = _variable_areas(n)
    rows = m.column_rows(area, area)
    cols = {k: z[k] for k in m.MASS_FIELDS + m.INTERFACE_FIELDS + m.SURFACE_FIELDS + ("kpbl", "vtype")}
    stat = {k: z[k] for k in m.STATIC_FIELDS + m.STATIC_PLANES}
    dtp = float(z.get("dtp", 150.0))
    mean = m.GfsV17DragSettings.for_mesh(float(np.sqrt(area.mean())))
    single = m.GfsV17Drag(z["zu"], mean, precision="single", threads=1024, rows=rows)
    twin = GfsV17DragTwin(_binary64(single))
    want = m.GfsV17Drag(z["zu"], mean, precision="double", threads=1024, rows=rows).run(cols, stat, dtp=dtp)
    rng = np.random.default_rng(5)
    dcol = {k: cp.asarray(rng.normal(size=np.shape(z[k])) * 1.0e-3 * (np.abs(z[k]).mean() + 1.0e-12)) for k in ACTIVE}
    value, tangent = twin.tl(cols, stat, dtp, dcol)
    for key in OUTPUTS:
        a, b = cp.asnumpy(value[key]), cp.asnumpy(want[key])
        assert np.abs(a - b).max() <= 1.0e-9 * max(np.abs(b).max(), 1.0e-30), key
    cot = {k: cp.asarray(rng.normal(size=tangent[k].shape)) / (float(cp.abs(tangent[k]).max()) + 1.0e-30)
           for k in OUTPUTS}
    grad = twin.ad(cols, stat, dtp, cot)
    left = sum(float((tangent[k] * cot[k]).sum()) for k in OUTPUTS)
    right = sum(float((dcol[k] * grad[k]).sum()) for k in ACTIVE)
    scale = sum(float(cp.abs(tangent[k] * cot[k]).sum()) for k in OUTPUTS)
    assert abs(left - right) <= 1.0e-10 * scale, (left, right, scale)
    assert twin.drag.rows is rows


def _fast_launch(cp, mod, rows_args, z, settings, dtp):
    """One PSL and one fast25/fast NGW launch of the fast module on the deck (as UgwpGfsF32.run_pool_and_post)."""
    f32 = lambda a: cp.ascontiguousarray(cp.asarray(a), dtype=cp.float32)
    L, nc = (int(x) for x in z["u"].shape)
    U = m
    pc = U.GFS_PHYSCONS
    tables = U.ngw_tables(z["zu"], settings)
    d = {name: cp.asarray(getattr(tables, name).astype(np.float32)) for name in
         ("constants", "zci", "zdci", "zcosang", "zsinang", "kvg", "kion")}
    nthr = ((nc + 31) // 32) * 32
    lp = L + 2
    scratch = cp.zeros(max(9 * lp, 29 * lp, 7 * lp) * nthr, dtype=cp.float32)
    out = {k: cp.zeros((L, nc), dtype=cp.float32) for k in ("du_oro", "dv_oro", "dt_oro", "du_ngw", "dv_ngw",
                                                            "dt_ngw", "kdis_ngw")}
    out.update({k: cp.zeros(nc, dtype=cp.float32) for k in ("dusfc", "dvsfc", "rdxzb", "zngw", "tau_ngw")})
    c = {k: f32(z[k]) for k in ("u", "v", "t", "q", "prsl", "prslk", "phil", "prsi", "phii", "hpbl", "br1", "slmsk",
                                "dx", "xlat_d", "sinlat", "rain", "var", "oc1", "oa4", "ol4", "varss", "oc1ss",
                                "oa4ss", "ol4ss", "elvmax")}
    kpbl = cp.ascontiguousarray(cp.asarray(z["kpbl"]), dtype=cp.int32)
    vtype = cp.ascontiguousarray(cp.asarray(z["vtype"]), dtype=cp.int32)
    grid = ((nthr + 127) // 128,)
    mod.get_function("gfs_drag_suite_psl")(grid, (128,), (
        np.int32(nc), np.int32(L), np.int32(nthr),
        c["u"], c["v"], c["t"], c["q"], c["prsl"], c["prslk"], c["phil"], c["prsi"],
        kpbl, c["var"], c["oc1"], c["oa4"], c["ol4"], c["varss"], c["oc1ss"], c["oa4ss"], c["ol4ss"],
        c["elvmax"], c["slmsk"], c["br1"], c["hpbl"], vtype, c["dx"],
        np.float32(dtp), np.float32(pc["g"]), np.float32(pc["cp"]), np.float32(pc["rd"]),
        np.float32(pc["fvirt"]), np.float32(pc["pi"]),
        np.float32(settings.alpha_fd), np.float32(settings.psl_gwd_dx_factor), *rows_args[0],
        np.int32(settings.do_gsl_drag_ls_bl), np.int32(settings.do_gsl_drag_ss), np.int32(settings.do_gsl_drag_tofd),
        out["du_oro"], out["dv_oro"], out["dt_oro"], out["dusfc"], out["dvsfc"], out["rdxzb"],
        np.uint64(0), np.uint64(0), scratch))
    mod.get_function("gfs_ugwpv1_ngw_fast25")(grid, (128,), (
        np.int32(nc), np.int32(L), np.int32(nthr), np.int32(len(tables.zci)), np.int32(len(tables.zcosang)),
        c["u"], c["v"], c["t"], c["q"], c["prsl"], c["prslk"], c["phil"], c["prsi"], c["phii"],
        c["xlat_d"], c["sinlat"], c["rain"], d["zci"], d["zdci"], d["zcosang"], d["zsinang"],
        d["kvg"], d["kion"], np.float32(dtp), d["constants"], *rows_args[1],
        out["du_ngw"], out["dv_ngw"], out["dt_ngw"], out["kdis_ngw"], out["zngw"], out["tau_ngw"], scratch))
    cp.cuda.get_current_stream().synchronize()
    return {k: cp.asnumpy(v) for k, v in out.items()}


def test_fast_module_per_column_rows_are_each_columns_one_row_run():
    cp = _card()
    from woof.core import gfs_v17_fast_kernels as fk
    z = dict(np.load(DECK))
    z["phil"] = z["phil"] - z["phii"][0:1]
    z["phii"] = z["phii"] - z["phii"][0:1]
    n = int(z["u"].shape[1])
    area = _variable_areas(n)
    rows = m.column_rows(area, area)
    dtp = float(z.get("dtp", 150.0))
    mean = m.GfsV17DragSettings.for_mesh(float(np.sqrt(area.mean())))
    tamp = cp.asarray(rows.tauamp.astype(np.float32))
    dxf = cp.asarray(rows.dx_factor.astype(np.float32))
    got = _fast_launch(cp, fk._ugwp_fast_rows_module(), ((dxf,), (tamp,)), z, mean, dtp)
    plain, _ = fk._ugwp_fast_modules()
    for index in np.unique(rows.index):
        want = _fast_launch(cp, plain, ((), ()), z, _one_row_settings(int(index)), dtp)
        mask = rows.index == index
        for key, value in want.items():
            assert np.array_equal(got[key][..., mask].view(np.uint32), value[..., mask].view(np.uint32)), (key, index)

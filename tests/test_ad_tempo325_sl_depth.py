"""Stage B semi-Lagrangian scratch and tape of the fast TEMPO v3.2.5 adjoint (WOOF_GFS_V17_ANALYTICAL_AD=1).

Breakage these tests prevent: the 120 km adjoint-test stopped with 'Stage B SL scratch overflow:
code=1000014' because the scratch held a fixed 10 sedimentation sub-steps and a real column took 14.
The scratch depth now comes from the deepest column the forward run recorded, and a column whose
per-step tape does not fit (3,927 entries against the 3,200 slab in the test case) is rerun alone
with a larger tape.
"""
from __future__ import annotations

import numpy as np
import pytest


def test_sl_scratch_plan_keeps_old_shape_when_columns_fit():
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    assert TF.SL_SUB_BASE == 10
    for rec_sub in (0, 1, 5, 10):
        assert TF.sl_scratch_plan(163842, 40962, rec_sub) == (10, 40962)
        assert TF.sl_scratch_plan(163842, 655362, rec_sub) == (10, 163842)


def test_sl_scratch_plan_grows_depth_and_never_grows_memory():
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    for rec_sub in (11, 14, 31, 255):
        for cap, n in ((163842, 40962), (163842, 163842), (163842, 655362), (163842, 50)):
            depth, chunk = TF.sl_scratch_plan(cap, n, rec_sub)
            assert depth == rec_sub
            old_words = ((min(cap, n) + 31) // 32) * 10 * 10
            new_words = ((chunk + 31) // 32) * 10 * depth
            assert new_words <= max(old_words, 10 * depth), (rec_sub, cap, n)
            assert chunk >= 32


def test_generated_source_has_no_fixed_substep_limit():
    from pathlib import Path
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    gen_src, _ = TF.generate_fast_f32_source(check=True)
    cu_txt = (Path(TF.__file__).resolve().parents[4] / "tools/ad/gfsv17/tempo325_ad_fast.cu").read_text(encoding="utf-8")
    assert cu_txt == gen_src, "tempo325_ad_fast.cu is stale: regenerate it with save_generated_cu()"
    assert "SL_MAX_SUB" not in gen_src
    assert gen_src.count("int slab_ops, int slab_p, int slab_av, int sl_max_sub,") == 2
    assert gen_src.count("col_retry[c] = 1; return;") == 8
    assert gen_src.count("if (substeps_sedi > sl_max_sub)") == 2


def test_generated_source_compiles_without_a_card():
    """Every kernel of the fast adjoint compiles: a helper the forward gains reaches the copies that hold
    sedimentation alone, whose work has none of its fields (seen when the fall got the layers' own air)."""
    nvrtc = pytest.importorskip("cupy.cuda").nvrtc
    try:
        nvrtc.getVersion()
    except Exception as error:  # noqa: BLE001 - a machine without NVRTC
        pytest.skip(f"no NVRTC here: {error}")
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    from woof.nvrtc_cache_key import compile_program
    source, _ = TF.generate_fast_f32_source(check=True)
    ptx = compile_program(source, ("-std=c++17", "-DTEMPO_NZ_MAX=8", "-DTEMPO_GEN=325", "-DSEDI_BLOCK=64",
                                   "-arch=compute_80"), name="tempo325_twin.cu")
    assert ptx


def _deep_rain_case(cp, nz: int, ncol: int):
    """Columns with heavy rain and graupel over thin bottom layers: TEMPO's fall-speed CFL count
    reaches well past 10 semi-Lagrangian sub-steps at a 600 s time step."""
    rng = np.random.default_rng(7)
    z_edges = np.concatenate([[0.0], np.cumsum(np.linspace(20.0, 600.0, nz))])
    zc = 0.5 * (z_edges[1:] + z_edges[:-1])
    dz = np.diff(z_edges)
    t = 300.0 - 0.0065 * zc
    p = 100000.0 * np.exp(-zc / 8000.0)
    f = {}
    shape = (nz, ncol)
    f["t"] = np.repeat(t[:, None], ncol, 1)
    f["p"] = np.repeat(p[:, None], ncol, 1)
    f["dz"] = np.repeat(dz[:, None], ncol, 1)
    f["w"] = np.zeros(shape)
    f["qv"] = np.repeat((0.016 * np.exp(-zc / 2500.0))[:, None], ncol, 1)
    amp = rng.uniform(0.5, 1.5, ncol)[None, :]
    warm = (t > 273.15)[:, None]
    f["qr"] = np.where(warm, 4.0e-3 * amp, 0.0)
    f["nr"] = np.where(warm, 2.0e3, 0.0)
    f["qg"] = np.where(~warm, 3.0e-3 * amp, 0.0)
    f["qc"] = np.where(warm, 5.0e-4, 0.0)
    f["qs"] = np.where(~warm, 1.0e-3, 0.0)
    f["qi"] = np.where(~warm, 1.0e-4, 0.0)
    f["ni"] = np.where(~warm, 1.0e5, 0.0)
    return {k: cp.asarray(v, dtype=cp.float32) for k, v in f.items()}


def _twin_case(closed_flag=None):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA card")
    from woof.ad.tempo_gfs import runtime as R
    from woof.core.tempo_runtime import TempoRuntime
    from woof.tempo_assets import ensure_tempo_tables
    nz, ncol, dt = 64, 256, 600.0
    rt = TempoRuntime(table_dir=ensure_tempo_tables(), nz_max=nz, hailaware=False, version="v3.2.5",
                      precision="auto", host_constants="gfs", max_work_bytes=256 << 20)
    ctx = R.ctx_for(rt, R.gfs_v17_config(), dt)
    assert int(ctx["semi_sedi_flag"][0]) == 1
    if closed_flag is not None:
        ctx["rain_snow_closed_flag"] = closed_flag
    return cp, R, rt, ctx, _deep_rain_case(cp, nz, ncol), nz, ncol


def _dot(cp, R, tw, rec, fields, nz, ncol):
    rng = np.random.default_rng(11)
    x = cp.asarray(rng.standard_normal((12 * nz, ncol)), dtype=cp.float32)
    for j, k in enumerate(R.IN_FIELDS):
        x[j * nz:(j + 1) * nz] *= 1.0e-3 * (float(cp.abs(fields[k]).max()) or 1.0)
    y = cp.asarray(rng.standard_normal((rec["nout"], ncol)), dtype=cp.float64)
    ydot = tw.tl(rec, x)
    xbar = cp.asarray(tw.adj(rec, y), dtype=cp.float64).reshape(12 * nz, ncol)
    lhs = float(cp.sum(ydot * y))
    rhs = float(cp.sum(x.astype(cp.float64) * xbar))
    return lhs, rhs, abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30), xbar


def test_adjoint_completes_when_a_column_needs_more_than_10_substeps():
    """Before the fix this stopped with 'Stage B SL scratch overflow: code=1000024'. The default sizes,
    a small chunk and a tape so small that most columns are rerun must all give the same adjoint."""
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    cp, R, rt, ctx, fields, nz, ncol = _twin_case()
    results = []
    for chunk, slab in ((163842, 3200), (64, 3200), (163842, 600)):
        tw = TF.Tempo325AnalyticalF32Twin(rt, nz, sedi_chunk=chunk, slab_ops=slab)
        rec = tw.record(fields, ctx, np.arange(ncol))
        deepest = max(int(rec["col_sub_r"].max()), int(rec["col_sub_g"].max()))
        assert deepest > TF.SL_SUB_BASE, f"case must need more than {TF.SL_SUB_BASE} sub-steps, got {deepest}"
        y = cp.asarray(np.random.default_rng(11).standard_normal((rec["nout"], ncol)), dtype=cp.float64)
        xbar = cp.asnumpy(cp.asarray(tw.adj(rec, y), dtype=cp.float64))
        assert np.all(np.isfinite(xbar))
        print(f"chunk={chunk} slab_ops={slab} deepest_substeps={deepest} max|xbar|={np.abs(xbar).max():.3e}")
        results.append(xbar)
        tw.release()
    for r in results[1:]:
        np.testing.assert_allclose(r, results[0], rtol=1e-4, atol=1e-6 * float(np.abs(results[0]).max()))


def test_adjoint_is_transpose_beyond_10_substeps_with_the_closed_rain_snow_limiter():
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    cp, R, rt, ctx, fields, nz, ncol = _twin_case(closed_flag=1)
    tw = TF.Tempo325AnalyticalF32Twin(rt, nz)
    rec = tw.record(fields, ctx, np.arange(ncol))
    assert max(int(rec["col_sub_r"].max()), int(rec["col_sub_g"].max())) > TF.SL_SUB_BASE
    lhs, rhs, rel, _ = _dot(cp, R, tw, rec, fields, nz, ncol)
    print(f"closed limiter: <TL x, y>={lhs:.9e} <x, AD y>={rhs:.9e} rel={rel:.3e}")
    assert rel < 1.0e-4


@pytest.mark.xfail(strict=True, reason=(
    "KNOWN DEFECT, open: with the upstream rain-snow limiter (rain_snow_closed_flag 0, what strict numerics "
    "selects for gfs_v17) the fast TEMPO adjoint is not the transpose of its tangent on these columns "
    "(relative gap about 1 at dt 600 s, 0.87 at dt 120 s, which needs at most 10 sub-steps, so it predates "
    "the sub-step fix). The closed limiter agrees to 6e-6."))
def test_adjoint_is_transpose_with_the_upstream_rain_snow_limiter():
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    cp, R, rt, ctx, fields, nz, ncol = _twin_case(closed_flag=0)
    tw = TF.Tempo325AnalyticalF32Twin(rt, nz)
    rec = tw.record(fields, ctx, np.arange(ncol))
    lhs, rhs, rel, _ = _dot(cp, R, tw, rec, fields, nz, ncol)
    print(f"upstream limiter: <TL x, y>={lhs:.9e} <x, AD y>={rhs:.9e} rel={rel:.3e}")
    assert rel < 1.0e-4

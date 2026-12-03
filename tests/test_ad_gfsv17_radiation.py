"""GFS v17 radiation twin (woof.ad.gfs_v17.radiation, experimental, opt-in): pins, replay, tangent-linear
against finite differences, dot test, on the 112-column oracle of tests/test_gfs_radiation.py (real 60 km
columns, 2024-05-21 12 UTC, 16 per class). The 2,048-column proof is tools/ad/gfs_v17_radiation/prove.py."""
import ast
import hashlib
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "tests" / "data" / "oracles" / "gfs_radiation" / "columns-2024052112.npz"


def test_pins_name_the_forward_bytes():
    """THE BREAKAGE: a forward edit leaves a twin that describes the old forward. The pins go red instead."""
    from woof.ad.gfs_v17.radiation import twin as tw
    for rel, want in tw.PINS.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == want, rel
    src = (ROOT / "woof/core/kernels/gfs_rrtmgp.cu").read_text()
    for a, _ in tw.SUBSTITUTIONS:
        assert src.count(a) == 1, a


def test_no_forecast_module_imports_the_twin():
    """With the twin off nothing changes: no module outside woof/ad imports it."""
    for p in (ROOT / "woof").rglob("*.py"):
        # Recast WOOF: woof/hex/ad is the folded gpuwm-hex's adjoint package (hexcore.ad in the engine's tree, a
        # separate package there), opt-in like woof/ad; a hex forecast module importing the twin still turns this red
        parts = p.relative_to(ROOT / "woof").parts
        if "ad" in parts[:1] or parts[:2] == ("hex", "ad"):
            continue
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
                assert not any(n.startswith("woof.ad.gfs_v17") for n in names), p


def _cols(ncol=None):
    o = dict(np.load(ORACLE))
    sel = np.arange(o["in_p_lay"].shape[0] if ncol is None else ncol)
    T = lambda a: np.ascontiguousarray(a[sel].T)
    cols = dict(prsl=T(o["in_p_lay"]), tgrs=T(o["in_t_lay"]), prsi=T(o["in_p_lev"]), q=T(o["in_q"]),
                o3=T(o["in_o3"]), qc=T(o["in_qc"]), qi=T(o["in_qi"]), qr=T(o["in_qr"]), qs=T(o["in_qs"]),
                effc=T(o["in_effc"]), effi=T(o["in_effi"]), effs=T(o["in_effs"]), cnvw=T(o["in_cnvw"]),
                tsfc=o["in_tsfc"][sel], semis=o["in_semis"][sel], lat=o["in_lat"][sel], lon=o["in_lon"][sel],
                alb_nir_dir=o["in_alb_nir_dir"][sel], alb_nir_dif=o["in_alb_nir_dif"][sel],
                alb_vis_dir=o["in_alb_vis_dir"][sel], alb_vis_dif=o["in_alb_vis_dif"][sel])
    hdr = o["hdr"]
    idate4 = (int(hdr[11]), int(hdr[9]), int(hdr[10]), int(hdr[8]))
    jdate8 = (int(hdr[2]), int(hdr[3]), int(hdr[4]), 0, int(hdr[5]), int(hdr[6]), 0, 0)
    return o, sel, cols, idate4, jdate8



def _data():
    """The verified RRTMGP folder, as the suite's binding passes it (gfs_v17_bind) and as
    tests/test_gfs_radiation.py does: since the release kit the tables are a fetched tier and the packaged
    rrtmgp/gfs_v17 folder holds none of them, so a default-constructed GfsRadiation finds no pinned table."""
    from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
    return ensure_radiation_data_dir()

OUT = ("htrlw", "htrsw", "flwu", "flwd", "fswu", "fswd", "sfcdlw", "sfcdsw", "sfcnsw", "nirbm", "nirdf", "visbm",
       "visdf", "topflw_up", "topfsw_up")


@pytest.mark.gpu
@requires_gpu
def test_twin_replays_the_forward_and_its_tangent_matches_finite_differences():
    import cupy as cp
    from woof.core import gfs_radiation as gr
    from woof.ad.gfs_v17.radiation import twin as tw
    o, sel, cols, idate4, jdate8 = _cols()
    L = cols["prsl"].shape[0]
    cols = {k: cp.asarray(v) for k, v in cols.items()}
    fwd = gr.GfsRadiation(nlay=L, precision="double", data_dir=_data())
    ts = fwd.time_scalars(idate4, jdate8, float(o["sec"]), float(o["dt"]))
    base = fwd.run(cols, ts, o["cells"][sel], int(o["nmesh"]))
    tl = tw.GfsRadiationTwin(nlay=L, mode="tl", data_dir=_data())
    rng = np.random.default_rng(7)
    dx = {"tgrs": cp.asarray(rng.standard_normal(cols["tgrs"].shape)),
          "q": cp.asarray(rng.standard_normal(cols["q"].shape)) * 0.1 * cols["q"]}
    val, tan = tw.tangent_linear(tl, cols, dx, ts, o["cells"][sel], int(o["nmesh"]))
    for k in OUT:
        assert int(cp.count_nonzero(val[k] != base[k])) == 0, k        # the twin's values are the forward's
    h = 1e-5
    p = dict(cols); m = dict(cols)
    for k in dx:
        p[k] = cols[k] + h * dx[k]
        m[k] = cols[k] - h * dx[k]
    rp, rm = fwd.run(p, ts, o["cells"][sel], int(o["nmesh"])), fwd.run(m, ts, o["cells"][sel], int(o["nmesh"]))
    for k in ("htrlw", "flwu", "flwd", "sfcdlw", "topflw_up"):
        fd = (rp[k] - rm[k]) / (2 * h)
        r = float((fd * tan[k]).sum()) / float((tan[k] * tan[k]).sum())
        assert abs(r - 1) < 1e-5, (k, r)


@pytest.mark.gpu
@requires_gpu
def test_adjoint_is_the_transpose_of_the_tangent():
    import cupy as cp
    from woof.core import gfs_radiation as gr
    from woof.ad.gfs_v17.radiation import twin as tw
    o, sel, cols, idate4, jdate8 = _cols(16)
    L = cols["prsl"].shape[0]
    cols = {k: cp.asarray(v) for k, v in cols.items()}
    tl = tw.GfsRadiationTwin(nlay=L, mode="tl", data_dir=_data())
    ad = tw.GfsRadiationTwin(nlay=L, mode="ad", data_dir=_data())
    ts = tl.time_scalars(idate4, jdate8, float(o["sec"]), float(o["dt"]))
    rng = np.random.default_rng(11)
    dx = {k: cp.asarray(rng.standard_normal(cols[k].shape)) * (1.0 if k in ("tgrs", "tsfc") else 0.1 * cp.abs(cols[k]))
          for k in tw.INPUT_COLS}
    _, tan = tw.tangent_linear(tl, cols, dx, ts, o["cells"][sel], int(o["nmesh"]))
    w = {k: cp.asarray(rng.standard_normal(tan[k].shape)) for k in OUT}
    _, g = tw.adjoint(ad, cols, ts, o["cells"][sel], int(o["nmesh"]), w)
    lhs = sum(float((tan[k] * w[k]).sum()) for k in OUT)
    rhs = sum(float((dx[k] * g[k]).sum()) for k in tw.INPUT_COLS)
    # binary64 floor of the SW two-stream near conservative scattering (RESULT.md): 1e-9 here
    assert abs(lhs - rhs) <= 1e-9 * abs(lhs), (lhs, rhs)
    for k in ("tsfc", "semis", "alb_nir_dir"):
        _, tk = tw.tangent_linear(tl, cols, {k: dx[k]}, ts, o["cells"][sel], int(o["nmesh"]))
        lk = sum(float((tk[j] * w[j]).sum()) for j in OUT)
        rk = float((dx[k] * g[k]).sum())
        assert abs(lk - rk) <= 1e-12 * abs(lk), (k, lk, rk)


def test_compiled_solver_reverse_generated_and_no_float_atomics():
    """THE BREAKAGE: hand-written solver reverses or floating-point atomics drift from the forward or vary across
    runs. All LW/SW solver reverses, reduction seed scatter, and deterministic fixed-order warp band reduction are
    generated by tools/ad/cuda-ad-gen into gfs_rad_rev_solvers_gen.cuh from pinned gfs_rrtmgp.cu, with zero
    floating-point atomicAdd in either reverse header."""
    from woof.ad.gfs_v17.radiation import twin as tw
    rad = ROOT / "woof" / "ad" / "gfs_v17" / "radiation"
    assert not (rad / "gfs_rad_dual_dd.cuh").exists()
    gen = (rad / "gfs_rad_rev_solvers_gen.cuh").read_text(encoding="utf-8")
    ker = (rad / "gfs_rad_rev_kernels.cuh").read_text(encoding="utf-8")
    fwd_sha = hashlib.sha256((ROOT / "woof/core/kernels/gfs_rrtmgp.cu").read_bytes()).hexdigest()
    assert f"//   sha256: {fwd_sha}" in gen
    src = tw.twin_source("ad")
    assert "gfs_rad_rev_kernels.cuh" in src
    assert "gfs_rad_rev_solvers_gen.cuh sha256 " in src
    assert "gfs_rad_rev.cuh" in src
    assert "typedef gad::AV R;" in src and "typedef R D;" in src
    for sym in (
        "gad_gen_lw_sources_rev",
        "gad_gen_lw_clear_solver_rev",
        "gad_gen_lw_tang_scale_rev",
        "gad_gen_lw_tang_solver_rev",
        "gad_sw_2stream_rev",
        "gad_gen_sw_alb_rev",
        "gad_gen_reduce_rev_seed",
        "gad_gen_warp_band_add",
    ):
        assert sym in gen, sym
    assert "atomicAdd(" not in gen
    # Only integer work-queue atomicAdd(next_col, 1) is allowed in gfs_rad_rev_kernels.cuh
    for line in ker.splitlines():
        if "atomicAdd(" in line:
            assert "next_col" in line, f"unexpected floating-point atomicAdd: {line}"


@pytest.mark.gpu
@requires_gpu
def test_ad_tape_under_100mb_and_clear_sky_false_and_aerosols():
    import cupy as cp
    from woof.ad.gfs_v17.radiation import twin as tw
    o, sel, cols, idate4, jdate8 = _cols(16)
    L = cols["prsl"].shape[0]
    cols = {k: cp.asarray(v) for k, v in cols.items()}
    tl = tw.GfsRadiationTwin(nlay=L, mode="tl", data_dir=_data())
    ad = tw.GfsRadiationTwin(nlay=L, mode="ad", data_dir=_data())
    assert ad.tape_bytes < 100_000_000, ad.tape_bytes
    ts = tl.time_scalars(idate4, jdate8, float(o["sec"]), float(o["dt"]))
    rng = np.random.default_rng(19)
    dx = {k: cp.asarray(rng.standard_normal(cols[k].shape)) * (1.0 if k in ("tgrs", "tsfc") else 0.1 * cp.abs(cols[k]))
          for k in tw.INPUT_COLS}
    _, tan = tw.tangent_linear(tl, cols, dx, ts, o["cells"][sel], int(o["nmesh"]), clear_sky=False)
    w = {k: cp.asarray(rng.standard_normal(tan[k].shape)) for k in ("htrlw", "htrsw", "sfcdlw", "sfcdsw", "sfcnsw")}
    _, g = tw.adjoint(ad, cols, ts, o["cells"][sel], int(o["nmesh"]), w, clear_sky=False)
    lhs = sum(float((tan[k] * w[k]).sum()) for k in w)
    rhs = sum(float((dx[k] * g[k]).sum()) for k in tw.INPUT_COLS)
    assert abs(lhs - rhs) <= 1e-10 * abs(lhs), (lhs, rhs)
    assert ad.tape_bytes < 100_000_000, ad.tape_bytes


def _aerosols(cp, rng, L, nc, lw, sw):
    """Aerosol optics of the shape gfs_v17 hands the radiation (16 and 14 bands), small and positive."""
    return {"lw_tau": cp.asarray(rng.uniform(0.0, 0.05, (lw, L, nc))),
            "sw_tau": cp.asarray(rng.uniform(0.0, 0.1, (sw, L, nc))),
            "sw_ssa": cp.asarray(rng.uniform(0.80, 0.99, (sw, L, nc))),
            "sw_g": cp.asarray(rng.uniform(0.5, 0.8, (sw, L, nc)))}


@pytest.mark.gpu
@requires_gpu
def test_the_adjoint_with_aerosols_is_the_transpose_and_two_runs_give_the_same_bits():
    """THE BREAKAGE: aerosol adjoints added with floating-point atomics into a band several g-points share differed
    in the last bits across runs. The compiled reverse reduces each band in fixed ascending lane order
    (gad_gen_warp_band_add): the same bits on every run, and the tangent's transpose with aerosols as inputs."""
    import cupy as cp
    from woof.ad.gfs_v17.radiation import twin as tw
    o, sel, cols, idate4, jdate8 = _cols(16)
    L = cols["prsl"].shape[0]
    nc = cols["tsfc"].size
    cols = {k: cp.asarray(v) for k, v in cols.items()}
    tl = tw.GfsRadiationTwin(nlay=L, mode="tl", data_dir=_data())
    ad = tw.GfsRadiationTwin(nlay=L, mode="ad", data_dir=_data())
    ts = tl.time_scalars(idate4, jdate8, float(o["sec"]), float(o["dt"]))
    rng = np.random.default_rng(23)
    aer = _aerosols(cp, rng, L, nc, tl.lw["nbnd"], tl.sw["nbnd"])
    dx = {k: cp.asarray(rng.standard_normal(cols[k].shape)) * (1.0 if k in ("tgrs", "tsfc") else 0.1 * cp.abs(cols[k]))
          for k in tw.INPUT_COLS}
    da = {k: cp.asarray(rng.standard_normal(v.shape)) * 0.1 * v for k, v in aer.items()}
    _, tan = tw.tangent_linear(tl, cols, dx, ts, o["cells"][sel], int(o["nmesh"]), aer=aer, daer=da)
    w = {k: cp.asarray(rng.standard_normal(tan[k].shape)) for k in OUT}
    runs = []
    for _ in range(3):
        _, g = tw.adjoint(ad, cols, ts, o["cells"][sel], int(o["nmesh"]), w, aer=aer)
        runs.append({k: cp.asnumpy(v) for k, v in g.items()})
    for r in runs[1:]:
        assert sorted(r) == sorted(runs[0])
        for k in runs[0]:
            assert runs[0][k].tobytes() == r[k].tobytes(), k
    g = runs[0]
    lhs = sum(float((tan[k] * w[k]).sum()) for k in OUT)
    rhs = sum(float((cp.asnumpy(dx[k]) * g[k]).sum()) for k in tw.INPUT_COLS)
    rhs += sum(float((cp.asnumpy(da[k]) * g[k]).sum()) for k in tw.AER)
    assert abs(lhs - rhs) <= 1e-10 * abs(lhs), (lhs, rhs)
    for k in tw.AER:
        _, tk = tw.tangent_linear(tl, cols, {}, ts, o["cells"][sel], int(o["nmesh"]), aer=aer, daer={k: da[k]})
        lk = sum(float((tk[j] * w[j]).sum()) for j in OUT)
        rk = float((cp.asnumpy(da[k]) * g[k]).sum())
        assert abs(lk - rk) <= 1e-10 * abs(lk), (k, lk, rk)
    # Compatibility kwarg rev_columns and partial-aerosol gating ({}, LW-only, SW-only + cw_seeds_fn)
    ad_compat = tw.GfsRadiationTwin(nlay=L, mode="ad", data_dir=_data(), rev_columns=5)
    _, g_empty = tw.adjoint(ad_compat, cols, ts, o["cells"][sel], int(o["nmesh"]), w, aer={})
    for k in tw.AER:
        assert float(cp.abs(g_empty[k]).max()) == 0.0, f"omitted {k} must stay zero"
    lw_only = {"lw_tau": aer["lw_tau"]}
    seen_cb = {}
    def _cb(adj_a):
        seen_cb.update({k: float(cp.abs(v).max()) for k, v in adj_a.items()})
        return {}
    _, g_lw = tw.adjoint(ad_compat, cols, ts, o["cells"][sel], int(o["nmesh"]), w, aer=lw_only, cw_seeds_fn=_cb)
    assert seen_cb["lw_tau"] > 0.0
    for k in ("sw_tau", "sw_ssa", "sw_g"):
        assert float(cp.abs(g_lw[k]).max()) == 0.0 and seen_cb[k] == 0.0, k
    sw_only = {k: aer[k] for k in ("sw_tau", "sw_ssa", "sw_g")}
    _, g_sw = tw.adjoint(ad_compat, cols, ts, o["cells"][sel], int(o["nmesh"]), w, aer=sw_only)
    assert float(cp.abs(g_sw["lw_tau"]).max()) == 0.0, "omitted lw_tau must stay zero for SW-only aer"
    _, t_sw = tw.tangent_linear(tl, cols, {}, ts, o["cells"][sel], int(o["nmesh"]),
                                aer=sw_only, daer={k: da[k] for k in sw_only})
    l_sw = sum(float((t_sw[j] * w[j]).sum()) for j in OUT)
    r_sw = sum(float((da[k] * g_sw[k]).sum()) for k in sw_only)
    assert abs(l_sw - r_sw) <= 1e-10 * abs(l_sw), (l_sw, r_sw)


def _beam_reference():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_gfsv17_sw_beam_reference",
                                                  ROOT / "tests" / "_gfsv17_sw_beam_reference.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_factored_direct_beam_terms_are_the_forwards_terms():
    """The form the twin differentiates near k mu0 = 1 is the forward's two direct-beam terms: equal in 60 digits
    less the forward text's own cancellation, over layers thin and thick, half of them within 1e-12 to 1e-1 of
    the point."""
    assert _beam_reference().identity(draws=800) < 1e-45


def test_the_forward_is_untouched_and_both_twins_read_the_same_partials_near_k_mu0_one():
    from woof.ad.gfs_v17.radiation import twin as tw
    rad = ROOT / "woof" / "ad" / "gfs_v17" / "radiation"
    assert "gfs_sw_beam" not in (ROOT / "woof/core/kernels/gfs_rrtmgp.cu").read_text()
    for mode in ("tl", "ad"):
        src = tw.twin_source(mode)
        assert src.count("gfs_sw_beam(ts, w0, gs, mu, k_mu, Rdir, Tdir);") == 1, mode
        assert f"#define GFS_SW_BEAM_{mode.upper()} 1" in src
        assert f"// {tw.BEAM} sha256 " in src          # a changed header is a changed kernel
    assert (rad / "gfs_rad_rev_solvers_gen.cuh").read_text().count("gsb::beam(ts, w0, gs, mu, jr, jt);") == 1
    assert (rad / tw.BEAM).read_text().count("gsb::beam(ts.v, w0.v, gs.v, mu.v, r, t);") == 2


@pytest.mark.gpu
@requires_gpu
def test_tangent_and_adjoint_hold_near_k_mu0_one_and_the_values_stay_the_forwards():
    """THE BREAKAGE: the forward forms a layer's direct-beam reflectance and transmittance as a bracket over
    1 - (k mu0)^2, and a derivative taken through those operations carries rounding of eps / (1 - k mu0)^2: on
    2,048 real columns one layer and g-point lay about 1e-7 from the point and the ozone tangent of the surface
    shortwave was 1 per cent off there, the adjoint with it. Near the point the twin takes the two terms'
    partials from the same terms with the factor divided out (gfs_rad_sw_beam.cuh) and keeps the forward's values.

    Against the forward's own text in 60 digits, at 1e-3 to 1e-9 from the point on both sides: the tangent is
    within 1e-12 of the largest word, or within the rounding the forward's own VALUES carry there
    (2 eps / |1 - k mu0|; the twin keeps those values) where that is more; the generated reverse kernel is the
    tangent's transpose to 1e-12, and so is the taped twin of the same lines; the twin's values are the forward's
    bytes."""
    import cupy as cp
    ref = _beam_reference()
    for r in ref.measure(cp):
        bar = max(1e-12, 2.0 * ref.EPS / abs(r["distance"]))
        assert r["same_bytes"], r
        assert r["tangent_error"] <= bar, (r, bar)
        assert r["transpose"] <= 1e-12, r
        assert r["transpose_taped"] <= 1e-12, r

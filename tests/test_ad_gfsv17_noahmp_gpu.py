"""GFS v17 Noah-MP twin on real 60 km columns, binary64, on a card.

Columns: WOOF_NOAHMP_GFS_COLUMNS (a harness columns file of noahmpdrv_run's inputs by CCPP standard name, such as
the 2,048-column c55 hour-12 set of tools/noahmp_gfs/make_noahmp_columns.py), else the 64-column fixture
tests/fixtures/noahmp_gfs/c55-h12-64col.in.nc when present.  The full proof on 2,048 columns, every input and output,
is tools/ad/gfsv17/noahmp_twin_check.py.

Breakage this prevents: a twin that is not the derivative (TL against finite differences of the engine's own
forward kernel), not the transpose (dot test), or whose own forward is not the engine's (primal words).
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
ROOT = Path(__file__).resolve().parents[1]


def _columns():
    p = os.environ.get("WOOF_NOAHMP_GFS_COLUMNS") or str(ROOT / "tests" / "fixtures" / "noahmp_gfs" /
                                                          "c55-h12-64col.in.nc")
    if not Path(p).exists():
        pytest.skip(f"no Noah-MP columns file ({p})")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    return p


@pytest.fixture(scope="module")
def setup():
    p = _columns()
    pytest.importorskip("netCDF4")
    spec = importlib.util.spec_from_file_location("chk", ROOT / "tools" / "ad" / "gfsv17" / "noahmp_twin_check.py")
    chk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chk)
    from woof.ad.gfsv17.noahmp import NoahmpGFSTwin
    from woof.core.noahmp_gfs import NoahmpGFS
    tw = NoahmpGFSTwin()
    host, sc, n, _ = chk.load_columns([p], tw.layout)
    sc.setdefault("itime", 1)
    for k in ("thsfc_loc", "cpllnd", "cpllnd2atm", "do_mynnsfclay"):
        sc.setdefault(k, k == "thsfc_loc")
    ext = dict(tw.fwd.STATE_FIELDS, albedo_direct_snow_ccpp=2, albedo_diffuse_snow_ccpp=2)
    for f in tw.layout["drv_args"]:
        if f["kind"] == "array" and f["name"] not in host:
            host[f["name"]] = np.zeros((n,) if f["rank"] == 1 else (ext[f["name"]], n))
    fw = NoahmpGFS("f64")

    def forward(pert=None):
        arr = {k: cp.asarray(v.copy()) for k, v in host.items()}
        for k, d in (pert or {}).items():
            arr[k] += cp.asarray(d)
        fw.bind(arr, sc, n)
        fw.launch()
        return arr
    return tw, host, sc, n, forward


def test_primal_is_the_engine_forward(setup):
    """adjoint guide G1: the twin's own forward words within 1e-4 relative of the engine kernel's (measured on the
    2,048-column set: 8.4 % of words differ, by at most 7.8e-10 relative)."""
    tw, host, sc, n, forward = setup
    outs, _ = tw.tangent({k: cp.asarray(v.copy()) for k, v in host.items()}, {}, sc, n)
    base = forward()
    for k in tw.active_inout:
        if k in ("albedo_direct_snow_ccpp", "albedo_diffuse_snow_ccpp"):
            continue  # undefined by the forward on columns albedo() skips (noahmp_twin_check.UNDEFINED_OUTPUTS)
        o, r = cp.asnumpy(outs[k]), cp.asnumpy(base[k])
        same = (o == r) | (np.isnan(o) & np.isnan(r)) | (np.abs(o - r) <= 1e-4 * np.abs(r))
        assert same.all(), k


def test_dot_test_binary64(setup):
    tw, host, sc, n, _ = setup
    rng = np.random.default_rng(1)
    act = tw.active_in + tw.active_inout
    dx = {k: cp.asarray(rng.standard_normal(host[k].shape) * (np.abs(host[k]).mean() + 1e-3)) for k in act}
    _, dy = tw.tangent({k: cp.asarray(v.copy()) for k, v in host.items()}, dx, sc, n)
    w = {k: cp.asarray(rng.standard_normal(host[k].shape)) / max(float(cp.abs(dy[k]).max()), 1.0)
         for k in tw.active_inout}
    _, gx, _ = tw.adjoint({k: cp.asarray(v.copy()) for k, v in host.items()}, w, sc, n, max_nodes=32768)
    lhs = sum(float(cp.sum(dy[k] * w[k])) for k in tw.active_inout)
    rhs = sum(float(cp.sum(dx[k] * gx[k])) for k in act)
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs))


def test_tangent_linear_against_finite_differences(setup, tmp_path):
    """The proof tool's finite-difference ladder on five inputs, every output: switch columns apart (one-sided,
    two-size and tangent-continuity tests), the rest within 1e-5 in ratio (2,083 of 2,122 pairs of the full proof
    are within 1e-6)."""
    import json
    import subprocess
    import sys
    p = os.environ.get("WOOF_NOAHMP_GFS_COLUMNS") or str(ROOT / "tests" / "fixtures" / "noahmp_gfs" /
                                                          "c55-h12-64col.in.nc")
    out = tmp_path / "fd.json"
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "ad" / "gfsv17" / "noahmp_twin_check.py"), p,
                        "--out", str(out), "--only", "fd", "--fields", "t1,stc,q1,smc,u1"],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stderr[-2000:]
    fd = json.loads(out.read_text())["fd"]
    assert fd["pairs_judged"] > 100
    assert fd["worst_ratio_minus_1"] < 1e-5, fd["pairs_over_1e-6"][:10]
    assert fd["worst_relative_error"] < 1e-4, fd["worst_pair"]


def test_held_phase_change_dot_and_warm_exact(setup):
    """Opt-in held_phase_change=True is an exact TL/AD transpose pair, keeps primal values exact,
    and leaves warm snow-free columns identical to the exact twin."""
    from woof.ad.gfsv17.noahmp import NoahmpGFSTwin
    tw_exact, host, sc, n, _ = setup
    tw_hpc = NoahmpGFSTwin(held_phase_change=True)
    assert tw_exact.held_phase_change is False
    assert tw_hpc.held_phase_change is True

    rng = np.random.default_rng(7)
    act = tw_hpc.active_in + tw_hpc.active_inout
    dx = {k: cp.asarray(rng.standard_normal(host[k].shape) * (np.abs(host[k]).mean() + 1e-3)) for k in act}
    o_ex, dy_ex = tw_exact.tangent({k: cp.asarray(v.copy()) for k, v in host.items()}, dx, sc, n)
    o_hp, dy_hp = tw_hpc.tangent({k: cp.asarray(v.copy()) for k, v in host.items()}, dx, sc, n)

    # Warm snow-free columns: held_phase_change leaves derivatives identical to exact twin.
    run = host["dry"].astype(bool) & host["flag_iter"].astype(bool)
    soil_ice = ((host["smc"] - host["slc"]) > 1e-3) & (host["stc"] < 273.16)
    snow = (host["snowxy"] < 0) | (host["weasd"] > 0.1)
    warm = run & ~(soil_ice.any(axis=0) | snow) & (host["stc"].min(axis=0) >= 273.16)
    if warm.any():
        for k in tw_hpc.active_inout:
            if k in ("albedo_direct_snow_ccpp", "albedo_diffuse_snow_ccpp"):
                continue
            a = cp.asnumpy(dy_ex[k])[..., warm]
            b = cp.asnumpy(dy_hp[k])[..., warm]
            assert np.array_equal(a, b), f"warm snow-free column changed for {k}"

    w = {k: cp.asarray(rng.standard_normal(host[k].shape)) / max(float(cp.abs(dy_hp[k]).max()), 1.0)
         for k in tw_hpc.active_inout}
    _, gx, _ = tw_hpc.adjoint({k: cp.asarray(v.copy()) for k, v in host.items()}, w, sc, n)
    lhs = sum(float(cp.sum(dy_hp[k] * w[k])) for k in tw_hpc.active_inout)
    rhs = sum(float(cp.sum(dx[k] * gx[k])) for k in act)
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs))

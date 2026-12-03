"""GFS v17 interstitials after TEMPO (woof.core.gfs_mp_post) against the unmodified Fortran.

Breakage each test names: the land model reading another precipitation split than GFS hands
it (tprcp, srflag, the per-species amounts and rates), GFS's buckets and maxima drifting, and
the hourly maxima resetting on another step than GFS's.
"""
import glob, os
import numpy as np
import pytest


def test_hourly_reset_is_gfs_rule():
    from woof.core.gfs_mp_post import hourly_reset_due
    # dtp 360 s: nint(3600/360) = 10; kdt 1, 11, 21 reset
    assert [k for k in range(1, 25) if hourly_reset_due(k, 360.0)] == [1, 11, 21]
    # dtp 150 s: 24 steps an hour
    assert [k for k in range(1, 50) if hourly_reset_due(k, 150.0)] == [1, 25, 49]
    # dtp 7200 s > avg_max_length: nint(0.5) = 1 (half away from zero): every step
    assert all(hourly_reset_due(k, 7200.0) for k in range(1, 5))


def test_kernel_module_is_registered():
    from woof.core.kernels import module_source
    src = module_source("gfs_mp_post")
    assert "gfs_mp_generic_post_tempo" in src and "gfs_maximum_hourly" in src
    assert "glibc_exp" in src


@pytest.mark.gpu
def test_real_columns_word_for_word():
    lib = os.environ.get("GFS_MP_POST_ORACLE_LIBRARY")
    cols = sorted(glob.glob(os.environ.get("GFS_MP_POST_COLUMNS", "") or "/nonexistent"))
    if not lib or not cols:
        pytest.skip("set GFS_MP_POST_ORACLE_LIBRARY (tools/gfs_mp_post_oracle/build.py) and "
                    "GFS_MP_POST_COLUMNS (a glob of check.py --save files)")
    from tools.gfs_mp_post_oracle.check import gpu, oracle
    for path in cols:
        z = np.load(path)
        c = {k: z[k] for k in z.files if not (k.startswith("q") and k[1:].isdigit())}
        c["q"] = [z[f"q{m}"] for m in range(sum(1 for k in z.files if k.startswith("q") and k[1:].isdigit()))]
        c["dtp"] = float(c["dtp"]); c["levs"] = int(c["levs"])
        ref = oracle(lib, c); got = gpu(c)
        for k in ref:
            e = np.ascontiguousarray(ref[k]); g = np.ascontiguousarray(got[k])
            if k == "refl":   # CUDA log10 in the convective-reflectivity merge: a diagnostic
                assert np.max(np.abs(e - g)) < 1e-10, k
            else:
                assert (e.view(np.uint64) == g.view(np.uint64)).all(), k

"""GFS NSST on the GPU against the pinned ccpp-physics Fortran on real columns.

The record is made by tools/gfs_nsst_oracle (build.sh, prep_columns.py from the
60 km globe's own history, nsst_ref_driver) and named by WOOF_NSST_REF.  The
breakage this catches: any change to the warm-layer, cool-skin or flux words
of the water skin temperature GFS v17 hands its surface layer.
"""
import os
from pathlib import Path

import numpy as np
import pytest


def test_cold_start_is_the_reset_state():
    from woof.ocean import nsst
    s = nsst.cold_start(np.array([300.0, 271.0]), xp=np)
    assert np.all(s["tref"] == [300.0, 271.0]) and np.all(s["xz"] == 20.0)
    for k in ("xt", "xs", "xu", "xv", "xtts", "xzts", "dt_cool", "z_c", "ifd", "d_conv"):
        assert np.all(s[k] == 0.0)


def test_flags_pack_bits():
    from woof.ocean import nsst
    f = nsst.flags(np.array([1, 1, 0]), np.array([1, 0, 1]), np.array([0, 1, 0]), xp=np)
    assert f.tolist() == [3, 5, 2]


@pytest.mark.skipif(not os.environ.get("WOOF_NSST_REF"), reason="WOOF_NSST_REF names the Fortran record")
def test_strict_binary64_equals_fortran_word_for_word():
    pytest.importorskip("cupy")
    from woof import numerics
    if not numerics.is_strict():
        pytest.skip("run with GPUWM_NUMERICS=strict")
    from tools.gfs_nsst_oracle.check import run
    r = run(Path(os.environ["WOOF_NSST_REF"]), "f64")
    assert r["columns"] >= 2000
    for arm in ("per_call", "free_run"):
        assert all(v["words_differ"] == 0 for v in r[arm].values()), arm

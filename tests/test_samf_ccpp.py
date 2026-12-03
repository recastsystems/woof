"""GFS v17 convection (woof.core.samf_ccpp) against the public Fortran, word for word.

The fixture holds 128 real columns of the 60 km case (x1.163842, 55 levels, GFS 2024-05-21 00Z run, 03Z frame)
picked from the 2,048-column reference set (64 deep, 40 shallow-only, 24 quiet), and the outputs of the Fortran
chain samfdeepcnv -> GFS_DCNV_generic_post -> samfshalcnv -> GFS_SCNV_generic_post of ufs-community/ccpp-physics
8b1a00854f built as UFS builds it (gfortran -O2 -fdefault-real-8 -fdefault-double-8; tools/samf_ccpp_reference).
Two settings: ps0 = progsigma off (UFS's MPAS GFS test), ps1 = progsigma on after the first step
(global-workflow GFS v17).  A green strict test means zero differing binary64 words in every output.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

FIX = Path(__file__).resolve().parent / "data" / "samf_ccpp" / "fixture-c55-2024052103.npz"
ROOT = Path(__file__).resolve().parents[1]


from samf_ccpp_case import _load, _run  # noqa: E402


def test_fixture_convects_deep_and_shallow():
    for tag in ("ps0", "ps1"):
        z, _ = _load(tag)
        k = z[f"{tag}.out.kcnv"]
        assert (k == 1).sum() >= 60, "the fixture must hold deep convection"
        assert (k == 2).sum() >= 36, "the fixture must hold shallow-only convection"
        assert (k == 0).sum() >= 20
        assert np.abs(z[f"{tag}.out.rn_deep"]).max() > 1e-4
        assert set(np.unique(z[f"{tag}.in.islimsk"])) >= {0, 1}


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("tag", ["ps0", "ps1"])
def test_strict_chain_is_the_fortran_word_for_word(tag):
    z, got = _run(tag, "strict")
    for n, v in got.items():
        ref = z[f"{tag}.out.{n}"]
        assert v.shape == ref.shape, n
        assert np.array_equal(v, ref), f"{n}: {(v != ref).sum()} words differ"


def _fast_child(tag, precision):
    """The fast build runs in a child process: tests/conftest.py pins GPUWM_NUMERICS=strict for this one."""
    code = "\n".join([f"import sys, numpy as np; sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'tests')!r}]",
                      "import samf_ccpp_case as t",
                      f"z, got = t._run({tag!r}, 'fast', {precision!r})",
                      "np.savez(sys.argv[1], **got)", ""])
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "got.npz")
        env = dict(os.environ, GPUWM_NUMERICS="fast")
        env.pop("GPUWM_WRF_EXACT", None)
        r = subprocess.run([sys.executable, "-c", code, out], env=env, capture_output=True, text=True, cwd=str(ROOT))
        assert r.returncode == 0, r.stdout + r.stderr
        g = np.load(out)
        return np.load(FIX), {k: g[k] for k in g.files}


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("tag", ["ps0", "ps1"])
@pytest.mark.parametrize("precision,tol", [("double", 1e-9), ("single", 1e-2)])
def test_fast_paths_hold_to_their_precision(tag, precision, tol):
    z, got = _fast_child(tag, precision)
    assert np.array_equal(got["kcnv"], z[f"{tag}.out.kcnv"]), "trigger decisions differ"
    for n in ("gt0", "gu0", "gv0", "gq0", "cnvw_phy_f3d"):
        base = z[f"{tag}.in.t1"] if n == "gt0" else z[f"{tag}.in.u1"] if n == "gu0" else \
            z[f"{tag}.in.v1"] if n == "gv0" else z[f"{tag}.in.gq0"] if n == "gq0" else 0.0
        ref = z[f"{tag}.out.{n}"]
        change = np.abs(ref - base).max()
        assert np.abs(got[n] - ref).max() <= tol * change, n
    for n in ("rn_deep", "rn_shal", "rainc"):
        ref = z[f"{tag}.out.{n}"]
        assert np.abs(got[n] - ref).max() <= tol * np.abs(ref).max(), n


def test_strict_is_refused_in_a_fast_process():
    code = "\n".join(["import woof.core.samf_ccpp as S", "try:", "    S.SamfGfsV17(55, 8, numerics='strict')",
                      "except ValueError as e:", "    print('REFUSED', e)", ""])
    env = dict(os.environ, GPUWM_NUMERICS="fast")
    env.pop("GPUWM_WRF_EXACT", None)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=str(ROOT))
    if "No module named 'cupy'" in r.stderr:
        pytest.skip("no cupy")
    assert "REFUSED" in r.stdout, r.stdout + r.stderr


def test_progomega_is_refused_by_name():
    from woof.core import samf_ccpp as S
    with pytest.raises(NotImplementedError, match="progomega"):
        S.SamfGfsV17(55, 8, settings=S.SamfSettings(progomega=True))


def test_generated_kernels_are_the_translator_output():
    src = os.environ.get("CCPP_PHYSICS")
    if not src:
        pytest.skip("CCPP_PHYSICS (a checkout of ufs-community/ccpp-physics 8b1a00854f physics/) not set")
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "samf_regen.py"), "--check", src],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr

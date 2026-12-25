"""MYNN's moisture repair heats its layer once (3.0.18, correct-mode MY3, ``mynn_fill_heat_once``).

THE BREAKAGE.  WRF 4.6.1's ``moisture_check`` (module_bl_mynn.F:5137-5224)
fills a layer's negative cloud water, ice or snow from its vapour and adds the latent heat of the
fill to the ``th`` it is handed.  ``mynn_tendencies`` hands it thl (:5020) and then builds theta
from that thl and from the filled cloud water and ice (:5033-5046), which carry the same heat
again: every cloud-water or ice fill warms its layer twice.  NCAR/MYNN-EDMF e4476911 (v6.1.0,
7 Oct 2026) builds theta before the repair and lets the repair add its heat to the tendency once.

A repair is a phase change, so it leaves the liquid-water potential temperature where the mixing
put it.  The columns are the WRF 4.6.1 tendency oracle's (tests/data/oracles/mynn), whose cloudy
and depleted-moisture columns drive the repair through both of its condensate branches.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from conftest import requires_gpu
from woof import correct_mode
from woof.core import mynn_pbl
from woof.core.mynn_pbl import XLSCP, XLVCP, mynn_tendencies_default
from test_mynn_pbl import _tendencies_inputs, _tendencies_oracle

F = np.float32
_MYNN = dict(nx=8, ny=6, nz=4, dx=1000.0, dy=1000.0, ztop=10000.0, dt=1.0, run_seconds=10.0,
             moist=True, mp_physics=6, bl_pbl_physics=5, sf_sfclay_physics=5)


def _oracle():
    _, fields = _tendencies_oracle()
    return fields, _tendencies_inputs(fields)


def _repairs(monkeypatch, inputs, **options):
    """The CPU referee's tendencies, with what each column held just before and after the repair."""
    seen = []
    repair = mynn_pbl._moisture_check_column_fp32

    def watched(delt, dp, exner, qv, qc, qi, qs, th, dqv, dqc, dqi, dqs, dth):
        before = {"thl": th.copy(), "qc": qc.copy(), "qi": qi.copy(), "qs": qs.copy()}
        repair(delt, dp, exner, qv, qc, qi, qs, th, dqv, dqc, dqi, dqs, dth)
        seen.append({"before": before, "fill_c": qc - before["qc"], "fill_i": qi - before["qi"],
                     "fill_s": qs - before["qs"], "thl": th.copy(), "exner": exner.copy()})
    monkeypatch.setattr(mynn_pbl, "_moisture_check_column_fp32", watched)
    out = mynn_tendencies_default(inputs, **options)
    monkeypatch.setattr(mynn_pbl, "_moisture_check_column_fp32", repair)
    return out, seen


def _fill_heat(seen, parts=("c", "i", "s")):
    """Latent heat of each layer's fill, K: (L_v dq_c + L_s (dq_i + dq_s)) / (c_p Pi)."""
    rows = []
    for col in seen:
        ex = col["exner"].astype(np.float64)
        heat = np.zeros_like(ex)
        if "c" in parts:
            heat += float(XLVCP) / ex * col["fill_c"]
        if "i" in parts:
            heat += float(XLSCP) / ex * col["fill_i"]
        if "s" in parts:
            heat += float(XLSCP) / ex * col["fill_s"]
        rows.append(heat)
    return np.asarray(rows)


def test_a_default_mynn_run_reads_it_and_exact_does_not():
    """Fails on 3.0.17: no key, so a default MYNN run heats every fill twice."""
    from woof.config import RunConfig
    assert correct_mode.FINDING_BY_KEY["mynn_fill_heat_once"] == "MY3"
    assert correct_mode.resolve("exact").settings["mynn_fill_heat_once"] is False
    assert correct_mode.resolve("correct").settings["mynn_fill_heat_once"] is True
    if correct_mode.STRICT:
        pytest.skip("strict process; exact is forced there")
    default = RunConfig(**_MYNN)
    assert default.mynn_fill_heat_once is True
    assert "MY3" in correct_mode.in_effect(default)["findings"]
    for version, read in (("wrf_461", True), ("gsd_41", True), ("wrf_471", False), ("wrf_480", False)):
        cfg = RunConfig(**_MYNN, bl_mynn_version=version)
        assert correct_mode.key_in_scope("mynn_fill_heat_once", {"bl_pbl_physics": 5,
                                                                 "bl_mynn_version": version}) is read
        # The generated WRF 4.7.1 and 4.8.0 sources carry it and do not read the key: named, never applied.
        assert ("MY3" in correct_mode.in_effect(cfg)["findings"]) is read, version
        assert ("MY3" in correct_mode.uncorrected(cfg)) is (not read), version
    assert not correct_mode.key_in_scope("mynn_fill_heat_once", {"bl_pbl_physics": 1})


def test_the_oracle_columns_fill_cloud_water_and_ice(monkeypatch):
    """Without fills the comparison below would be empty."""
    _, inputs = _oracle()
    _, seen = _repairs(monkeypatch, inputs)
    fills_c = sum(int((col["fill_c"] > 0).sum()) for col in seen)
    fills_i = sum(int((col["fill_i"] > 0).sum()) for col in seen)
    assert fills_c >= 1 and fills_i >= 1, (fills_c, fills_i)


def test_wrf_461_counts_the_fill_heat_twice_and_the_fix_once(monkeypatch):
    """The issue's arithmetic, on the referee: WRF's theta carries the cloud-water and ice fill heat
    once more than e4476911's, and nothing else differs."""
    _, inputs = _oracle()
    off, seen_off = _repairs(monkeypatch, inputs)
    on, seen_on = _repairs(monkeypatch, inputs, fill_heat_once=True)
    delt = inputs["delt"].astype(np.float64)[:, None]
    extra = (off["dth"].astype(np.float64) - on["dth"].astype(np.float64)) * delt
    twice = _fill_heat(seen_off, parts=("c", "i"))
    filled = np.abs(twice) > 0
    assert (np.abs(twice) > 1e-3).sum() >= 2   # K: the fills are not round-off
    # float32 theta near 300 K carries about 3e-5 K a word.
    np.testing.assert_allclose(extra[filled], twice[filled], rtol=1e-3, atol=2e-4)
    # Where nothing was filled the two forms are the same words.
    np.testing.assert_array_equal(off["dth"][~filled], on["dth"][~filled])
    for name in ("du", "dv", "dqv", "dqc", "dqi", "dqs", "thl"):
        np.testing.assert_array_equal(off[name], on[name], err_msg=name)
    # The repair itself is unchanged: the same fills on both.
    for a, b in zip(seen_off, seen_on):
        for k in ("fill_c", "fill_i", "fill_s"):
            np.testing.assert_array_equal(a[k], b[k])


def test_the_fix_leaves_theta_l_where_the_mixing_put_it(monkeypatch):
    """A fill is a phase change: theta - (L_v q_c + L_s q_i)/(c_p Pi) after the step is the mixed
    theta_l (plus the snow fill's heat, which that sum leaves out).  WRF's is above it by the
    cloud-water and ice fill heat."""
    fields, inputs = _oracle()
    delt = inputs["delt"].astype(np.float64)[:, None]
    for once in (True, False):
        out, seen = _repairs(monkeypatch, inputs, fill_heat_once=once)
        ex = inputs["exner"].astype(np.float64)
        theta = inputs["th"].astype(np.float64) + out["dth"].astype(np.float64) * delt
        qc = fields["sqc_before"].astype(np.float64) + out["dqc"].astype(np.float64) * delt
        qi = fields["sqi_before"].astype(np.float64) + out["dqi"].astype(np.float64) * delt
        theta_l = theta - (float(XLVCP) * qc + float(XLSCP) * qi) / ex
        mixed = np.asarray([col["before"]["thl"] for col in seen], dtype=np.float64)
        snow = _fill_heat(seen, parts=("s",))
        twice = _fill_heat(seen, parts=("c", "i"))
        assert np.abs(twice).max() > 1e-3   # K: the fills are not round-off
        want = mixed + snow + (0.0 if once else twice)
        np.testing.assert_allclose(theta_l, want, rtol=0, atol=2e-4)


def test_off_is_wrfs_referee_word_for_word():
    fields, inputs = _oracle()
    np.testing.assert_array_equal(mynn_tendencies_default(inputs, bl_mynn_edmf_mom=0)["dth"],
                                  mynn_pbl.mynn_tendencies_nomf(inputs)["dth"])
    np.testing.assert_array_equal(mynn_pbl.mynn_tendencies_nomf(inputs)["dth"], fields["dth"])


def _gpu(inputs, **options):
    import cupy as cp
    from woof.core.mynn_pbl_gpu import mynn_tendencies_default_cuda
    values = {name: cp.asarray(value) for name, value in inputs.items()}
    if options.get("bl_mynn_version") == "gsd_41":
        sqv = inputs["sqv"].astype(np.float64)
        for name in ("qc", "qi"):
            values[name] = cp.asarray((inputs["sq" + name[1]] / (1.0 - sqv)).astype(F))
    out = mynn_tendencies_default_cuda(values, **options)
    cp.cuda.get_current_stream().synchronize()
    return {name: cp.asnumpy(getattr(out, name)) for name in ("dth", "dqv", "dqc", "dqi", "thl")}


@requires_gpu
@pytest.mark.parametrize("once", [False, True])
def test_device_wrf_461_is_the_referee_word_for_word(once):
    _, inputs = _oracle()
    want = mynn_tendencies_default(inputs, fill_heat_once=once)
    got = _gpu(inputs, **({"mynn_fill_heat_once": True} if once else {}))
    for name in ("dth", "dqv", "dqc", "dqi", "thl"):
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)


@requires_gpu
def test_device_v61_unit_carries_it():
    """The default wrf_461 route loads its tendency kernel from mynn_pbl_v61 (MY1): the define must
    reach that unit too.  Its surface edits move the solve a little, so the extra heat is compared
    with the ordinary unit's, not word for word."""
    _, inputs = _oracle()
    delt = inputs["delt"].astype(np.float64)[:, None]
    base = {"mynn_fixes_v61": True}
    off, on = _gpu(inputs, **base), _gpu(inputs, **base, mynn_fill_heat_once=True)
    ref = (_gpu(inputs)["dth"].astype(np.float64)
           - _gpu(inputs, mynn_fill_heat_once=True)["dth"].astype(np.float64)) * delt
    extra = (off["dth"].astype(np.float64) - on["dth"].astype(np.float64)) * delt
    filled = np.abs(ref) > 1e-4
    assert filled.sum() >= 2
    assert (extra[filled] > 0).all()
    np.testing.assert_allclose(extra[filled], ref[filled], rtol=0.05)
    np.testing.assert_array_equal(off["thl"], on["thl"])


@requires_gpu
def test_device_gsd_41_fills_once_under_its_default_cloud_form():
    """GSD MYNN 4.1 (the HRRR recipes') calls the same repair under its default cloud form.  Its
    fork form (bl_mynn_cloud_tendency_form = "gsd_41") never repairs, so its thl is the mixed thl:
    the difference is the heat the repair added, and WRF's order counts the cloud-water and ice
    part of it twice."""
    _, inputs = _oracle()
    delt = inputs["delt"].astype(np.float64)[:, None]
    gsd = {"bl_mynn_version": "gsd_41"}
    off, on = _gpu(inputs, **gsd), _gpu(inputs, **gsd, mynn_fill_heat_once=True)
    fork = _gpu(inputs, **gsd, bl_mynn_cloud_tendency_form="gsd_41")
    added = off["thl"].astype(np.float64) - fork["thl"].astype(np.float64)
    np.testing.assert_array_equal(on["thl"], off["thl"])
    extra = (off["dth"].astype(np.float64) - on["dth"].astype(np.float64)) * delt
    filled = np.abs(added) > 1e-4
    assert filled.sum() >= 2
    # No snow in these columns, so all of the repair's heat is cloud water and ice.
    np.testing.assert_allclose(extra[filled], added[filled], rtol=1e-3, atol=2e-4)
    # thl near 300 K cannot show a repair under about 3e-5 K, so the untouched layers are read from
    # the water the repair moves, not from the heat it adds.
    untouched = np.logical_and.reduce([off[n] == fork[n] for n in ("dqv", "dqc", "dqi")])
    assert untouched.sum() >= 20 and not (untouched & filled).any()
    np.testing.assert_array_equal(off["dth"][untouched], on["dth"][untouched])
    # The fork form has no repair and does not read the key.
    np.testing.assert_array_equal(
        _gpu(inputs, **gsd, bl_mynn_cloud_tendency_form="gsd_41", mynn_fill_heat_once=True)["dth"],
        fork["dth"])


_FAST = r"""
import json, os, sys; sys.path.insert(0, 'tests')
import numpy as np
from test_mynn_fill_heat_once import _gpu, _oracle
os.environ['GPUWM_NUMERICS'] = 'fast'      # conftest.py makes test processes strict
from woof import numerics; numerics._mode = 'fast'
_, inputs = _oracle()
delt = inputs['delt'].astype(np.float64)[:, None]
out = {}
for label, base in (('wrf_461', {}), ('v61', {'mynn_fixes_v61': True}), ('gsd_41', {'bl_mynn_version': 'gsd_41'})):
    off, on = _gpu(inputs, **base), _gpu(inputs, **base, mynn_fill_heat_once=True)
    out[label] = ((off['dth'].astype(np.float64) - on['dth'].astype(np.float64)) * delt).tolist()
print(json.dumps(out))
"""


@requires_gpu
@pytest.mark.parametrize("fast_libm", ["0", "1"])
def test_fast_numerics_fill_once_too(fast_libm):
    """This test process is strict; a forecast runs fast numerics, with the ordinary unit by default
    and kernels/fast/mynn_pbl.cu.diff's form under WOOF_REGIONAL_FAST_LIBM=1."""
    _, inputs = _oracle()
    delt = inputs["delt"].astype(np.float64)[:, None]
    ref = (_gpu(inputs)["dth"].astype(np.float64)
           - _gpu(inputs, mynn_fill_heat_once=True)["dth"].astype(np.float64)) * delt
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_", "WOOF_"))}
    env.update(GPUWM_NUMERICS="fast", WOOF_REGIONAL_FAST_LIBM=fast_libm)
    run = subprocess.run([sys.executable, "-c", _FAST], cwd=Path(__file__).resolve().parents[1], env=env,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    got = {k: np.asarray(v) for k, v in json.loads(run.stdout.splitlines()[-1]).items()}
    filled = np.abs(ref) > 1e-4
    assert filled.sum() >= 2
    for label in ("wrf_461", "v61"):
        np.testing.assert_allclose(got[label][filled], ref[filled], rtol=0.05, err_msg=label)
        assert np.abs(got[label][~filled]).max() < 2e-4, label
    assert (got["gsd_41"] > 1e-4).sum() >= 2


_ARWEN_PLUS = r"""
import json, os, sys; sys.path.insert(0, 'tests')
import numpy as np
from test_mynn_fill_heat_once import _step
os.environ['GPUWM_NUMERICS'] = 'fast'      # conftest.py makes test processes strict
from woof import numerics; numerics._mode = 'fast'
from woof.core import arwen_plus_mynn
calls = []
columns = arwen_plus_mynn.columns
arwen_plus_mynn.columns = lambda *a, **k: (calls.append(1), columns(*a, **k))[1]
off, on = _step(False), _step(True)
print(json.dumps({'extra': ((off - on) * 20.0).tolist(), 'off': (off * 20.0).tolist(), 'fused': len(calls)}))
"""


def _step(once, calls=3):
    """``mynn_pbl_step`` on the MY2 test's convective columns with ice driven negative in a layer of
    every other column: the wrapper's last-call theta tendency, (nz, ncol)."""
    import cupy as cp
    from woof.core.mynn_pbl_runtime import (MYNN_PBL_DIAGNOSTICS_2D, MYNN_PBL_DIAGNOSTICS_INT_2D,
                                             mynn_pbl_step)
    from test_mynn_column_mass_gpu import NCOL, NZ, _columns
    atm, sfc = _columns()
    atm["qi"] = np.zeros_like(atm["qv"])
    atm["qi"][6:9, ::2] = -2.0e-6
    atm["qc"] = np.zeros_like(atm["qv"])
    atm["qc"][10:12, 1::2] = -3.0e-6
    atm = {k: cp.asarray(v.astype(F).reshape(NZ, 1, NCOL)) for k, v in atm.items()}
    f = {k: cp.asarray(v.astype(F).reshape(1, NCOL)) for k, v in sfc.items()}
    for k in ("qke", "tsq", "qsq", "cov", "el_pbl", "sh3d", "sm3d", "qc_bl", "qi_bl", "cldfra_bl",
              "exch_h", "exch_m"):
        f[k] = cp.zeros((NZ, 1, NCOL), F)
    f["kpbl"] = cp.ones((1, NCOL), cp.int32)
    for k in MYNN_PBL_DIAGNOSTICS_2D:
        f.setdefault(k, cp.zeros((1, NCOL), F))
    for k in MYNN_PBL_DIAGNOSTICS_INT_2D:
        f.setdefault(k, cp.zeros((1, NCOL), cp.int32))
    for it in range(1, calls + 1):
        out = mynn_pbl_step(atm, f, w=cp.zeros((NZ, 1, NCOL), F), dx=3000.0, delt=20.0, itimestep=it,
                            mp_physics=28, closure=2.6, bl_mynn_cloudpdf=2, bl_mynn_mixlength=2,
                            bl_mynn_version="gsd_41", mynn_column_mass=True,
                            **({"mynn_fill_heat_once": True} if once else {}))
    return cp.asnumpy(out["dtheta"]).astype(np.float64)[:, 0]


@requires_gpu
def test_arwen_plus_fused_solve_fills_once_as_the_ordinary_one_does():
    """ARWEN_PLUS=1 (experimental) replaces the gsd_41 tendency kernel with a fused one that carries
    its own repair; it must add the same heat as the ordinary fast form."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_", "WOOF_", "ARWEN_PLUS"))}
    env.update(GPUWM_NUMERICS="fast", WOOF_REGIONAL_FAST_LIBM="1")
    got = {}
    for label, plus in (("ordinary", "0"), ("fused", "1")):
        run = subprocess.run([sys.executable, "-c", _ARWEN_PLUS], cwd=Path(__file__).resolve().parents[1],
                             env={**env, "ARWEN_PLUS": plus}, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr[-3000:]
        got[label] = json.loads(run.stdout.splitlines()[-1])
    assert got["fused"]["fused"] > 0 and got["ordinary"]["fused"] == 0
    ordinary, fused = np.asarray(got["ordinary"]["extra"]), np.asarray(got["fused"]["extra"])
    filled = np.abs(ordinary) > 1e-4
    assert filled.sum() >= 4
    assert (ordinary[filled] > 0).all()
    # Each number is a difference of two REAL32 theta tendencies near 300 K, where one step of theta is 2**-15 K.  The two
    # solves round apart by up to 9.3 steps since the cloud of a plume has its own warmth (MY10; 5.4 before), and the
    # ordinary solve from itself by 9.3 to 9.9 when each theta of its start moves by one bit.  The limit stands between
    # that and the repair, up to 1,300 steps: it sees one lost or doubled in every cell of more than 32 steps (1e-3 K);
    # for the smaller ones the mean square and the sum speak.
    step = 2.0 ** -15

    def apart(one, other):
        return np.abs(one - other) > 16 * step + 1e-3 * np.abs(other)
    assert not apart(fused, ordinary).any(), np.argwhere(apart(fused, ordinary))
    assert np.sqrt(np.mean((fused - ordinary)[filled] ** 2)) < 1.5 * step
    seen = ordinary > 32 * step
    assert seen.sum() > 1000
    assert apart(2 * fused, ordinary)[seen].all() and apart(0 * fused, ordinary)[seen].all()
    without = [np.asarray(got[label]["off"]) for label in ("fused", "ordinary")]       # the two solves with the repair as WRF has it
    assert np.abs(without[0] - without[1]).max() < 16 * step
    assert ordinary.max() > 0.02
    assert abs(fused.sum() / ordinary.sum() - 1) < 1e-3


def test_the_key_is_refused_where_nothing_reads_it():
    from woof.core.mynn_pbl_gpu import MYNN_FILL_HEAT_ONCE_VERSIONS, mynn_pbl_kernel
    assert MYNN_FILL_HEAT_ONCE_VERSIONS == ("wrf_461", "gsd_41")
    from woof.core.mynn_pbl_gpu import mynn_bl_driver_cuda
    for version in ("wrf_471", "wrf_480"):
        with pytest.raises(ValueError, match="mynn_fill_heat_once"):
            mynn_bl_driver_cuda({}, initflag=0, delt=20.0, bl_mynn_version=version,
                                mynn_fill_heat_once=True)
    with pytest.raises(TypeError, match="mynn_fill_heat_once"):
        mynn_bl_driver_cuda({}, initflag=0, delt=20.0, mynn_fill_heat_once=1)
    assert callable(mynn_pbl_kernel)

"""``WOOF_MYNN_RESOLVED_CLOUD``: cloud the grid resolves stays cloud to the radiation where MYNN has none.

THE BREAKAGE THIS PREVENTS (3.0.20): MYNN's cloud fraction is zero from its own tropopause up and wherever its total water
stays under saturation, and radiation took that zero as it was.  The top of an anvil and the snow at a cloud's edge were
clear air to both beams, in every ready-made suite that hands MYNN's cloud to radiation."""
from __future__ import annotations

import ast
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import mynn_radiation as mr

F = np.float32
VERSIONS = ("wrf_461", "gsd_41")


def merge(version, cldfra, cldfra_bl, itimestep, keep, qc_bl=0.0):
    cldfra, cldfra_bl = np.array(cldfra, F), np.array(cldfra_bl, F)
    qi = np.full_like(cldfra, 2e-5)
    out = mr.merge_mynn_bl_clouds(
        np.zeros_like(qi), qi, cldfra, qc_bl=np.full_like(qi, qc_bl), qi_bl=np.zeros_like(qi), cldfra_bl=cldfra_bl,
        bl_pbl_physics=5, icloud_bl=1, itimestep=itimestep, bl_mynn_version=version, temperature=np.full_like(qi, 230.0),
        keep_resolved=keep)
    return out


@pytest.mark.parametrize("version", VERSIONS)
def test_an_anvil_mynn_does_not_see_keeps_its_own_fraction(version):
    """Ice where MYNN has no cloud, a trace of it (WRF's threshold is 0.001), a third, and all of the layer."""
    resolved, mynn = [0.8, 0.8, 0.8, 0.0], [0.0, 0.001, 0.3, 1.0]
    _, _, wrf = merge(version, resolved, mynn, 5, False)
    qc, qi, kept = merge(version, resolved, mynn, 5, True)
    assert wrf.tolist() == F(mynn).tolist()                                  # the anvil is clear air
    assert kept.tolist() == F([0.8, 0.8, 0.3, 1.0]).tolist()
    assert (qc == 0).all() and (qi == F(2e-5)).all()                         # the water is the grid's own


@pytest.mark.parametrize("version", VERSIONS)
def test_only_the_fraction_changes_and_the_first_step_not_at_all(version):
    rng = np.random.default_rng(3)
    resolved, mynn = rng.random(500).astype(F), np.where(rng.random(500) < 0.4, 0, rng.random(500)).astype(F)
    for step in (1, 2):
        wrf, kept = (merge(version, resolved, mynn, step, keep, qc_bl=1e-4) for keep in (False, True))
        assert np.array_equal(wrf[0], kept[0]) and np.array_equal(wrf[1], kept[1])
        same = np.array_equal(wrf[2], kept[2])
        assert same if step == 1 else np.array_equal(wrf[2] != kept[2], (mynn == 0) & (resolved != 0))


@pytest.mark.parametrize("how, on", [({}, True), ({mr.RESOLVED_CLOUD_ENV: "0"}, False), ({"GPUWM_NUMERICS": "strict"}, False),
                                     ({"GPUWM_WRF_EXACT": "1"}, False), ({"WOOF_FAST_DEFAULTS": "0"}, False)])
def test_a_plain_run_takes_it_and_strict_and_exact_runs_keep_wrfs_merge(monkeypatch, how, on):
    from woof.core import regional_speed
    for name in (mr.RESOLVED_CLOUD_ENV, "GPUWM_NUMERICS", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    for name, value in how.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict" if how.get("GPUWM_NUMERICS") == "strict" else "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr("woof.correct_mode.resolution_of", lambda cfg: SimpleNamespace(mode="default"))
    assert mr.resolved_cloud_kept(SimpleNamespace()) is on
    monkeypatch.setattr("woof.correct_mode.resolution_of", lambda cfg: SimpleNamespace(mode="exact"))
    assert mr.resolved_cloud_kept(SimpleNamespace()) is False
    assert mr.RESOLVED_CLOUD_ENV in regional_speed.FIXES_ON_BY_DEFAULT_ENVS       # a run that turns it off records it


def test_every_radiation_coupling_that_takes_mynns_fraction_asks_for_it():
    """A coupling hands its fraction as the third argument; Dudhia and the 3-D shadow hand None and read the water alone."""
    seen = []
    for path in sorted((pathlib.Path(mr.__file__).parents[1]).rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "merge_mynn_bl_clouds(" not in text or path.name == "mynn_radiation.py" or "hex" in path.parts:     # (WOOF) hex has its own couplings and tests
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "merge_mynn_bl_clouds":
                if isinstance(node.args[2], ast.Constant) or getattr(node.args[2], "id", "") == "None":
                    continue
                assert "keep_resolved" in {k.arg for k in node.keywords}, f"{path.name}:{node.lineno}"
                seen.append(path.name)
    assert {"rrtmgp.py", "farms.py", "cam3.py", "gsfcsw.py", "flg_radiation.py", "rrtm_lw.py"} <= set(seen)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("version", VERSIONS)
def test_the_kernels_of_the_legacy_adapter_are_the_shared_merge(version):
    import cupy as cp
    from woof.core.rrtmg_legacy import _adapter_kernel
    from test_mynn_radiation_preserve import _fields
    host = _fields(np)
    n = host[0].size
    qc, qi, qc_bl, qi_bl, cldfra_bl, t, cldfra = (cp.asarray(a.copy()) for a in host)
    null, tail = np.uint64(0), (np.int32(0), F(mr.MERGE_QC_BELOW), F(mr.MERGE_QI_BELOW), F(mr.MERGE_CLDFRA_BL_ABOVE))
    if version == "gsd_41":
        _adapter_kernel("rla_mynn_gsd41")(((n + 127) // 128,), (128,), (
            np.int64(n), qc, qi, qc_bl, cldfra_bl, t, cldfra, np.int32(1), null, null, *tail))
    else:
        _adapter_kernel("rla_mynn")(((n + 127) // 128,), (128,), (
            np.int64(n), qc, qi, qc_bl, qi_bl, cldfra_bl, cldfra, np.int32(2), null, null, *tail))
    a, b, c_bl, i_bl, f_bl, temp, f = (x.copy() for x in host)
    want = mr.merge_mynn_bl_clouds(a, b, f, qc_bl=c_bl, qi_bl=i_bl, cldfra_bl=f_bl, bl_pbl_physics=5, icloud_bl=1,
                                   itimestep=5, bl_mynn_version=version, temperature=temp, keep_resolved=True)
    for name, got, ref in zip(("qc", "qi", "cldfra"), (qc, qi, cldfra), want):
        assert np.array_equal(cp.asnumpy(got), ref), name


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("engine", ["legacy", "rte"])
@pytest.mark.parametrize("version", VERSIONS)
def test_an_anvil_above_mynns_tropopause_shades_the_ground_and_holds_heat_back(monkeypatch, engine, version):
    """Both radiation codes on a column with ice at 25 to 40 kPa and no MYNN cloud: the answer of the run without MYNN."""
    from test_ice_size_gpu import adapter_call
    ice = ([6e-5, 2e-4], [0.0, 0.0], [40.0, 45.0], [9.99, 9.99])
    bare = adapter_call(engine, [0.0, 0.0], *ice[1:])
    without_mynn = adapter_call(engine, *ice)
    got = {}
    for on in (False, True):
        monkeypatch.setattr(mr, "resolved_cloud_kept", lambda cfg, on=on: on)
        for module in ("woof.core.rrtmgp", "woof.core.rrtmg_legacy"):
            monkeypatch.setattr(f"{module}.resolved_cloud_kept", lambda cfg, on=on: on)
        got[on] = adapter_call(engine, *ice, mynn=version)
    for name, clear, right, before, after in zip(("sunshine", "outgoing longwave"), bare, without_mynn, got[False], got[True]):
        print(engine, version, name, "clear", clear, "without MYNN", right, "before", before, "after", after)
        assert np.allclose(before, clear, atol=1.5), name                   # the fault: the anvil is not there
        assert np.array_equal(after, right), name
        assert (np.abs(right - clear) > 15.0).all(), name

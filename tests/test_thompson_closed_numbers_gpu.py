"""The closed Thompson limiter moves particle numbers as WRF does when a species' mass runs out.

Breakage this catches (3.0.20 cut, 21 Dec 2026): the closed limiter (woof.core.thompson_closed, on by
default) capped each number rate at the number present and then multiplied it by the factor that keeps the
masses above zero.  A drop of rain that three processes compete for has a mass factor of one third or less, so
once the rain was used up only that share of its drops left it: the mass froze into a few very large graupel
particles, and the drops left behind had no mass.  With the same masses to 5 percent, reflectivity came out up to
38 dB above WRF's (52.7 dBZ for 14.4 from 0.05 g/kg of graupel; 32.1 for 22.2 dBZ in a real 3 km column) and
the rain number was off by more than a factor of 3 in 2 percent of these cells.

Random realistic mixes are given to the production adapters once with each limiter, on layers so deep that
nothing falls out, so every level is a case of its own.  Where the two limiters leave the same masses they must
leave the same particles.

One thing does tie the levels of a column together: the reflectivity looks for the highest warm layer with rain under
ice and reads the snow and graupel of every layer below it as wet.  A trace of rain (1.3e-12 kg/kg left by one limiter,
none by the other) moves that layer, and dry snow eleven layers down then echoes 6.5 dB more in one of the runs with
the same mass and the same particles.  Echoes are compared in the columns where both runs find the same layer.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

_SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "nwfa", "nifa")


def _mixes(n=200, nz=50):
    rng = np.random.default_rng(1221)
    u = lambda lo, hi: rng.uniform(lo, hi, (n, nz))
    t = np.where(rng.random((n, nz)) < 0.75, u(233, 288), u(195, 305))
    p = np.clip(1.0e5 * (np.clip(t, 190, 300) / 300) ** 5.2 * u(0.9, 1.05), 5000, 1.03e5)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qvs = 0.622 * es / np.clip(p - es, 1, None)
    mass = lambda prob, lo, hi, warm, cold: (np.where(rng.random((n, nz)) < prob, 10 ** u(lo, hi), 0.0)
                                             * (t < warm) * (t > cold))
    f = {"p": p, "th": t / (p / 1e5) ** (287.0 / 1004.5), "qv": np.clip(qvs * u(0.7, 1.02), 1e-7, 0.03),
         "qc": mass(0.6, -6, -2.5, 400, 235), "qr": mass(0.6, -7, -2.2, 400, 235),
         "qi": mass(0.5, -8, -3.2, 273.15, 0), "qs": mass(0.6, -7, -2.3, 280, 0), "qg": mass(0.6, -7, -2, 285, 0)}
    f["nr"] = f["qr"] / (np.pi / 6 * 1000 * (10 ** u(-3.9, -2.7)) ** 3)
    f["ni"] = f["qi"] / (np.pi / 6 * 890 * (10 ** u(-5, -3.6)) ** 3)
    f["nc"] = np.where(f["qc"] > 0, 10 ** u(7, 9), 0.0)
    f["nwfa"], f["nifa"] = 10 ** u(8, 9.5), 10 ** u(4.5, 7)
    f["geop"] = np.tile(np.arange(nz + 1) * 9.81e7, (n, 1))
    f["w"] = rng.uniform(-1, 10, (n, nz + 1))
    return f


class _State:
    """The fields the two Thompson adapters read and write, one column per x."""

    def __init__(self, f, dt):
        import cupy as cp
        n, nz = f["p"].shape
        vol = lambda a: cp.asarray(np.ascontiguousarray(a.T.astype(np.float32)).reshape(a.shape[1], 1, n))
        self.p, self.thp, self.php, self.w = (vol(f[k]) for k in ("p", "th", "geop", "w"))
        self.thb, self.phb = cp.zeros((nz,), cp.float32), cp.zeros((nz + 1,), cp.float32)
        for name in _SPECIES:
            setattr(self, name, vol(f[name]))
        for name in ("effc", "effi", "effs", "h_diabatic"):
            setattr(self, name, cp.zeros((nz, 1, n), cp.float32))
        self.nwfa2d, self.nifa2d = cp.zeros((1, n), cp.float32), cp.zeros((1, n), cp.float32)
        self.physics = SimpleNamespace(refl_10cm=None, state=self)
        self.elapsed_seconds, self._scratch = dt, {}

    def scratch(self, shape, slot, dtype=None):
        import cupy as cp
        if slot not in self._scratch:
            self._scratch[slot] = cp.zeros(tuple(shape), dtype=np.float32 if dtype is None else dtype)
        return self._scratch[slot]

    def existing_scratch(self, slot):
        return self._scratch.get(slot)


def _call(out, mp_physics, version):
    import cupy as cp
    from woof import numerics
    os.environ["GPUWM_NUMERICS"] = "fast"      # tests/conftest.py names strict numerics for the battery
    numerics._mode = None
    dt = 20.0
    state = _State(_mixes(), dt)
    cfg = SimpleNamespace(mp_physics=mp_physics, no_mp_heating=0, mp_tend_lim=10.0, thompson_version=version,
                          thompson_fork_snow_fall="blend" if version == "wrf_461" else version)
    if mp_physics == 8:
        from woof.core.microphysics import _apply_thompson as apply
    else:
        from woof.core.microphysics_aerosol import _apply_thompson_aerosol as apply
    apply(state, cfg, dt, refl_10cm_due=True)
    np.savez(out, refl=cp.asnumpy(state.physics.refl_10cm).ravel(),
             t=cp.asnumpy(state.thp * (state.p / 1.0e5) ** (287.0 / 1004.5)).ravel(),
             **{name: cp.asnumpy(getattr(state, name)).ravel() for name in _SPECIES})


def _melting_level(run):
    """Per column the layer refl.cu starts its bright band from: above the highest warm layer with rain under ice."""
    t, qr, qs, qg = (run[n].reshape(-1, 200) for n in ("t", "qr", "qs", "qg"))
    found = (t[:-1] > 273.15) & (qr[:-1] > 1.0e-12) & ((qs[1:] > 1.0e-12) | (qg[1:] > 1.0e-12))
    return np.where(found, np.arange(1, len(t))[:, None], 0).max(axis=0)


@requires_gpu
@pytest.mark.parametrize("mp_physics,version", [(28, "wrf_461"), (28, "wrf_39_noaa"), (8, "wrf_461")])
def test_numbers_leave_with_the_mass(mp_physics, version, tmp_path):
    here = Path(__file__).resolve().parent
    got = {}
    for closed in ("1", "0"):                  # one fresh process each: the kernel caches are per process
        env = dict(os.environ, GPUWM_NUMERICS="fast", WOOF_FAST_DEFAULTS="1", WOOF_THOMPSON_CLOSED=closed)
        env.pop("GPUWM_WRF_EXACT", None)
        out = tmp_path / f"closed{closed}.npz"
        code = (f"import sys; sys.path.insert(0, {str(here)!r}); import test_thompson_closed_numbers_gpu as t; "
                f"t._call({str(out)!r}, {mp_physics}, {version!r})")
        run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
        assert run.returncode == 0, run.stderr[-3000:]
        got[closed] = np.load(out)
    ours, wrf = got["1"], got["0"]
    same = np.ones(wrf["qr"].shape, dtype=bool)
    for name in ("qr", "qi", "qs", "qg"):
        same &= np.abs(ours[name] - wrf[name]) <= 0.05 * wrf[name] + 1e-9
    # the trace that falls in from the level above is that level's answer: keep levels under a "same" level
    same = same.reshape(-1, 200)
    same = (same & np.vstack([same[1:], np.ones((1, 200), dtype=bool)])).ravel()
    assert same.sum() > 4000
    number = np.abs(np.log10((ours["nr"][same] + 1.0) / (wrf["nr"][same] + 1.0))) > 0.5
    print("SAME", int(same.sum()), "rain number off by 3 or more", int(number.sum()))
    if version == "wrf_461":                   # NOAA's generation diagnoses the graupel intercept instead
        level = _melting_level(ours) == _melting_level(wrf)
        assert level.mean() > 0.95, float(level.mean())
        echo = same & (wrf["refl"] > 0.0) & np.tile(level, len(same) // 200)
        worst = np.abs(ours["refl"][echo] - wrf["refl"][echo])
        print("ECHO worst", float(worst.max()), "over 6 dB", int((worst > 6.0).sum()))
        assert (worst > 6.0).sum() == 0, float(worst.max())
    assert number.mean() < 0.002, float(number.mean())

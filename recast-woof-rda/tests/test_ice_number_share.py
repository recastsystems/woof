"""The smooth gate keeps the mean crystal mass of trace ice, and its reverse is exact (WOOF-RDA 1.2.5). No card needed."""
import numpy as np
import pytest

pytest.importorskip("cupy")

from test_rain_number_floor import _state, kernels  # noqa: E402, F401
from woof_rda.engines.fourdvar import inner_loop_model as I, pbl_sfclay_lsm_rad_ad as P  # noqa: E402
from woof_rda.engines.fdcheck import judged  # noqa: E402


class _IceScheme:
    """A linear stand-in: qi and ni feed each other; the wrapper around it carries all the nonlinearity."""
    mp_tend_lim, dt = 10.0, 25.0

    def forward(self, theta, pressure, z, w, sp, *, keep_for_ad=True):
        self.qi, self.ni = sp["qi"].copy(), sp["ni"].copy()
        out = dict(sp, qi=0.9 * sp["qi"] - 2e-14 * sp["ni"], ni=-4.0 * sp["ni"] + 3e11 * sp["qi"])
        return {"theta": theta, "theta0": theta, "theta_phy": theta, "species": out, "surface": None, "inside": theta > 0}

    def ad(self, rec, a_theta, a, a_sfc):
        return {"theta": a_theta, "species": dict(a, qi=0.9 * a["qi"] + 3e11 * a["ni"], ni=-2e-14 * a["qi"] - 4.0 * a["ni"])}


@pytest.fixture()
def twin(kernels, monkeypatch):  # noqa: F811
    monkeypatch.setattr(P, "cp", np)
    monkeypatch.setattr(I, "cp", np)
    monkeypatch.setattr(P, "_get_mod", lambda key, src: type("M", (), {"get_function": staticmethod(kernels)}))
    return I.SmoothZeroTapeTempoPhase2(_IceScheme(), q_scale=5e-6)


def _ice(qi, ni):
    th, sp = _state(np.zeros(len(qi)), np.zeros(len(qi)))
    return th, dict(sp, qi=np.atleast_2d(np.float32(qi)), ni=np.atleast_2d(np.float32(ni)))


def _step(twin, th, sp):
    return twin.forward(th, th, th, th, sp, keep_for_ad=True)


def test_the_scheme_sees_crystals_of_the_right_mass_and_none_are_lost(twin):
    qi = np.geomspace(1e-7, 1e-3, 60)
    th, sp = _ice(qi, np.full(60, 1.0e6))
    rec = _step(twin, th, sp)
    assert np.allclose(twin.phase2.qi / twin.phase2.ni, sp["qi"] / sp["ni"], rtol=1e-5, atol=0.0)   # 50 times too light at 2.7e-6 before
    inside = twin.phase2.ni.astype(np.float64)
    passed = rec["species"]["ni"] - (-4.0 * inside + 3e11 * twin.phase2.qi)
    assert np.allclose(inside + passed, sp["ni"], rtol=1e-4)


def test_no_ice_keeps_its_old_path(twin):
    th, sp = _ice([0.0, -1e-9], [5.0, 7.0])
    _step(twin, th, sp)
    assert twin.phase2.ni.tolist() == [[5.0, 7.0]]


def test_the_reverse_is_the_transpose(twin):
    rng = np.random.default_rng(4)
    th, sp = _ice(10.0 ** rng.uniform(-6.5, -3.5, 400), 10.0 ** rng.uniform(4, 7, 400))
    rec = _step(twin, th, sp)
    y = {k: np.zeros_like(v) for k, v in sp.items()}
    y["qi"], y["ni"] = (rng.normal(size=th.shape) * 1e6).astype(np.float32), (rng.normal(size=th.shape) * 1e-6).astype(np.float32)
    a = twin.ad(rec, np.zeros_like(th), y)["species"]
    num = den = 0.0
    n_judged = 0
    for name in ("qi", "ni"):
        up, dn = (dict(sp, **{name: (sp[name] * np.float32(1 + s * 1e-2)).astype(np.float32)}) for s in (1, -1))
        fu, fd = (_step(twin, th, s)["species"] for s in (up, dn))
        diff = sum((fu[k].astype(np.float64) - fd[k]) * y[k] for k in ("qi", "ni"))
        got = a[name].astype(np.float64) * (up[name].astype(np.float64) - dn[name])
        j = judged(diff)                                  # a point whose difference is exactly 0 is not judged
        n_judged += int(j.sum())
        num += ((diff - got)[j] ** 2).sum()
        den += (diff[j] ** 2).sum()
    assert n_judged > 0 and np.sqrt(num / den) < 2e-3

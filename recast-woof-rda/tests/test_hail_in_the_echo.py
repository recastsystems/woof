"""The forecast's TEMPO splits hail off its graupel before it computes reflectivity; the operator does the same.

Breakage prevented: without the split the operator read heavy graupel 3 to 10 dB low (seven storm days), and an
analysis added water to reach an echo the forecast already had."""
import numpy as np
import pytest

pytest.importorskip("cupy")
from woof_rda.engines.fast import tempo_refl_gpu as T  # noqa: E402


def _state(n=4000, seed=3):
    """Levels by columns: graupel of every density and size, dry and wet, frozen and melting."""
    r = np.random.default_rng(seed)
    shape = (8, n)
    t, p = r.uniform(235.0, 283.0, shape), r.uniform(3.0e4, 8.5e4, shape)
    qv = r.uniform(1.0e-4, 8.0e-3, shape)
    rho = 0.622 * p / (287.04 * t * (qv + 0.622))
    some = lambda lo, hi, share: np.where(r.random(shape) < share, 10.0 ** r.uniform(lo, hi, shape), 0.0)
    qr, qc, qs, qg = some(-6, -2.3, 0.6), some(-6, -2.7, 0.5), some(-6, -2.5, 0.6), some(-5, -2.0, 0.9)
    size = r.uniform(0.3e-3, 12.0e-3, shape)
    density = r.uniform(60.0, 800.0, shape)
    return dict(t=t, p=p, qv=qv, qr=qr, nr=qr * (3.672 / 1.2e-3) ** 3 / (np.pi * 1000.0), qs=qs, qg=qg,
                ng=qg * (3.672 / size) ** 3 / (np.pi * density), litres=qg * 1000.0 / density, qc=qc, rho=rho)


def _card():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception as exc:
        pytest.skip(f"no CUDA device ({exc})")
    return cp


def _share(s):
    return T.forecast_hail_share(s["qg"], s["ng"], s["litres"], s["rho"], s["qr"], s["qc"], s["qv"], s["t"], s["p"])


def test_the_echo_is_the_engines_on_a_card():
    cp = _card()
    from woof.hex.mpasphys.resources_build import PhysicsResourceError
    from woof.hex.mpasphys.rrfs.tempo_refl_v303 import refl10cm

    s = _state()
    fields = {k: s[k].astype("f") for k in ("t", "p", "qv", "qr", "nr", "qs", "qg", "ng", "qc")}
    fields["volg"] = (s["litres"] / 1000.0).astype("f")
    try:
        engine = cp.asnumpy(refl10cm(fields, corrections=("TP5", "TP9")))
    except PhysicsResourceError as exc:
        pytest.skip(str(exc))
    dev = [cp.asarray(np.ascontiguousarray(s[k]), "f") for k in ("qr", "nr", "qs", "qg", "ng", "litres", "rho", "t")]
    share = _share(s)
    ours = cp.asnumpy(T.tempo_refl_exact_2m(*dev, hail_share=cp.asarray(share), snow_mass_moment=True))
    seen = engine > -20.0
    gap = np.abs(engine - ours)[seen]
    # a point at one of TEMPO's own thresholds may fall on the other side in single precision
    assert np.mean(gap > 0.02) < 2.0e-3, (gap.max(), np.mean(gap > 0.02))
    whole = cp.asnumpy(T.tempo_refl_exact_2m(*dev, snow_mass_moment=True))
    heavy = share > 0.0
    assert heavy.mean() > 0.1 and (engine - whole)[heavy].mean() > 1.5


def test_the_reverse_matches_a_central_difference_on_a_card():
    cp = _card()
    r = np.random.default_rng(11)
    n = 200000
    f = lambda a: cp.asarray(a, "f")
    qg = 10.0 ** r.uniform(-4.0, -2.3, n)
    s = [f(np.full(n, 1.0e-3)), f(np.full(n, 1.0e-3)), f(np.sqrt(qg))]
    rho, temp = f(r.uniform(0.4, 1.1, n)), f(np.full(n, 260.0))
    bg = (f(np.full(n, 5.6e6)), f(r.uniform(1.0e5, 2.0e6, n)), f(r.choice([400.0, 600.0, 800.0], n)))
    share = f(r.choice([0.2, 0.5, 0.7], n))
    w, dg, dr = f(r.uniform(0.5, 1.5, n)), f(r.uniform(0.0, 0.01, n)) * s[2], f(r.uniform(0.0, 0.01, n))    # one sign: rounding does not cancel the sum
    ar, at = cp.empty_like(rho), cp.empty_like(rho)
    _, _, _, gg = T.tempo_refl_fwd_adj_s(*s, rho, temp, *bg, w, thermo_grads=(ar, at), hail_share=share)
    z = lambda k: T.tempo_refl_fwd_adj_s(s[0], s[1], s[2] + k * dg, rho + k * dr, temp, *bg, hail_share=share)[0].astype("d")
    fd = 0.5 * float((w.astype("d") * (z(1.0) - z(-1.0))).sum())
    adj = float((gg.astype("d") * dg + ar.astype("d") * dr).sum())
    assert abs(adj - fd) < 5.0e-3 * abs(fd), (adj, fd)


def test_the_closure_is_the_forecasts_own_graupel():
    s = _state()
    s["ng"] = s["qg"] * (3.672 / 3.0e-3) ** 3 / (np.pi * 700.0)
    s["litres"] = s["qg"] * 1000.0 / 700.0
    c = T.graupel_closure(*(s[k] for k in ("qg", "ng", "litres", "rho", "qr", "qc", "qv", "t", "p")))
    assert 600.0 <= c.density <= 700.0 and 0.2 <= c.hail <= 0.7 and 1.0e5 <= c.n0 <= 3.0e7
    few = {k: v[:, :3] for k, v in s.items()}
    assert T.graupel_closure(*(few[k] for k in ("qg", "ng", "litres", "rho", "qr", "qc", "qv", "t", "p"))) == T.GraupelClosure()


def test_written_graupel_splits_into_what_the_operator_saw():
    """Mass, number and volume of added graupel: the forecast takes its hail out, and the operator's graupel is left."""
    qg, rho = np.array([[2.0e-4, 1.0e-3, 3.0e-3]]), np.full((1, 3), 0.8)
    c = T.GraupelClosure(5.0e5, 800.0, 0.5)
    full = lambda v: np.full(qg.shape, v)
    _, ng, litres = T.consistent_tempo_moments_from_q(0.0 * qg, qg, rho, full(5.6e6), full(c.n0), full(c.density), c.hail)
    share = T.forecast_hail_share(qg, ng, litres, rho, 0.0 * qg, 0.0 * qg, full(2.0e-3), full(255.0), full(5.0e4))
    assert share[0, 0] == 0.0 and np.all(np.abs(share[0, 1:] - c.hail) < 0.01)
    q, n, v = T.graupel_beside_hail(qg, ng, litres, rho, np.where(qg > T.HAIL_FROM, c.hail, 0.0))
    lam = np.cbrt(np.pi * c.density * n / q)
    np.testing.assert_allclose(q * rho * lam ** 4 / (np.pi * c.density), c.n0, rtol=1.0e-3)
    np.testing.assert_allclose(q * 1000.0 / v, c.density, rtol=1.0e-3)

# SPDX-License-Identifier: Apache-2.0
"""--compiled-tempo zero-tape and --compiled-tempo-smooth on a card (EXPERIMENTAL; woof.hex.ad.compiled.tempo_fast).

* the zero-tape phase two's forward is the generated one's word for word;
* both reverses (generated, zero-tape) are the transpose of the generated tangent-linear, input field by input field
  (dot tests), and agree with each other;
* the smoothed phase two's reverse is the transpose of the tangent of its own forward (rain number floor, gate and
  ice number share tangents, generated TEMPO tangent, tanh-clamp tangent), and the gate and clamp kernels match
  centred differences;
* at near-dropless trace rain the smoothed reverse of the rain number stays bounded (the floor).

Columns: every column of a real start when WOOF_HEX_COMPILED_INIT names an MPAS init.nc, else 2,048 stratified
cloudy columns built here."""
from __future__ import annotations

import os

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _CARDS = cp.cuda.runtime.getDeviceCount()
except Exception:   # no driver or no visible card: these checks need one
    _CARDS = 0
if not _CARDS:
    pytest.skip("needs a CUDA card", allow_module_level=True)
pytest.importorskip("woof.ad.tempo_gfs.phase2")
pytest.importorskip("woof.ad.gfs_v17.analytical.tempo325_ad_fast")

from woof.hex.ad.compiled import tempo_fast as T   # noqa: E402

SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
#: THE BREAKAGE THE DOT BAR CATCHES: a reverse that is not the transpose of the tangent. Binary32 rounding keeps a
#: correct reverse near 1e-6 here; the first zero-tape version, whose recomputed forward took another branch in one
#: column of the 3 km start, read 8e-4 on rain.
DOT_BAR = 1e-4


def _columns():
    path = os.environ.get("WOOF_HEX_COMPILED_INIT")
    if path:
        import netCDF4
        with netCDF4.Dataset(path) as d:
            d.set_auto_mask(False)
            th = np.asarray(d["theta"][0], dtype=np.float32).T
            if "pressure_p" in d.variables:
                p = (np.asarray(d["pressure_p"][0]) + np.asarray(d["pressure_base"][0])).astype(np.float32).T
            else:   # an init.nc holds the density of dry air: the gas law on theta_m gives the pressure
                theta_m = np.asarray(d["theta"][0], np.float64) * (1.0 + 461.6 / 287.0 * np.asarray(d["qv"][0], np.float64))
                p = (1.0e5 * (287.0 * np.asarray(d["rho"][0], np.float64) * theta_m / 1.0e5) ** 1.4).astype(np.float32).T
            z = np.asarray(d["zgrid"][:], dtype=np.float32).T
            w = np.asarray(d["w"][0], dtype=np.float32).T
            sp = {k: np.maximum(np.asarray(d[k][0], dtype=np.float32), 0.0).T for k in SPECIES}
        c = np.ascontiguousarray   # the kernels index raw memory: C order, as the model's arrays are
        return c(th), c(p), c(z), c(w), {k: c(v) for k, v in sp.items()}
    rng = np.random.default_rng(3)
    nz, n = 50, 2048
    zi = np.linspace(0.0, 20000.0, nz + 1)[:, None] * (1.0 + 0.01 * rng.standard_normal((1, n)))
    zi[0] = 0.0
    zm = 0.5 * (zi[1:] + zi[:-1])
    t = np.maximum(300.0 - 6.5e-3 * zm, 215.0) + rng.standard_normal((1, n))
    p = 1.0e5 * np.exp(-zm / 7500.0)
    th = t * (1.0e5 / p) ** 0.2857
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qsat = 0.622 * es / (p - es)
    band = lambda lo, hi: ((zm > lo) & (zm < hi)).astype(float)   # noqa: E731
    wet = rng.uniform(0.5, 1.5, (1, n))
    sp = {"qv": 0.9 * qsat * band(0, 12000) + 1e-6, "qc": 4e-4 * wet * band(500, 3500),
          "qr": 8e-4 * wet * band(0, 3000), "qi": 1e-4 * wet * band(8000, 11000),
          "qs": 5e-4 * wet * band(3500, 8000), "qg": 3e-4 * wet * band(2500, 6000),
          "ni": 2e5 * wet * band(8000, 11000), "nr": 3e4 * wet * band(0, 3000)}
    w = 0.3 * rng.standard_normal((nz + 1, n))
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)   # noqa: E731
    return f32(th), f32(p), f32(zi), f32(w), {k: f32(v) for k, v in sp.items()}


@pytest.fixture(scope="module")
def case():
    os.environ["WOOF_GFS_V17_ANALYTICAL_AD"] = "1"   # the generated binary32 twin, the one the moist model runs
    from woof.ad.tempo_gfs.phase2 import TempoPhase2
    th, p, z, w, sp = _columns()
    nz, n = th.shape
    gen = TempoPhase2(nz, 20.0, tile=max(163842, n))
    zt = T.ZeroTapeTempoPhase2(gen)
    x = (cp.asarray(th), cp.asarray(p), cp.asarray(z), cp.asarray(w), {k: cp.asarray(v) for k, v in sp.items()})
    rng = np.random.default_rng(17)
    y_th = cp.asarray(rng.standard_normal((nz, n)))
    y_q = {k: cp.asarray(rng.standard_normal((nz, n))) / max(float(np.std(sp[k])), 1e-12) for k in SPECIES}
    return gen, zt, x, (y_th, y_q), rng


def _f64(a):
    return cp.asarray(a, dtype=cp.float64)


def _direction(rng, field, x):
    th, p, z, w, sp = x
    nz, n = th.shape
    d = {"theta": cp.zeros((nz, n)), "pressure": cp.zeros((nz, n)), "z_interface": cp.zeros((nz + 1, n)),
         "w_interface": cp.zeros((nz + 1, n)), "species": {k: cp.zeros((nz, n)) for k in SPECIES}}
    if field == "theta":
        d["theta"] = cp.asarray(rng.standard_normal((nz, n))) * 0.01
    elif field == "pressure":
        d["pressure"] = cp.asarray(rng.standard_normal((nz, n)))
    elif field == "z_interface":
        d["z_interface"] = cp.asarray(rng.standard_normal((nz + 1, n))) * 0.1
        d["z_interface"][0] = 0.0
    elif field == "w_interface":
        d["w_interface"] = cp.asarray(rng.standard_normal((nz + 1, n))) * 0.01
    else:
        d["species"][field] = cp.asarray(rng.standard_normal((nz, n))) * 0.01 * _f64(sp[field])
    return d


def _adjoint_dot(back, d):
    out = sum(float(cp.sum(_f64(back[k]) * d[k])) for k in ("theta", "pressure", "z_interface", "w_interface"))
    return out + sum(float(cp.sum(_f64(back["species"][k]) * d["species"][k])) for k in SPECIES)


def _tangent_dot(tl, y):
    y_th, y_q = y
    return float(cp.sum(_f64(tl["theta"]) * y_th)) + sum(float(cp.sum(_f64(tl["species"][k]) * y_q[k]))
                                                          for k in SPECIES)


def test_the_zero_tape_forward_is_the_generated_forward_word_for_word(case):
    gen, zt, (th, p, z, w, sp), _, _ = case
    rg, rz = gen.forward(th, p, z, w, sp), zt.forward(th, p, z, w, sp)
    assert int(cp.count_nonzero(rg["theta"].view(cp.uint32) != rz["theta"].view(cp.uint32))) == 0
    for k in SPECIES:
        a = cp.asarray(rg["species"][k], dtype=cp.float32).view(cp.uint32)
        assert int(cp.count_nonzero(a != rz["species"][k].view(cp.uint32))) == 0, k


@pytest.mark.parametrize("field", ["theta", "pressure", "z_interface", "w_interface", *SPECIES])
def test_both_reverses_are_the_transpose_of_the_generated_tangent(case, field):
    gen, zt, x, y, rng = case
    th, p, z, w, sp = x
    rg = gen.forward(th, p, z, w, sp)
    d = _direction(rng, field, x)
    lhs = _tangent_dot(gen.tl(rg, d["theta"], d["pressure"], d["z_interface"], d["w_interface"], d["species"]), y)
    for name, phase2 in (("generated", gen), ("zero-tape", zt)):
        back = phase2.ad(phase2.forward(th, p, z, w, sp), y[0], y[1], None)
        rhs = _adjoint_dot(back, d)
        err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
        assert err < DOT_BAR, (name, field, err, lhs, rhs)


def test_the_two_reverses_agree(case):
    gen, zt, (th, p, z, w, sp), (y_th, y_q), _ = case
    bg = gen.ad(gen.forward(th, p, z, w, sp), y_th, y_q, None)
    bz = zt.ad(zt.forward(th, p, z, w, sp), y_th, y_q, None)
    pairs = [(bg[k], bz[k], k) for k in ("theta", "pressure", "z_interface", "w_interface")]
    pairs += [(bg["species"][k], bz["species"][k], k) for k in SPECIES]
    for a, b, k in pairs:
        a, b = _f64(a), _f64(b)
        assert bool(cp.all(cp.isfinite(b))), k
        rel = float(cp.linalg.norm(b - a) / max(float(cp.linalg.norm(a)), 1e-300))
        assert rel < 1e-3, (k, rel)


def _smoothed_inputs(sm, sp):
    """What the smoothed phase two hands TEMPO: the floored rain number, the gated amounts, ni in qi's shares."""
    k_ = T._smooth_kernels()
    n = int(sp["qv"].size)
    grid = ((n + 255) // 256,)
    nr_f = cp.empty_like(sp["nr"])
    k_["rain_number_floor_fwd_f32"](grid, (256,), (np.int32(n), np.float32(T.RAIN_FLOOR_DROP_MASS), sp["qr"],
                                                   sp["nr"], nr_f))
    q_eff = {}
    for k in SPECIES:
        if k in sm.scales:
            e, pz = cp.empty_like(sp[k]), cp.empty_like(sp[k])
            k_["smooth_tempo_gate_fwd_f32"](grid, (256,), (np.int32(n), np.float32(sm.scales[k]), sp[k], e, pz))
            q_eff[k] = e
        else:
            q_eff[k] = nr_f if k == "nr" else sp[k]
    e, pz = cp.empty_like(sp["ni"]), cp.empty_like(sp["ni"])
    k_["number_share_fwd_f32"](grid, (256,), (np.int32(n), np.float32(sm.scales["qi"]), sp["qi"], sp["ni"], e, pz))
    q_eff["ni"] = e
    return q_eff, nr_f


@pytest.mark.parametrize("field", ["theta", "pressure", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr"])
def test_the_smoothed_reverse_is_the_transpose_of_its_own_tangent(case, field):
    """THE BREAKAGE: a floor, gate, share or tanh-clamp reverse that is not the derivative of the smoothed forward."""
    gen, zt, x, y, rng = case
    th, p, z, w, sp = x
    sm = T.SmoothedTempoPhase2(zt, T.SMOOTH_DEFAULT_Q)
    srec = sm.forward(th, p, z, w, sp)
    back = sm.ad(srec, y[0], y[1], None)
    q_eff, nr_f = _smoothed_inputs(sm, sp)
    grec = gen.forward(th, p, z, w, q_eff)
    d = _direction(rng, field, x)
    dq_eff, dq_pass = {}, {}
    for k in SPECIES:
        if k in sm.scales:
            q = _f64(sp[k])
            r3 = (q / sm.scales[k]) ** 3
            dphi = cp.where(q > 0, r3 * (r3 + 4.0) / (r3 + 1.0) ** 2, 0.0)
            dq_eff[k], dq_pass[k] = dphi * d["species"][k], (1.0 - dphi) * d["species"][k]
        else:
            dq_eff[k], dq_pass[k] = d["species"][k], cp.zeros_like(d["species"][k])
    qr, nr, nf, m = _f64(sp["qr"]), _f64(sp["nr"]), _f64(nr_f), T.RAIN_FLOOR_DROP_MASS
    rain = (qr > 0) & (nf > 0)
    dq_eff["nr"] = cp.where(rain, cp.maximum(nr, 0.0) / cp.where(rain, nf, 1.0) * d["species"]["nr"]
                            + (qr / m) / cp.where(rain, nf, 1.0) / m * d["species"]["qr"], d["species"]["nr"])
    qi, ni = _f64(sp["qi"]), _f64(sp["ni"])
    r = qi / sm.scales["qi"]
    shared = (qi > 0) & (r <= 2097152.0)
    r3, den = r ** 3, r ** 3 + 1.0
    dshare = ni * 3.0 * r * r / den ** 2 / sm.scales["qi"] * d["species"]["qi"]
    dq_eff["ni"] = cp.where(shared, r3 / den * d["species"]["ni"] + dshare, d["species"]["ni"])
    dq_pass["ni"] = cp.where(shared, d["species"]["ni"] / den - dshare, 0.0)
    inside = grec["inside"]
    grec["inside"] = cp.ones_like(inside)   # the tangent of theta before the clamp
    tl = gen.tl(grec, d["theta"], d["pressure"], d["z_interface"], d["w_interface"], dq_eff)
    grec["inside"] = inside
    s = 1.0 - cp.tanh((_f64(srec["theta_phy"]) - _f64(srec["theta0"])) / srec["lim"]) ** 2
    tl = {"theta": s * _f64(tl["theta"]) + (1.0 - s) * d["theta"],
          "species": {k: _f64(tl["species"][k]) + dq_pass[k] for k in SPECIES}}
    lhs, rhs = _tangent_dot(tl, y), _adjoint_dot(back, d)
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300) < DOT_BAR, (field, lhs, rhs)


def test_the_gate_and_clamp_kernels_match_centred_differences(case):
    _, _, (th, p, z, w, sp), _, rng = case
    k_ = T._smooth_kernels()
    nz, n1 = th.shape
    n = nz * n1
    grid = ((n + 255) // 256,)
    for k in T.SMOOTH_SPECIES:
        q, qs = cp.ascontiguousarray(sp[k]), np.float32(T.smooth_scales(T.SMOOTH_DEFAULT_Q)[k])
        c1, c2 = (cp.asarray(rng.standard_normal((nz, n1)), dtype=cp.float32) for _ in range(2))

        def J(qq):
            e, pz = cp.empty_like(qq), cp.empty_like(qq)
            k_["smooth_tempo_gate_fwd_f32"](grid, (256,), (np.int32(n), qs, qq, e, pz))
            return float(cp.sum(_f64(e) * c1) + cp.sum(_f64(pz) * c2))

        a = cp.empty_like(q)
        k_["smooth_tempo_gate_ad_f32"](grid, (256,), (np.int32(n), qs, q, c1, c2, a))
        errs = []
        for eps in (1e-3, 5e-3, 2e-2):
            dq = cp.asarray(rng.standard_normal((nz, n1)) * eps, dtype=cp.float32) * q
            fd = (J(q + dq) - J(q - dq)) / 2.0
            errs.append(abs(float(cp.sum(_f64(a) * _f64(dq))) / fd - 1.0) if fd else 0.0)
        assert min(errs) < 1e-3, (k, errs)
    lim = np.float32(200.0)
    t0 = th
    tp = th + cp.asarray(rng.standard_normal((nz, n1)) * 3.0, dtype=cp.float32)
    c = cp.asarray(rng.standard_normal((nz, n1)), dtype=cp.float32)

    def Jc(a0, a1):
        o = cp.empty_like(a0)
        k_["smooth_tanh_clamp_fwd_f32"](grid, (256,), (np.int32(n), lim, a0, a1, o))
        return float(cp.sum(_f64(o) * c))

    g0, g1 = cp.empty_like(t0), cp.empty_like(t0)
    k_["smooth_tanh_clamp_ad_f32"](grid, (256,), (np.int32(n), lim, t0, tp, c, g0, g1))
    errs = []
    for eps in (1e-2, 5e-2, 2e-1):
        d0, d1 = (cp.asarray(rng.standard_normal((nz, n1)) * eps, dtype=cp.float32) for _ in range(2))
        fd = (Jc(t0 + d0, tp + d1) - Jc(t0 - d0, tp - d1)) / 2.0
        errs.append(abs(float(cp.sum(_f64(g0) * _f64(d0)) + cp.sum(_f64(g1) * _f64(d1))) / fd - 1.0))
    assert min(errs) < 1e-3, errs


def test_near_dropless_trace_rain_keeps_the_rain_number_reverse_bounded(case):
    """THE BREAKAGE (WOOF-RDA 1.2.5's finding, LAST-MILE 16 Dec 2026): TEMPO's fall speed depends on rain per drop, so
    the reverse grows as 1 / nr, and the gate smoothed the mixing ratios only. Every column of the start gets the point
    of a real analysis in its lowest three levels (1.2e-7 kg/kg of rain, 2.3e-6 drops per kg); the rain number's
    cotangent there, against the same smoothed TEMPO with the rain number unfloored (the gate alone, as before)."""
    gen, zt, x, y, rng = case
    th, p, z, w, sp = x
    sp = {k: v.copy() for k, v in sp.items()}
    sp["qr"][:3], sp["nr"][:3] = np.float32(1.2e-7), np.float32(2.3e-6)
    sm = T.SmoothedTempoPhase2(zt, T.SMOOTH_DEFAULT_Q)
    seed = {k: cp.zeros_like(v, dtype=cp.float64) for k, v in sp.items()}
    seed["qr"] = cp.ones_like(seed["qr"])
    zero = cp.zeros_like(th, dtype=cp.float64)
    a_new = sm.ad(sm.forward(th, p, z, w, sp), zero, seed, None)["species"]
    q_eff, _ = _smoothed_inputs(sm, sp)
    q_eff["nr"], q_eff["ni"] = sp["nr"], sp["ni"]               # the gate alone, as before the floor and the share
    a_old = gen.ad(gen.forward(th, p, z, w, q_eff), zero, seed, None)["species"]
    new, old = (float(cp.abs(_f64(a["nr"][:3])).max()) for a in (a_new, a_old))
    print(f"near-dropless trace rain, |d(sum qr_out)/d nr| over the lowest three levels: unfloored {old:.3e}, "
          f"floored {new:.3e}")
    assert bool(cp.all(cp.isfinite(_f64(a_new["nr"])))) and bool(cp.all(cp.isfinite(_f64(a_new["qr"]))))
    assert new < 1e-3 * old, (new, old)


def test_what_is_added_to_clear_air_reaches_both_reverses(case):
    """An absent condensate can only rise: both reverses carry the forecast's own answer to a small amount of it (before
    gpuwm 3.0.20's rule the derivative there was exactly 0, and before 3.1's rain below 0 C froze in it onto ice that is
    not there). Read in air warmer than 236 K, where what is added evaporates and cools. Colder, cloud water freezes at
    once and the forecast's own answer per kilogram changes sign with the amount
    (these columns, summed: -1.6e7 at 1e-6 kg/kg, +3.1e6 at 3e-6, -7.7e6 at 3e-5; the gradient reads +1.7e7), so no one
    number answers for it there. Rain is read above -20 C alone: colder, the forecast freezes it by a table read by bin number,
    which has no slope, and warms (+0.30 K for each g/kg at -37 to -35 C, +0.21 at -30 to -25 C) where the derivative says -0.05 and
    -0.08. That is a limit of the twin, not checked here (COMPILED-REVERSE.md, "Condensate added to clear air")."""
    gen, zt, x, _, _ = case
    th, p, z, w, sp = x
    half = cp.arange(th.shape[1]) % 2 == 0          # every second column emptied of condensate and dried to 0.4 of its vapour
    sp = {k: cp.where(half, (np.float32(0.4) if k == "qv" else np.float32(0.0)) * v, v) for k, v in sp.items()}
    seed = cp.ones(th.shape), {k: cp.zeros(th.shape) for k in SPECIES}
    base = gen.forward(th, p, z, w, sp)
    back = {n: q.ad(q.forward(th, p, z, w, sp), seed[0], seed[1], None) for n, q in (("generated", gen), ("zero-tape", zt))}
    clear = _f64(sp["qc"] + sp["qr"] + sp["qi"] + sp["qs"] + sp["qg"]) == 0
    air = _f64(th) * (_f64(p) / 1.0e5) ** 0.2857
    clear &= air > 236.0
    assert int(clear.sum()) > 10_000
    for k in ("qc", "qr", "qi", "qs", "qg"):
        add = 3e-5 * (clear & (air > 253.15) if k == "qr" else clear)
        moved = gen.forward(th, p, z, w, {**sp, k: cp.asarray(_f64(sp[k]) + add, dtype=cp.float32)})
        want = float(cp.sum(_f64(moved["theta"]) - _f64(base["theta"])))
        assert want < 0.0, k
        for name, b in back.items():
            # snow and graupel melt and evaporate with a power of their amount, so one slope answers for them less well
            rel = 0.2 if k in ("qc", "qr", "qi") else 0.5
            assert float(cp.sum(_f64(b["species"][k]) * add)) == pytest.approx(want, rel=rel), (name, k)

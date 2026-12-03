# SPDX-License-Identifier: Apache-2.0
"""The shortwave two-stream of the GFS v17 radiation in 60 digits, and the card kernels that hold the radiation
twin against it (suite gfs_v17, experimental, opt-in; used by tests/test_ad_gfsv17_radiation.py).

``layer`` is the text of ``sw_2stream`` (woof/core/kernels/gfs_rrtmgp.cu) for the direct-beam terms of one layer,
``beam`` the same two terms with their common factor 1 - k mu0 divided out, as the twin differentiates them near
k mu0 = 1 (woof/ad/gfs_v17/radiation/gfs_rad_sw_beam.cuh), and ``two_stream`` the whole solver. ``slope`` is a
centred difference of ``two_stream`` in the same digits: the forward's own source in higher precision.
``identity`` is the largest difference of the two forms over random layers, half of them drawn within 1e-12 to
1e-1 of the point, in units of the forward text's own cancellation 1 / |1 - k mu0|. ``measure`` runs the forward,
the tangent-linear twin and the reverse of ``sw_2stream`` on a card for columns with one layer put near the point.
This module never imports cupy: the caller hands it in.
"""
from __future__ import annotations

import random
from decimal import Decimal as Dc
from decimal import localcontext
from pathlib import Path

import numpy as np

DIGITS = 60
_EPS = Dc("2.220446049250313e-16")
_MIN_K = Dc("1e4") * _EPS


def _k(w0, gs):
    g1 = (8 - w0 * (5 + 3 * gs)) / 4
    g2 = 3 * (w0 * (1 - gs)) / 4
    return g1, g2, max((g1 - g2) * (g1 + g2), _MIN_K).sqrt()


def layer(ts, w0, gs, mu):
    """Rdir, Tdir (before the forward's two limits), Rdif, Tdif, Tnoscat and k mu of one layer: the forward's text."""
    g1, g2, k = _k(w0, gs)
    e1 = (-ts * k).exp()
    e2 = e1 * e1
    rt = 1 / (k * (1 + e2) + g1 * (1 - e2))
    rdif = rt * g2 * (1 - e2)
    tdif = rt * 2 * k * e1
    x = k * mu
    d1 = 1 - x * x
    rt = w0 * rt / (d1 if abs(d1) >= _EPS else _EPS)
    g3 = (2 - 3 * mu * gs) / 4
    g4 = 1 - g3
    a1 = g1 * g4 + g2 * g3
    a2 = g1 * g3 + g2 * g4
    kg3, kg4 = k * g3, k * g4
    tn = (-ts / mu).exp()
    rdir = rt * ((1 - x) * (a2 + kg3) - (1 + x) * (a2 - kg3) * e2 - 2 * (kg3 - a2 * x) * e1 * tn)
    tdir = -rt * ((1 + x) * (a1 + kg4) * tn - (1 - x) * (a1 - kg4) * e2 * tn - 2 * (kg4 + a1 * x) * e1)
    return rdir, tdir, rdif, tdif, tn, x


def _expm1(u):
    return u.exp() - 1


def _exprel(u):
    return _expm1(u) / u if u != 0 else Dc(1)


def beam(ts, w0, gs, mu):
    """Rdir, Tdir of one layer with the factor 1 - k mu divided out (gfs_rad_sw_beam.cuh, gsb::beam)."""
    g1, g2, k = _k(w0, gs)
    w = ts * k
    e1 = (-w).exp()
    e2 = e1 * e1
    om2 = -_expm1(-2 * w)
    x = k * mu
    q = w0 / (k * (1 + e2) + g1 * om2) / (1 + x)
    g3 = (2 - 3 * mu * gs) / 4
    g4 = 1 - g3
    a1 = g1 * g4 + g2 * g3
    a2 = g1 * g3 + g2 * g4
    kg3, kg4 = k * g3, k * g4
    b = ts / mu
    tn = (-b).exp()
    u = w - b
    d = -(b * e1 * _exprel(u)) if u <= 0 else -(b * tn * _exprel(-u))
    s = -(e1 * _expm1(-(w + b)))
    return q * ((a2 + kg3) * om2 - 2 * (kg3 - a2 * x) * e1 * d), -(q * ((a1 - kg4) * s + (1 + x) * (a1 + kg4) * d))


def two_stream(tau, ssa, g, mu0, toa, adir, adif):
    """up, dn, dir at the L + 1 levels (0 = surface): sw_2stream line for line, in the context's digits."""
    L = len(tau)
    min_mu0 = _EPS.sqrt()
    dirf = [Dc(0)] * (L + 1)
    rdif, tdif, sdn, sup = ([Dc(0)] * L for _ in range(4))
    dirf[L] = toa * mu0
    mu = max(min_mu0, mu0)
    for li in range(L - 1, -1, -1):
        inc = dirf[li + 1]
        rdir, tdir, rdif[li], tdif[li], tn, _ = layer(tau[li], ssa[li], g[li], mu)
        rdir = max(Dc(0), min(rdir, 1 - tn))
        tdir = max(Dc(0), min(tdir, 1 - tn - rdir))
        sup[li] = rdir * inc
        sdn[li] = tdir * inc
        dirf[li] = tn * inc
    alb = [Dc(0)] * (L + 1)
    src = [Dc(0)] * (L + 1)
    den = [Dc(0)] * L
    alb[0] = adif
    src[0] = dirf[0] * adir if mu0 > 0 else Dc(0)
    for k in range(L):
        den[k] = 1 / (1 - rdif[k] * alb[k])
        alb[k + 1] = rdif[k] + tdif[k] * tdif[k] * alb[k] * den[k]
        src[k + 1] = sup[k] + tdif[k] * den[k] * (src[k] + alb[k] * sdn[k])
    up = [Dc(0)] * (L + 1)
    dn = [Dc(0)] * (L + 1)
    up[L] = dn[L] * alb[L] + src[L]
    for k in range(L - 1, -1, -1):
        dn[k] = (tdif[k] * dn[k + 1] + rdif[k] * src[k] + sdn[k]) * den[k]
        up[k] = dn[k] * alb[k] + src[k]
    return up, [a + b for a, b in zip(dn, dirf)], dirf


def _unpack(x, L):
    return x[:L], x[L:2 * L], x[2 * L:3 * L], x[3 * L], x[3 * L + 1], x[3 * L + 2], x[3 * L + 3]


def values(x, L, digits=DIGITS):
    """two_stream of the packed input (tau[L], ssa[L], g[L], mu0, toa, adir, adif; binary64 words, taken exactly)."""
    with localcontext() as c:
        c.prec = digits
        up, dn, dirf = two_stream(*_unpack([Dc(float(v)) for v in x], L))
        return [float(v) for v in up + dn + dirf]


def slope(x, dx, L, h="1e-25", digits=DIGITS):
    """The directional derivative of two_stream at x along dx: a centred difference of size h in ``digits`` digits."""
    with localcontext() as c:
        c.prec = digits
        hh = Dc(h)
        xs = [Dc(float(v)) for v in x]
        ds = [Dc(float(v)) for v in dx]
        p = two_stream(*_unpack([a + hh * b for a, b in zip(xs, ds)], L))
        m = two_stream(*_unpack([a - hh * b for a, b in zip(xs, ds)], L))
        return [float((a - b) / (2 * hh)) for fp, fm in zip(p, m) for a, b in zip(fp, fm)]


def distance(x, L, j, digits=DIGITS):
    """1 - k mu0 of layer j of the packed input."""
    with localcontext() as c:
        c.prec = digits
        tau, ssa, g, mu0, *_ = _unpack([Dc(float(v)) for v in x], L)
        return float(1 - layer(tau[j], ssa[j], g[j], mu0)[5])


def identity(draws=4000, seed=3, digits=DIGITS):
    """The largest relative difference of ``layer`` and ``beam`` over the draws, per unit of 1 / |1 - k mu|."""
    rnd = random.Random(seed)
    worst = Dc(0)
    with localcontext() as c:
        c.prec = digits
        for n in range(draws):
            ts = Dc(10) ** Dc(rnd.uniform(-8, 2.5))
            w0 = Dc(rnd.uniform(1e-6, 0.999999))
            gs = Dc(rnd.uniform(0, 0.9))
            mu = Dc(rnd.uniform(0.02, 1))
            if n % 2:
                k = _k(w0, gs)[2]
                if k <= 1:
                    continue
                mu = (1 + Dc(rnd.choice([-1, 1])) * Dc(10) ** Dc(rnd.uniform(-12, -1))) / k
            r, t, _, _, _, x = layer(ts, w0, gs, mu)
            rs, tt = beam(ts, w0, gs, mu)
            scale = max(abs(r), abs(t), Dc("1e-300")) * max(Dc(1), 1 / abs(1 - x))
            worst = max(worst, max(abs(r - rs), abs(t - tt)) / scale)
    return float(worst)


ROOT = Path(__file__).resolve().parents[1]
L = 4          # layers of the test column
J = 1          # the layer put near the point
EPS = 2.220446049250313e-16
# 1 - k mu0 of layer J: outside the twin's neighbourhood (1/64), then towards the point from both sides
DISTANCES = (0.1, 1e-3, 1e-5, 1e-7, 1e-9, -1e-4, -1e-6, -1e-8)

_BODY = r'''
  R ta[MAXLAY], sa[MAXLAY], ga[MAXLAY];
  D up[MAXLAY + 1], dn[MAXLAY + 1], dir[MAXLAY + 1], Rdif[MAXLAY], Tdif[MAXLAY], sdn[MAXLAY], sup[MAXLAY];
  D alb[MAXLAY + 1], src[MAXLAY + 1], den[MAXLAY];
  for (int k = 0; k < L; ++k) { ta[k] = IN(k); sa[k] = IN(L + k); ga[k] = IN(2 * L + k); }
  sw_2stream(L, ta, sa, ga, IN(3 * L), IN(3 * L + 1), IN(3 * L + 2), IN(3 * L + 3),
             up, dn, dir, Rdif, Tdif, sdn, sup, alb, src, den);
'''
# x: tau[L], ssa[L], g[L], mu0, toa, adir, adif.  out: up[L + 1], dn[L + 1], dir[L + 1] (0 = surface)
_FWD = r'''
extern "C" __global__ void t_sw_fwd(int L, const double* x, double* out) {
#define IN(j) x[j]
''' + _BODY + r'''
  for (int k = 0; k <= L; ++k) { out[k] = up[k]; out[L + 1 + k] = dn[k]; out[2 * (L + 1) + k] = dir[k]; }
#undef IN
}
'''
_TL = r'''
extern "C" __global__ void t_sw_tl(int L, const double* x, const double* dx, double* out, double* dout) {
#define IN(j) R(x[j], dx[j])
''' + _BODY + r'''
  for (int k = 0; k <= L; ++k) {
    out[k] = up[k].v; out[L + 1 + k] = dn[k].v; out[2 * (L + 1) + k] = dir[k].v;
    dout[k] = up[k].d; dout[L + 1 + k] = dn[k].d; dout[2 * (L + 1) + k] = dir[k].d;
  }
#undef IN
}
'''
# s: adjoints of up, dn, dir.  gx: adjoints of x (the top-of-atmosphere flux is a table word: no adjoint)
_AD = r'''
extern "C" __global__ void t_sw_ad(int L, const double* x, const double* s, double* gx) {
  int mx = 0;
  double a_mu0 = 0.0, a_adir = 0.0, a_adif = 0.0;
  gad_sw_2stream_rev(0, L, x, x + L, x + 2 * L, x[3 * L], x[3 * L + 1], x[3 * L + 2], x[3 * L + 3],
                     s, s + (L + 1), s + 2 * (L + 1), gx, gx + L, gx + 2 * L, a_mu0, a_adir, a_adif, mx);
  gx[3 * L] = a_mu0; gx[3 * L + 1] = 0.0; gx[3 * L + 2] = a_adir; gx[3 * L + 3] = a_adif;
}
'''



# the taped twin of sw_2stream itself (the reverse-mode scalar through the forward's own lines), swept in the kernel
_TAPE = r'''
extern "C" __global__ void t_sw_tape(int L, const double* x, const double* s, double* gx) {
  const int t = gad::tid();
  R in[3 * MAXLAY + 4];
  double loc[3 * MAXLAY + 4];
  D up[MAXLAY + 1], dn[MAXLAY + 1], dir[MAXLAY + 1], Rdif[MAXLAY], Tdif[MAXLAY], sdn[MAXLAY], sup[MAXLAY];
  D alb[MAXLAY + 1], src[MAXLAY + 1], den[MAXLAY];
  for (int j = 0; j < 3 * L + 4; ++j) { in[j] = gad::leaf(x[j], j); loc[j] = 0.0; }
  gad_ctx.cnt[t] = 0;
  sw_2stream(L, in, in + L, in + 2 * L, in[3 * L], in[3 * L + 1], in[3 * L + 2], in[3 * L + 3],
             up, dn, dir, Rdif, Tdif, sdn, sup, alb, src, den);
  for (int k = 0; k <= L; ++k) {
    gad::seed_local(t, up[k], s[k], loc);
    gad::seed_local(t, dn[k], s[L + 1 + k], loc);
    gad::seed_local(t, dir[k], s[2 * (L + 1) + k], loc);
  }
  int mx = 0;
  gad::sweep_local(t, loc, mx);
  for (int j = 0; j < 3 * L + 4; ++j) gx[j] = loc[j];
}
'''
TAPE_CAP = 16384


def modules(cp):
    """The forward, the tangent-linear twin, the reverse twin and the taped twin, each with its test kernel
    behind it; the last entry arms the one-thread tape the taped kernel records on."""
    from woof.ad.gfs_v17.radiation import twin as tw
    base = ("-std=c++17", "-DMAXLAY=8", "-DNGPT_LW=128", "-DNGPT_SW=112", "-DGFS_FP64", "--fmad=false")
    ad = base + ("-DGPUWM_AD_NO_CONTRACTION=1", f"-I{tw._HEADERS}", f"-I{tw._HERE}")
    fwd = cp.RawModule(code=(ROOT / "woof/core/kernels/gfs_rrtmgp.cu").read_text() + _FWD, options=base)
    tl = cp.RawModule(code=tw.twin_source("tl") + _TL, options=ad)
    rev = cp.RawModule(code=tw.twin_source("ad") + _AD + _TAPE, options=ad)
    pool = dict(pa=cp.zeros(TAPE_CAP, np.int32), pb=cp.zeros(TAPE_CAP, np.int32), da=cp.zeros(TAPE_CAP),
                db=cp.zeros(TAPE_CAP), adj=cp.zeros(TAPE_CAP), cnt=cp.zeros(1, np.int32),
                overflow=cp.zeros(1, np.int32), maxcnt=cp.zeros(1, np.int32))

    def arm():
        pool["adj"][:] = 0.0
        pool["overflow"][0] = 0
        tw._set_ctx(rev, tw._ctx_bytes(pool, TAPE_CAP, 1, 0))
        return pool

    return (fwd.get_function("t_sw_fwd"), tl.get_function("t_sw_tl"), rev.get_function("t_sw_ad"),
            rev.get_function("t_sw_tape"), arm)


def case(asked, seed):
    """A 4-layer column whose layer J has 1 - k mu0 = asked (as binary64 lets it), and a direction."""
    rng = np.random.default_rng(seed)
    tau = 10.0 ** rng.uniform(-3.0, 0.3, L)
    ssa = rng.uniform(0.05, 0.6, L)
    g = rng.uniform(0.0, 0.8, L)
    ssa[J] = rng.uniform(0.05, 0.3)                              # k > 1.4 there, so mu0 < 1
    g1 = (8.0 - ssa[J] * (5.0 + 3.0 * g[J])) * 0.25
    g2 = 3.0 * (ssa[J] * (1.0 - g[J])) * 0.25
    mu0 = (1.0 - asked) / np.sqrt((g1 - g2) * (g1 + g2))
    x = np.concatenate([tau, ssa, g, [mu0, 1.3, 0.2, 0.25]])
    dx = x * rng.uniform(-1.0, 1.0, x.size)
    dx[3 * L + 1] = 0.0
    return x, dx


def measure(cp, seeds=(1, 2, 3)):
    """One row a case: the distance from the point, the tangent's error against ``slope`` (of the largest word),
    the transpose's defect for the reverse kernel and for the taped twin, whether the twin's values are the
    forward's bytes, and the forward's own value error."""
    fwd, tl, rev, tape, arm = modules(cp)
    n = 3 * (L + 1)
    rows = []
    for asked in DISTANCES:
        for seed in seeds:
            x, dx = case(asked, seed)
            s = np.random.default_rng(100 + seed).uniform(-1.0, 1.0, n)
            xg, v0, v, dv, gx = cp.asarray(x), cp.zeros(n), cp.zeros(n), cp.zeros(n), cp.zeros(x.size)
            gt = cp.zeros(x.size)
            fwd((1,), (1,), (np.int32(L), xg, v0))
            tl((1,), (1,), (np.int32(L), xg, cp.asarray(dx), v, dv))
            rev((1,), (1,), (np.int32(L), xg, cp.asarray(s), gx))
            pool = arm()
            tape((1,), (1,), (np.int32(L), xg, cp.asarray(s), gt))
            if int(pool["overflow"].get()[0]):
                raise RuntimeError("the test tape overflowed")
            v0, v, dv, gx, gt = v0.get(), v.get(), dv.get(), gx.get(), gt.get()
            ref = np.array(slope(x, dx, L))
            lhs, rhs, rht = float(s @ dv), float(gx @ dx), float(gt @ dx)
            rows.append(dict(asked=asked, seed=seed, distance=distance(x, L, J),
                             tangent_error=float(np.abs(dv - ref).max() / np.abs(ref).max()),
                             transpose=abs(lhs - rhs) / max(abs(lhs), 1e-300),
                             transpose_taped=abs(lhs - rht) / max(abs(lhs), 1e-300),
                             same_bytes=bool(np.array_equal(v0, v)),
                             value_error=float(np.abs(v0 - np.array(values(x, L))).max())))
    return rows

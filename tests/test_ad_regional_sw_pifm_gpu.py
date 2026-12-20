"""The regional adjoint differentiates the shortwave layer the forward runs (gpuwm 3.0.17).

THE BREAKAGE: since 3.0.16 the default forward solves each shortwave layer with ``rte_sw_pifm``
(``rrtmgp_rte_default.cu``: the PIFM coefficients written in h = 1 - ssa, k never floored).  The regional
adjoint's tangent-linear and adjoint of ``rrtmgp_sw_2stream_pair`` (``rrtmgp_rte_ad.cu``) still differentiated
the upstream two-stream form, k held at its binary32 floor 0.0345 and the beams clamped.  For a water-cloud
layer of single-scattering albedo 0.99999 and asymmetry 0.85 at mu 0.6, the derivative of its diffuse
reflectance by optical depth was 0.93 of the forward's at optical depth 10 and 0.45 at 40.  The window gates
and the kernel dot test held: the adjoint was the transpose of its own tangent-linear, and both were of the
other form.

Checked here in double and in the single-precision build (``--ad-grad-prec f32``):

* the layer's tangent-linear (``sw_pair_layer_dn``) against central differences of the forward's own
  ``rte_sw_pifm``, compiled in double from ``rrtmgp_rte_default.cu``;
* the pair kernel's tangent-linear and adjoint handlers against central differences of the engine's own
  shortwave solve (``rrtmgp._sw_rte``, binary32) for columns holding such clouds, and against each other
  (the dot test).
"""
from __future__ import annotations

import pathlib
import types

import numpy as np
import pytest

from conftest import requires_gpu

FAMILY = pathlib.Path(__file__).resolve().parents[1] / "woof" / "ad" / "regional" / "families" / "rrtmgp_rad"
FORWARD = pathlib.Path(__file__).resolve().parents[1] / "woof" / "core" / "kernels" / "rrtmgp_rte_default.cu"

#: (optical depth, single-scattering albedo, asymmetry, mu) of one layer, as the layer function receives them
LAYERS = [
    (10.0, 0.99999, 0.85, 0.6),      # water cloud (the two cases the breakage names)
    (40.0, 0.99999, 0.85, 0.6),
    (2.775, 0.999964, 0.4595, 0.6),  # the same cloud, optical depth 10 and 40 after delta scaling
    (11.1, 0.999964, 0.4595, 0.6),
    (120.0, 0.9999999, 0.85, 0.25),  # a deep, almost conservative deck under a low sun
    (10.0, 0.95, 0.85, 0.6),         # near-infrared cloud
    (5.0, 0.8, 0.8, 0.3),
    (0.02, 0.9999, 0.0, 0.6),        # clear air
    (0.3, 0.5, 0.0, 0.9),            # an absorbing gas layer
    (4.0, 0.5, 0.0, 1.0 / (2.0 * np.sqrt(0.5 * 0.875))),   # k mu = 1, where the beam pair has its 0/0
    (10.0, 1.0, 0.85, 0.6),          # conservative: the albedo is not varied (its derivative is one-sided)
]
NAMES = ("rdif", "tdif", "rdir", "tdir", "tnoscat")

_TL_KERNEL = r"""
extern "C" __global__ void swad_layer_tl(const double* x, double* y, int n) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= n) return;
  const DualN<4> ts = DualN<4>::var(x[5 * i], 0), ws = DualN<4>::var(x[5 * i + 1], 1);
  const DualN<4> gs = DualN<4>::var(x[5 * i + 2], 2), mu = DualN<4>::var(x[5 * i + 3], 3);
#ifdef AD_SINGLE
  DualN<4> co(x[5 * i + 4]);
  co.d[1] = -1.0;
#endif
  DualN<4> o[5];
  sw_pair_layer_dn<4>(ts, ws, gs, mu, o[0], o[1], o[2], o[3], o[4] SW_CO_ARG);
  for (int k = 0; k < 5; ++k) {
    y[25 * i + 5 * k] = o[k].v;
    for (int j = 0; j < 4; ++j) y[25 * i + 5 * k + 1 + j] = o[k].d[j];
  }
}
"""

_FWD_KERNEL = r"""
extern "C" __global__ void swad_layer_forward(const double* x, double* y, int n) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= n) return;
  double R, Tr, r, t, b;
  rte_sw_pifm<double>(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3], R, Tr, r, t, b);
  y[5 * i] = R; y[5 * i + 1] = Tr; y[5 * i + 2] = r; y[5 * i + 3] = t; y[5 * i + 4] = b;
}
"""


def _forward_pifm_source() -> str:
    """The forward's ``rte_sw_pifm`` template, word for word from the unit a default forecast compiles."""
    text = FORWARD.read_text(encoding="utf-8")
    start = text.index("template<class T>\n__device__ __forceinline__ void rte_sw_pifm(")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


def _forward_layers(x: np.ndarray) -> np.ndarray:
    """rte_sw_pifm<double> at each row (tau, ssa, g, mu) of ``x``: (n, 5)."""
    import cupy as cp
    mod = cp.RawModule(code=_forward_pifm_source() + _FWD_KERNEL, options=("-std=c++17", "--fmad=false"))
    fn = mod.get_function("swad_layer_forward")
    xd = cp.asarray(np.ascontiguousarray(x, dtype=np.float64))
    n = x.shape[0]
    y = cp.zeros((n, 5), dtype=cp.float64)
    fn(((n + 63) // 64,), (64,), (xd, y, np.int32(n)))
    return cp.asnumpy(y)


def _central(x: np.ndarray, var: int, step: np.ndarray) -> np.ndarray:
    """d(outputs)/d(x[:, var]) by central differences of the forward, Richardson-extrapolated (fourth order)."""
    def diff(h):
        up, dn = x.copy(), x.copy()
        up[:, var] += h
        dn[:, var] -= h
        return (_forward_layers(up) - _forward_layers(dn)) / (2.0 * h)[:, None]
    return (4.0 * diff(step / 2.0) - diff(step)) / 3.0


def _layer_tangents(real: str, x: np.ndarray) -> np.ndarray:
    """sw_pair_layer_dn<4> of the regional adjoint at each row of ``x``, in ``real``: (n, 5 outputs, 1 + 4)."""
    import cupy as cp
    from woof.ad.regional import precision
    src = (FAMILY / "rrtmgp_rte_ad.cu").read_text(encoding="utf-8") + _TL_KERNEL
    opts = ("-std=c++17", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1", "-DRRTMGP_MAX_LAYERS=128")
    with precision.use(real):
        code = precision.unit_source(src, name="rrtmgp_rte_ad.cu")
        opts += () if real == "f64" else precision.SINGLE_OPTIONS
        dtype = precision.W.dtype
    mod = cp.RawModule(code=code, options=opts)
    fn = mod.get_function("swad_layer_tl")
    n = x.shape[0]
    xin = np.empty((n, 5))
    xin[:, :4] = x
    xin[:, 4] = 1.0 - x[:, 1]                     # the co-albedo the single build carries beside the albedo
    xd = cp.asarray(xin.astype(dtype))
    y = cp.zeros((n, 25), dtype=dtype)
    fn(((n + 63) // 64,), (64,), (xd, y, np.int32(n)))
    return cp.asnumpy(y).astype(np.float64).reshape(n, 5, 5)


def _layer_report(real: str) -> dict:
    x = np.array(LAYERS, dtype=np.float64)
    if real == "f32":
        x = x.astype(np.float32).astype(np.float64)   # the forward is differenced where the single build is
    tl = _layer_tangents(real, x)
    value = _forward_layers(x)
    whole = x[:, 1] >= 1.0
    steps = {0: 1e-4 * x[:, 0], 1: np.where(whole, 1e-6, 1e-3 * np.minimum(1.0 - x[:, 1], x[:, 1])),
             2: 1e-4 * np.maximum(x[:, 2], 0.1), 3: 1e-4 * x[:, 3]}
    fd = np.stack([_central(x, v, s) for v, s in steps.items()], axis=-1)
    fd[whole, :, 1] = 0.0                              # not judged: an albedo of 1 is varied only downwards
    return {"x": x, "value": value, "tl": tl, "fd": fd}


def _layer_misses(rep: dict) -> list[str]:
    """Rows whose value or derivative is not the forward's: each derivative is judged against the largest
    derivative of the same output by the same input over all rows (its scale), within ``tol`` of that scale,
    and within ``tol`` of its own size."""
    x, value, tl, fd, tol = rep["x"], rep["value"], rep["tl"], rep["fd"], rep["tol"]
    out = []
    for i, row in enumerate(x):
        for k, name in enumerate(NAMES):
            if abs(tl[i, k, 0] - value[i, k]) > tol["value"] * max(abs(value[i, k]), 1e-6):
                out.append(f"layer {tuple(row)} {name}: value {tl[i, k, 0]!r} against the forward's {value[i, k]!r}")
            for v, var in enumerate(("tau", "ssa", "g", "mu")):
                if var == "ssa" and row[1] >= 1.0:
                    continue
                scale = np.max(np.abs(fd[:, k, v]))
                err = abs(tl[i, k, 1 + v] - fd[i, k, v])
                if err > tol["derivative"] * max(abs(fd[i, k, v]), 1e-3 * scale):
                    out.append(f"layer {tuple(row)} d{name}/d{var}: {tl[i, k, 1 + v]!r} against the forward's "
                               f"{fd[i, k, v]!r} (ratio {tl[i, k, 1 + v] / fd[i, k, v] if fd[i, k, v] else np.inf:.4f})")
    return out


@requires_gpu
@pytest.mark.parametrize("real,tol", [
    ("f64", {"value": 1e-12, "derivative": 1e-6}),
    ("f32", {"value": 1e-5, "derivative": 2e-3}),
], ids=["double", "single"])
def test_the_layer_derivative_is_the_forwards_own_layer(real, tol):
    rep = _layer_report(real)
    rep["tol"] = tol
    for i, row in enumerate(rep["x"]):
        ratio = rep["tl"][i, 0, 1] / rep["fd"][i, 0, 0] if rep["fd"][i, 0, 0] else np.nan
        print(f"{real} layer {tuple(float(v) for v in row)}: drdif/dtau {rep['tl'][i, 0, 1]:.9g} against the "
              f"forward's {rep['fd'][i, 0, 0]:.9g} (ratio {ratio:.6f})")
    misses = _layer_misses(rep)
    assert not misses, "\n".join(misses[:20])
    # the breakage's own numbers: the diffuse reflectance's derivative by optical depth in the water cloud
    for i in (0, 1):
        assert abs(rep["tl"][i, 0, 1] / rep["fd"][i, 0, 0] - 1.0) < tol["derivative"]


# ---- the pair kernel: handlers against the engine's own solve -----------------------------------------------

NLAY = 50
CLOUD = 8          # the cloud layer (bottom-to-top, as the pair kernel's layout)
INC = 800.0
#: per column: (cloud optical depth, its single-scattering albedo, its asymmetry); 0.2775 is 1 - 0.85^2 * 0.99999,
#: so the first two cloud layers reach the layer solver at optical depth 10 and 40 after delta scaling
COLUMNS = [(10.0 / 0.2775, 0.99999, 0.85), (40.0 / 0.2775, 0.99999, 0.85), (0.0, 0.99999, 0.85),
           (20.0, 0.95, 0.85)]


def _inputs():
    ncol = len(COLUMNS)
    tau = np.full((ncol, NLAY, 1), 0.005, np.float32)
    ssa = np.full((ncol, NLAY, 1), 0.9999, np.float32)
    mu0 = np.full((ncol, NLAY), 0.6, np.float32)
    alb = np.full((ncol, 1), 0.15, np.float32)
    inc = np.full((ncol, 1), INC, np.float32)
    ct = np.zeros((ncol, NLAY, 1), np.float32)
    cs = np.zeros((ncol, NLAY, 1), np.float32)
    cg = np.zeros((ncol, NLAY, 1), np.float32)
    for c, (t, w, g) in enumerate(COLUMNS):
        ct[c, CLOUD, 0], cs[c, CLOUD, 0], cg[c, CLOUD, 0] = t, w, g
    return {0: tau, 1: ssa, 2: mu0, 3: alb, 4: alb.copy(), 5: inc, 16: ct, 17: cs, 18: cg}


def _engine(x: dict) -> dict:
    """The engine's shortwave solve of the default unit (binary32), all-sky and clear-sky: outputs 6 to 10."""
    import cupy as cp
    from woof.core import rrtmgp
    tables = types.SimpleNamespace(ngpt=1, nband=1, to_device=lambda: types.SimpleNamespace(
        gpoint_bands=cp.zeros(1, dtype=cp.int32)))
    d = {i: cp.asarray(a) for i, a in x.items()}
    fused = rrtmgp.FusedCloudOptics(tables=tables, cloud=rrtmgp.CloudOpticsResult(d[16], d[17], d[18]), mask=None)
    flux, clear = rrtmgp._sw_rte(d[0], d[1], None, d[2], d[3], d[4], d[5], top_at_1=False, out=None,
                                 fused_cloud=fused, with_clear=True)
    outs = {6: flux.flux_up, 7: flux.flux_dn, 8: flux.flux_dir, 9: clear.flux_up, 10: clear.flux_dn}
    return {o: cp.asnumpy(a).astype(np.float64) for o, a in outs.items()}


def _pre_args(x: dict) -> tuple:
    import cupy as cp
    d = {i: cp.asarray(a) for i, a in x.items()}
    ncol = d[0].shape[0]
    flux = [cp.zeros((ncol, NLAY + 1), cp.float32) for _ in range(5)]
    return (d[0], d[1], d[2], d[3], d[4], d[5], *flux, ncol, NLAY, 1, 0, 1, d[16], d[17], d[18],
            cp.zeros(1, cp.int32), d[0], 1, 0, np.float32(0.0))


#: the words of each output the forward writes: every level of the all-sky fluxes, the top and the surface of the
#: clear-sky ones
def _written(o: int) -> np.ndarray:
    m = np.ones(NLAY + 1, bool)
    if o in (9, 10):
        m[1:NLAY] = False
    return m


def _weights(seed=5) -> dict:
    rng = np.random.default_rng(seed)
    return {o: rng.uniform(0.5, 1.5, (len(COLUMNS), NLAY + 1)) * _written(o) for o in (6, 7, 8, 9, 10)}


def _per_column(w: dict, out: dict) -> np.ndarray:
    return sum(np.sum(w[o] * out[o], axis=1) for o in w)


def _directions(x: dict) -> dict:
    """name -> (input index, the float32 values a step up and down, the realized half step).  The cloud's three move
    its own layer only; the gas optical depth moves every other layer (in the cloud layer its share of the absorption
    is a tenth of one binary32 unit of the combined albedo there, which the engine's differences cannot resolve);
    mu0 moves every layer."""
    out = {}
    for name, i, rel in (("cloud tau", 16, 1e-2), ("cloud ssa", 17, None), ("cloud g", 18, 1e-3),
                         ("gas tau", 0, 0.5), ("mu0", 2, 1e-3)):
        a = x[i].astype(np.float64)
        step = np.zeros_like(a)
        if i == 2:
            step[...] = rel * a
        elif i == 17:
            step[:, CLOUD] = 0.1 * (1.0 - a[:, CLOUD])
        elif i == 0:
            step[...] = rel * a
            step[:, CLOUD] = 0.0
        else:
            step[:, CLOUD] = rel * a[:, CLOUD]
        up, dn = (a + step).astype(np.float32), (a - step).astype(np.float32)
        out[name] = (i, up, dn, (up.astype(np.float64) - dn.astype(np.float64)) / 2.0)
    return out


def _pair_report(real: str) -> dict:
    import cupy as cp
    from woof.ad.regional import precision
    from woof.ad.regional.families.rrtmgp_rad import handlers as H
    x = _inputs()
    w = _weights()
    rows = {}
    with precision.use(real):
        dtype = precision.W.dtype
        pre = _pre_args(x)
        grads = {i: cp.zeros(x[i].shape, dtype=dtype) for i in x}
        H.HANDLERS["rrtmgp_sw_2stream_pair"]({}, pre, {o: cp.asarray(v, dtype=dtype) for o, v in w.items()}, grads)
        grads = {i: cp.asnumpy(g).astype(np.float64) for i, g in grads.items()}
        for name, (i, up, dn, half) in _directions(x).items():
            tl = H.JVP_HANDLERS["rrtmgp_sw_2stream_pair"]({}, pre, {i: cp.asarray(half, dtype=dtype)})
            tl = {o: cp.asnumpy(tl[o]).astype(np.float64) for o in w}
            xu, xd = dict(x), dict(x)
            xu[i], xd[i] = up, dn
            fd = (_per_column(w, _engine(xu)) - _per_column(w, _engine(xd))) / 2.0
            lin = _per_column(w, tl)
            adj = np.sum((grads[i] * half).reshape(len(COLUMNS), -1), axis=1)
            rows[name] = {"fd": fd, "tl": lin, "adjoint": adj}
        # the dot test on every float input at once, white noise at each input's spread
        rng = np.random.default_rng(7)
        dx = {i: rng.standard_normal(a.shape) * (float(np.std(a)) or float(np.max(np.abs(a))) or 1.0)
              for i, a in x.items()}
        tl = H.JVP_HANDLERS["rrtmgp_sw_2stream_pair"]({}, pre, {i: cp.asarray(v, dtype=dtype) for i, v in dx.items()})
        terms_tl = [w[o] * cp.asnumpy(tl[o]).astype(np.float64) for o in w]
        terms_ad = [grads[i] * dx[i] for i in dx]
    return {"rows": rows, "dot": (float(sum(t.sum() for t in terms_tl)), float(sum(t.sum() for t in terms_ad)),
                                  float(sum(np.abs(t).sum() for t in terms_tl + terms_ad)))}


@requires_gpu
@pytest.mark.parametrize("real", ["f64", "f32"], ids=["double", "single"])
def test_the_pair_kernels_tangent_and_adjoint_are_the_engines_own_derivative(real, monkeypatch):
    import woof.wrf_exact as exact
    from woof.ad.regional import gates
    monkeypatch.setattr(exact, "ENABLED", False)
    rep = _pair_report(real)
    bad = []
    for name, r in rep["rows"].items():
        for c, (t, wc, g) in enumerate(COLUMNS):
            fd, tl, ad = r["fd"][c], r["tl"][c], r["adjoint"][c]
            print(f"{real} column {c} {name}: difference {fd:.7g} tangent-linear {tl:.7g} adjoint {ad:.7g}"
                  + (f" ratio {tl / fd:.5f}" if fd else ""))
            if name.startswith("cloud") and t == 0.0:
                assert tl == 0.0 and ad == 0.0 and fd == 0.0, (name, c, fd, tl, ad)
                continue
            # binary32 differences of the engine: 1 % holds them; the upstream form missed by 6 to 36 %
            for side, v in (("tangent-linear", tl), ("adjoint", ad)):
                if not abs(v - fd) <= 1e-2 * abs(fd):
                    bad.append(f"column {c} (cloud tau {t:.4g}, ssa {wc}, g {g}) {name}: {side} {v:.6g} against "
                               f"the engine's central difference {fd:.6g} (ratio {v / fd if fd else np.inf:.4f})")
    assert not bad, "\n".join(bad)
    lhs, rhs, terms = rep["dot"]
    row = gates.kernel_dot_test(lhs, rhs, terms, real)
    print(f"{real} dot test: <TL dx, w> {lhs!r} <dx, AD w> {rhs!r} relative {row.get('relative')!r} "
          f"roundings {row['roundings_of_abs_terms']!r} held by {row['held_by']}")
    assert row["holds"], row

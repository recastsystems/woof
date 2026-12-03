"""Correct-mode TP7: TEMPO's depletion limiters close every collection they cut (GPU tier).

THE BREAKAGE THIS PREVENTS: upstream TEMPO's check_over_depletion (v3.0.3 and v3.2.5 alike) scales only the part
of a collection that drains the limited species.  Below freezing the rain-snow collection is three parts that sum
to zero (prr_rcs, prs_rcs, prg_rcs) and the rain limiter scaled only prr_rcs, the snow limiter only prs_rcs; the
ice and rain limiters each scaled one addend of the rain-ice graupel gain prg_rci = pri_rci + prr_rci.  Each call
the limiters acted, the column gained water (36.8 kg m-2 in one column of a T127 tempo_edmf call, 26 Nov 2026).

What is measured: randomised mixed-phase levels below freezing, the process rates drawn with the relations the
production sets (the rain-snow triplet sums to zero, prg_rci = pri_rci + prr_rci, rain-graupel and rain-hail
pairs opposite), sized so every limiter acts on some levels.  check_over_depletion then sum_tendencies run as
the column runs them, in the strict text (binary64 rates) and the fast text (binary32), both generations.  Per
level the water tendencies must sum to zero and the heating must equal the latent heat of the phase changes
(tten / ocp = lvap (qc + qr)' + lsub (qi + qs + qg + qh)').  The upstream text fails both on the levels where
a limiter cut a collection; TP7 holds both to rounding.
"""
import re

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

from woof.hex.mpasphys.rrfs import tempo_v303 as t303
from woof.hex.mpasphys.rrfs import tempo_v325 as t325

NZ = 8
SCALARS = {"eps": 1.0e-15, "t0": 273.15, "lsub": 2.834e6, "lfus": 3.337e5, "meters3_to_liters": 1.0e3,
           "r1": 1.0e-12, "nrhg": 9.0, "rho_i": 890.0}
RHO_G = np.linspace(50.0, 800.0, 9)
LEVEL_FIELDS = ("rho", "temp", "qvsi", "qv", "rc", "ri", "rr", "rs", "rg", "rh", "lvap", "ocp")
TEN = ("qvten", "qcten", "qrten", "qiten", "qsten", "qgten", "qhten", "tten")
RATES = ("pri_inu", "pri_ide", "prs_ide", "prs_sde", "prg_gde", "pri_iha", "prh_hde",
         "prr_wau", "pri_wfz", "prr_rcw", "prs_scw", "prg_scw", "prg_gcw", "prh_hcw",
         "prs_iau", "prs_sci", "pri_rci", "prr_rci", "prg_rci",
         "prg_rfz", "pri_rfz", "prr_rcg", "prg_rcg", "prr_rch", "prh_rch",
         "prr_rcs", "prs_rcs", "prg_rcs", "prs_ihm", "prg_ihm")


def _harness(source, v325):
    fields = set(re.findall(r"TT\((\w+)\)", source[source.index("#define TEMPO_TEND_FIELDS(TT)"):
                                                     source.index("struct TempoTend")]))
    rates = [r for r in RATES if r in fields]
    const = "__constant__ TempoScalarsF tempo_k" in source
    names = list(SCALARS) + ["rho_g"]
    lay = []
    for i, n in enumerate(names):
        if const and n != "rho_g":
            lay.append(f"  out[{3*i}]=1; out[{3*i+1}]=(long long)((const char*)&tempo_k.{n} - (const char*)&tempo_k);"
                       f" out[{3*i+2}]=sizeof(tempo_k.{n});")
        else:
            lay.append(f"  out[{3*i}]=0; out[{3*i+1}]=(long long)((const char*)&L->{n}[0] - (const char*)L);"
                       f" out[{3*i+2}]=sizeof(L->{n}[0]);")
    sets = "\n".join(f"    T.{r}[k] = rates[((long long)c*{len(rates)}+{j})*{NZ}+(k-1)];" for j, r in enumerate(rates))
    hail_args = ", l_qh, v[9]" if v325 else ""
    hail_ten = ", ten[6]" if v325 else ""
    code = f"""
extern "C" __global__ void tp7_layout(const TempoBlob* L, long long* out) {{
{chr(10).join(lay)}
  out[{3*len(names)}] = sizeof(TempoBlob);
}}
extern "C" __global__ void tp7_case(const TempoBlob* blob, float dt, int ncase, const float* lev,
                                    const double* rates, float* out) {{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncase) return;
  TempoParams P={{blob}};
  TempoCtx C{{}};
  C.global_dt = dt; C.global_inverse_dt = 1.0f / dt;
  float v[{len(LEVEL_FIELDS)}][TEMPO_NZP];
  bool l_qc[TEMPO_NZP], l_qi[TEMPO_NZP], l_qr[TEMPO_NZP], l_qs[TEMPO_NZP], l_qg[TEMPO_NZP], l_qh[TEMPO_NZP];
  int idx[TEMPO_NZP];
  float ten[{len(TEN)}][TEMPO_NZP];
  float ncten[TEMPO_NZP], niten[TEMPO_NZP], nrten[TEMPO_NZP], ngten[TEMPO_NZP], qbten[TEMPO_NZP];
  TempoTend T;
  for (int k = 0; k < TEMPO_NZP; ++k) {{
    for (int j = 0; j < {len(LEVEL_FIELDS)}; ++j) v[j][k] = 0.0f;
    for (int j = 0; j < {len(TEN)}; ++j) ten[j][k] = 0.0f;
    ncten[k] = niten[k] = nrten[k] = ngten[k] = qbten[k] = 0.0f;
    l_qc[k] = l_qi[k] = l_qr[k] = l_qs[k] = l_qg[k] = l_qh[k] = false; idx[k] = 9;
  }}
  {{ char* t = (char*)&T; for (unsigned long long b = 0; b < sizeof(TempoTend); ++b) t[b] = 0; }}
  for (int k = 1; k <= {NZ}; ++k) {{
    for (int j = 0; j < {len(LEVEL_FIELDS)}; ++j) v[j][k] = lev[((long long)c*{len(LEVEL_FIELDS)}+j)*{NZ}+(k-1)];
    l_qc[k] = v[4][k] > 0.0f; l_qi[k] = v[5][k] > 0.0f; l_qr[k] = v[6][k] > 0.0f;
    l_qs[k] = v[7][k] > 0.0f; l_qg[k] = v[8][k] > 0.0f; l_qh[k] = v[9][k] > 0.0f;
{sets}
  }}
  check_over_depletion(P, C, {NZ}, v[0], v[1], v[2], v[3], l_qc, v[4], l_qi, v[5], l_qr, v[6], l_qs, v[7],
                       l_qg, v[8]{hail_args}, T);
  sum_tendencies(P, {NZ}, v[0], v[1], idx, v[10], v[11], T, ten[7], ten[0], ten[1], ncten, ten[3], niten,
                 ten[4], ten[2], nrten, ten[5], ngten, qbten{hail_ten});
  for (int k = 1; k <= {NZ}; ++k)
    for (int j = 0; j < {len(TEN)}; ++j) out[((long long)c*{len(TEN)}+j)*{NZ}+(k-1)] = ten[j][k];
}}
"""
    return code, rates


def _maths():
    from woof.hex.mpasphys.resources_build import _vendored_maths, tempo_maths
    return tempo_maths(_vendored_maths())


def _cases(rates, n, seed, v325):
    """Below-freezing levels with the production's relations, sized so the limiters act.

    v3.0.3 books no freezing heat for rain-graupel collection (v3.2.0 #48 added it), so its cases carry none:
    that is a separate upstream change, not the limiter's."""
    g = np.random.default_rng(seed)
    shape = (n, NZ)
    rho = g.uniform(0.5, 1.1, shape)
    temp = g.uniform(250.0, 272.5, shape)
    qvsi = g.uniform(1e-4, 3e-3, shape)
    qv = qvsi * g.uniform(0.8, 1.2, shape)
    dt = 150.0

    def mass():  # kg m-3, present on about 85 % of levels
        return np.where(g.random(shape) < 0.85, 10 ** g.uniform(-6.5, -2.5, shape), 0.0)
    rc, ri, rr, rs, rg, rh = (mass() for _ in range(6))

    def rate(m):  # a loss of a few times what the species holds per step, often more than it holds
        return m / dt * 10 ** g.uniform(-1.5, 0.7, shape)
    R = {}
    for name, m in (("pri_inu", qvsi * rho), ("pri_iha", qvsi * rho)):
        R[name] = rate(m) * 0.1
    for name, m in (("pri_ide", ri), ("prs_ide", rs), ("prs_sde", rs), ("prg_gde", rg), ("prh_hde", rh)):
        R[name] = rate(m) * np.where(g.random(shape) < 0.5, 1.0, -1.0)
    for name in ("prr_wau", "pri_wfz", "prr_rcw", "prs_scw", "prg_scw", "prg_gcw", "prh_hcw"):
        R[name] = rate(rc) / 3
    for name in ("prs_iau", "prs_sci"):
        R[name] = rate(ri) / 3
    R["pri_rci"] = rate(ri) / 2
    R["prr_rci"] = rate(rr) / 3
    R["prg_rci"] = R["pri_rci"] + R["prr_rci"]
    R["prg_rfz"], R["pri_rfz"] = rate(rr) / 3, rate(rr) / 6
    R["prg_rcg"] = rate(rr) / 3 if v325 else np.zeros(shape)
    R["prr_rcg"] = -R["prg_rcg"]
    R["prh_rch"] = rate(rr) / 4
    R["prr_rch"] = -R["prh_rch"]
    a, b, c_, d = (rate(rr) / 4 for _ in range(4))
    e, f = rate(rs) / 2, rate(rs) / 2
    R["prr_rcs"] = -(a + b + c_ + d)
    R["prs_rcs"] = a + b - e - f
    R["prg_rcs"] = c_ + d + e + f
    R["prs_ihm"], R["prg_ihm"] = rate(rs) * 0.01, rate(rg) * 0.01
    lvap = 2.5e6 + (2106.0 - 4218.0) * (temp - 273.15)
    ocp = 1.0 / (1004.0 * (1.0 + 0.887 * qv))
    lev = np.stack([rho, temp, qvsi, qv, rc, ri, rr, rs, rg, rh, lvap, ocp], axis=1).astype(np.float32)
    rr_ = np.stack([R[r] for r in rates], axis=1).astype(np.float64)
    return lev, rr_, dt


def _run(module, rates, lev, rate_arr, dt):
    n = lev.shape[0]
    names = list(SCALARS) + ["rho_g"]
    lay = cp.zeros(3 * len(names) + 1, dtype=cp.int64)
    module.get_function("tp7_layout")((1,), (1,), (np.uint64(0), lay))
    lay = cp.asnumpy(lay)
    blob = cp.zeros(int(lay[-1]) // 8 + 1, dtype=cp.float64)
    raw = blob.view(cp.uint8)
    for i, name in enumerate(names):
        is_const, off, size = (int(x) for x in lay[3 * i:3 * i + 3])
        vals = RHO_G if name == "rho_g" else np.array([SCALARS[name]])
        data = np.asarray(vals, dtype=np.float64 if size == 8 else np.float32).view(np.uint8)
        if is_const:
            ptr = module.get_global("tempo_k")
            (ptr + off).copy_from_host(data.ctypes.data, data.nbytes)
        else:
            raw[off:off + data.nbytes] = cp.asarray(data)
    out = cp.zeros((n, len(TEN), NZ), dtype=cp.float32)
    module.get_function("tp7_case")(((n + 63) // 64,), (64,), (blob, np.float32(dt), np.int32(n),
                                                              cp.asarray(lev), cp.asarray(rate_arr), out))
    cp.cuda.Device().synchronize()
    return cp.asnumpy(out).astype(np.float64), lev.astype(np.float64)


def _residuals(ten, lev):
    qv, qc, qr, qi, qs, qg, qh, tt = (ten[:, j] for j in range(len(TEN)))
    water = qv + qc + qr + qi + qs + qg + qh
    scale = np.abs(ten[:, :7]).sum(axis=1) + 1e-30
    lvap, ocp = lev[:, 10], lev[:, 11]
    latent = lvap * (qc + qr) + 2.834e6 * (qi + qs + qg + qh)
    heat = tt / ocp
    escale = 2.834e6 * scale
    return water / scale, (heat - latent) / escale


@pytest.mark.parametrize("numerics", ["strict", "fast", "mixed"])
@pytest.mark.parametrize("mod", [t303, t325], ids=["v303", "v325"])
def test_tp7_closes_water_and_heat_of_every_limited_collection(mod, numerics, monkeypatch):
    from cupy.cuda import compiler
    from woof.hex import numerics as hexnum
    if numerics == "mixed":
        # config_tempo_math=mixed: the fast column with its binary64 guardrails (rrfs/tempo_math).
        from woof.hex.mpasphys.rrfs import tempo_math
        monkeypatch.setattr(tempo_math, "mixed_selected", lambda: True)
        numerics = "fast"
    maths = _maths()
    lev, rate_arr, dt = None, None, None
    results = {}
    for corrections in ((), ("TP7",)):
        src = mod.cuda_source(maths, max_levels=NZ, numerics=numerics, corrections=corrections)
        code, rates = _harness(src, mod is t325)
        if lev is None:
            lev, rate_arr, dt = _cases(rates, 4096, 20261126, mod is t325)
        options = tuple(o for o in hexnum.options(mod.COMPILE_OPTIONS, numerics=numerics))
        module = cp.RawModule(code=src + code, options=options, name_expressions=None)
        ten, levd = _run(module, rates, lev, rate_arr, dt)
        results[corrections] = _residuals(ten, levd)
    up_w, up_e = results[()]
    tp_w, tp_e = results[("TP7",)]
    tol = 1e-5
    # The upstream text makes or loses water wherever a limiter cut one part of a collection.
    assert (np.abs(up_w) > 1e-3).sum() > 100, np.abs(up_w).max()
    assert (np.abs(up_e) > 1e-3).sum() > 100, np.abs(up_e).max()
    # TP7: every level closes to rounding, water and heat.
    assert np.abs(tp_w).max() < tol, np.abs(tp_w).max()
    assert np.abs(tp_e).max() < tol, np.abs(tp_e).max()

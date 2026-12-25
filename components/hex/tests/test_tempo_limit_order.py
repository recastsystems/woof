"""Correct-mode TP12: TEMPO's depletion limits leave no species below zero and make no water, whatever the mix and the step.

THE BREAKAGE THIS PREVENTS: a limit counted a gain that a later limit took back.  Just above 0 C in dry air rain counted
the graupel it sweeps up and melts, graupel (subliming as well) was cut afterwards, and rain ended below zero, which the
floors behind the limits turn into water made from nothing: 0.35 g/kg in one level by a 120 s step, 0.8 g/kg by 300 s,
the steps of coarse meshes.  Below 0 C graupel counted rain that rain's own limit had already cut.

check_over_depletion and sum_tendencies of the column's own text, both versions, strict and fast, run on the CPU through
cuda_on_host.h: the two smallest mixes that broke the old order, then random levels with every rate the process functions
can leave, at steps of 20 to 600 s.
"""
import ctypes as ct
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpasphys.resources_build import _vendored_maths, tempo_maths
from woof.hex.mpasphys.rrfs import tempo_v303 as t303, tempo_v325 as t325

NZ = 8
STEPS = (20.0, 40.0, 60.0, 90.0, 120.0, 300.0, 360.0, 600.0)
SCALARS = {"eps": 1.0e-15, "t0": 273.15, "lsub": 2.834e6, "lfus": 3.337e5, "meters3_to_liters": 1.0e3, "r1": 1.0e-12,
           "nrhg": 9.0, "rho_i": 890.0, "xm0i": 1.0e-12}
RHO_G = np.array([50.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0])
LEVEL = ("rho", "temp", "qvsi", "qv", "rc", "ri", "rr", "rs", "rg", "rh", "lvap", "ocp")
TEN = ("tten", "qvten", "qcten", "ncten", "qiten", "niten", "qsten", "qrten", "nrten", "qgten", "ngten", "qbten", "qhten")
MASS = {"qcten": "rc", "qiten": "ri", "qrten": "rr", "qsten": "rs", "qgten": "rg", "qhten": "rh"}
#: number or volume of a process -> the mass rates it goes with.  Left whole on purpose: crystals formed on nuclei,
#: droplets that freeze, and the crystals leaving ice that sublimes or turns to snow.
IN_STEP = {"png_gde": "prg_gde", "pnr_wau": "prr_wau", "png_scw": "prg_scw", "pbg_scw": "prg_scw", "pbg_gcw": "prg_gcw",
           "pni_rci": "pri_rci", "pnr_rci": "prr_rci", "png_rci": "prr_rci", "pbg_rci": "prg_rci", "pnr_rcs": "prr_rcs",
           "png_rcs": "prr_rcs", "pbg_rcs": "prg_rcs", "pnr_rcg": "prr_rcg", "png_rcg": "prg_rcg", "pbg_rcg": "prg_rcg",
           "pnr_rfz": "prg_rfz", "png_rfz": "prg_rfz", "pbg_rfz": "prg_rfz", "pni_rfz": "pri_rfz", "pnr_sml": "prr_sml",
           "pnr_gml": "prr_gml", "pbg_gml": "prr_gml", "pnr_hml": "prr_hml", "pnr_rch": "prr_rch", "pni_ihm": "pri_ihm"}


def _harness(source, v325):
    fields = re.findall(r"TT\((\w+)\)", source[source.index("#define TEMPO_TEND_FIELDS(TT)"):source.index("struct TempoTend")])
    fields = [f for f in fields if f != "TT"]
    const = "__constant__ TempoScalarsF tempo_k" in source
    names = list(SCALARS) + ["rho_g"]
    lay = []
    for i, n in enumerate(names):
        base, at = ("&tempo_k.%s" % n, "&tempo_k") if const and n != "rho_g" else ("&L->%s[0]" % n, "L")
        size = "tempo_k.%s" % n if const and n != "rho_g" else "L->%s[0]" % n
        lay.append(f"out[{3*i}]={int(const and n != 'rho_g')}; out[{3*i+1}]=(long long)((const char*){base}-(const char*){at}); out[{3*i+2}]=sizeof({size});")
    load = "\n".join(f"    T.{r}[k] = rates[((long long)c*{len(fields)}+{j})*{NZ}+(k-1)];" for j, r in enumerate(fields))
    keep = "\n".join(f"    rates[((long long)c*{len(fields)}+{j})*{NZ}+(k-1)] = T.{r}[k];" for j, r in enumerate(fields))
    hail, hail_ten = (", l_q[5], v[9]", ", ten[12]") if v325 else ("", "")
    order = ", ".join(f"ten[{i}]" for i in range(12))
    return f"""
extern "C" __global__ void tp12_layout(const TempoBlob* L, long long* out) {{
{chr(10).join(lay)}
  out[{3*len(names)}] = sizeof(TempoBlob);
}}
extern "C" __global__ void tp12_case(const TempoBlob* blob, const float* dt, int ncase, const float* lev, double* rates, float* out) {{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncase) return;
  TempoParams P={{blob}};
  TempoCtx C{{}};
  C.global_dt = dt[c]; C.global_inverse_dt = 1.0f / dt[c];
  static float v[{len(LEVEL)}][TEMPO_NZP], ten[13][TEMPO_NZP];
  static bool l_q[6][TEMPO_NZP];
  static int idx[TEMPO_NZP];
  static TempoTend T;
  memset(&T, 0, sizeof(T)); memset(v, 0, sizeof(v)); memset(ten, 0, sizeof(ten)); memset(l_q, 0, sizeof(l_q));
  for (int k = 0; k < TEMPO_NZP; ++k) idx[k] = 5;
  for (int k = 1; k <= {NZ}; ++k) {{
    for (int j = 0; j < {len(LEVEL)}; ++j) v[j][k] = lev[((long long)c*{len(LEVEL)}+j)*{NZ}+(k-1)];
    for (int j = 0; j < 6; ++j) l_q[j][k] = v[4+j][k] > 1.0e-12f;
{load}
  }}
  check_over_depletion(P, C, {NZ}, v[0], v[1], v[2], v[3], l_q[0], v[4], l_q[1], v[5], l_q[2], v[6], l_q[3], v[7],
                       l_q[4], v[8]{hail}, T);
  sum_tendencies(P, {NZ}, v[0], v[1], idx, v[10], v[11], T, {order}{hail_ten});
  for (int k = 1; k <= {NZ}; ++k) {{
    for (int j = 0; j < 13; ++j) out[((long long)c*13+j)*{NZ}+(k-1)] = ten[j][k];
{keep}
  }}
}}
""", fields


def _run(source, fields, lev, rates, dt, work):
    """(tendencies, rates behind the limits) of the text on the levels."""
    compiler = shutil.which("c++") or pytest.skip("host C++ compiler unavailable")
    const = "__constant__ TempoScalarsF tempo_k" in source
    if const:
        source += '\nextern "C" void tp_const(const char* d,long long at,long long n){memcpy((char*)&tempo_k+at,d,n);}\n'
    text = work / "limits.cu"
    library = work / f"limits{len(list(work.iterdir()))}.so"
    text.write_text(source)
    subprocess.run([compiler, "-std=c++17", "-O0", "-fPIC", "-shared", "-w", "-include",
                    str(Path(__file__).with_name("cuda_on_host.h")), "-x", "c++", str(text), "-o", str(library)], check=True)
    loaded = ct.CDLL(str(library))
    p = lambda a: a.ctypes.data_as(ct.c_void_p)
    names = list(SCALARS) + ["rho_g"]
    lay = np.zeros(3 * len(names) + 1, np.int64)
    loaded.tp12_layout(None, p(lay))
    blob = np.zeros(int(lay[-1]) // 8 + 1)
    for i, name in enumerate(names):
        is_const, at, size = (int(x) for x in lay[3 * i:3 * i + 3])
        data = np.asarray(RHO_G if name == "rho_g" else [SCALARS[name]], dtype=np.float64 if size == 8 else np.float32)
        if is_const:
            loaded.tp_const(p(data), ct.c_longlong(at), ct.c_longlong(data.nbytes))
        else:
            blob.view(np.uint8)[at:at + data.nbytes] = data.view(np.uint8)
    lev = np.ascontiguousarray(lev, np.float32)
    after = np.ascontiguousarray(rates, np.float64).copy()
    out = np.zeros((len(lev), 13, NZ), np.float32)
    dt = np.ascontiguousarray(dt, np.float32)
    for i in range(len(lev)):
        loaded.hostcol(i)
        loaded.tp12_case(p(blob), p(dt), ct.c_int(len(lev)), p(lev), p(after), p(out))
    return {n: out[:, i].astype(np.float64) for i, n in enumerate(TEN)}, {n: after[:, i] for i, n in enumerate(fields)}


def _level(v, dt):
    v["lvap"] = 2.5e6 + (2106.0 - 4218.0) * (v["temp"] - 273.15)
    v["ocp"] = 1.0 / (1004.0 * (1.0 + 0.887 * v["qv"]))
    return v, dt


def _smallest():
    """Odd levels, 1 C: rain holds 1 g/m3, gives 2 to the snow it freezes on and counts 1 of graupel it sweeps up and melts;
    graupel holds 1, sublimes 1 as well, and is cut by half.  Even levels, -5 C: rain is asked for twice what it holds, so
    half of what it gives graupel falls away, while graupel sublimes and splinters all it holds and the whole of that gain."""
    n = len(STEPS)
    warm = np.arange(NZ)[None, :].repeat(n, 0) % 2 == 0
    dt = np.array(STEPS)
    o = 1.0 / dt[:, None]
    w = lambda a, b: np.where(warm, a, b)
    zero = np.zeros((n, NZ))
    v = {"rho": zero + 1.0, "temp": w(274.15, 268.15), "qvsi": zero + 9e-3, "qv": zero + 2e-3, "rc": zero + 1e-12,
         "ri": zero + 1e-12, "rr": w(1e-3, 1e-4), "rs": w(5e-3, 1e-12), "rg": w(1e-3, 1e-4), "rh": zero + 1e-12}
    r = {"prs_rcs": w(2e-3, 0) * o, "prr_rcg": w(1e-3, -1e-4) * o, "prg_gde": w(-1e-3, -1e-4) * o, "pri_rfz": w(0, 1e-4) * o,
         "prg_ihm": w(0, 1e-4) * o}
    r["prr_rcs"], r["prg_rcg"], r["pri_ihm"] = -r["prs_rcs"], -r["prr_rcg"], r["prg_ihm"]
    r["pni_ihm"], r["png_gde"] = r["pri_ihm"] / 1e-12, r["prg_gde"] / 1e-7
    r["pni_rfz"], r["pbg_rcg"] = r["pri_rfz"] / 1e-9, 1000.0 * r["prg_rcg"] / w(400.0, 800.0)
    return _level(v, dt), r


def _mixes(v325, cases=2048, seed=20261222):
    """Random levels: any set of species, every rate a share of what its giver holds, as the process functions leave it."""
    g = np.random.default_rng(seed)
    shape = (cases, NZ)
    dt = np.array(STEPS)[np.arange(cases) % len(STEPS)]
    o = 1.0 / dt[:, None]
    warm = np.arange(cases)[:, None] % 2 == 0
    u = lambda a, b: g.uniform(a, b, shape)
    none, full = np.choose(g.integers(0, 3, shape), (0.15, 0.5, 0.8)), u(0.1, 0.8)

    def share(top):
        a = g.random(shape)
        return np.where(a < none, 0.0, np.where(a < none + (1 - none) * full, top, top * 10 ** u(-2, 0)))

    def mass(absent):
        return np.where(g.random(shape) < absent, 1e-12, 10 ** u(-8, -1.9))
    v = {"rho": u(0.3, 1.2), "temp": np.where(warm, 273.15 + np.where(g.random(shape) < 0.1, 0.0, u(0, 8)), 273.15 - u(1e-3, 60)),
         "qvsi": 10 ** u(-4, -2.2), "rc": mass(0.3), "ri": np.where(warm, 1e-12, mass(0.3)), "rr": mass(0.2), "rs": mass(0.2),
         "rg": mass(0.2), "rh": mass(0.5) if v325 else np.zeros(shape) + 1e-12}
    v["qv"] = v["qvsi"] * u(0.2, 1.3)
    c, i, r, s, gr, h = (v[k] > 1e-12 for k in ("rc", "ri", "rr", "rs", "rg", "rh"))
    cold, over = ~warm, v["temp"] > 273.15
    room = (v["qv"] - v["qvsi"]) * v["rho"] * o * 0.999
    q = {}
    cb = v["rc"] * o
    q["prr_wau"], q["prr_rcw"], q["pri_wfz"] = share(cb) * c, share(cb) * (c & r), share(cb) * (c & cold)
    scw, f = share(cb) * (c & s), np.where(g.random(shape) < 0.5, u(0, 0.95), 0.0) * cold
    q["prs_scw"], q["prg_scw"], q["prg_gcw"] = scw * (1 - f), scw * f, share(3 * cb) * (c & gr)
    q["prh_hcw"] = share(3 * cb) * (c & h)
    rime = q["prs_scw"] + q["prg_gcw"]
    q["pni_ihm"] = np.where(g.random(shape) < 0.5, 3.5e8 * g.random(shape) * q["prg_gcw"], 0.0) * cold
    q["pri_ihm"] = 1e-12 * q["pni_ihm"]
    with np.errstate(divide="ignore", invalid="ignore"):
        q["prs_ihm"], q["prg_ihm"] = (np.where(rime > 0, q[k] / rime * q["pri_ihm"], 0.0) for k in ("prs_scw", "prg_gcw"))
    # rain and snow: three parts that sum to zero below 0 C (one factor keeps the production in bounds), a pair above
    a, sh, b = share(3 * v["rr"] * o), g.random(shape), share(3 * v["rs"] * o)
    parts = -a, a * sh - b, a * (1 - sh) + b
    cap = lambda x, low: np.where(x < low, low / np.where(x < 0, x, -1.0), 1.0)
    one = cap(parts[0], -v["rr"] * o)
    one = one * cap(parts[1] * one, -v["rs"] * o)
    one = one * cap(-parts[2] * one, -(v["rr"] + v["rs"]) * o) * (r & s & cold)
    pair = np.where(g.random(shape) < 0.6, share(3 * v["rr"] * o), -share(v["rs"] * o)) * (r & s & warm)
    q["prr_rcs"], q["prs_rcs"], q["prg_rcs"] = parts[0] * one - pair, parts[1] * one + pair, parts[2] * one
    q["pnr_rcs"], q["png_rcs"] = a * one / 1e-7, a * (1 - sh) * one / 1e-7
    freeze, melt = share(v["rr"] * o) * (r & gr & cold), share(v["rg"] * o) * (r & gr & warm)
    q["prr_rcg"], q["prg_rcg"] = melt - freeze, freeze - melt
    q["pnr_rcg"], q["png_rcg"] = freeze / 1e-7 - melt / 1e-6, melt / 1e-7
    q["pbg_rcg"] = 1000 * freeze / 800.0 - 1000 * melt / 400.0
    q["prh_rch"] = share(v["rr"] * o) * (r & h & cold)
    q["prr_rch"], q["pnr_rch"] = -q["prh_rch"], q["prh_rch"] / 1e-7
    q["prg_rfz"], q["pri_rfz"] = share(v["rr"] * o) * (r & cold), share(v["rr"] * o) * (r & cold)
    q["pnr_rfz"], q["pni_rfz"] = q["prg_rfz"] / 1e-7, q["pri_rfz"] / 1e-9
    q["png_rfz"] = q["pnr_rfz"]
    q["pri_inu"], q["pri_iha"] = (share(np.maximum(room, 0)) * cold for _ in range(2))
    d, f = share(np.maximum(room, 0)) * (i & cold), g.random(shape)
    gone = lambda m, there: -np.minimum(share(np.maximum(-room, 0)), m * o) * (there & cold)
    dry = lambda m, there: -share(m * o) * (there & over & (room < 0) & (g.random(shape) < 0.5))
    q["pri_ide"], q["prs_ide"] = d * f + gone(v["ri"], i), d * (1 - f)
    q["prs_sde"] = share(np.maximum(room, 0)) * (s & cold) + gone(v["rs"], s) + dry(v["rs"], s)
    q["prg_gde"] = gone(v["rg"], gr) + dry(v["rg"], gr)
    q["prh_hde"] = gone(v["rh"], h)
    q["prr_sml"] = share(v["rs"] * o) * (s & over & (q["prs_sde"] == 0))
    q["prr_gml"] = share(v["rg"] * o) * (gr & over & (q["prg_gde"] == 0))
    q["prr_hml"] = share(v["rh"] * o) * (h & over)
    ib = v["ri"] * o
    q["prs_iau"], q["prs_sci"] = 0.99 * share(ib) * (i & cold), share(3 * ib) * (i & s & cold)
    q["pri_rci"], q["prr_rci"] = share(3 * ib) * (i & r & cold), share(v["rr"] * o) * (i & r & cold)
    q["prg_rci"] = q["pri_rci"] + q["prr_rci"]
    for number, of, one in (("pnr_wau", "prr_wau", 6e-11), ("png_scw", "prg_scw", 1e-8), ("png_gde", "prg_gde", 1e-7),
                            ("pni_rci", "pri_rci", 1e-10), ("pnr_rci", "prr_rci", 1e-7), ("png_rci", "prr_rci", 1e-7),
                            ("pnr_sml", "prr_sml", 1e-8), ("pnr_gml", "prr_gml", 1e-7), ("pnr_hml", "prr_hml", 1e-6)):
        q[number] = q[of] / one
    for volume, of, density in (("pbg_scw", "prg_scw", 200.0), ("pbg_gcw", "prg_gcw", 300.0), ("pbg_rcs", "prg_rcs", 800.0),
                                ("pbg_rci", "prg_rci", 800.0), ("pbg_rfz", "prg_rfz", 800.0), ("pbg_gml", "prr_gml", 400.0)):
        q[volume] = 1000.0 * q[of] / density
    long = np.broadcast_to((dt[:, None] > 120.0) & warm, shape)
    q["prr_rcw"] = q["prr_rcw"] + (q["prs_scw"] + q["prg_gcw"]) * long
    q["prs_scw"], q["prg_gcw"] = q["prs_scw"] * ~long, q["prg_gcw"] * ~long
    return _level(v, dt), q


def _judge(level, dt, before, ten, after):
    """(worst mass below zero in kg/kg, by level; water out of balance; heat out of balance in K; rates out of step)."""
    step = dt[:, None]
    low = np.max([-(level[m] / level["rho"] + ten[t] * step) for t, m in MASS.items()], axis=0)
    water = np.abs(sum(ten[t] for t in (*MASS, "qvten"))) * step
    # every exchange with vapour here is ice's (lsub); the rest of ice's change was liquid
    ice = sum(ten[t] for t in ("qiten", "qsten", "qgten", "qhten"))
    fusion = SCALARS["lsub"] - level["lvap"]           # above 0 C too: TP18
    latent = -SCALARS["lsub"] * ten["qvten"] + fusion * (ice + ten["qvten"])
    heat = np.abs(ten["tten"] - latent * level["ocp"]) * step
    apart = {}
    for number, of in IN_STEP.items():
        if number not in after or number not in before or of not in before:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            share = after[number] / before[number] - after[of] / before[of]
        apart[number] = int((np.abs(np.where((before[number] != 0) & (before[of] != 0), share, 0.0)) > 1e-4).sum())
    return low, water, heat, {k: n for k, n in apart.items() if n}


@pytest.mark.parametrize("numerics", ["strict", "fast"])
@pytest.mark.parametrize("mod", [t303, t325], ids=["v303", "v325"])
def test_one_pass_of_the_limits_leaves_nothing_below_zero(mod, numerics, tmp_path):
    v325 = mod is t325
    every = tuple(mod.CORRECTIONS)
    assert "TP12" in every
    for corrections in (tuple(c for c in every if c != "TP12"), every):
        source = mod.cuda_source(tempo_maths(_vendored_maths()), max_levels=NZ, numerics=numerics, corrections=corrections)
        code, fields = _harness(source, v325)
        for name, ((level, dt), rates) in (("smallest", _smallest()), ("mixes", _mixes(v325))):
            lev = np.stack([level[k] for k in LEVEL], axis=1)
            zero = np.zeros(level["rho"].shape)
            before = {f: np.asarray(rates.get(f, zero), np.float64) + zero for f in fields}
            ten, after = _run(source + code, fields, lev, np.stack([before[f] for f in fields], axis=1), dt, tmp_path)
            low, water, heat, apart = _judge(level, dt, before, ten, after)
            print("LIMITS", mod.__name__[-4:], numerics, "TP12" in corrections, name, "below zero by more than 1e-6 kg/kg: %d of %d,"
                  " worst %.2e; water %.1e, heat %.1e K; out of step %s" % ((low > 1e-6).sum(), low.size, low.max(), water.max(),
                                                                          heat.max(), apart))
            if "TP12" in corrections:
                assert low.max() < 2e-8, low.max()
                assert water.max() < 2e-8 and heat.max() < 1e-4, (water.max(), heat.max())
                assert not apart, apart
            elif name == "smallest":
                assert (low[:, ::2] > 2e-4).all() and (low[:, 1::2] > 2e-5).all(), low       # rain at 1 C, graupel at -5 C


def test_exact_mode_keeps_the_pinned_limits():
    for mod in (t303, t325):
        assert mod._column_source("strict", ()) == mod._COLUMN
        assert "TP12" not in mod._COLUMN and "graupel_first" not in mod._COLUMN

"""config_tempo_math=mixed: the guardrailed reflectivity of hex's own TEMPO column is finite and right (GPU tier).

THE BREAKAGE THIS PREVENTS: the mixed column promotes reflectivity_10cm to binary64, where the rain and graupel
intercepts call tempo_pow with a binary64 base and a binary32 exponent (tempo_pow(lamr, cre(2))).  That call takes
the fast column's generic tempo_pow template with T = double; with the binary64 overload inserted after the
template, the template's own call could not see it and called itself without end, which NVRTC deletes as undefined.
On a 3 km hrrrv5 forecast (HRRR 2023-03-31 18Z, 27 Nov 2026) refl10cm was NaN in 18 to 21 % of its values, and the
option was refused by name until the binary64 maths went in before the template (tempo_math.apply_mixed_guardrails).

What is measured: reflectivity_10cm on rain and graupel levels of 4,096 columns, in the fast column (binary32)
and the mixed column, both generations, against the routine's formula in float64 numpy with the same
parameters.  Every mixed value is finite and within 0.01 dBZ of the formula; the fast column (binary32
intrinsics) is within 1 dBZ, the harness check.
"""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

from woof.hex.mpasphys.rrfs import tempo_v303 as t303
from woof.hex.mpasphys.rrfs import tempo_v325 as t325

NZ = 8
NCOL = 4096
SCALARS = {"pi": 3.1415926536, "am_s": 0.069, "org2": 1.0, "ogg2": 0.5, "nrhg": 9.0}
# Arrays, every element set to the first value, then the elements reflectivity_10cm reads (0-based) set apart.
ARRAYS = {"cre": (7.0, {1: 1.0, 3: 7.0}), "crg": (1.0, {3: 720.0}), "cge": (7.0, {1: 1.0, 3: 7.0}),
          "cgg": (1.0, {3: 720.0}), "am_g": (261.8, {})}


def _harness(source, v325):
    const = "__constant__ TempoScalarsF tempo_k" in source
    lay = []
    names = list(SCALARS) + list(ARRAYS)
    for i, n in enumerate(names):
        if const and n in SCALARS:
            lay.append(f"  out[{3*i}]=1; out[{3*i+1}]=(long long)((const char*)&tempo_k.{n} - (const char*)&tempo_k);"
                       f" out[{3*i+2}]=sizeof(tempo_k.{n});")
        elif n in SCALARS:
            lay.append(f"  out[{3*i}]=0; out[{3*i+1}]=(long long)((const char*)&L->{n} - (const char*)L);"
                       f" out[{3*i+2}]=sizeof(L->{n});")
        else:
            lay.append(f"  out[{3*i}]=2; out[{3*i+1}]=(long long)((const char*)&L->{n}[0] - (const char*)L);"
                       f" out[{3*i+2}]=sizeof(L->{n});")
    hail = ", l_qh, zero, zero" if v325 else ""
    code = f"""
extern "C" __global__ void refl_layout(const TempoBlob* L, long long* out) {{
{chr(10).join(lay)}
  out[{3*len(names)}] = sizeof(TempoBlob);
}}
extern "C" __global__ void refl_case(const TempoBlob* blob, int ncase, const float* lev, float* out) {{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ncase) return;
  TempoParams P={{blob}};
  TempoCtx C{{}};
  float temp[TEMPO_NZP], rr[TEMPO_NZP], nr[TEMPO_NZP], ilamr[TEMPO_NZP], rg[TEMPO_NZP], ng[TEMPO_NZP];
  float ilamg[TEMPO_NZP], zero[TEMPO_NZP], dbz[TEMPO_NZP];
  bool l_qr[TEMPO_NZP], l_qs[TEMPO_NZP], l_qg[TEMPO_NZP], l_qh[TEMPO_NZP];
  int idx[TEMPO_NZP];
  for (int k = 0; k < TEMPO_NZP; ++k) {{
    temp[k] = 280.0f; rr[k] = nr[k] = rg[k] = ng[k] = zero[k] = 0.0f; ilamr[k] = ilamg[k] = 1.0e-3f; dbz[k] = 0.0f;
    l_qr[k] = l_qs[k] = l_qg[k] = l_qh[k] = false; idx[k] = 5;
  }}
  for (int k = 1; k <= {NZ}; ++k) {{
    const float* v = lev + ((long long)c * {NZ} + (k - 1)) * 6;
    rr[k] = v[0]; nr[k] = v[1]; ilamr[k] = v[2]; rg[k] = v[3]; ng[k] = v[4]; ilamg[k] = v[5];
    l_qr[k] = rr[k] > 0.0f; l_qg[k] = rg[k] > 0.0f;
  }}
  reflectivity_10cm(P, C, {NZ}, 0, temp, l_qr, rr, nr, ilamr, l_qs, zero, zero, zero, zero, l_qg, rg, ng, idx,
                    ilamg{hail}, dbz);
  for (int k = 1; k <= {NZ}; ++k) out[(long long)c * {NZ} + (k - 1)] = dbz[k];
}}
"""
    return code, names


def _cases():
    g = np.random.default_rng(20261208)
    shape = (NCOL, NZ)
    rain = g.random(shape) < 0.7
    graupel = g.random(shape) < 0.5
    rr = np.where(rain, 10 ** g.uniform(-6.0, -2.5, shape), 0.0)
    nr = 10 ** g.uniform(2.0, 5.0, shape)
    ilamr = 10 ** g.uniform(-4.0, -2.8, shape)
    rg = np.where(graupel, 10 ** g.uniform(-6.0, -2.5, shape), 0.0)
    ng = 10 ** g.uniform(0.0, 4.0, shape)
    ilamg = 10 ** g.uniform(-4.0, -2.6, shape)
    return np.stack([rr, nr, ilamr, rg, ng, ilamg], axis=-1).astype(np.float32)


def _formula(lev, v325):
    """module_mp_tempo_diags.F90 reflectivity_10cm with the melting flag off, no snow or hail, in float64."""
    lev = lev.astype(np.float64)
    rr, nr, ilamr, rg, ng, ilamg = (lev[..., j] for j in range(6))
    pi, org2, ogg2 = SCALARS["pi"], SCALARS["org2"], SCALARS["ogg2"]
    am_g = ARRAYS["am_g"][0]
    floor = 0.75e-22 if v325 else 1.0e-22  # each species' term before it is set (v3.2.0 lowered it)
    ze_r = np.where(rr > 0, nr * org2 * (1.0 / ilamr) ** 1.0 * 720.0 * ilamr ** 7.0, floor)
    n0_g = ng * ogg2 * (1.0 / ilamg) ** 1.0
    ze_g = np.where(rg > 0, (0.176 / 0.93) * (6.0 / pi) ** 2 * (am_g / 900.0) ** 2 * n0_g * 720.0 * ilamg ** 7.0,
                    floor)
    total = ze_r + floor + ze_g + (floor if v325 else 0.0)
    return np.maximum(-35.0, 10.0 * np.log10(total * 1.0e18)), (rr > 0) | (rg > 0)


def _run(module, names, lev, src):
    lay = cp.zeros(3 * len(names) + 1, dtype=cp.int64)
    module.get_function("refl_layout")((1,), (1,), (np.uint64(0), lay))
    lay = cp.asnumpy(lay)
    blob = cp.zeros(int(lay[-1]) // 8 + 1, dtype=cp.float64)
    raw = blob.view(cp.uint8)
    for i, name in enumerate(names):
        kind, off, size = (int(x) for x in lay[3 * i:3 * i + 3])
        if name in SCALARS:
            data = np.asarray([SCALARS[name]], dtype=np.float64 if size == 8 else np.float32)
        else:
            first, rest = ARRAYS[name]
            item = 8 if f"using TK_{name} = double;" in src else 4
            vals = np.full(size // item, first)
            for j, v in rest.items():
                vals[j] = v
            data = vals.astype(np.float64 if item == 8 else np.float32)
        data = data.view(np.uint8)
        if kind == 1:
            ptr = module.get_global("tempo_k")
            (ptr + off).copy_from_host(data.ctypes.data, data.nbytes)
        else:
            raw[off:off + data.nbytes] = cp.asarray(data)
    out = cp.zeros((lev.shape[0], NZ), dtype=cp.float32)
    module.get_function("refl_case")(((lev.shape[0] + 63) // 64,), (64,), (blob, np.int32(lev.shape[0]),
                                                                         cp.asarray(lev), out))
    cp.cuda.Device().synchronize()
    return cp.asnumpy(out).astype(np.float64)


@pytest.mark.parametrize("numerics", ["fast", "mixed"])
@pytest.mark.parametrize("mod", [t303, t325], ids=["v303", "v325"])
def test_mixed_reflectivity_is_finite_and_matches_the_formula(mod, numerics, monkeypatch):
    from woof.hex import numerics as hexnum
    from woof.hex.mpasphys.resources_build import _vendored_maths, tempo_maths
    from woof.hex.mpasphys.rrfs import tempo_math
    monkeypatch.setattr(tempo_math, "mixed_selected", lambda: numerics == "mixed")
    src = mod.cuda_source(tempo_maths(_vendored_maths()), max_levels=NZ, numerics="fast")
    assert ("using mp_acc = double;" in src) == (numerics == "mixed")
    v325 = mod is t325
    code, names = _harness(src, v325)
    options = tuple(hexnum.options(mod.COMPILE_OPTIONS, numerics="fast"))
    module = cp.RawModule(code=src + code, options=options, name_expressions=None)
    lev = _cases()
    dbz = _run(module, names, lev, src)
    ref, echo = _formula(lev, v325)
    assert echo.sum() > NCOL, echo.sum()
    tol = 0.01 if numerics == "mixed" else 1.0
    bad = ~np.isfinite(dbz)
    assert not bad.any(), f"{bad.sum()} of {dbz.size} reflectivities not finite ({bad[echo].sum()} with echo)"
    err = np.abs(dbz - ref)
    assert err.max() < tol, (float(err.max()), float(np.median(err)))

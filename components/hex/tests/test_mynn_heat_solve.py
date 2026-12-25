# SPDX-License-Identifier: Apache-2.0
"""MY9 and PB6: MYNN's heat solve makes no heat by rounding, and the heat of friction arrives whole.

THE BREAKAGE THIS PREVENTS: (1 + mixing) was formed in 32 bits, which keeps two digits of a mixing number of 1e-5 and leans one way:
up to 2 W/m2 of heat from nothing; and friction's heat was cut by 10 to 18 percent below 100 hPa and added to potential temperature
as if it were temperature.  The lines of theta's solve are cut out of each kernel and run on the processor in 32 and in 64 bits."""
import ctypes as ct
import re
import shutil
import subprocess

import numpy as np
import pytest

from woof.hex.mpasphys import bl_mynn_v842 as v842
from woof.hex.mpasphys.rrfs import bl_mynnedmf_c6d08709 as pin, bl_mynnedmf_c942418 as older, bl_mynnedmf_v611 as v611

NZ, NC, CP = 50, 200, 1004.5
FIELDS = ("dtz", "khdz", "rhoinv", "s_aw", "sd_aw", "s_awthl", "sd_awthl", "tcd", "diss_heat", "sub_thl", "det_thl", "thl")
HOST = """
#include <cmath>
typedef REAL real;
struct Row { real v[NZ + 2]; real& operator()(int k) { return v[k]; } };
static real add(real a, real b) { return a + b; }
static real sub(real a, real b) { return a - b; }
static real mul(real a, real b) { return a * b; }
#define r6_add add
#define r6_sub sub
#define r6_mul mul
#define r6_neg(a) (-(a))
#define mpas_add add
#define mpas_sub sub
#define mpas_mul mul
#define mynn_neg(a) (-(a))
#define mynn_trip(lo, hi, st) ((hi) - (lo) + 1)
#define mynn_lane_sync()
#define s_aw1 s_aw
#define sd_aw1 sd_aw
#define s_awthl1 s_awthl
#define sd_awthl1 sd_awthl
static void f_tridiag2(int n, Row& a, Row& b, Row& c, Row& d, Row& x) {
  static Row cp, dp;
  cp(1) = c(1) / b(1); dp(1) = d(1) / b(1);
  for (int k = 2; k <= n; ++k) { const real m = b(k) - cp(k - 1) * a(k); cp(k) = c(k) / m; dp(k) = (d(k) - dp(k - 1) * a(k)) / m; }
  x(n) = dp(n);
  for (int k = n - 1; k >= 1; --k) x(k) = dp(k) - cp(k) * x(k + 1);
}
extern "C" void solve(int edmf, const double* in, double flt_, double rhosfc_, double delt_, double* out) {
  static Row %s, a, b, c, d, x, upcont, dncont;
  Row* rows[] = {%s};
  for (int f = 0; f < %d; ++f) for (int k = 1; k <= NZ + 1; ++k) (*rows[f])(k) = (real)in[f * (NZ + 1) + k - 1];
  const real one = 1, zero = 0, p5 = real(.5), upwind = 1, flt = (real)flt_, rhosfc = (real)rhosfc_, delt = (real)delt_;
  const int kts = 1, kte = NZ, bl_mynn_edmf = edmf, lane_sub = 0, lane_width = 1; int k = 1;
  for (int j = 1; j <= NZ; ++j) { upcont(j) = 0; dncont(j) = 0; }
  %s
  for (int j = 1; j <= NZ; ++j) out[j - 1] = thl(j);
}
"""


def compiled(text: str, real: str, work):
    names = ", ".join(FIELDS)
    body = re.sub(r"\bfloat\b", "real", text).replace("0.f", "real(0)").replace("1.f", "real(1)").replace("0.5f", "real(.5)")
    body += "}" * (body.count("{") - body.count("}"))                                     # the last loop, cut behind its line
    code = work / f"solve{len(list(work.iterdir()))}.cpp"
    code.write_text(HOST % (names, ", ".join("&" + n for n in FIELDS), len(FIELDS), body))
    subprocess.run(["c++", "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-w", f"-DREAL={real}", f"-DNZ={NZ}", str(code), "-o",
                    str(code.with_suffix(".so"))], check=True)
    call = ct.CDLL(str(code.with_suffix(".so"))).solve
    call.argtypes = [ct.c_int, ct.c_void_p, ct.c_double, ct.c_double, ct.c_double, ct.c_void_p]
    return call


def columns():
    """A convective layer 1.5 km deep with plumes, weak mixing (1e-3 to 1e-1 m2/s) in the air above; 20 s steps."""
    rng = np.random.default_rng(7)
    dz = np.linspace(20.0, 600.0, NZ) * rng.uniform(0.95, 1.05, (NC, 1))
    face = np.concatenate([np.zeros((NC, 1)), np.cumsum(dz, 1)], 1)
    mid = 0.5 * (face[:, 1:] + face[:, :-1])
    rho = 1.15 * np.exp(-mid / 8500.0)
    top = rng.uniform(1000.0, 2000.0, (NC, 1))
    theta = 300.0 + np.where(mid > top, 2.0 + 0.004 * (mid - top), 0.0) + rng.normal(0.0, 0.05, mid.shape)
    inside = np.clip(1.0 - face / top, 0.0, 1.0)
    k = 60.0 * (face / top) * inside**2 * 6.75 + 10.0 ** rng.uniform(-3.0, -1.0, face.shape)
    gap = np.concatenate([dz[:, :1], 0.5 * (dz[:, 1:] + dz[:, :-1]), dz[:, -1:]], 1)
    khdz = 1.15 * np.exp(-face / 8500.0) * k / gap
    khdz[:, 0] = 0.0
    plume = 0.1 * inside * (face > 0.0)
    below = np.concatenate([theta[:, :1], theta], 1)
    full = lambda a: np.concatenate([a, a[:, -1:]], 1)
    zero = np.zeros_like(face)
    data = dict(dtz=full(20.0 / dz), khdz=khdz, rhoinv=full(1.0 / rho), s_aw=plume, sd_aw=zero, s_awthl=plume * (below + 0.4), sd_awthl=zero,
                tcd=zero, diss_heat=full(2e-6 * (mid < top)), sub_thl=zero, det_thl=zero, thl=full(theta))
    return np.stack([data[name] for name in FIELDS], 1).astype(np.float32).astype(float), rho * dz


def block(source: str) -> str:
    end = source.index("thl(k) = x(k);") if "thl(k) = x(k);" in source else source.index("_add(thl(k), x(k));")
    first = re.search(r"^[abd]\((?:k|1)\) = [^\n]*diss_heat\(k\)", source, re.M).start()
    begin = source.rindex("k = kts;", 0, first)
    end = source.index("\n", end)
    text = source[begin:end]
    if "bl_mynn_edmf) > (1)" in source[begin - 2500:begin] and "} else {" in text:
        text = "if (bl_mynn_edmf > 1) { " + text
    return "\n".join(line for line in text.split("\n") if not line.startswith("//")).replace("(((k) - (1)))", "(k - 1)").replace(
        "(((k) + (1)))", "(k + 1)")


KERNELS = {"v6.1.1": (v611, "MY9"), "c6d08709": (pin, "MY9"), "c942418": (older, "MY9"), "v8.4.2": (v842, "PB6")}


def texts(name):
    module, finding = KERNELS[name]
    if module is v842:
        from woof.hex.mpasphys.driver_v842 import correct_source
        return module.MYNN_MODULE_CUDA, correct_source(module.MYNN_MODULE_CUDA, module.MYNN_TEXT_CORRECTIONS, (finding,), "test")
    return module.MODULE_CUDA, module.module_cuda((finding,))


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++ compiler")
@pytest.mark.parametrize("name", KERNELS)
def test_the_heat_solve_makes_no_heat_by_rounding(name, tmp_path):
    fields, mass = columns()
    whole, change = (block(text) for text in texts(name))

    def heat(call, edmf):
        out = np.zeros((NC, NZ))
        for c in range(NC):
            given = np.ascontiguousarray(fields[c])
            call(edmf, given.ctypes.data, 0.2, 1.15, 20.0, out[c].ctypes.data)
        return out

    for edmf in (1, 2) if "bl_mynn_edmf > 1" in change else (1,):
        exact = heat(compiled(whole, "double", tmp_path), edmf)
        same = heat(compiled(change, "double", tmp_path), edmf)
        assert np.abs(exact - same).max() < 1e-10                                      # the same equations
        made = {}
        for form, text in (("whole", whole), ("change", change)):
            wrong = heat(compiled(text, "float", tmp_path), edmf) - exact
            made[form] = (CP * mass * wrong).sum(1) / 20.0                             # W/m2 from nothing
        assert np.abs(made["whole"]).mean() > 0.5, made["whole"].mean()                # what 0.7.15 made
        assert abs(made["change"].mean()) < 0.1 and np.abs(made["change"]).mean() < 0.4 * np.abs(made["whole"]).mean()


@pytest.mark.parametrize("name", KERNELS)
def test_friction_heats_in_full_below_100_hpa(name):
    before, after = texts(name)
    line = next(text for text in after.split("\n") if re.match(r"diss_heat1?\(k\) = \w+_div\(", text))
    assert line not in before
    rate, pressure = re.match(r"(\w+)\(k\) = \w+_div\((\w+)\(k\)", line).groups()
    right = re.sub(r"\(float\)|(?<=\d\.)f", "", line.split(" = ", 1)[1].rstrip(";"))
    test, yes, no = re.match(r"\w+_div\((\w+\(k\) < 10000\.) \? (.*) : (\w+\(k\)), ex1\(k\)\)$", right).groups()
    names = dict(k=0, mynn_max=max, mynn_exp=np.exp, r6_mul=lambda a, b: a * b, mpas_mul=lambda a, b: a * b, r6_sub=lambda a, b: a - b,
                 mpas_sub=lambda a, b: a - b, r6_div=lambda a, b: a / b, mpas_div=lambda a, b: a / b)
    for p, share in ((1.0e5, 1.0), (5.0e4, 1.0), (1.0e4, 1.0), (5.0e3, np.exp(-1.0))):
        names.update({rate: lambda k: 1.0e-4, pressure: lambda k: p})
        assert eval(yes if eval(test, names) else no, names) == pytest.approx(1.0e-4 * share)


def test_a_plain_run_applies_it_and_exact_mode_does_not():
    from woof.hex.mpasphys.driver_v842 import resolve_namelist as mpas
    from woof.hex.mpasphys.rrfs.driver_rrfs import resolve_namelist as rrfs
    for resolve, suite, finding in ((rrfs, "hrrrv5", "MY9"), (mpas, "convection_permitting", "PB6")):
        text = f"&physics\nconfig_physics_suite='{suite}'\n/"
        assert finding in resolve(text, default_backend="hex-cuda", physics_mode="correct").corrections
        assert finding not in resolve(text, default_backend="hex-cuda", physics_mode="exact").corrections


@pytest.mark.parametrize("hrrrv5_only", (True, False))
def test_the_default_runs_fast_form_solves_for_the_change_too(hrrrv5_only):
    """THE BREAKAGE: the fast form of hrrrv5 looks for a line of theta's solve to share its factors, and did not find it here."""
    from woof.hex.mpasphys.rrfs.mynn_fast_v611 import image_request
    text = image_request(hrrrv5_only, ("MY9",))[0]
    body = text[text.index("solve for the change of theta"):]
    assert "b(k) = r6_add(one, b(k)); }" in body
    first = re.search(r"f_tridiag2\w*\(", body).group(0)
    assert first == ("f_tridiag2_factor_solve(" if hrrrv5_only else "f_tridiag2(")
    assert text.count("f_tridiag2_reuse(kte, a, b, c") == image_request(hrrrv5_only, ())[0].count("f_tridiag2_reuse(kte, a, b, c")

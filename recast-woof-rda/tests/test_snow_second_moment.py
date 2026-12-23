"""The radar operator's snow echo is made on the second moment the forecast's own TEMPO takes.

On the processor: snow_moments out of the hex engine's TEMPO source, and tempo_snow_params out of the operator's, compiled
side by side. On a card: the engine's whole reflectivity of a snow state against the operator's.
"""
from __future__ import annotations

import ast
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "woof_rda" / "engines" / "fast" / "tempo_refl_gpu.py"
TEMPS = (273.0, 270.0, 263.0, 253.0, 243.0, 228.0, 208.0)
MASS = (1.0e-5, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3)

DRIVER = r"""
int main() {
    TempoParams P; const float t[] = {%(temps)s}, m[] = {%(mass)s};
    for (float tk : t) for (float rs : m) {
        double smob, smoc, smoz;
        snow_moments(P, rs, std::min(-0.1f, tk - 273.15f), &smob, &smoc, nullptr, nullptr, nullptr, nullptr, nullptr,
                     nullptr, nullptr, &smoz);
        const double k = (0.176 / 0.93) * std::pow(6.0 / M_PI, 2) * std::pow(0.069 / 900.0, 2) * 1.0e18;
        float C, g; tempo_snow_params(tk, C, g);
        std::printf("%%.6f %%.6f\n", 10.0 * std::log10(k * smoz), 10.0 * std::log10(double(C) * std::pow(double(rs), double(g))));
    }
}
"""


def _operator_text() -> str:
    text = next(ast.literal_eval(a.value) for a in ast.parse(SOURCE.read_text(encoding="utf-8")).body
                if isinstance(a, ast.Assign) and getattr(a.targets[0], "id", "") == "_TEMPO_REFL_CUDA")
    return text.split("// Forward + Analytical Derivative")[0]


def _echoes(tmp_path, corrections: tuple[str, ...], define: str = "") -> np.ndarray:
    """dBZ of snow alone by (the engine's TEMPO, the operator), for every temperature and mass."""
    from woof.hex.mpasphys.rrfs import tempo_v325

    column = tempo_v325.corrected_column(corrections)
    moments = "TEMPO_HD void snow_moments(" + column.split("TEMPO_HD void snow_moments(")[1].split("\n}\n")[0] + "\n}\n"
    sa, sb = ([float(v) for v in values] for values in _polynomials())
    engine = """
#include <algorithm>
#include <cmath>
#include <cstdio>
#define TEMPO_HD
#define __device__
#define __forceinline__ inline
struct TempoParams {};
struct TempoPowBase {double x;};
static double tempo_pow(double x, double y) {return std::pow(x, y);}
static TempoPowBase tempo_pow_base(double x) {return {x};}
static double tempo_pow_with(TempoPowBase b, double y) {return std::pow(b.x, y);}
// TEMPO's words: snow mass 0.069 D^2; cse(1), (3), (13), (15), (16), (17) are bm_s + 1, 2 bm_s and three this test does not read
static const float k_bm_s = 2.0f, k_oams = 1.0f / 0.069f, k_lam0 = 20.78f, k_lam1 = 3.29f, k_kap0 = 490.6f, k_kap1 = 17.46f,
                   k_mu_s = 0.6357f, k_t0 = 273.15f;
static const float k_sa[10] = {%s}, k_sb[10] = {%s};
static const float k_cse[18] = {3.0f, 1.0f, 4.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.5f, 1.0f, 1.6357f, 2.5f, 2.5f, 1.0f};
static const float k_csg[18] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
#define PS(name) k_##name
#define PA1(name, i) k_##name[(i) - 1]
""" % (", ".join(f"{v}f" for v in sa), ", ".join(f"{v}f" for v in sb))
    names = dict(temps=", ".join(f"{v}f" for v in TEMPS), mass=", ".join(f"{v}f" for v in MASS))
    exe = tmp_path / "snow"
    subprocess.run(["g++", "-std=c++17", "-O2", "-x", "c++", "-o", str(exe), "-"], text=True, check=True,
                   input=engine + moments + "using std::pow; using std::fmax;\n" + define + _operator_text() + DRIVER % names)
    out = subprocess.run([str(exe)], text=True, check=True, capture_output=True).stdout
    return np.array([[float(v) for v in line.split()] for line in out.splitlines()]).reshape(len(TEMPS), len(MASS), 2)


def _polynomials():
    from woof.hex.mpasphys.rrfs import tempo_refl_v303
    import json
    words = json.loads(tempo_refl_v303._pin_metadata("rrfs-44c0849").read_text())["tempo_constants"]
    for name in ("sa", "sb"):
        row = words[name]
        yield np.array(row["words"], np.uint64 if row["dtype"] == "float64" else np.uint32).view(row["dtype"])


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_snow_echo_is_the_forecasts_in_both_forms(tmp_path):
    """Fails on 2ecfc7175: the operator had the pinned TEMPO's fit of the second moment, the default forecast has not."""
    from woof.hex.mpasphys.driver_v842 import load_table

    declared = load_table()["mpasphys_rrfs"]["slots"]["microphysics"]["cuda_entries"]["mp_tempo"]["corrections"]
    plain = _echoes(tmp_path, tuple(c for c in declared if c == "TP5"))
    assert np.abs(plain[..., 0] - plain[..., 1]).max() < 0.01, plain[..., 1] - plain[..., 0]
    pinned = _echoes(tmp_path, (), "#define TEMPO_SNOW_MASS_MOMENT 0\n")
    assert np.abs(pinned[..., 0] - pinned[..., 1]).max() < 0.01
    # The two forms are not the same echo: near the melting level the fit reads snow low.
    assert (plain[0, :, 0] - pinned[0, :, 0]).max() > 0.5


def test_the_operator_follows_the_engines_own_table(monkeypatch):
    pytest.importorskip("cupy")
    from woof.hex import forecast_door
    from woof.hex.mpasphys import driver_v842
    from woof_rda.engines.fast import tempo_refl_gpu as op

    entry = driver_v842.load_table()["mpasphys_rrfs"]["slots"]["microphysics"]["cuda_entries"]["mp_tempo"]
    op.forecast_snow_mass_moment.cache_clear()
    assert op.forecast_snow_mass_moment() is ("TP5" in entry["corrections"])
    for name, value in (("PHYSICS_MODE_DEFAULT", "exact"),):
        monkeypatch.setattr(forecast_door, name, value)
        op.forecast_snow_mass_moment.cache_clear()
        assert op.forecast_snow_mass_moment() is False
    op.forecast_snow_mass_moment.cache_clear()


def test_a_snow_states_echo_is_the_engines_on_a_card():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception as exc:
        pytest.skip(f"no CUDA device ({exc})")
    from woof.hex.mpasphys.resources_build import PhysicsResourceError
    from woof.hex.mpasphys.rrfs.tempo_refl_v303 import refl10cm
    from woof_rda.engines.fast.tempo_refl_gpu import tempo_refl_exact_2m, tempo_refl_fwd_adj_s, forecast_snow_mass_moment

    nz, n = 40, 256
    t = np.repeat(np.linspace(272.9, 222.0, nz, dtype="f")[:, None], n, 1)
    p = np.repeat(np.linspace(7.0e4, 2.5e4, nz, dtype="f")[:, None], n, 1)
    qv = np.full((nz, n), 1.0e-4, "f")
    qs = np.repeat(np.geomspace(2.0e-5, 4.0e-3, n, dtype="f")[None, :], nz, 0)
    zero = np.zeros((nz, n), "f")
    rho = 0.622 * p / (287.04 * t * (qv + 0.622))
    dev = {k: cp.asarray(v, "f") for k, v in dict(t=t, p=p, qv=qv, qs=qs, z=zero, rho=rho).items()}
    seen = {}
    for mass in (True, False):
        try:
            engine = refl10cm(dict(t=t, p=p, qv=qv, qc=zero, qr=zero, nr=zero, qs=qs, qg=zero, ng=zero, volg=zero),
                              corrections=("TP5",) if mass else ())
        except PhysicsResourceError as exc:
            pytest.skip(str(exc))
        operator = tempo_refl_exact_2m(dev["z"], dev["z"], dev["qs"], dev["z"], dev["z"], dev["z"], dev["rho"], dev["t"],
                                       snow_mass_moment=mass)
        gap = float(cp.abs(engine - operator).max())
        assert gap < 0.05, (mass, gap)
        seen[mass] = cp.asnumpy(operator)
    own = tempo_refl_exact_2m(dev["z"], dev["z"], dev["qs"], dev["z"], dev["z"], dev["z"], dev["rho"], dev["t"])
    assert np.array_equal(cp.asnumpy(own), seen[forecast_snow_mass_moment()])
    assert np.abs(seen[True] - seen[False]).max() > 0.5

    # The transpose against a central difference in mass and temperature, in both forms.
    rng = np.random.default_rng(7)
    m = 65536
    f = lambda lo, hi: cp.asarray(rng.uniform(lo, hi, m), "f")
    sr, ss, sg, dens, temp = f(.001, .002), f(.005, .05), f(.001, .002), f(.5, 1.1), f(225., 272.)
    bg = (cp.full(m, 8e6, "f"), cp.full(m, 4e6, "f"), cp.full(m, 400., "f"))
    w, ds, dt = (cp.asarray(rng.normal(0, s, m), "f") for s in (1., .001, .5))
    for mass in (True, False):
        ar, at = cp.empty_like(sr), cp.empty_like(sr)
        _, _, gs, _ = tempo_refl_fwd_adj_s(sr, ss, sg, dens, temp, *bg, w, thermo_grads=(ar, at), snow_mass_moment=mass)
        h = np.float32(.25)
        up, down = (tempo_refl_fwd_adj_s(sr, ss + k * h * ds, sg, dens, temp + k * h * dt, *bg, snow_mass_moment=mass)[0]
                    for k in (1, -1))
        fd = float((w.astype("d") * (up.astype("d") - down)).sum()) / (2 * float(h))
        adj = float((gs.astype("d") * ds + at.astype("d") * dt).sum())
        assert abs(adj - fd) < 5e-3 * abs(fd), (mass, adj, fd)

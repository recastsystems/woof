"""Thompson where cloud freezes below -38 C: the default kernels against WRF's words (mp_physics=8, and 28 as WRF 3.9).

    python tools/thompson_real_column_parity/cold_cloud_check.py

Both forms run on the processor (host_backend) from the same built columns, one 18 s step:

``cloud``  cloud of 1e-7 to 2e-3 kg/kg at 195 to 234 K, from dry to a third supersaturated over water.  The
           sources freeze it; the final phase change (:3956-3965) then freezes what is left or has just condensed.
``heavy``  cloud of 0.05 to 5 g m-3 there, as in a strong updraft: it freezes and falls in the same step, at the speed
           WRF takes from a number capped at 999 per litre (:3036-3055, :3669-3673).
``fork``   the same heavy cloud through mp_physics=28 as WRF 3.9 (NOAA's fork, capped at 499 per litre), against the
           fork's own column kernel.

WRF's words are run twice: as they are, and with the droplet number held at zero or above.  In WRF a cloud the sources
emptied loses its fixed 100 droplets per cm3 a second time when it evaporates (:3429), its number goes to -100 per cm3,
and wherever rounding leaves a trace of cloud the final freezing subtracts that from the ice.  Whether a trace is left
is decided by the last bit, so the default form is held to the words without that accident.  Prints one JSON object."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
os.environ["GPUWM_NUMERICS"] = "fast"
for _name in [n for n in os.environ if n.startswith(("WOOF_FAST_DEFAULTS", "GPUWM_FAST_DEFAULTS", "WOOF_THOMPSON_F",
                                                    "GPUWM_THOMPSON_F", "ARWEN_"))]:
    del os.environ[_name]          # the closed limiter and binary32 forms have tests of their own
os.environ["GPUWM_WRF_EXACT"] = "0"

import numpy as np  # noqa: E402

import host_backend  # noqa: E402

host_backend.install()
import real_column_parity as R  # noqa: E402

f32, NCOL, NZ, DT = np.float32, 480, 24, 18.0
WORDS = "const float xnc = nc1d + ncten * DT;"


def columns(kind):
    r = np.random.default_rng(11)
    lev = np.linspace(0.0, 1.0, NZ)[None, :]
    temperature = 234.0 - 38.0 * lev + r.uniform(-1.0, 0.0, (NCOL, NZ))
    pressure = 42000.0 * (12000.0 / 42000.0) ** lev * r.uniform(0.9, 1.1, (NCOL, 1))
    water = 611.2 * np.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
    full = 0.622 * water / pressure
    vapour = full * (r.uniform(0.1, 1.35, (NCOL, NZ)) if kind == "cloud" else 1.0)
    rho = pressure / (287.04 * temperature)
    cols = {"p": pressure, "th": temperature * (1.0e5 / pressure) ** (287.0 / 1004.0), "qv": vapour,
            "geop": np.broadcast_to(np.arange(NZ + 1) * 300.0 * 9.81, (NCOL, NZ + 1)), "w": np.zeros((NCOL, NZ + 1))}
    for name in ("qc", "qr", "qi", "qs", "qg", "ni", "nr"):
        cols[name] = np.zeros((NCOL, NZ))
    if kind == "cloud":
        cols["qc"] = 10.0 ** r.uniform(-7.0, -2.7, (NCOL, NZ))
    else:
        cols["qc"] = np.linspace(0.05e-3, 5.0e-3, NCOL)[:, None] / rho
    return R.prepare({k: np.asarray(v, f32) for k, v in cols.items()}, 8)


def step(inp, adapter, mp=8, version="wrf_461"):
    state = R.ColumnState(inp, mp)
    cfg = SimpleNamespace(mp_physics=mp, no_mp_heating=0, mp_tend_lim=10.0, thompson_version=version,
                          thompson_fork_snow_fall="blend")
    surface = adapter(state, cfg, DT)
    out = {n: R._cols(getattr(state, n)) for n in ("qc", "qi", "ni", "qv")}
    out["surface"] = np.asarray(surface.rainncv, np.float64).ravel()
    return out


def fork():
    """The heavy cloud through the WRF 3.9 generation: its default kernels and its column kernel."""
    from woof.core import microphysics_aerosol as A, thompson_fork as F
    inp = columns("heavy")
    rho = inp["p"] / (287.04 * inp["T"])
    inp.update(nc=np.asarray(1.0e8 / rho, f32), nwfa=np.full_like(inp["p"], 1.0e9), nifa=np.full_like(inp["p"], 1.0e6),
               nwfa2d=np.zeros(NCOL, f32), nifa2d=np.zeros(NCOL, f32))
    F._kernel = lambda: host_backend.host_get_kernel(F.MODULE, F.KERNEL)
    F._tile = lambda kernel, ncol: ncol
    default = step(inp, A._apply_thompson_aerosol, 28, "wrf_39_noaa")
    words = step(inp, lambda s, c, dt: A._apply_thompson_fork_call(s, c, dt, A._thompson_table_root(),
                                                                   refl_10cm_due=False), 28, "wrf_39_noaa")
    return {n: float(default[n].sum() / words[n].sum() - 1.0) for n in ("ni", "qi", "surface")}


def main():
    from woof.core import microphysics as M
    result = {}
    for kind in ("cloud", "heavy"):
        inp = columns(kind)
        default = step(inp, M._apply_thompson_default)
        host_backend.set_transform("thompson_classic", None)
        words = step(inp, M._apply_thompson_strict)

        def held(text):
            assert text.count(WORDS) == 1, "WRF's final freezing moved in thompson_classic.cu"
            return text.replace(WORDS, "const float xnc = fmaxf(0.f, nc1d + ncten * DT);")

        host_backend.set_transform("thompson_classic", held)
        ref = step(inp, M._apply_thompson_strict)
        host_backend.set_transform("thompson_classic", None)
        shift = lambda a, n: float(a[n].sum() / ref[n].sum() - 1.0)
        result[kind] = {
            "ni": shift(default, "ni"), "qi": shift(default, "qi"), "surface": shift(default, "surface"),
            "ni_cells_apart": float((np.abs(default["ni"] - ref["ni"]) > 1e-2 * ref["ni"]).mean()),
            "ni_of_wrfs_words": shift(words, "ni"),
        }
    result["fork"] = fork()
    print(json.dumps(result))


if __name__ == "__main__":
    main()

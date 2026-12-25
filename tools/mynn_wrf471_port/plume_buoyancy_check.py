"""How buoyant is the cloud of a MYNN plume?  WRF's words beside a plain run's, for the generations before WRF 4.8.0.

    python tools/mynn_wrf471_port/plume_buoyancy_check.py

The routine that condenses a plume's water (condensation_edmf; for WRF 4.7.1 the downdraft's condensation_ddmf too) is run on the
processor, out of the text a run compiles: 300 K of liquid-water potential temperature and a total water that leaves about 1 g/kg of
cloud.  ``thv`` is the virtual potential temperature it gives, ``right`` the one its own cloud water has with theta = thl + Lv/(cp
exner) qc and the same weights for vapour and water, both in K.  Prints one JSON object."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "thompson_real_column_parity"), str(HERE.parent / "mynn_wrf480_port")]
os.environ.update(GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0")
os.environ.pop("WOOF_MYNN_W30", None)
import numpy as np  # noqa: E402
import host_backend  # noqa: E402
host_backend.install()
from plume_and_sea_check import on_processor  # noqa: E402
from woof.core import kernels, mynn471_gpu, mynn_plume_heat  # noqa: E402
from woof.fp32 import cold_fits  # noqa: E402

F = np.float32
XLVCP, RVOVRD, P608 = 2.5e6 / 1004.5, 461.6 / 287.0, 461.6 / 287.0 - 1.0
#: hPa, g/kg of total water
AIR = ((900.0, 17.5), (850.0, 15.5), (700.0, 9.6))
HEAD = 'extern "C" __global__ void plume_probe(const float*qt, const float*thl, const float*p, const float*z, float*thv, float*qc, float*td, float*qd) {'
OWN = HEAD + " float v = 0.f, q = 0.f; mynn_condensation_edmf(qt[0], thl[0], p[0], z[0], &q, &v); thv[0] = v; qc[0] = q; }\n"
WRF471 = HEAD + r"""
 static unsigned char work[1 << 16]; int off = 0;
 float a = qt[0], b = thl[0], d = p[0], e = z[0], v = 0.f, q = 0.f, w = 0.f, r = 1.e-6f, i = 0.f;
 condensation_edmf__(work, 1, &a, &b, &d, &e, &v, &q); thv[0] = v; qc[0] = q;
 condensation_ddmf__(work, 1, &a, &b, &d, &e, &w, &r, &i, &off); td[0] = w; qd[0] = r;
}
"""


def texts():
    """generation -> (the text a plain run compiles, how WRF has it, the probe)."""
    out = {}
    plain = kernels.module_source("mynn_pbl")
    for generation, macro in (("wrf_461", ""), ("gsd_41", "#define MYNN_GSD41 1\n")):
        out[generation] = [macro + t for t in (plain, undone("mynn_pbl", plain))] + [OWN]
    plain = mynn_plume_heat.repaired("mynn471", cold_fits(mynn471_gpu.source(49)))
    out["wrf_471"] = [plain, undone("mynn471", plain), WRF471]
    return out


def undone(name, text):
    for wrf, ours in mynn_plume_heat.REPAIRS[name]:
        assert text.count(ours) == 1, (name, ours)
        text = text.replace(ours, wrf)
    return text


def main():
    out = {}
    for generation, (plain, wrf, probe) in texts().items():
        out[generation] = {}
        for name, text in (("wrf", wrf), ("plain", plain)):
            module = host_backend.HostModule(f"plume-{generation}-{name}", on_processor(text) + probe)
            rows = out[generation][name] = {}
            for hpa, water in AIR:
                a = lambda v: np.full(1, v, F)
                got = {n: a(0.0) for n in ("thv", "qc", "td", "qd")}
                module.get_function("plume_probe")((1,), (1,), (a(1e-3 * water), a(300.0), a(100.0 * hpa), a(2000.0), *got.values()))
                exner, qt = (hpa / 1000.0) ** (287.0 / 1004.5), 1e-3 * water
                qc, qd = (float(got[n][0]) for n in ("qc", "qd"))
                rows[f"{hpa:.0f} hPa"] = {
                    "cloud": round(1e3 * qc, 3), "thv": round(float(got["thv"][0]), 3),
                    "right": round((300.0 + XLVCP / exner * qc) * (1.0 + qt * (RVOVRD - 1.0) - RVOVRD * qc), 3)}
                if generation == "wrf_471":
                    rows[f"{hpa:.0f} hPa"] |= {"down": round(float(got["td"][0]), 3),
                                               "right down": round((300.0 + XLVCP / exner * qd) * (1.0 + P608 * (qt - qd)), 3)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
